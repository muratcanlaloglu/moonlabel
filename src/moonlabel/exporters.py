from __future__ import annotations

import base64
import io
import json
import mimetypes
import random
import re
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.etree.ElementTree import Element, SubElement, fromstring, tostring

from .coco import CocoWriter
from .types import Detection
from .utils import IMAGE_EXTENSIONS, load_image_normalized


def _clamp_int(v: float, lo: int, hi: int) -> int:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return int(v)


def format_yolo_lines(
    detections: Iterable[Detection],
    image_size: Tuple[int, int],
    class_to_id: Dict[str, int],
) -> str:
    width, height = image_size
    lines: List[str] = []
    for det in detections:
        x_c, y_c, w, h = det.to_yolo(width, height)
        class_id = class_to_id.get(det.label, 0)
        lines.append(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def build_data_yaml(
    class_list: Sequence[str],
    *,
    has_val: bool = False,
    has_test: bool = False,
) -> str:
    if has_val:
        train_path = "images/train"
        val_path = "images/val"
        test_path = "images/test" if has_test else "images/val"
    else:
        train_path = "images"
        val_path = "images"
        test_path = "images"

    lines = [
        "path: .",
        f"train: {train_path}",
        f"val: {val_path}",
        f"test: {test_path}",
        "",
        "names:",
        *[f"  {idx}: {name}" for idx, name in enumerate(class_list)],
    ]
    return "\n".join(lines) + "\n"


def build_voc_xml_bytes(
    image_filename: str,
    image_size: Tuple[int, int, int],
    detections: Iterable[Detection],
    *,
    folder_name: str = "annotations",
) -> bytes:
    w, h, d = image_size
    root = Element("annotation")
    SubElement(root, "folder").text = folder_name
    SubElement(root, "filename").text = image_filename

    size_el = SubElement(root, "size")
    SubElement(size_el, "width").text = str(w)
    SubElement(size_el, "height").text = str(h)
    SubElement(size_el, "depth").text = str(d)
    SubElement(root, "segmented").text = "0"

    if w > 0 and h > 0:
        for det in detections:
            xmin = _clamp_int(det.x_min, 0, w - 1)
            ymin = _clamp_int(det.y_min, 0, h - 1)
            xmax = _clamp_int(det.x_max, 1, w)
            ymax = _clamp_int(det.y_max, 1, h)
            if xmax <= xmin or ymax <= ymin:
                continue

            obj = SubElement(root, "object")
            SubElement(obj, "name").text = str(det.label)
            SubElement(obj, "pose").text = "Unspecified"
            SubElement(obj, "truncated").text = "0"
            SubElement(obj, "difficult").text = "0"

            bnd = SubElement(obj, "bndbox")
            SubElement(bnd, "xmin").text = str(xmin)
            SubElement(bnd, "ymin").text = str(ymin)
            SubElement(bnd, "xmax").text = str(xmax)
            SubElement(bnd, "ymax").text = str(ymax)

    return tostring(root, encoding="utf-8", xml_declaration=True)


def normalize_split_ratios(split: Sequence[float]) -> Tuple[float, float, float]:
    """Validate and normalize a 2-tuple (train, val) or 3-tuple (train, val, test)."""
    vals = [float(x) for x in split]
    if len(vals) not in (2, 3):
        raise ValueError("split must be a 2-tuple (train, val) or 3-tuple (train, val, test)")
    if any(v < 0 for v in vals) or sum(vals) <= 0:
        raise ValueError("split ratios must be non-negative and sum to > 0")
    total = sum(vals)
    train_r = vals[0] / total
    val_r = vals[1] / total
    test_r = (vals[2] / total) if len(vals) == 3 else 0.0
    return train_r, val_r, test_r


def assign_splits(
    keys: Sequence[str],
    split: Optional[Sequence[float]],
    *,
    seed: int = 42,
) -> Dict[str, str]:
    """Deterministically assign each key to 'train', 'val', or 'test' (or '' if no split)."""
    if not split:
        return {k: "" for k in keys}

    train_r, val_r, test_r = normalize_split_ratios(split)
    shuffled = list(keys)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n = len(shuffled)
    if n == 0:
        return {}
    if n == 1:
        return {shuffled[0]: "train"}

    val_count = int(round(n * val_r)) if val_r > 0 else 0
    test_count = int(round(n * test_r)) if test_r > 0 else 0

    if val_r > 0 and val_count == 0 and n >= 2:
        val_count = 1
    if test_r > 0 and test_count == 0 and n >= 3:
        test_count = 1

    # Always keep at least 1 training item
    while val_count + test_count >= n:
        if test_count > 0:
            test_count -= 1
        elif val_count > 0:
            val_count -= 1
        else:
            break

    train_count = n - val_count - test_count
    result: Dict[str, str] = {}
    for idx, key in enumerate(shuffled):
        if idx < train_count:
            result[key] = "train"
        elif idx < train_count + val_count:
            result[key] = "val"
        else:
            result[key] = "test"
    return result


def _normalized_dicts_to_detections(
    dets_raw: Sequence[Dict[str, Any]],
    width: int,
    height: int,
) -> List[Detection]:
    detections: List[Detection] = []
    if width <= 0 or height <= 0:
        return detections
    for det in dets_raw:
        try:
            lbl = str(det.get("label", "object"))
            xc = float(det["x_center"])
            yc = float(det["y_center"])
            bw = float(det["width"])
            bh = float(det["height"])
            x0 = max(0.0, min((xc - bw / 2.0) * width, float(width)))
            y0 = max(0.0, min((yc - bh / 2.0) * height, float(height)))
            x1 = max(0.0, min((xc + bw / 2.0) * width, float(width)))
            y1 = max(0.0, min((yc + bh / 2.0) * height, float(height)))
            if x1 <= x0 or y1 <= y0:
                continue
            detections.append(Detection(lbl, x0, y0, x1, y1))
        except Exception:
            continue
    return detections


def build_dataset_zip(
    *,
    export_format: str,
    image_blobs: Dict[str, bytes],
    image_sizes: Dict[str, Tuple[int, int]],
    ann_map: Dict[str, List[Dict[str, Any]]],
    class_list: Sequence[str],
    precomputed_captions: Optional[Dict[str, str]] = None,
    val_split: float = 0.0,
    seed: int = 42,
    caption_fn: Optional[Callable[[str, bytes], str]] = None,
) -> bytes:
    """Build a complete dataset ZIP archive using the unified library writers."""
    precomputed = precomputed_captions or {}
    label_to_index = {lbl: idx for idx, lbl in enumerate(class_list)}

    split_ratios: Optional[Tuple[float, float]] = None
    if export_format != "caption" and val_split and 0.0 < val_split < 1.0 and len(image_blobs) >= 2:
        split_ratios = (1.0 - val_split, val_split)

    split_map = assign_splits(list(image_blobs.keys()), split_ratios, seed=seed)
    has_val = any(s == "val" for s in split_map.values())

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, blob in image_blobs.items():
            sp = split_map.get(name, "")
            img_arc = f"images/{sp}/{name}" if sp else f"images/{name}"
            zf.writestr(img_arc, blob)

        if export_format == "yolo":
            for name in image_blobs:
                base = Path(name).with_suffix("").name
                sp = split_map.get(name, "")
                dets_raw = ann_map.get(name, [])
                lines: List[str] = []
                for det in dets_raw:
                    try:
                        cls_id = label_to_index.get(str(det.get("label", "object")), 0)
                        xc = float(det["x_center"])
                        yc = float(det["y_center"])
                        w = float(det["width"])
                        h = float(det["height"])
                        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                    except Exception:
                        continue
                lbl_arc = f"labels/{sp}/{base}.txt" if sp else f"labels/{base}.txt"
                zf.writestr(lbl_arc, "\n".join(lines) + ("\n" if lines else ""))

            zf.writestr("data.yaml", build_data_yaml(class_list, has_val=has_val))

        elif export_format == "voc":
            for name in image_blobs:
                base = Path(name).with_suffix("").name
                sp = split_map.get(name, "")
                w, h = image_sizes.get(name, (0, 0))
                dets = _normalized_dicts_to_detections(ann_map.get(name, []), w, h)
                xml_bytes = build_voc_xml_bytes(name, (w, h, 3), dets, folder_name="annotations")
                ann_arc = f"annotations/{sp}/{base}.xml" if sp else f"annotations/{base}.xml"
                zf.writestr(ann_arc, xml_bytes)

        elif export_format == "coco":
            writers: Dict[str, CocoWriter] = {}
            for name in image_blobs:
                sp = split_map.get(name, "")
                if sp not in writers:
                    writers[sp] = CocoWriter()
                w, h = image_sizes.get(name, (0, 0))
                dets = _normalized_dicts_to_detections(ann_map.get(name, []), w, h)
                writers[sp].add_image(name, (w, h), dets, label_to_index)

            categories = [{"id": idx + 1, "name": lbl} for idx, lbl in enumerate(class_list)]
            for sp, writer in writers.items():
                payload = {
                    "images": writer.images,
                    "annotations": writer.annotations,
                    "categories": categories,
                }
                fname = f"annotations/instances_{sp}.json" if sp else "annotations/instances.json"
                zf.writestr(fname, json.dumps(payload, indent=2))

        else:  # caption
            entries: List[str] = []
            for name, blob in image_blobs.items():
                if name in precomputed:
                    cap = precomputed[name]
                elif caption_fn is not None:
                    cap = caption_fn(name, blob)
                else:
                    cap = ""
                entries.append(json.dumps({"image": name, "caption": cap}, ensure_ascii=False))
            zf.writestr("annotations/captions.jsonl", "\n".join(entries) + ("\n" if entries else ""))

        if export_format != "caption":
            zf.writestr("classes.txt", "\n".join(class_list) + ("\n" if class_list else ""))

    return buf.getvalue()


# ---------------------------------------------------------------------------
# Dataset Importers (ZIP & Local Directory -> UI Review Format)
# ---------------------------------------------------------------------------


def _parse_data_yaml_names(text: str) -> Dict[int, str]:
    names: Dict[int, str] = {}
    in_names = False
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("names:"):
            in_names = True
            rest = stripped[len("names:") :].strip()
            if rest.startswith("[") and rest.endswith("]"):
                items = [x.strip().strip("'\"") for x in rest[1:-1].split(",") if x.strip()]
                return {i: item for i, item in enumerate(items)}
            continue
        if in_names:
            if not raw_line.startswith((" ", "\t", "-")):
                break
            m = re.match(r"^\s*(\d+)\s*:\s*(.+?)\s*$", raw_line)
            if m:
                names[int(m.group(1))] = m.group(2).strip().strip("'\"")
            elif stripped.startswith("- "):
                names[len(names)] = stripped[2:].strip().strip("'\"")
    return names


def _guess_mime(filename: str) -> str:
    mime, _ = mimetypes.guess_type(filename)
    return mime or "image/jpeg"


def _import_from_file_map(files: Dict[str, bytes]) -> Dict[str, Any]:
    """Auto-detect YOLO, COCO, VOC, or Caption dataset from a `{relative_path: bytes}` map."""
    # Collect images by basename and by relative path
    image_entries: Dict[str, Tuple[str, bytes]] = {}  # basename -> (relpath, bytes)
    image_by_stem: Dict[str, str] = {}  # lowercase stem -> basename

    for rel, content in sorted(files.items()):
        p = Path(rel)
        if p.name.startswith(".") or "__MACOSX" in p.parts:
            continue
        if p.suffix.lower() in IMAGE_EXTENSIONS:
            image_entries[p.name] = (rel, content)
            image_by_stem[p.stem.lower()] = p.name

    if not image_entries:
        raise ValueError("No supported image files found in the dataset.")

    # 1. Caption dataset (captions.jsonl)
    caption_files = [rel for rel in files if Path(rel).name == "captions.jsonl"]
    if caption_files:
        cap_map: Dict[str, str] = {}
        for rel in caption_files:
            for line in files[rel].decode("utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    img_name = Path(str(obj.get("image", ""))).name
                    if img_name:
                        cap_map[img_name] = str(obj.get("caption", ""))
                except Exception:
                    continue

        items = []
        for fname, (_, blob) in image_entries.items():
            items.append(
                {
                    "filename": fname,
                    "mime": _guess_mime(fname),
                    "image_b64": base64.b64encode(blob).decode("ascii"),
                    "caption": cap_map.get(fname, ""),
                }
            )
        return {"mode": "caption", "format": "caption", "items": items}

    # Pre-compute normalized dimensions for pixel-coordinate formats (COCO / VOC)
    image_sizes: Dict[str, Tuple[int, int]] = {}
    for fname, (_, blob) in image_entries.items():
        try:
            im = load_image_normalized(blob)
            image_sizes[fname] = (im.width, im.height)
        except Exception:
            image_sizes[fname] = (0, 0)

    # 2. COCO dataset (instances*.json)
    coco_files = [
        rel
        for rel in files
        if Path(rel).suffix.lower() == ".json"
        and "instances" in Path(rel).name.lower()
        and "__MACOSX" not in Path(rel).parts
    ]
    if coco_files:
        det_map: Dict[str, List[Dict[str, Any]]] = {fname: [] for fname in image_entries}
        for rel in coco_files:
            try:
                data = json.loads(files[rel].decode("utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
                continue
            cat_names = {int(c["id"]): str(c["name"]) for c in data.get("categories", []) if "id" in c}
            img_info = {
                int(im["id"]): (
                    Path(str(im.get("file_name", ""))).name,
                    int(im.get("width", 0)),
                    int(im.get("height", 0)),
                )
                for im in data.get("images", [])
                if "id" in im
            }
            for ann in data.get("annotations", []):
                info = img_info.get(int(ann.get("image_id", -1)))
                if not info:
                    continue
                fname, w, h = info
                if fname not in det_map:
                    continue
                if w <= 0 or h <= 0:
                    w, h = image_sizes.get(fname, (0, 0))
                if w <= 0 or h <= 0:
                    continue
                bbox = ann.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                bx, by, bw, bh = [float(v) for v in bbox]
                if bw <= 0 or bh <= 0:
                    continue
                lbl = cat_names.get(int(ann.get("category_id", 0)), "object")
                det_map[fname].append(
                    {
                        "label": lbl,
                        "x_center": (bx + bw / 2.0) / w,
                        "y_center": (by + bh / 2.0) / h,
                        "width": bw / w,
                        "height": bh / h,
                    }
                )
        items = [
            {
                "filename": fname,
                "mime": _guess_mime(fname),
                "image_b64": base64.b64encode(blob).decode("ascii"),
                "detections": det_map.get(fname, []),
            }
            for fname, (_, blob) in image_entries.items()
        ]
        return {"mode": "detect", "format": "coco", "items": items}

    # 3. Pascal VOC dataset (*.xml)
    xml_files = [
        rel for rel in files if Path(rel).suffix.lower() == ".xml" and "__MACOSX" not in Path(rel).parts
    ]
    if xml_files:
        det_map = {fname: [] for fname in image_entries}
        for rel in xml_files:
            try:
                root = fromstring(files[rel])
            except Exception:
                continue
            fname_el = root.find("filename")
            fname = Path(fname_el.text.strip()).name if fname_el is not None and fname_el.text else ""
            if fname not in det_map:
                fname = image_by_stem.get(Path(rel).stem.lower(), "")
            if not fname or fname not in det_map:
                continue
            w, h = image_sizes.get(fname, (0, 0))
            size_el = root.find("size")
            if (w <= 0 or h <= 0) and size_el is not None:
                try:
                    w = int(size_el.findtext("width", "0"))
                    h = int(size_el.findtext("height", "0"))
                except ValueError:
                    w, h = 0, 0
            if w <= 0 or h <= 0:
                continue
            for obj in root.findall("object"):
                lbl = (obj.findtext("name") or "object").strip()
                bnd = obj.find("bndbox")
                if bnd is None:
                    continue
                try:
                    xmin = float(bnd.findtext("xmin", "0"))
                    ymin = float(bnd.findtext("ymin", "0"))
                    xmax = float(bnd.findtext("xmax", "0"))
                    ymax = float(bnd.findtext("ymax", "0"))
                except ValueError:
                    continue
                if xmax <= xmin or ymax <= ymin:
                    continue
                det_map[fname].append(
                    {
                        "label": lbl,
                        "x_center": ((xmin + xmax) / 2.0) / w,
                        "y_center": ((ymin + ymax) / 2.0) / h,
                        "width": (xmax - xmin) / w,
                        "height": (ymax - ymin) / h,
                    }
                )
        items = [
            {
                "filename": fname,
                "mime": _guess_mime(fname),
                "image_b64": base64.b64encode(blob).decode("ascii"),
                "detections": det_map.get(fname, []),
            }
            for fname, (_, blob) in image_entries.items()
        ]
        return {"mode": "detect", "format": "voc", "items": items}

    # 4. YOLO dataset (labels/*.txt + data.yaml or classes.txt)
    class_map: Dict[int, str] = {}
    for rel in files:
        name = Path(rel).name.lower()
        if name == "data.yaml":
            class_map = _parse_data_yaml_names(files[rel].decode("utf-8", errors="replace"))
            break
    if not class_map:
        for rel in files:
            if Path(rel).name.lower() == "classes.txt":
                lines = [
                    ln.strip()
                    for ln in files[rel].decode("utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
                class_map = {idx: lbl for idx, lbl in enumerate(lines)}
                break

    det_map = {fname: [] for fname in image_entries}
    for rel, blob in files.items():
        p = Path(rel)
        if p.suffix.lower() != ".txt" or p.name.lower() == "classes.txt" or "__MACOSX" in p.parts:
            continue
        fname = image_by_stem.get(p.stem.lower())
        if not fname:
            continue
        for line in blob.decode("utf-8", errors="replace").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            except ValueError:
                continue
            if bw <= 0 or bh <= 0:
                continue
            det_map[fname].append(
                {
                    "label": class_map.get(cls_id, f"class_{cls_id}"),
                    "x_center": xc,
                    "y_center": yc,
                    "width": bw,
                    "height": bh,
                }
            )

    items = [
        {
            "filename": fname,
            "mime": _guess_mime(fname),
            "image_b64": base64.b64encode(blob).decode("ascii"),
            "detections": det_map.get(fname, []),
        }
        for fname, (_, blob) in image_entries.items()
    ]
    return {"mode": "detect", "format": "yolo", "items": items}


def import_dataset_from_zip(zip_bytes: bytes) -> Dict[str, Any]:
    """Parse a YOLO, COCO, VOC, or Caption ZIP archive into UI review items."""
    files: Dict[str, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            files[info.filename] = zf.read(info.filename)
    return _import_from_file_map(files)


def import_dataset_from_dir(root_dir: str | Path) -> Dict[str, Any]:
    """Parse a local YOLO, COCO, VOC, or Caption dataset folder into UI review items."""
    root = Path(root_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    files: Dict[str, bytes] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        files[rel] = p.read_bytes()
    return _import_from_file_map(files)
