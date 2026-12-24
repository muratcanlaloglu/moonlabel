from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from shutil import copy2
import threading
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from .backends import VisionBackend, create_backend
from .coco import CocoWriter
from .exporters import assign_splits
from .types import Detection, ExportFormat, ProviderName
from .utils import (
    image_needs_exif_transpose,
    iter_image_files,
    load_image_normalized,
    make_unique_output_names,
    progress_iter,
)
from .voc import write_voc_annotation
from .yolo import write_data_yaml, write_yolo_labels


def _materialize_image(src: Path, dst: Path) -> Tuple[int, int, str]:
    """Copy/link `src` into `dst`, applying EXIF transpose on disk if needed.

    Returns `(width, height, mode)` of the visually-oriented image.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = load_image_normalized(src)
    width, height, mode = img.width, img.height, img.mode

    if not dst.exists():
        if image_needs_exif_transpose(src):
            save_img = img.convert("RGB") if dst.suffix.lower() in {".jpg", ".jpeg"} and mode not in ("RGB", "L") else img
            save_img.save(dst)
        else:
            try:
                os.link(src, dst)
            except Exception:
                copy2(src, dst)
    return width, height, mode


def _load_existing_captions(captions_file: Path) -> Dict[str, str]:
    existing: Dict[str, str] = {}
    if not captions_file.exists():
        return existing
    for line in captions_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and "image" in obj:
                existing[str(obj["image"])] = str(obj.get("caption", ""))
        except Exception:
            continue
    return existing


def _load_existing_coco_detections(coco_file: Path) -> Dict[str, Tuple[Tuple[int, int], List[Detection]]]:
    """Load previously exported COCO detections keyed by image filename for resume."""
    restored: Dict[str, Tuple[Tuple[int, int], List[Detection]]] = {}
    if not coco_file.exists():
        return restored
    try:
        data = json.loads(coco_file.read_text(encoding="utf-8"))
    except Exception:
        return restored
    cat_map = {int(c["id"]): str(c["name"]) for c in data.get("categories", []) if "id" in c}
    img_by_id: Dict[int, Tuple[str, int, int]] = {}
    for im in data.get("images", []):
        if "id" not in im:
            continue
        fname = str(im.get("file_name", ""))
        w, h = int(im.get("width", 0)), int(im.get("height", 0))
        img_by_id[int(im["id"])] = (fname, w, h)
        restored[fname] = ((w, h), [])
    for ann in data.get("annotations", []):
        info = img_by_id.get(int(ann.get("image_id", -1)))
        if not info:
            continue
        fname, _, _ = info
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        bx, by, bw, bh = [float(v) for v in bbox]
        lbl = cat_map.get(int(ann.get("category_id", 0)), "object")
        restored[fname][1].append(Detection(lbl, bx, by, bx + bw, by + bh))
    return restored


def create_dataset(
    images_dir: str | Path,
    export_format: ExportFormat = "yolo",
    output_dir: Optional[str | Path] = "moonlabel_out_dataset",
    objects: Sequence[str] = (),
    api_key: Optional[str] = None,
    station_endpoint: Optional[str] = None,
    show_progress: bool = True,
    caption_length: str = "short",
    *,
    provider: Optional[ProviderName | str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    backend: Optional[VisionBackend] = None,
    caption_prompt: Optional[str] = None,
    detect_prompt: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout: float = 120.0,
    max_image_size: Optional[int] = 1536,
    extra_headers: Optional[Dict[str, str]] = None,
    workers: int = 1,
    skip_existing: bool = False,
    on_error: Literal["raise", "skip"] = "skip",
    max_retries: int = 3,
    retry_backoff: float = 1.5,
    split: Optional[Sequence[float]] = None,
    seed: int = 42,
    write_data_yaml_file: bool = True,
) -> Path:
    """Create an object detection or image caption dataset using Moondream or a Multimodal LLM.

    Parameters:
    - images_dir: Directory containing images to annotate.
    - export_format: "yolo", "voc", "coco", or "caption".
    - output_dir: Output directory for images/labels (created if missing). If None, defaults under images_dir.
    - objects: Sequence of class names to prompt the model with; defaults to generic object detection.
    - api_key: API key for Moondream Cloud or the chosen Multimodal LLM provider.
    - station_endpoint: URL for a local Moondream Station endpoint.
    - show_progress: Whether to show a tqdm progress bar when available.
    - caption_length: One of "short", "normal", or "long" (caption export only).
    - provider: Inference provider ("moondream", "openai", "gemini", "anthropic",
      "ollama", "openrouter", or "openai-compatible"). Defaults to "moondream" when
      neither `provider`, `model`, nor `base_url` is provided.
    - model: Model id served by the selected provider API.
    - base_url: Custom base URL for OpenAI-compatible, Ollama, or proxied endpoints.
    - backend: Optional pre-configured `VisionBackend` instance (overrides provider/model/api_key).
    - caption_prompt: Optional custom prompt for caption generation.
    - detect_prompt: Optional extra instructions for object detection.
    - temperature: Sampling temperature for multimodal LLM requests (default: 0.0).
    - max_tokens: Maximum output tokens for multimodal LLM responses (default: 2048).
    - timeout: HTTP request timeout in seconds (default: 120.0).
    - max_image_size: Max edge length (pixels) when encoding images for LLM APIs (default: 1536).
    - extra_headers: Additional HTTP headers sent with multimodal LLM API requests.
    - workers: Number of concurrent worker threads for API calls (default: 1).
      Automatically clamped to 1 for local Hugging Face Moondream inference.
    - skip_existing: Skip images that already have generated outputs (resume interrupted runs).
    - on_error: "skip" logs failed images to `errors.jsonl` and continues; "raise" aborts immediately.
    - max_retries: Automatic retry attempts on HTTP 429 / 5xx / transient timeouts (default: 3).
    - retry_backoff: Base exponential backoff delay in seconds between retries (default: 1.5).
    - split: Optional (train, val) or (train, val, test) split ratios (e.g. `(0.8, 0.2)`).
    - seed: Random seed used when `split` is set (default: 42).
    - write_data_yaml_file: Write Ultralytics-compatible `data.yaml` for YOLO exports (default: True).

    Returns:
    - Path to the dataset root directory.
    """
    images_root = Path(images_dir).resolve()
    if not images_root.exists() or not images_root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_root}")

    if output_dir is None:
        output_root = images_root / "moonlabel_out"
    else:
        output_root = Path(output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    images_out = output_root / "images"
    images_out.mkdir(exist_ok=True)

    labels_out = output_root / "labels"
    annotations_out = output_root / "annotations"
    if export_format == "yolo":
        labels_out.mkdir(exist_ok=True)
    else:
        annotations_out.mkdir(exist_ok=True)

    image_paths = list(iter_image_files(images_root, exclude_dirs=[output_root]))
    if not image_paths:
        raise RuntimeError(f"No images found under {images_root}")

    output_name_map = make_unique_output_names(image_paths, images_root)
    ordered_names = [output_name_map[p] for p in image_paths]
    split_map = (
        assign_splits(ordered_names, split, seed=seed)
        if export_format != "caption" and split
        else {name: "" for name in ordered_names}
    )
    has_val = any(s == "val" for s in split_map.values())
    has_test = any(s == "test" for s in split_map.values())

    infer = backend or create_backend(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        station_endpoint=station_endpoint,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        max_image_size=max_image_size,
        extra_headers=extra_headers,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )

    # Local Hugging Face model shares a single GPU/CPU instance; keep single-threaded
    effective_workers = max(1, int(workers))
    if getattr(infer, "source", None) == "local":
        effective_workers = 1

    labels_list: List[str] = list(objects) if objects else ["object"]
    class_to_id: Dict[str, int] = {label: idx for idx, label in enumerate(labels_list)}
    lock = threading.Lock()

    # Load existing outputs for resume when skip_existing=True
    captions_file = annotations_out / "captions.jsonl"
    existing_captions: Dict[str, str] = (
        _load_existing_captions(captions_file) if (export_format == "caption" and skip_existing) else {}
    )
    if export_format == "caption" and not skip_existing and captions_file.exists():
        captions_file.unlink()

    existing_coco: Dict[str, Tuple[Tuple[int, int], List[Detection]]] = {}
    if export_format == "coco" and skip_existing:
        for sp_name in ("", "train", "val", "test"):
            cfile = annotations_out / (f"instances_{sp_name}.json" if sp_name else "instances.json")
            existing_coco.update(_load_existing_coco_detections(cfile))
            for _, (_, dets) in existing_coco.items():
                for d in dets:
                    if d.label not in class_to_id:
                        class_to_id[d.label] = len(labels_list)
                        labels_list.append(d.label)

    coco_results: Dict[str, Tuple[str, Tuple[int, int], List[Detection]]] = {}
    errors: List[Dict[str, str]] = []

    def _run_inference_for_image(
        img_path: Path,
    ) -> Tuple[str, str, Tuple[int, int, str], Optional[List[Detection]], Optional[str]]:
        out_name = output_name_map[img_path]
        sp = split_map.get(out_name, "")
        target_img = (images_out / sp / out_name) if sp else (images_out / out_name)

        # Resume short-circuits before calling inference
        if skip_existing:
            if export_format == "yolo":
                txt_name = Path(out_name).with_suffix(".txt").name
                txt_path = (labels_out / sp / txt_name) if sp else (labels_out / txt_name)
                if txt_path.exists() and target_img.exists():
                    return out_name, sp, (0, 0, "RGB"), None, None
            elif export_format == "voc":
                xml_name = Path(out_name).with_suffix(".xml").name
                xml_path = (annotations_out / sp / xml_name) if sp else (annotations_out / xml_name)
                if xml_path.exists() and target_img.exists():
                    return out_name, sp, (0, 0, "RGB"), None, None
            elif export_format == "caption":
                if out_name in existing_captions and target_img.exists():
                    return out_name, sp, (0, 0, "RGB"), None, None
            elif export_format == "coco":
                if out_name in existing_coco and target_img.exists():
                    (w, h), dets = existing_coco[out_name]
                    return out_name, sp, (w, h, "RGB"), dets, None

        width, height, mode = _materialize_image(img_path, target_img)

        if export_format == "caption":
            _, cap_text = infer.caption(
                str(target_img),
                length=caption_length,
                prompt=caption_prompt,
            )
            return out_name, sp, (width, height, mode), None, cap_text

        detections: List[Detection] = []
        if objects:
            if infer.supports_multi_object_detect:
                _, dets_raw = infer.detect(
                    str(target_img),
                    list(objects),
                    prompt=detect_prompt,
                )
                default_lbl = objects[0] if len(objects) == 1 else "object"
                for d in dets_raw:
                    label = d.get("label") or default_lbl
                    detections.append(
                        Detection(
                            label,
                            float(d["x_min"]) * width,
                            float(d["y_min"]) * height,
                            float(d["x_max"]) * width,
                            float(d["y_max"]) * height,
                        )
                    )
            else:
                for obj in objects:
                    _, dets_raw = infer.detect(
                        str(target_img),
                        obj,
                        prompt=detect_prompt,
                    )
                    for d in dets_raw:
                        label = d.get("label") or obj
                        detections.append(
                            Detection(
                                label,
                                float(d["x_min"]) * width,
                                float(d["y_min"]) * height,
                                float(d["x_max"]) * width,
                                float(d["y_max"]) * height,
                            )
                        )
        else:
            _, dets_raw = infer.detect(
                str(target_img),
                "object",
                prompt=detect_prompt,
            )
            for d in dets_raw:
                label = d.get("label") or "object"
                detections.append(
                    Detection(
                        label,
                        float(d["x_min"]) * width,
                        float(d["y_min"]) * height,
                        float(d["x_max"]) * width,
                        float(d["y_max"]) * height,
                    )
                )

        return out_name, sp, (width, height, mode), detections, None

    def _commit_result(
        out_name: str,
        sp: str,
        dims: Tuple[int, int, str],
        detections: Optional[List[Detection]],
        cap_text: Optional[str],
    ) -> None:
        width, height, mode = dims
        with lock:
            if export_format == "caption":
                if cap_text is not None:
                    with captions_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"image": out_name, "caption": cap_text}, ensure_ascii=False) + "\n")
                        f.flush()
                return

            if detections is None:
                return

            for det in detections:
                if det.label not in class_to_id:
                    class_to_id[det.label] = len(labels_list)
                    labels_list.append(det.label)

            if export_format == "yolo":
                txt_name = Path(out_name).with_suffix(".txt").name
                txt_path = (labels_out / sp / txt_name) if sp else (labels_out / txt_name)
                write_yolo_labels(txt_path, detections, (width, height), class_to_id)
            elif export_format == "voc":
                depth = 4 if mode == "RGBA" else (3 if mode in {"RGB", "P"} else 1)
                xml_name = Path(out_name).with_suffix(".xml").name
                xml_path = (annotations_out / sp / xml_name) if sp else (annotations_out / xml_name)
                write_voc_annotation(xml_path, out_name, (width, height, depth), detections)
            elif export_format == "coco":
                coco_results[out_name] = (sp, (width, height), detections)

    if effective_workers == 1:
        for img_path in progress_iter(
            image_paths, total=len(image_paths), desc="Creating dataset", enabled=show_progress
        ):
            try:
                res = _run_inference_for_image(img_path)
                _commit_result(*res)
            except Exception as exc:
                if on_error == "raise":
                    raise
                errors.append({"image": str(img_path), "error": str(exc)})
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            future_to_path = {pool.submit(_run_inference_for_image, p): p for p in image_paths}
            for fut in progress_iter(
                as_completed(future_to_path),
                total=len(future_to_path),
                desc="Creating dataset",
                enabled=show_progress,
            ):
                img_path = future_to_path[fut]
                try:
                    res = fut.result()
                    _commit_result(*res)
                except Exception as exc:
                    if on_error == "raise":
                        raise
                    errors.append({"image": str(img_path), "error": str(exc)})

    if errors:
        errors_file = output_root / "errors.jsonl"
        with errors_file.open("w", encoding="utf-8") as f:
            for err in errors:
                f.write(json.dumps(err, ensure_ascii=False) + "\n")

    if export_format == "coco":
        writers: Dict[str, CocoWriter] = {}
        for out_name in ordered_names:
            if out_name not in coco_results:
                continue
            sp, size, dets = coco_results[out_name]
            if sp not in writers:
                writers[sp] = CocoWriter()
            writers[sp].add_image(out_name, size, dets, class_to_id)
        for sp, writer in writers.items():
            out_json = annotations_out / (f"instances_{sp}.json" if sp else "instances.json")
            writer.write(out_json, class_to_id)

    if export_format == "caption":
        # Ensure captions.jsonl exists even if all items failed/skipped
        if not captions_file.exists():
            captions_file.write_text("", encoding="utf-8")
        return output_root

    classes_file = output_root / "classes.txt"
    classes_file.write_text("\n".join(labels_list) + "\n", encoding="utf-8")

    if export_format == "yolo" and write_data_yaml_file:
        write_data_yaml(
            output_root / "data.yaml",
            labels_list,
            has_val=has_val,
            has_test=has_test,
        )

    return output_root
