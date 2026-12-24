from __future__ import annotations

from collections import OrderedDict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from importlib.resources import files as resource_files
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from ..backends import PROVIDER_DEFAULTS, VisionBackend, create_backend
from ..exporters import (
    build_dataset_zip,
    import_dataset_from_dir,
    import_dataset_from_zip,
)
from ..utils import load_image_normalized


app = FastAPI(title="MoonLabel Server")

_ORIG_CREATE_BACKEND = create_backend
_BACKEND_CACHE: OrderedDict[Tuple[str, ...], VisionBackend] = OrderedDict()
_BACKEND_CACHE_MAX = 16


def _cache_key(
    provider: Optional[str],
    model: Optional[str],
    api_key: Optional[str],
    base_url: Optional[str],
    station_endpoint: Optional[str],
) -> Tuple[str, ...]:
    key_hash = hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()[:16] if api_key else ""
    return (
        (provider or "").strip().lower(),
        (model or "").strip(),
        key_hash,
        (base_url or "").strip(),
        (station_endpoint or "").strip(),
    )


def _build_backend(
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    station_endpoint: Optional[str] = None,
) -> VisionBackend:
    # Bypass cache when create_backend is monkeypatched in tests
    use_cache = create_backend is _ORIG_CREATE_BACKEND
    ckey = _cache_key(provider, model, api_key, base_url, station_endpoint)
    if use_cache and ckey in _BACKEND_CACHE:
        _BACKEND_CACHE.move_to_end(ckey)
        return _BACKEND_CACHE[ckey]

    try:
        instance = create_backend(
            provider=provider or None,
            model=model or None,
            api_key=api_key or None,
            base_url=base_url or None,
            station_endpoint=station_endpoint or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    if use_cache:
        _BACKEND_CACHE[ckey] = instance
        if len(_BACKEND_CACHE) > _BACKEND_CACHE_MAX:
            _BACKEND_CACHE.popitem(last=False)
    return instance


@app.get("/api/providers")
async def list_providers():
    env_keys = {
        name: any(bool(os.environ.get(env_name)) for env_name in info.get("api_key_envs", []))
        for name, info in PROVIDER_DEFAULTS.items()
    }
    return {"providers": PROVIDER_DEFAULTS, "env_keys": env_keys}


@app.get("/api/initial-dataset")
async def get_initial_dataset():
    dataset_dir = os.environ.get("MOONLABEL_DATASET_DIR", "").strip()
    if not dataset_dir:
        return {"mode": None, "format": None, "items": []}
    try:
        return await run_in_threadpool(import_dataset_from_dir, dataset_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load dataset directory: {exc}")


@app.post("/api/import")
async def import_dataset(archive: UploadFile = File(...)):
    try:
        raw = await archive.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded archive: {exc}")

    try:
        return await run_in_threadpool(import_dataset_from_zip, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid dataset archive: {exc}")


@app.post("/api/test-connection")
async def test_connection(
    provider: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
    base_url: Optional[str] = Form(None),
    station_endpoint: Optional[str] = Form(None),
    mode: Optional[str] = Form(None),
):
    resolved_provider = (provider or "moondream").strip().lower()

    if resolved_provider == "moondream" and mode == "local":
        missing = [pkg for pkg in ("torch", "transformers") if importlib.util.find_spec(pkg) is None]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Local Hugging Face mode requires optional packages ({', '.join(missing)}). "
                    "Install with: pip install 'moonlabel[local]'"
                ),
            )
        return {"ok": True, "message": "Local Hugging Face dependencies are installed and ready."}

    backend = await run_in_threadpool(
        _build_backend,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        station_endpoint=station_endpoint,
    )

    with NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        Image.new("RGB", (32, 32), color=(64, 96, 160)).save(tmp, format="JPEG")
        tmp_path = Path(tmp.name)

    try:
        prompt = None if resolved_provider == "moondream" else "Reply with OK."
        _, reply = await run_in_threadpool(
            lambda: backend.caption(str(tmp_path), length="short", prompt=prompt)
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Connection test failed: {exc}")
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    preview = (reply or "").strip()
    if len(preview) > 60:
        preview = preview[:57] + "..."
    return {
        "ok": True,
        "message": f"Connected successfully{f' ({preview})' if preview else ''}.",
    }


@app.post("/api/caption")
async def caption(
    image: UploadFile = File(...),
    api_key: Optional[str] = Form(None),
    station_endpoint: Optional[str] = Form(None),
    caption_length: Optional[str] = Form("short"),
    provider: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    base_url: Optional[str] = Form(None),
    caption_prompt: Optional[str] = Form(None),
):
    try:
        suffix = Path(image.filename or "image.jpg").suffix or ".jpg"
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await image.read())
            tmp_path = Path(tmp.name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read image file: {exc}")

    infer = await run_in_threadpool(
        _build_backend,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        station_endpoint=station_endpoint,
    )
    try:
        _, cap = await run_in_threadpool(
            lambda: infer.caption(
                str(tmp_path),
                length=caption_length or "short",
                prompt=caption_prompt or None,
            )
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Caption inference failed: {exc}")
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    return {"caption": cap}


@app.post("/api/detect")
async def detect(
    image: UploadFile = File(...),
    objects: List[str] = Form(...),
    api_key: Optional[str] = Form(None),
    station_endpoint: Optional[str] = Form(None),
    provider: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    base_url: Optional[str] = Form(None),
    detect_prompt: Optional[str] = Form(None),
):
    try:
        suffix = Path(image.filename or "image.jpg").suffix or ".jpg"
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await image.read())
            tmp_path = Path(tmp.name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read image file: {exc}")

    object_list: List[str] = []
    for entry in objects:
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned:
                object_list.append(cleaned)
    if not object_list:
        object_list = ["object"]

    detector = await run_in_threadpool(
        _build_backend,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        station_endpoint=station_endpoint,
    )

    def _run_detect() -> List[Dict[str, Any]]:
        collected: List[Dict[str, Any]] = []
        if detector.supports_multi_object_detect:
            _, dets_raw = detector.detect(
                str(tmp_path),
                object_list,
                prompt=detect_prompt or None,
            )
            collected.extend(dets_raw)
        else:
            for obj in object_list:
                _, dets_raw = detector.detect(
                    str(tmp_path),
                    obj,
                    prompt=detect_prompt or None,
                )
                for det in dets_raw:
                    item = dict(det)
                    if not item.get("label"):
                        item["label"] = obj
                    collected.append(item)
        return collected

    try:
        detections = await run_in_threadpool(_run_detect)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Detection inference failed: {exc}")
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    yolo = []
    for det in detections:
        x_min = float(det["x_min"])
        y_min = float(det["y_min"])
        x_max = float(det["x_max"])
        y_max = float(det["y_max"])
        x_c = (x_min + x_max) / 2.0
        y_c = (y_min + y_max) / 2.0
        bw = x_max - x_min
        bh = y_max - y_min
        label = det.get("label") or (object_list[0] if len(object_list) == 1 else "object")
        yolo.append(
            {
                "label": label,
                "x_center": x_c,
                "y_center": y_c,
                "width": bw,
                "height": bh,
            }
        )

    return {"detections": yolo}


@app.post("/api/export")
async def export_dataset(
    export_format: str = Form(...),  # 'yolo' | 'voc' | 'coco' | 'caption'
    annotations: str | None = Form(None),
    classes: str | None = Form(None),
    captions: str | None = Form(None),
    images: list[UploadFile] = File(...),
    api_key: Optional[str] = Form(None),
    station_endpoint: Optional[str] = Form(None),
    caption_length: Optional[str] = Form("short"),
    provider: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    base_url: Optional[str] = Form(None),
    caption_prompt: Optional[str] = Form(None),
    val_split: float = Form(0.0),
    seed: int = Form(42),
):
    if export_format not in {"yolo", "voc", "coco", "caption"}:
        raise HTTPException(status_code=400, detail="Invalid export_format; expected yolo|voc|coco|caption")

    if not (0.0 <= val_split < 1.0):
        raise HTTPException(status_code=400, detail="val_split must be between 0.0 and < 1.0")

    if export_format != "caption":
        try:
            ann_map = json.loads(annotations or "{}")
            if not isinstance(ann_map, dict):
                raise ValueError("annotations must be a JSON object")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid annotations JSON: {exc}")
    else:
        ann_map = {}

    precomputed_captions: Dict[str, str] = {}
    if export_format == "caption" and captions:
        try:
            parsed_caps = json.loads(captions)
            if isinstance(parsed_caps, dict):
                precomputed_captions = {str(k): str(v) for k, v in parsed_caps.items()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid captions JSON: {exc}")

    if export_format != "caption":
        if classes:
            try:
                class_list = json.loads(classes)
                if not isinstance(class_list, list):
                    raise ValueError("classes must be a JSON array")
                class_list = [str(x) for x in class_list]
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid classes JSON: {exc}")
        else:
            seen: List[str] = []
            for v in ann_map.values():
                if isinstance(v, list):
                    for det in v:
                        lbl = str(det.get("label", "object"))
                        if lbl not in seen:
                            seen.append(lbl)
            class_list = seen or ["object"]
    else:
        class_list = []

    image_blobs: Dict[str, bytes] = {}
    image_sizes: Dict[str, Tuple[int, int]] = {}
    for up in images:
        fname = up.filename or "image.jpg"
        content = await up.read()
        image_blobs[fname] = content
        try:
            im = load_image_normalized(content)
            image_sizes[fname] = (im.width, im.height)
        except Exception:
            image_sizes[fname] = (0, 0)

    caption_fn = None
    if export_format == "caption" and any(name not in precomputed_captions for name in image_blobs):
        infer = await run_in_threadpool(
            _build_backend,
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            station_endpoint=station_endpoint,
        )

        def _caption_blob(name: str, blob: bytes) -> str:
            with NamedTemporaryFile(delete=False, suffix=Path(name).suffix or ".jpg") as tmp:
                tmp.write(blob)
                tmp_path = Path(tmp.name)
            try:
                _, cap = infer.caption(
                    str(tmp_path),
                    length=caption_length or "short",
                    prompt=caption_prompt or None,
                )
                return cap
            except Exception:
                return ""
            finally:
                tmp_path.unlink(missing_ok=True)

        caption_fn = _caption_blob

    zip_bytes = await run_in_threadpool(
        lambda: build_dataset_zip(
            export_format=export_format,
            image_blobs=image_blobs,
            image_sizes=image_sizes,
            ann_map=ann_map,
            class_list=class_list,
            precomputed_captions=precomputed_captions,
            val_split=val_split,
            seed=seed,
            caption_fn=caption_fn,
        )
    )

    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=dataset.zip"},
    )


_pkg_static = resource_files("moonlabel.server").joinpath("static")
_fallback_dist = (Path(__file__).resolve().parents[3] / "ui" / "dist").resolve()


def _select_static_root() -> Path | None:
    if _pkg_static.is_dir():
        pkg_index = Path(os.fspath(_pkg_static)) / "index.html"
        if pkg_index.exists():
            return Path(os.fspath(_pkg_static))
    if _fallback_dist.is_dir() and (_fallback_dist / "index.html").exists():
        return _fallback_dist
    return None


_static_root = _select_static_root()

if _static_root and _static_root.exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(_static_root / "assets")),
        name="assets",
    )


@app.get("/favicon.ico")
async def favicon():
    if _static_root and _static_root.exists():
        fav = _static_root / "favicon.ico"
        if fav.exists():
            return FileResponse(fav)
        assets_dir = _static_root / "assets"
        if assets_dir.is_dir():
            for svg in sorted(assets_dir.glob("moonlabellogo*.svg")):
                return FileResponse(svg, media_type="image/svg+xml")
    raise HTTPException(status_code=404, detail="Not Found")


@app.get("/{full_path:path}")
async def spa_fallback(full_path: str):
    if not (_static_root and _static_root.exists()):
        raise HTTPException(status_code=404, detail="Not Found")
    index_file = _static_root / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    raise HTTPException(status_code=404, detail="Not Found")
