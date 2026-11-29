from __future__ import annotations

import json
import os
from pathlib import Path
from shutil import copy2
from typing import Dict, List, Optional, Sequence

from PIL import Image

from .backends import VisionBackend, create_backend
from .coco import CocoWriter
from .types import Detection, ExportFormat, ProviderName
from .utils import iter_image_files, progress_iter
from .voc import write_voc_annotation
from .yolo import write_yolo_labels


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
    - model: Model name for the multimodal LLM (e.g. "gpt-4o-mini", "gemini-2.5-flash",
      "claude-sonnet-4-20250514", "qwen2.5vl").
    - base_url: Custom base URL for OpenAI-compatible, Ollama, or proxied endpoints.
    - backend: Optional pre-configured `VisionBackend` instance (overrides provider/model/api_key).
    - caption_prompt: Optional custom prompt for caption generation.
    - detect_prompt: Optional extra instructions for object detection.
    - temperature: Sampling temperature for multimodal LLM requests (default: 0.0).
    - max_tokens: Maximum output tokens for multimodal LLM responses (default: 2048).
    - timeout: HTTP request timeout in seconds (default: 120.0).
    - max_image_size: Max edge length (pixels) when encoding images for LLM APIs (default: 1536).
    - extra_headers: Additional HTTP headers sent with multimodal LLM API requests.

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

    # Prepare per-format outputs
    labels_out = output_root / "labels"  # YOLO
    annotations_out = output_root / "annotations"  # VOC XMLs, COCO JSON, or captions.jsonl
    if export_format == "yolo":
        labels_out.mkdir(exist_ok=True)
    else:
        annotations_out.mkdir(exist_ok=True)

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
    )

    processed = 0
    labels_list: List[str] = list(objects) if objects else ["object"]
    class_to_id: dict[str, int] = {label: idx for idx, label in enumerate(labels_list)}

    coco: CocoWriter | None = None
    if export_format == "coco":
        coco = CocoWriter()
    caption_entries: List[Dict[str, str]] = []
    image_paths = list(iter_image_files(images_root))
    for img_path in progress_iter(
        image_paths, total=len(image_paths), desc="Creating dataset", enabled=show_progress
    ):
        with Image.open(img_path) as image:
            width, height = image.width, image.height
            mode = image.mode

        if export_format == "caption":
            _, cap_text = infer.caption(
                str(img_path),
                length=caption_length,
                prompt=caption_prompt,
            )
            caption_entries.append({"image": img_path.name, "caption": cap_text})
        else:
            detections: List[Detection] = []
            if objects:
                if infer.supports_multi_object_detect:
                    _, dets_raw = infer.detect(
                        str(img_path),
                        list(objects),
                        prompt=detect_prompt,
                    )
                    default_lbl = objects[0] if len(objects) == 1 else "object"
                    for d in dets_raw:
                        label = d.get("label") or default_lbl
                        x_min = float(d["x_min"]) * width
                        y_min = float(d["y_min"]) * height
                        x_max = float(d["x_max"]) * width
                        y_max = float(d["y_max"]) * height
                        detections.append(Detection(label, x_min, y_min, x_max, y_max))
                        if label not in class_to_id:
                            class_to_id[label] = len(labels_list)
                            labels_list.append(label)
                else:
                    for obj in objects:
                        _, dets_raw = infer.detect(
                            str(img_path),
                            obj,
                            prompt=detect_prompt,
                        )
                        for d in dets_raw:
                            label = d.get("label") or obj
                            x_min = float(d["x_min"]) * width
                            y_min = float(d["y_min"]) * height
                            x_max = float(d["x_max"]) * width
                            y_max = float(d["y_max"]) * height
                            detections.append(Detection(label, x_min, y_min, x_max, y_max))
                            if label not in class_to_id:
                                class_to_id[label] = len(labels_list)
                                labels_list.append(label)
            else:
                _, dets_raw = infer.detect(
                    str(img_path),
                    "object",
                    prompt=detect_prompt,
                )
                for d in dets_raw:
                    label = d.get("label") or "object"
                    x_min = float(d["x_min"]) * width
                    y_min = float(d["y_min"]) * height
                    x_max = float(d["x_max"]) * width
                    y_max = float(d["y_max"]) * height
                    detections.append(Detection(label, x_min, y_min, x_max, y_max))
                    if label not in class_to_id:
                        class_to_id[label] = len(labels_list)
                        labels_list.append(label)

            if export_format == "yolo":
                txt_name = img_path.with_suffix(".txt").name
                write_yolo_labels(labels_out / txt_name, detections, (width, height), class_to_id)
            elif export_format == "voc":
                depth = 4 if mode == "RGBA" else (3 if mode in {"RGB", "P"} else 1)
                xml_name = img_path.with_suffix(".xml").name
                write_voc_annotation(
                    annotations_out / xml_name,
                    img_path.name,
                    (width, height, depth),
                    detections,
                )
            elif export_format == "coco":
                assert coco is not None
                coco.add_image(img_path.name, (width, height), detections, class_to_id)

        target_img = images_out / img_path.name
        if not target_img.exists():
            try:
                os.link(img_path, target_img)
            except Exception:
                copy2(img_path, target_img)

        processed += 1

    if processed == 0:
        raise RuntimeError(f"No images found under {images_root}")

    if export_format == "coco":
        assert coco is not None
        coco.write(annotations_out / "instances.json", class_to_id)

    if export_format == "caption":
        captions_file = annotations_out / "captions.jsonl"
        with captions_file.open("w", encoding="utf-8") as f:
            for entry in caption_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return output_root

    classes_file = output_root / "classes.txt"
    with classes_file.open("w", encoding="utf-8") as f:
        for label in labels_list:
            f.write(label + "\n")

    return output_root
