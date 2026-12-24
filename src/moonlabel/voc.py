from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

from .exporters import build_voc_xml_bytes
from .types import Detection


def write_voc_annotation(
    xml_path: Path,
    image_filename: str,
    image_size: Tuple[int, int, int],  # (width, height, depth)
    detections: Iterable[Detection],
) -> None:
    xml_bytes = build_voc_xml_bytes(
        image_filename=image_filename,
        image_size=image_size,
        detections=detections,
        folder_name=xml_path.parent.name,
    )
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path.write_bytes(xml_bytes)
