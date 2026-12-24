from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .exporters import build_data_yaml, format_yolo_lines
from .types import Detection


def write_yolo_labels(
    txt_path: Path,
    detections: List[Detection],
    image_size: Tuple[int, int],
    class_to_id: Dict[str, int],
) -> None:
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    content = format_yolo_lines(detections, image_size, class_to_id)
    txt_path.write_text(content, encoding="utf-8")


def write_data_yaml(
    yaml_path: Path,
    class_list: Sequence[str],
    *,
    has_val: bool = False,
    has_test: bool = False,
) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        build_data_yaml(class_list, has_val=has_val, has_test=has_test),
        encoding="utf-8",
    )
