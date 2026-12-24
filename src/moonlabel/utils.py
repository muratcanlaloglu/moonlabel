from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_EXIF_ORIENTATION_TAG = 274


def load_image_normalized(source: str | Path | bytes) -> Image.Image:
    """Open an image from a path or raw bytes and apply EXIF orientation transpose.

    Returns a detached PIL Image so file handles are always closed promptly and
    pixel coordinates match visual orientation (critical for mobile photos).
    """
    if isinstance(source, (bytes, bytearray)):
        with Image.open(io.BytesIO(source)) as im:
            transposed = ImageOps.exif_transpose(im)
            return transposed.copy()
    with Image.open(source) as im:
        transposed = ImageOps.exif_transpose(im)
        return transposed.copy()


def image_needs_exif_transpose(path: Path) -> bool:
    """Return True if the image carries a non-identity EXIF Orientation tag."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            orientation = exif.get(_EXIF_ORIENTATION_TAG, 1) if exif else 1
            return orientation not in (1, None)
    except Exception:
        return False


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def iter_image_files(
    root: Path,
    exclude_dirs: Optional[Iterable[Path]] = None,
) -> Iterable[Path]:
    """Yield image files under `root`, skipping any directories in `exclude_dirs`."""
    resolved_excludes = [Path(d).resolve() for d in (exclude_dirs or ())]
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTENSIONS or not p.is_file():
            continue
        if resolved_excludes:
            resolved_p = p.resolve()
            if any(_is_relative_to(resolved_p, ex) for ex in resolved_excludes):
                continue
        yield p


def make_unique_output_names(paths: Sequence[Path], root: Path) -> Dict[Path, str]:
    """Assign collision-free output filenames (with unique stems) for a list of image paths.

    Preserves plain basenames when there are no stem collisions; otherwise prefixes
    with the relative parent path (and numeric suffix if still needed) so YOLO `.txt`
    and VOC `.xml` sidecars never overwrite each other across subdirectories.
    """
    resolved_root = root.resolve()
    stem_counts: Dict[str, int] = {}
    for p in paths:
        stem_key = p.stem.lower()
        stem_counts[stem_key] = stem_counts.get(stem_key, 0) + 1

    used_stems: set[str] = set()
    mapping: Dict[Path, str] = {}

    for p in paths:
        suffix = p.suffix.lower() or ".jpg"
        stem = p.stem
        if stem_counts[stem.lower()] > 1:
            try:
                rel_parent = p.resolve().parent.relative_to(resolved_root)
                parent_parts = [part for part in rel_parent.parts if part not in ("", ".")]
            except ValueError:
                parent_parts = []
            if parent_parts:
                stem = f"{'__'.join(parent_parts)}__{stem}"

        candidate_stem = stem
        counter = 2
        while candidate_stem.lower() in used_stems:
            candidate_stem = f"{stem}_{counter}"
            counter += 1

        used_stems.add(candidate_stem.lower())
        mapping[p] = f"{candidate_stem}{suffix}"

    return mapping


try:
    from tqdm.auto import tqdm as _tqdm
except Exception:
    _tqdm = None


def progress_iter(iterable, total: Optional[int], desc: str, enabled: bool):
    if enabled and _tqdm is not None:
        return _tqdm(iterable, total=total, desc=desc, dynamic_ncols=True)
    return iterable
