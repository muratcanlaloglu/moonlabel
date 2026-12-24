from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional, Sequence, Tuple

from . import __version__
from .dataset import create_dataset


def _parse_split(raw: Optional[str]) -> Optional[Tuple[float, ...]]:
    if not raw or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    try:
        vals = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid --split '{raw}'. Expected comma-separated numbers like '0.8,0.2' or '0.7,0.2,0.1'."
        ) from exc
    if len(vals) not in (2, 3):
        raise argparse.ArgumentTypeError("--split must have 2 (train,val) or 3 (train,val,test) values.")
    return vals


def _parse_objects(values: Optional[Sequence[str]]) -> List[str]:
    if not values:
        return []
    result: List[str] = []
    for entry in values:
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in result:
                result.append(cleaned)
    return result


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        default=None,
        help="Provider: openai, gemini, anthropic, ollama, openrouter, openai-compatible, or moondream",
    )
    parser.add_argument("--model", default=None, help="Model id served by the selected provider API")
    parser.add_argument("--api-key", default=None, help="API key (or set the provider's env variable)")
    parser.add_argument("--base-url", default=None, help="Custom base URL for OpenAI-compatible/Ollama endpoints")
    parser.add_argument("--station-endpoint", default=None, help="Moondream Station endpoint URL")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent worker threads (default: 1)")
    parser.add_argument("--max-retries", type=int, default=3, help="Retry attempts on 429/5xx errors (default: 3)")
    parser.add_argument("--resume", action="store_true", help="Skip images that already have generated outputs")
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort immediately on the first failed image instead of logging to errors.jsonl",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bar")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="moonlabel",
        description="Auto-label object detection and image caption datasets with Multimodal LLMs & Moondream.",
    )
    parser.add_argument("--version", action="version", version=f"moonlabel {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # detect
    p_det = sub.add_parser("detect", help="Run object detection on a folder of images and export dataset")
    p_det.add_argument("images_dir", help="Directory containing images to annotate")
    p_det.add_argument(
        "-c",
        "--objects",
        action="append",
        help="Comma-separated class names to detect (repeatable, e.g. --objects person,car)",
    )
    p_det.add_argument(
        "-f",
        "--format",
        dest="export_format",
        choices=("yolo", "coco", "voc"),
        default="yolo",
        help="Export format (default: yolo)",
    )
    p_det.add_argument("-o", "--output", default="moonlabel_out_dataset", help="Output dataset directory")
    p_det.add_argument("--prompt", default=None, help="Optional custom detection instructions")
    p_det.add_argument(
        "--split",
        default=None,
        help="Optional train/val or train/val/test split ratios, e.g. '0.8,0.2' or '0.7,0.2,0.1'",
    )
    p_det.add_argument("--seed", type=int, default=42, help="Random seed for dataset splitting (default: 42)")
    _add_backend_args(p_det)

    # caption
    p_cap = sub.add_parser("caption", help="Generate captions for a folder of images (captions.jsonl)")
    p_cap.add_argument("images_dir", help="Directory containing images to caption")
    p_cap.add_argument(
        "--length",
        choices=("short", "normal", "long"),
        default="short",
        help="Caption length preset (default: short)",
    )
    p_cap.add_argument("--prompt", default=None, help="Optional custom caption prompt")
    p_cap.add_argument("-o", "--output", default="moonlabel_out_dataset", help="Output dataset directory")
    _add_backend_args(p_cap)

    # ui
    p_ui = sub.add_parser("ui", help="Launch the interactive MoonLabel web UI")
    p_ui.add_argument("--host", default="localhost", help="Bind address (default: localhost)")
    p_ui.add_argument("--port", type=int, default=8342, help="Port number (default: 8342)")
    p_ui.add_argument(
        "--dataset",
        default=None,
        help="Optional local YOLO/COCO/VOC/Caption dataset folder to open in the UI for review",
    )
    p_ui.add_argument("--reload", action="store_true", help="Enable auto-reload (dev mode)")
    p_ui.add_argument("--no-open", action="store_true", help="Do not open the browser automatically")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ui":
        from .server.cli import run_server

        run_server(
            host=args.host,
            port=args.port,
            reload=args.reload,
            open_browser=not args.no_open,
            dataset_dir=args.dataset,
        )
        return 0

    if args.command == "detect":
        split = _parse_split(args.split)
        objects = _parse_objects(args.objects)
        out = create_dataset(
            args.images_dir,
            export_format=args.export_format,
            output_dir=args.output,
            objects=objects,
            api_key=args.api_key,
            station_endpoint=args.station_endpoint,
            show_progress=not args.no_progress,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            detect_prompt=args.prompt,
            workers=args.workers,
            skip_existing=args.resume,
            on_error="raise" if args.fail_fast else "skip",
            max_retries=args.max_retries,
            split=split,
            seed=args.seed,
        )
        print(f"Dataset written to: {Path(out).resolve()}")
        errors_file = Path(out) / "errors.jsonl"
        if errors_file.exists():
            count = sum(1 for ln in errors_file.read_text(encoding="utf-8").splitlines() if ln.strip())
            if count:
                print(f"Warning: {count} image(s) failed; see {errors_file}", file=sys.stderr)
        return 0

    if args.command == "caption":
        out = create_dataset(
            args.images_dir,
            export_format="caption",
            output_dir=args.output,
            api_key=args.api_key,
            station_endpoint=args.station_endpoint,
            show_progress=not args.no_progress,
            caption_length=args.length,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            caption_prompt=args.prompt,
            workers=args.workers,
            skip_existing=args.resume,
            on_error="raise" if args.fail_fast else "skip",
            max_retries=args.max_retries,
        )
        print(f"Caption dataset written to: {Path(out).resolve()}")
        errors_file = Path(out) / "errors.jsonl"
        if errors_file.exists():
            count = sum(1 for ln in errors_file.read_text(encoding="utf-8").splitlines() if ln.strip())
            if count:
                print(f"Warning: {count} image(s) failed; see {errors_file}", file=sys.stderr)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
