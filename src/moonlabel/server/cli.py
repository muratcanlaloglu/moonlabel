from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional
import webbrowser


DEFAULT_HOST = "localhost"
DEFAULT_PORT = 8342  # fixed, uncommon port


def run_server(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    reload: bool = False,
    open_browser: bool = True,
    dataset_dir: Optional[str] = None,
) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit(
            'Web UI dependencies are not installed. Install them with: pip install "moonlabel[ui]"'
        ) from exc

    if dataset_dir:
        resolved = Path(dataset_dir).resolve()
        if not resolved.is_dir():
            raise SystemExit(f"Dataset directory not found: {resolved}")
        os.environ["MOONLABEL_DATASET_DIR"] = str(resolved)
    else:
        os.environ.pop("MOONLABEL_DATASET_DIR", None)

    url = f"http://{host}:{port}"
    if open_browser:
        try:
            webbrowser.open_new_tab(url)
        except Exception:
            pass

    uvicorn.run("moonlabel.server.api:app", host=host, port=port, reload=reload)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="moonlabel-ui",
        description="Start the MoonLabel UI (FastAPI + built UI)",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind address (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional local YOLO/COCO/VOC/Caption dataset directory to open for review",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto reload (dev mode)")
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser automatically")
    args = parser.parse_args()

    run_server(
        host=args.host,
        port=args.port,
        reload=args.reload,
        open_browser=not args.no_open,
        dataset_dir=args.dataset,
    )
