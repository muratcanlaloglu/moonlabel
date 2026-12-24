<div align="center">
  <h1>MoonLabel</h1>
  <img src="https://raw.githubusercontent.com/muratcanlaloglu/moonlabel/main/ui/src/assets/moonlabellogo.svg" alt="MoonLabel Logo" width="200" />
  <p>An object-detection and image-caption dataset tool.</p>
  <p><em>Powered by Multimodal LLMs (OpenAI, Gemini, Claude, Ollama, OpenRouter, vLLM) &amp; <a href="https://moondream.ai/">Moondream VLM</a></em></p>
  <p>
    <a href="https://pypi.org/project/moonlabel/"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fpypi.org%2Fpypi%2Fmoonlabel%2Fjson&amp;query=%24.info.version&amp;logo=pypi&amp;label=pypi" alt="PyPI version"></a>
    <a href="https://pepy.tech/projects/moonlabel"><img src="https://static.pepy.tech/personalized-badge/moonlabel?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads" alt="PyPI Downloads"></a>
    <a href="https://github.com/muratcanlaloglu/moonlabel/actions/workflows/ci.yml"><img src="https://github.com/muratcanlaloglu/moonlabel/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  </p>
</div>

---

## Overview

MoonLabel is both a Python library and a lightweight web UI to generate object-detection and image-caption datasets quickly.

1. Use the library to auto-label folders of images and export YOLO, COCO, VOC, or Captions.
2. Or launch the UI, switch between Detection/Caption, and export with one click.

Supported backends:
- **Multimodal LLMs** (zero extra dependencies): the **OpenAI**, **Google Gemini**, and **Anthropic** APIs, plus **Ollama**, **OpenRouter**, and any **OpenAI-compatible** endpoint (vLLM, LM Studio, Groq, Together, and similar). You pass the model id that API serves; MoonLabel does not pin a model.
- **Moondream VLM**: Moondream Cloud, Moondream Station, or fully local (Hugging Face).
- **Custom backends**: Implement `VisionBackend` to plug in any custom vision model.

## Demo

<div align="center">
  <img src="https://raw.githubusercontent.com/muratcanlaloglu/moonlabel/main/ui/src/assets/demo.webp" alt="MoonLabel UI Demo" width="100%" />
</div>


---

## Features

* 🤖 **Multimodal LLM support** — OpenAI, Google Gemini, and Anthropic APIs, plus Ollama, OpenRouter, and any OpenAI-compatible vision API.
* 📦 **Library + CLI + Web UI** — Python API, `moonlabel` terminal CLI, and an interactive web UI with inline bounding-box editing and dataset import.
* 🚀 **Resilient batch pipeline** — EXIF orientation normalization, automatic HTTP 429/5xx retries, parallel `--workers`, `--resume`, and `--split` (train/val/test).
* 🖼️ **Object detection** — Export YOLO (`data.yaml` + `labels/`), COCO (`instances.json`), or Pascal VOC (`.xml`).
* 📝 **Image caption datasets** — Export editable captions as `captions.jsonl` alongside images, with length presets or custom prompts.
* ⚡ **GPU-accelerated & offline** — Local Ollama, vLLM, Moondream Station, and Hugging Face modes run fully offline.


## Install

- Core library (Multimodal LLMs — ultra-lightweight: only Pillow & tqdm):
```bash
pip install moonlabel
```
- Library + Web UI:
```bash
pip install "moonlabel[ui]"
```
- Moondream Cloud / Station support:
```bash
pip install "moonlabel[moondream]"
```
- Local Moondream (Hugging Face) offline inference:
```bash
pip install "moonlabel[local]"
```
- Everything (Web UI + Moondream):
```bash
pip install "moonlabel[all]"
```

## Quick Start (UI)

```bash
pip install "moonlabel[ui]"
moonlabel ui    # opens http://localhost:8342 (or: moonlabel-ui)
```

Review and edit an existing dataset locally in the UI (Human-in-the-Loop):
```bash
moonlabel ui --dataset ./moonlabel_out_dataset
```
Or click **Import ZIP** in the header to load any YOLO, COCO, Pascal VOC, or Caption `.zip` archive directly in the browser.

## Quick Start (CLI)

```bash
# Object detection with parallel workers, resume, and 80/20 train/val split
moonlabel detect ./images \
  --objects person,car \
  --provider gemini \
  --model MODEL_ID \
  --format yolo \
  --workers 4 \
  --split 0.8,0.2 \
  --resume \
  -o ./out_dataset

# Image captioning
moonlabel caption ./images \
  --length normal \
  --provider openai \
  --model MODEL_ID \
  --workers 4 \
  --resume \
  -o ./out_captions
```

Choose a provider in **Settings**:
- **Multimodal LLMs**: OpenAI, Google Gemini, Anthropic Claude, Ollama (Local), OpenRouter, or OpenAI-Compatible (vLLM / LM Studio / custom `base_url`)
- **Moondream**: Cloud (API key), Station (`http://localhost:2020/v1`), or Local (Hugging Face)

In the Home page:
- Use the top toggle to select **Detection** or **Caption** dataset.
- For Caption, choose length (`short`/`normal`/`long`) or enter an optional custom prompt, then generate and export.

## Quick Start (Library)

### Using Multimodal LLMs

Pass `provider` for the API you are calling and `model` as the id that API serves. MoonLabel does not bundle or recommend a model. API keys can be passed via `api_key=...` or read from `OPENAI_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENROUTER_API_KEY`.

```python
from moonlabel import create_dataset

# OpenAI, Gemini, or Anthropic API
create_dataset(
    "/path/to/images",
    objects=["person", "car"],
    provider="openai",  # "gemini" or "anthropic"
    model="MODEL_ID",
    api_key="YOUR_API_KEY",
)

# OpenRouter
create_dataset(
    "/path/to/images",
    objects=["car", "traffic light"],
    provider="openrouter",
    model="MODEL_ID",
    api_key="YOUR_API_KEY",
)

# Ollama, or any OpenAI-compatible server (vLLM, LM Studio, Groq, Together, ...)
create_dataset(
    "/path/to/images",
    objects=["laptop", "cup"],
    provider="ollama",  # or "openai-compatible"
    model="MODEL_ID",
    base_url="http://localhost:11434/v1",
)
```

### Using Moondream (Cloud / Station / Local)

```python
from moonlabel import create_dataset

# Cloud
create_dataset("/path/to/images", objects=["person"], api_key="YOUR_API_KEY")

# Station
create_dataset("/path/to/images", objects=["car"], station_endpoint="http://localhost:2020/v1")

# Local (after: pip install "moonlabel[local]")
create_dataset("/path/to/images", objects=["bottle"])  # no key needed
```

### Export Formats

By default `create_dataset` exports YOLO. Choose formats via `export_format`:

```python
# YOLO (default — writes data.yaml, classes.txt, and optional train/val split)
create_dataset(
    "/path/to/images",
    objects=["person"],
    export_format="yolo",
    provider="gemini",
    model="MODEL_ID",
    workers=4,
    split=(0.8, 0.2),
    skip_existing=True,
)

# COCO
create_dataset("/path/to/images", objects=["person", "car"], export_format="coco", provider="openai", model="MODEL_ID")

# Pascal VOC
create_dataset("/path/to/images", objects=["cat", "dog"], export_format="voc", provider="anthropic", model="MODEL_ID")

# Image Captioning (short | normal | long)
create_dataset("/path/to/images", export_format="caption", caption_length="normal", provider="openai", model="MODEL_ID")

# Image Captioning with a custom prompt
create_dataset(
    "/path/to/images",
    export_format="caption",
    caption_prompt="Describe the product and any visible surface defects in one sentence.",
    provider="gemini",
    model="MODEL_ID",
)
```

Output layouts:
- YOLO: `images/`, `labels/`, `data.yaml`, `classes.txt` (with `train/` & `val/` subdirs when `split` is set)
- COCO: `images/`, `annotations/instances.json`, `classes.txt`
- VOC: `images/`, `annotations/*.xml`, `classes.txt`
- Caption: `images/`, `annotations/captions.jsonl`

### Direct Inference & Custom Backends

You can also run inference directly on single images or implement a custom `VisionBackend`:

```python
from moonlabel import MultimodalInference, VisionBackend, create_dataset

client = MultimodalInference(provider="gemini", model="MODEL_ID")
image, detections = client.detect("photo.jpg", ["person", "car"])
image, caption = client.caption("photo.jpg", length="normal")

# Or pass a pre-configured / custom VisionBackend directly
create_dataset("/path/to/images", objects=["person"], backend=client)
```

## Moondream Station Mode

The backend can connect to a running [Moondream Station](https://moondream.ai/station) instance for fast, native, on-device inference.

1. Download, install, and run Moondream Station.
2. Ensure the endpoint matches your Station configuration (default: `http://localhost:2020/v1`).

## Local Mode (Hugging Face)

The backend can run fully offline using the open-source [Moondream checkpoint on Hugging Face](https://huggingface.co/vikhyatk/moondream2).

1. `pip install "moonlabel[local]"`
2. In the UI, select **Moondream Local (HF)** (no API key required).

The first detection will trigger a one-off model download to `~/.cache/huggingface/`; subsequent runs reuse the cached weights.

### GPU / Device selection

The backend chooses the best device automatically in the following order: CUDA → Apple Silicon (MPS) → CPU.

Override via environment variable before launching the backend:

```bash
# Force GPU
export MOONDREAM_DEVICE=cuda

# Force Apple Silicon
export MOONDREAM_DEVICE=mps

# CPU only
export MOONDREAM_DEVICE=cpu
```

## Project Structure

```
moonlabel/
├── src/moonlabel/             # Python package (library + CLI + server)
│   ├── backends.py            # Multimodal LLM backends (OpenAI, Gemini, Anthropic, Ollama, OpenRouter, Custom)
│   ├── cli.py                 # moonlabel CLI (detect, caption, ui)
│   ├── dataset.py             # create_dataset API (parallel workers, resume, train/val split)
│   ├── exporters.py           # Unified YOLO / COCO / VOC / Caption exporters & importers
│   ├── infer.py               # Moondream wrapper (cloud/station/local) + re-exports
│   ├── types.py               # shared types
│   ├── utils.py               # EXIF normalization, file discovery, and helpers
│   ├── yolo.py                # YOLO label & data.yaml writer
│   ├── coco.py                # COCO writer
│   ├── voc.py                 # Pascal VOC XML writer
│   └── server/                # FastAPI app + static assets
│       ├── api.py
│       ├── cli.py             # moonlabel-ui entrypoint (port 8342)
│       └── static/            # embedded UI build (no npm for users)
├── ui/                        # Frontend source (for maintainers)
│   └── dist/                  # Built files to embed
├── .github/workflows/ci.yml   # Python test matrix + UI lint/build CI
├── scripts/embed_ui.py        # Copies ui/dist → src/moonlabel/server/static
├── Makefile                   # make ui-build, ui-embed, release
└── pyproject.toml
```

---

## Roadmap / TODOs

Below are planned enhancements and upcoming features. Contributions welcome!

- [x] **Multimodal LLM support** – OpenAI, Google Gemini, and Anthropic APIs, plus Ollama, OpenRouter, and OpenAI-compatible endpoints.
- [x] **Local Hugging Face model support** – Offline inference with optional GPU acceleration.
- [x] **Moondream Station integration** – Native Mac/Linux app support for on-device inference.
- [x] **Batch uploads** – Label multiple images in one go, with progress tracking.
- [x] **Additional export formats** – COCO JSON and Pascal VOC alongside YOLO.

---

## License

This project is licensed under the terms of the Apache License 2.0. See [LICENSE](LICENSE) for details.
