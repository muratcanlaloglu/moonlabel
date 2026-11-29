from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from PIL import Image

from .backends import (
    AnthropicBackend,
    GeminiBackend,
    MultimodalInference,
    OpenAICompatibleBackend,
    VisionBackend,
    create_backend,
)

"""Inference utilities for MoonLabel.

This module provides `MoonDreamInference` (supporting Moondream Cloud,
Moondream Station, and local Hugging Face inference) and re-exports the
unified `MultimodalInference` and provider backends for general
multimodal LLMs (OpenAI, Gemini, Anthropic, Ollama, OpenRouter, and
OpenAI-compatible APIs).
"""


_HF_MODEL = None


class MoonDreamInference(VisionBackend):
    """Unified inference interface for Moondream detection and captioning.

    Parameters:
    - api_key: API key for the hosted (cloud) Moondream service.
    - station_endpoint: URL for a local Station endpoint.

    If neither is provided, a local Hugging Face model is loaded lazily
    (once per process) for on-device inference.
    """

    provider = "moondream"
    supports_multi_object_detect = False

    # In practice this can be a cloud client, a Station client, or an HF model
    model: Any
    source: Literal["cloud", "station", "local"]

    def __init__(self, api_key: Optional[str] = None, station_endpoint: Optional[str] = None):
        if api_key and api_key.strip():
            import moondream as md

            self.model = md.vl(api_key=api_key)
            self.source = "cloud"
        elif station_endpoint and station_endpoint.strip():
            import moondream as md

            self.model = md.vl(endpoint=station_endpoint)
            self.source = "station"
        else:
            global _HF_MODEL
            if _HF_MODEL is None:
                try:
                    from transformers import AutoModelForCausalLM  # type: ignore
                    import torch  # type: ignore
                    import os
                except Exception as exc:  # ImportError or others
                    raise RuntimeError(
                        "Local inference requires optional dependencies. Install with 'pip install \"moonlabel[local]\"' or provide api_key/station_endpoint."
                    ) from exc

                env_device = os.getenv("MOONDREAM_DEVICE", "").lower()
                if env_device:
                    device_target = env_device
                else:
                    if torch.cuda.is_available():
                        device_target = "cuda"
                    elif torch.backends.mps.is_available():
                        device_target = "mps"
                    else:
                        device_target = "cpu"

                device_map_arg = {"": device_target} if device_target != "cpu" else None

                _HF_MODEL = AutoModelForCausalLM.from_pretrained(
                    "vikhyatk/moondream2",
                    revision="2025-06-21",
                    trust_remote_code=True,
                    device_map=device_map_arg,
                )
            self.model = _HF_MODEL
            self.source = "local"

    def detect(
        self,
        image_path: str | Path,
        objects: str | Sequence[str],
        *,
        prompt: Optional[str] = None,
    ) -> Tuple[Image.Image, List[Dict[str, Any]]]:
        """Run detection on an image file for the given object prompt.

        Parameters:
        - image_path: Path to the image on disk.
        - objects: Object name (or sequence of object names) used as prompt.

        Returns:
        - A tuple of `(image, detections)`, where `image` is the loaded
          `PIL.Image.Image`, and `detections` is a list of dictionaries
          as returned by the underlying model.
        """
        image = Image.open(image_path)
        query_obj = objects if isinstance(objects, str) else ", ".join(str(o) for o in objects)
        result = self.model.detect(image, query_obj)
        detections = result.get("objects", [])
        return image, detections

    def caption(
        self,
        image_path: str | Path,
        length: str = "short",
        *,
        prompt: Optional[str] = None,
    ) -> Tuple[Image.Image, str]:
        """Generate a caption for an image.

        If `prompt` is provided and supported by the Moondream model, uses
        visual QA (`query`); otherwise calls `caption(image, length=length)`.
        """
        image = Image.open(image_path)
        if prompt and prompt.strip() and hasattr(self.model, "query"):
            result = self.model.query(image, prompt.strip())
            cap = result.get("answer", "") if isinstance(result, dict) else result
        else:
            result = self.model.caption(image, length=length)
            try:
                cap = result.get("caption", "")  # type: ignore[assignment]
            except AttributeError:
                cap = result  # type: ignore[assignment]

        if isinstance(cap, str):
            text = cap
        else:
            try:
                text = "".join(part for part in cap)
            except Exception:
                text = str(cap)

        return image, text


__all__ = [
    "MoonDreamInference",
    "MultimodalInference",
    "VisionBackend",
    "OpenAICompatibleBackend",
    "AnthropicBackend",
    "GeminiBackend",
    "create_backend",
]
