from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import io
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib import error as urllib_error
from urllib import request as urllib_request

from PIL import Image

from .utils import load_image_normalized


PROVIDER_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "moondream": {
        "display_name": "Moondream",
        "default_model": "vikhyatk/moondream2",
        "default_base_url": None,
        "api_key_envs": ["MOONDREAM_API_KEY"],
        "requires_api_key": False,
        "supports_multi_object_detect": False,
    },
    "openai": {
        "display_name": "OpenAI",
        "default_model": "",
        "default_base_url": "https://api.openai.com/v1",
        "api_key_envs": ["OPENAI_API_KEY"],
        "requires_api_key": True,
        "supports_multi_object_detect": True,
    },
    "gemini": {
        "display_name": "Google Gemini",
        "default_model": "",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_envs": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "requires_api_key": True,
        "supports_multi_object_detect": True,
    },
    "anthropic": {
        "display_name": "Anthropic Claude",
        "default_model": "",
        "default_base_url": "https://api.anthropic.com/v1",
        "api_key_envs": ["ANTHROPIC_API_KEY"],
        "requires_api_key": True,
        "supports_multi_object_detect": True,
    },
    "ollama": {
        "display_name": "Ollama (Local)",
        "default_model": "",
        "default_base_url": "http://localhost:11434/v1",
        "api_key_envs": ["OLLAMA_API_KEY"],
        "requires_api_key": False,
        "supports_multi_object_detect": True,
    },
    "openrouter": {
        "display_name": "OpenRouter",
        "default_model": "",
        "default_base_url": "https://openrouter.ai/api/v1",
        "api_key_envs": ["OPENROUTER_API_KEY"],
        "requires_api_key": True,
        "supports_multi_object_detect": True,
    },
    "openai-compatible": {
        "display_name": "OpenAI-Compatible",
        "default_model": "",
        "default_base_url": "http://localhost:8000/v1",
        "api_key_envs": ["OPENAI_API_KEY"],
        "requires_api_key": False,
        "supports_multi_object_detect": True,
    },
}

_PROVIDER_ALIASES: Dict[str, str] = {
    "moondream": "moondream",
    "md": "moondream",
    "openai": "openai",
    "gpt": "openai",
    "gemini": "gemini",
    "google": "gemini",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "ollama": "ollama",
    "openrouter": "openrouter",
    "openai-compatible": "openai-compatible",
    "openai_compatible": "openai-compatible",
    "custom": "openai-compatible",
    "vllm": "openai-compatible",
    "lmstudio": "openai-compatible",
    "lm-studio": "openai-compatible",
}


class VisionBackend(ABC):
    """Abstract base class for vision/multimodal backends used by MoonLabel.

    Implement this class to plug any custom vision-language model or API
    directly into `create_dataset(..., backend=my_backend)`.
    """

    supports_multi_object_detect: bool = False
    provider: str = "custom"

    @abstractmethod
    def detect(
        self,
        image_path: str | Path,
        objects: str | Sequence[str],
        *,
        prompt: Optional[str] = None,
    ) -> Tuple[Image.Image, List[Dict[str, Any]]]:
        """Run object detection on an image.

        Returns `(image, detections)` where each detection dict contains
        normalized `[0.0, 1.0]` coordinates:
        `{"label": str, "x_min": float, "y_min": float, "x_max": float, "y_max": float}`.
        """

    @abstractmethod
    def caption(
        self,
        image_path: str | Path,
        length: str = "short",
        *,
        prompt: Optional[str] = None,
    ) -> Tuple[Image.Image, str]:
        """Generate a caption for an image and return `(image, text)`."""


def _normalize_object_list(objects: str | Sequence[str]) -> List[str]:
    if isinstance(objects, str):
        items = [part.strip() for part in objects.split(",") if part.strip()]
    else:
        items = []
        for item in objects:
            for part in str(item).split(","):
                cleaned = part.strip()
                if cleaned:
                    items.append(cleaned)
    # Deduplicate while preserving order
    seen: set[str] = set()
    result: List[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _encode_image(
    image: Image.Image,
    max_size: Optional[int] = 1536,
    quality: int = 90,
) -> Tuple[str, str]:
    """Encode a PIL image to base64 JPEG while preserving aspect ratio.

    Uniform resizing preserves normalized [0, 1] bounding box coordinates while
    reducing payload size and token consumption for multimodal LLMs.
    """
    img = image
    if max_size and max(img.width, img.height) > max_size:
        img = img.copy()
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

    if img.mode not in ("RGB",):
        img = img.convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return encoded, "image/jpeg"


def _build_detection_prompts(
    object_list: List[str],
    coord_format: str = "xyxy_norm",
    custom_prompt: Optional[str] = None,
) -> Tuple[str, str]:
    generic = not object_list or (len(object_list) == 1 and object_list[0].lower() == "object")
    if generic:
        target_clause = (
            "Detect all prominent, clearly visible objects in the image and assign "
            "each a concise lowercase class label."
        )
    else:
        labels_formatted = ", ".join(f'"{lbl}"' for lbl in object_list)
        target_clause = (
            f"Detect all instances of the following object classes: {labels_formatted}. "
            "Use the exact class name from that list for each detection's label. "
            "Do not include classes that are not in the list."
        )

    if coord_format == "box_2d_1000":
        system_prompt = (
            "You are a precise object detection engine. "
            "Return ONLY valid JSON with no markdown or extra commentary. "
            'Schema: {"detections": [{"label": "<class>", "box_2d": [ymin, xmin, ymax, xmax]}]}. '
            "Coordinates in box_2d must be integers in [0, 1000] normalized to the image height and width "
            "(ymin < ymax, xmin < xmax). Return {\"detections\": []} if nothing matches."
        )
        user_prompt = (
            f"{target_clause}\n"
            'Return JSON in the form {"detections": [{"label": "...", "box_2d": [ymin, xmin, ymax, xmax]}]} '
            "where coordinates are integers between 0 and 1000."
        )
    else:
        system_prompt = (
            "You are a precise object detection engine. "
            "Return ONLY valid JSON with no markdown or extra commentary. "
            'Schema: {"detections": [{"label": "<class>", "x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0}]}. '
            "All coordinates must be floats normalized to [0.0, 1.0] relative to image width (x) and height (y), "
            "with origin at the top-left corner and x_min < x_max, y_min < y_max. "
            'Return {"detections": []} if nothing matches.'
        )
        user_prompt = (
            f"{target_clause}\n"
            'Return ONLY JSON: {"detections": [{"label": "...", "x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0}]}.'
        )

    if custom_prompt and custom_prompt.strip():
        user_prompt = f"{user_prompt}\nAdditional instructions: {custom_prompt.strip()}"

    return system_prompt, user_prompt


def _build_caption_prompts(
    length: str = "short",
    custom_prompt: Optional[str] = None,
) -> Tuple[str, str]:
    system_prompt = (
        "You are an accurate image captioning assistant for dataset creation. "
        "Return ONLY the caption text itself without quotes, prefixes, or commentary."
    )
    if custom_prompt and custom_prompt.strip():
        return system_prompt, custom_prompt.strip()

    normalized = (length or "short").strip().lower()
    if normalized == "short":
        user_prompt = "Write a concise single-sentence caption describing this image."
    elif normalized == "long":
        user_prompt = (
            "Write a detailed, thorough caption (4 to 6 sentences) describing the subjects, "
            "actions, objects, colors, spatial layout, lighting, and background of this image."
        )
    else:  # "normal" (or fallback)
        user_prompt = (
            "Write a clear, natural caption (2 to 3 sentences) describing the main subjects, "
            "setting, and notable details of this image."
        )
    return system_prompt, user_prompt


def _strip_thinking_blocks(text: str) -> str:
    # Remove <think>...</think> blocks emitted by reasoning models
    return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()


def _extract_json_payload(text: str) -> Any:
    cleaned = _strip_thinking_blocks(text)
    if not cleaned:
        return []

    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fallback: find first balanced JSON object or array
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                return obj
            except json.JSONDecodeError:
                continue

    return []


def _to_float(val: Any) -> Optional[float]:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _normalize_box_coords(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    image_width: int,
    image_height: int,
    *,
    expect_1000: bool,
) -> Optional[Tuple[float, float, float, float]]:
    max_val = max(abs(x_min), abs(y_min), abs(x_max), abs(y_max))
    if max_val <= 1.0:
        nx0, ny0, nx1, ny1 = x_min, y_min, x_max, y_max
    elif expect_1000:
        if max_val <= 1000.0:
            nx0, ny0, nx1, ny1 = x_min / 1000.0, y_min / 1000.0, x_max / 1000.0, y_max / 1000.0
        elif image_width > 0 and image_height > 0:
            nx0, ny0 = x_min / image_width, y_min / image_height
            nx1, ny1 = x_max / image_width, y_max / image_height
        else:
            return None
    else:
        # We asked for [0, 1], but some VLMs return pixel coords or 0..1000 coords
        fits_pixels = (
            image_width > 0
            and image_height > 0
            and x_min >= 0
            and y_min >= 0
            and max(x_min, x_max) <= image_width * 1.05
            and max(y_min, y_max) <= image_height * 1.05
        )
        if fits_pixels:
            nx0, ny0 = x_min / image_width, y_min / image_height
            nx1, ny1 = x_max / image_width, y_max / image_height
        elif max_val <= 1000.0:
            nx0, ny0, nx1, ny1 = x_min / 1000.0, y_min / 1000.0, x_max / 1000.0, y_max / 1000.0
        elif image_width > 0 and image_height > 0:
            nx0, ny0 = x_min / image_width, y_min / image_height
            nx1, ny1 = x_max / image_width, y_max / image_height
        else:
            return None

    if nx1 < nx0:
        nx0, nx1 = nx1, nx0
    if ny1 < ny0:
        ny0, ny1 = ny1, ny0

    nx0 = max(0.0, min(1.0, nx0))
    ny0 = max(0.0, min(1.0, ny0))
    nx1 = max(0.0, min(1.0, nx1))
    ny1 = max(0.0, min(1.0, ny1))

    if nx1 <= nx0 or ny1 <= ny0:
        return None
    return nx0, ny0, nx1, ny1


def _parse_detections(
    text: str,
    image_width: int,
    image_height: int,
    requested_labels: List[str],
    coord_format: str = "xyxy_norm",
) -> List[Dict[str, Any]]:
    payload = _extract_json_payload(text)

    if isinstance(payload, dict):
        items = (
            payload.get("detections")
            or payload.get("objects")
            or payload.get("boxes")
            or payload.get("results")
            or []
        )
    elif isinstance(payload, list):
        items = payload
    else:
        items = []

    if not isinstance(items, list):
        return []

    canonical_labels = {lbl.lower(): lbl for lbl in requested_labels}
    default_label = requested_labels[0] if len(requested_labels) == 1 else "object"

    detections: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue

        raw_label = item.get("label") or item.get("class") or item.get("name") or item.get("category")
        if raw_label is not None and str(raw_label).strip():
            label_str = str(raw_label).strip()
            label = canonical_labels.get(label_str.lower(), label_str)
        else:
            label = default_label

        coords: Optional[Tuple[float, float, float, float]] = None
        expect_1000 = coord_format == "box_2d_1000"

        if "box_2d" in item and isinstance(item["box_2d"], (list, tuple)) and len(item["box_2d"]) == 4:
            vals = [_to_float(v) for v in item["box_2d"]]
            if all(v is not None for v in vals):
                ymin, xmin, ymax, xmax = vals  # type: ignore[misc]
                coords = _normalize_box_coords(
                    xmin, ymin, xmax, ymax, image_width, image_height, expect_1000=True
                )
        elif any(k in item for k in ("x_min", "xmin")):
            x0 = _to_float(item.get("x_min", item.get("xmin")))
            y0 = _to_float(item.get("y_min", item.get("ymin")))
            x1 = _to_float(item.get("x_max", item.get("xmax")))
            y1 = _to_float(item.get("y_max", item.get("ymax")))
            if None not in (x0, y0, x1, y1):
                coords = _normalize_box_coords(
                    x0, y0, x1, y1, image_width, image_height, expect_1000=expect_1000  # type: ignore[arg-type]
                )
        else:
            box = item.get("bbox") or item.get("box") or item.get("bbox_2d")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                vals = [_to_float(v) for v in box]
                if all(v is not None for v in vals):
                    if expect_1000:
                        ymin, xmin, ymax, xmax = vals  # type: ignore[misc]
                        coords = _normalize_box_coords(
                            xmin, ymin, xmax, ymax, image_width, image_height, expect_1000=True
                        )
                    else:
                        x0, y0, x1, y1 = vals  # type: ignore[misc]
                        coords = _normalize_box_coords(
                            x0, y0, x1, y1, image_width, image_height, expect_1000=False
                        )

        if coords is None:
            continue

        x_min, y_min, x_max, y_max = coords
        detections.append(
            {
                "label": label,
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
            }
        )

    return detections


class _APIError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _parse_retry_after(headers: Any) -> Optional[float]:
    if not headers:
        return None
    val = headers.get("Retry-After") if hasattr(headers, "get") else None
    if not val:
        return None
    try:
        seconds = float(str(val).strip())
        return max(0.0, min(seconds, 60.0))
    except ValueError:
        return None


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: float = 120.0,
    *,
    max_retries: int = 3,
    retry_backoff: float = 1.5,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    attempts = max(0, int(max_retries)) + 1

    for attempt in range(attempts):
        req = urllib_request.Request(url, data=data, headers=req_headers, method="POST")
        try:
            with urllib_request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib_error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            detail = body
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    err_obj = parsed.get("error")
                    if isinstance(err_obj, dict) and err_obj.get("message"):
                        detail = str(err_obj["message"])
                    elif parsed.get("message"):
                        detail = str(parsed["message"])
            except Exception:
                pass

            if exc.code in _RETRYABLE_STATUS_CODES and attempt < attempts - 1:
                retry_after = _parse_retry_after(exc.headers)
                delay = (
                    retry_after
                    if retry_after is not None
                    else retry_backoff * (2 ** attempt) + random.uniform(0.0, 0.25)
                )
                time.sleep(delay)
                continue

            raise _APIError(exc.code, f"HTTP {exc.code} from {url}: {detail or exc.reason}") from exc
        except (urllib_error.URLError, TimeoutError) as exc:
            if attempt < attempts - 1:
                delay = retry_backoff * (2 ** attempt) + random.uniform(0.0, 0.25)
                time.sleep(delay)
                continue
            reason = getattr(exc, "reason", str(exc))
            raise RuntimeError(f"Failed to connect to {url}: {reason}") from exc

    raise RuntimeError(f"Request to {url} failed after {attempts} attempts.")


def _resolve_api_key(provider: str, api_key: Optional[str]) -> Optional[str]:
    if api_key and api_key.strip():
        return api_key.strip()
    meta = PROVIDER_DEFAULTS.get(provider, {})
    for env_name in meta.get("api_key_envs", []):
        val = os.getenv(env_name)
        if val and val.strip():
            return val.strip()
    return None


class _BaseMultimodalLLMBackend(VisionBackend):
    supports_multi_object_detect: bool = True
    coord_format: str = "xyxy_norm"

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
        max_image_size: Optional[int] = 1536,
        extra_headers: Optional[Dict[str, str]] = None,
        max_retries: int = 3,
        retry_backoff: float = 1.5,
    ):
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_image_size = max_image_size
        self.extra_headers = dict(extra_headers or {})
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff

    @abstractmethod
    def _generate(
        self,
        *,
        image_b64: str,
        mime_type: str,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
    ) -> str:
        """Send an image + prompt request to the provider and return response text."""

    def detect(
        self,
        image_path: str | Path,
        objects: str | Sequence[str],
        *,
        prompt: Optional[str] = None,
    ) -> Tuple[Image.Image, List[Dict[str, Any]]]:
        image = load_image_normalized(image_path)
        image_b64, mime_type = _encode_image(image, max_size=self.max_image_size)
        object_list = _normalize_object_list(objects)
        system_prompt, user_prompt = _build_detection_prompts(
            object_list,
            coord_format=self.coord_format,
            custom_prompt=prompt,
        )
        raw_text = self._generate(
            image_b64=image_b64,
            mime_type=mime_type,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=True,
        )
        detections = _parse_detections(
            raw_text,
            image.width,
            image.height,
            requested_labels=object_list,
            coord_format=self.coord_format,
        )
        return image, detections

    def caption(
        self,
        image_path: str | Path,
        length: str = "short",
        *,
        prompt: Optional[str] = None,
    ) -> Tuple[Image.Image, str]:
        image = load_image_normalized(image_path)
        image_b64, mime_type = _encode_image(image, max_size=self.max_image_size)
        system_prompt, user_prompt = _build_caption_prompts(length=length, custom_prompt=prompt)
        raw_text = self._generate(
            image_b64=image_b64,
            mime_type=mime_type,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=False,
        )
        text = _strip_thinking_blocks(raw_text).strip()
        return image, text


class OpenAICompatibleBackend(_BaseMultimodalLLMBackend):
    """Backend for OpenAI and OpenAI-compatible vision APIs.

    Works with OpenAI (GPT-4o / GPT-4.1 / GPT-5), Ollama, OpenRouter,
    vLLM, LM Studio, Groq, Together, Fireworks, and other OpenAI-compatible servers.
    """

    coord_format = "xyxy_norm"

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: str = "openai",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
        max_image_size: Optional[int] = 1536,
        extra_headers: Optional[Dict[str, str]] = None,
        max_retries: int = 3,
        retry_backoff: float = 1.5,
    ):
        meta = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["openai-compatible"])
        resolved_model = (model or "").strip()
        if not resolved_model:
            raise ValueError(
                f"A model name is required for provider '{provider}'. Pass model='<model_id>'."
            )

        resolved_url = (base_url or "").strip() or str(meta.get("default_base_url") or "")
        if not resolved_url:
            raise ValueError(f"A base_url is required for provider '{provider}'.")

        resolved_key = _resolve_api_key(provider, api_key)
        if meta.get("requires_api_key") and not resolved_key:
            envs = ", ".join(meta.get("api_key_envs", []))
            raise ValueError(
                f"API key is required for provider '{provider}'. "
                f"Pass api_key=... or set {envs}."
            )

        headers = dict(extra_headers or {})
        if provider == "openrouter":
            headers.setdefault("X-Title", "MoonLabel")

        super().__init__(
            provider=provider,
            model=resolved_model,
            api_key=resolved_key,
            base_url=resolved_url.rstrip("/"),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_image_size=max_image_size,
            extra_headers=headers,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )

    def _endpoint(self) -> str:
        assert self.base_url is not None
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _generate(
        self,
        *,
        image_b64: str,
        mime_type: str,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
    ) -> str:
        url = self._endpoint()
        headers = dict(self.extra_headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
                        },
                    ],
                },
            ],
        }
        if json_mode and self.provider in {"openai", "openrouter"}:
            payload["response_format"] = {"type": "json_object"}

        # Retry gracefully on 400 errors caused by optional parameter incompatibilities
        # (e.g., reasoning models requiring max_completion_tokens or rejecting temperature/response_format)
        for _ in range(3):
            try:
                data = _http_post_json(
                    url,
                    payload,
                    headers,
                    timeout=self.timeout,
                    max_retries=self.max_retries,
                    retry_backoff=self.retry_backoff,
                )
                break
            except _APIError as exc:
                if exc.status_code != 400:
                    raise
                msg = exc.message.lower()
                retried = False
                if "max_completion_tokens" in msg and "max_tokens" in payload:
                    payload["max_completion_tokens"] = payload.pop("max_tokens")
                    retried = True
                if "response_format" in msg and "response_format" in payload:
                    payload.pop("response_format", None)
                    retried = True
                if "temperature" in msg and "temperature" in payload:
                    payload.pop("temperature", None)
                    retried = True
                if not retried:
                    raise
        else:
            raise RuntimeError(f"Request to {url} failed after compatibility retries.")

        choices = data.get("choices") or []
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            parts = [
                str(p.get("text", ""))
                for p in content
                if isinstance(p, dict) and p.get("type") in (None, "text")
            ]
            return "".join(parts)
        return str(content or "")


class AnthropicBackend(_BaseMultimodalLLMBackend):
    """Backend for Anthropic Claude multimodal models via the Messages API."""

    coord_format = "xyxy_norm"

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
        max_image_size: Optional[int] = 1536,
        extra_headers: Optional[Dict[str, str]] = None,
        anthropic_version: str = "2023-06-01",
        max_retries: int = 3,
        retry_backoff: float = 1.5,
    ):
        meta = PROVIDER_DEFAULTS["anthropic"]
        resolved_model = (model or "").strip()
        if not resolved_model:
            raise ValueError(
                "A model name is required for provider 'anthropic'. Pass model='<model_id>'."
            )
        resolved_url = (base_url or "").strip() or str(meta["default_base_url"])
        resolved_key = _resolve_api_key("anthropic", api_key)
        if not resolved_key:
            raise ValueError(
                "API key is required for provider 'anthropic'. "
                "Pass api_key=... or set ANTHROPIC_API_KEY."
            )
        self.anthropic_version = anthropic_version
        super().__init__(
            provider="anthropic",
            model=resolved_model,
            api_key=resolved_key,
            base_url=resolved_url.rstrip("/"),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_image_size=max_image_size,
            extra_headers=extra_headers,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )

    def _endpoint(self) -> str:
        assert self.base_url is not None
        if self.base_url.endswith("/messages"):
            return self.base_url
        return f"{self.base_url}/messages"

    def _generate(
        self,
        *,
        image_b64: str,
        mime_type: str,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
    ) -> str:
        url = self._endpoint()
        headers = {
            "x-api-key": self.api_key or "",
            "anthropic-version": self.anthropic_version,
            **self.extra_headers,
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": system_prompt,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": mime_type,
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": user_prompt},
                    ],
                }
            ],
        }
        data = _http_post_json(
            url,
            payload,
            headers,
            timeout=self.timeout,
            max_retries=self.max_retries,
            retry_backoff=self.retry_backoff,
        )
        blocks = data.get("content") or []
        parts = [
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        return "".join(parts)


class GeminiBackend(_BaseMultimodalLLMBackend):
    """Backend for Google Gemini multimodal models using native 0-1000 box_2d grounding."""

    coord_format = "box_2d_1000"

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
        max_image_size: Optional[int] = 1536,
        extra_headers: Optional[Dict[str, str]] = None,
        max_retries: int = 3,
        retry_backoff: float = 1.5,
    ):
        meta = PROVIDER_DEFAULTS["gemini"]
        resolved_model = (model or "").strip()
        if not resolved_model:
            raise ValueError(
                "A model name is required for provider 'gemini'. Pass model='<model_id>'."
            )
        resolved_url = (base_url or "").strip() or str(meta["default_base_url"])
        resolved_key = _resolve_api_key("gemini", api_key)
        if not resolved_key:
            raise ValueError(
                "API key is required for provider 'gemini'. "
                "Pass api_key=... or set GEMINI_API_KEY or GOOGLE_API_KEY."
            )
        super().__init__(
            provider="gemini",
            model=resolved_model,
            api_key=resolved_key,
            base_url=resolved_url.rstrip("/"),
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_image_size=max_image_size,
            extra_headers=extra_headers,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )

    def _endpoint(self) -> str:
        assert self.base_url is not None
        if ":generateContent" in self.base_url:
            return self.base_url
        model_id = self.model if self.model.startswith("models/") else f"models/{self.model}"
        return f"{self.base_url}/{model_id}:generateContent"

    def _generate(
        self,
        *,
        image_b64: str,
        mime_type: str,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
    ) -> str:
        url = self._endpoint()
        headers = {
            "x-goog-api-key": self.api_key or "",
            **self.extra_headers,
        }
        gen_config: Dict[str, Any] = {
            "temperature": self.temperature,
            "maxOutputTokens": self.max_tokens,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": mime_type,
                                "data": image_b64,
                            }
                        },
                        {"text": user_prompt},
                    ],
                }
            ],
            "generationConfig": gen_config,
        }
        data = _http_post_json(
            url,
            payload,
            headers,
            timeout=self.timeout,
            max_retries=self.max_retries,
            retry_backoff=self.retry_backoff,
        )
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts") or []
        texts = [
            str(p.get("text", ""))
            for p in parts
            if isinstance(p, dict) and "text" in p and not p.get("thought")
        ]
        return "".join(texts)


def resolve_provider(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> str:
    """Resolve the canonical provider name from explicit provider, model, or base_url."""
    if provider and provider.strip():
        key = provider.strip().lower()
        if key not in _PROVIDER_ALIASES:
            supported = ", ".join(sorted(PROVIDER_DEFAULTS.keys()))
            raise ValueError(f"Unsupported provider '{provider}'. Supported providers: {supported}")
        return _PROVIDER_ALIASES[key]

    if base_url and base_url.strip():
        return "openai-compatible"

    if model and model.strip():
        m = model.strip().lower()
        if m.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")):
            return "openai"
        if m.startswith("claude-"):
            return "anthropic"
        if m.startswith("gemini-"):
            return "gemini"
        if "moondream" in m:
            return "moondream"
        raise ValueError(
            f"Could not infer provider for model '{model}'. "
            "Please pass provider='openai'|'gemini'|'anthropic'|'ollama'|'openrouter'|'openai-compatible'."
        )

    return "moondream"


def create_backend(
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    station_endpoint: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout: float = 120.0,
    max_image_size: Optional[int] = 1536,
    extra_headers: Optional[Dict[str, str]] = None,
    max_retries: int = 3,
    retry_backoff: float = 1.5,
) -> VisionBackend:
    """Create a configured VisionBackend for Moondream or any supported Multimodal LLM."""
    resolved = resolve_provider(provider=provider, model=model, base_url=base_url)

    if resolved == "moondream":
        from .infer import MoonDreamInference

        return MoonDreamInference(api_key=api_key, station_endpoint=station_endpoint)

    if resolved == "anthropic":
        return AnthropicBackend(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_image_size=max_image_size,
            extra_headers=extra_headers,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )

    if resolved == "gemini":
        return GeminiBackend(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_image_size=max_image_size,
            extra_headers=extra_headers,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )

    # openai, ollama, openrouter, openai-compatible
    return OpenAICompatibleBackend(
        provider=resolved,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        max_image_size=max_image_size,
        extra_headers=extra_headers,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )


class MultimodalInference(VisionBackend):
    """Unified inference client supporting Moondream and Multimodal LLMs.

    Example:
        client = MultimodalInference(provider="gemini", model="MODEL_ID", api_key="...")
        image, detections = client.detect("photo.jpg", ["person", "car"])
        image, caption = client.caption("photo.jpg", length="normal")
    """

    def __init__(
        self,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        station_endpoint: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
        max_image_size: Optional[int] = 1536,
        extra_headers: Optional[Dict[str, str]] = None,
        max_retries: int = 3,
        retry_backoff: float = 1.5,
    ):
        self.backend = create_backend(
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
        self.provider = self.backend.provider
        self.supports_multi_object_detect = self.backend.supports_multi_object_detect

    def detect(
        self,
        image_path: str | Path,
        objects: str | Sequence[str],
        *,
        prompt: Optional[str] = None,
    ) -> Tuple[Image.Image, List[Dict[str, Any]]]:
        return self.backend.detect(image_path, objects, prompt=prompt)

    def caption(
        self,
        image_path: str | Path,
        length: str = "short",
        *,
        prompt: Optional[str] = None,
    ) -> Tuple[Image.Image, str]:
        return self.backend.caption(image_path, length=length, prompt=prompt)
