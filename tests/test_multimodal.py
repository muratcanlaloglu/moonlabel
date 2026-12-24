from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

from moonlabel import (
    AnthropicBackend,
    GeminiBackend,
    MultimodalInference,
    OpenAICompatibleBackend,
    VisionBackend,
    create_backend,
    create_dataset,
)
from moonlabel.backends import (
    _APIError,
    _extract_json_payload,
    _parse_detections,
    resolve_provider,
)


def _make_test_image(path: Path, size: tuple[int, int] = (200, 100), color=(120, 180, 220)) -> Path:
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG")
    return path


class TestProviderResolution(unittest.TestCase):
    def test_default_is_moondream(self):
        self.assertEqual(resolve_provider(), "moondream")

    def test_aliases(self):
        self.assertEqual(resolve_provider("google"), "gemini")
        self.assertEqual(resolve_provider("claude"), "anthropic")
        self.assertEqual(resolve_provider("openai_compatible"), "openai-compatible")
        self.assertEqual(resolve_provider("vllm"), "openai-compatible")
        self.assertEqual(resolve_provider("lmstudio"), "openai-compatible")

    def test_model_inference(self):
        self.assertEqual(resolve_provider(model="gpt-4o-mini"), "openai")
        self.assertEqual(resolve_provider(model="o4-mini"), "openai")
        self.assertEqual(resolve_provider(model="claude-sonnet-4-20250514"), "anthropic")
        self.assertEqual(resolve_provider(model="gemini-2.5-flash"), "gemini")
        self.assertEqual(resolve_provider(base_url="http://localhost:8000/v1"), "openai-compatible")

    def test_unknown_provider_raises(self):
        with self.assertRaises(ValueError):
            resolve_provider("nonexistent-provider")

    def test_ambiguous_model_without_provider_raises(self):
        with self.assertRaises(ValueError):
            resolve_provider(model="qwen2.5vl")


class TestParsingAndNormalization(unittest.TestCase):
    def test_extract_json_from_markdown_and_thinking(self):
        raw = '<think>Let me locate the objects.</think>\n```json\n{"detections": [{"label": "cat", "x_min": 0.1, "y_min": 0.2, "x_max": 0.5, "y_max": 0.8}]}\n```'
        parsed = _extract_json_payload(raw)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(len(parsed["detections"]), 1)

    def test_extract_json_with_surrounding_prose(self):
        raw = 'Here are the boxes:\n{"detections": [{"label": "dog", "x_min": 0.2, "y_min": 0.1, "x_max": 0.9, "y_max": 0.7}]}\nDone!'
        dets = _parse_detections(raw, 400, 300, ["Dog"])
        self.assertEqual(len(dets), 1)
        # Canonicalizes label casing to requested label
        self.assertEqual(dets[0]["label"], "Dog")
        self.assertAlmostEqual(dets[0]["x_min"], 0.2)
        self.assertAlmostEqual(dets[0]["y_max"], 0.7)

    def test_gemini_box_2d_1000(self):
        raw = json.dumps(
            {
                "detections": [
                    {"label": "person", "box_2d": [100, 200, 600, 800]},
                ]
            }
        )
        dets = _parse_detections(raw, 1920, 1080, ["person"], coord_format="box_2d_1000")
        self.assertEqual(len(dets), 1)
        self.assertAlmostEqual(dets[0]["x_min"], 0.2)
        self.assertAlmostEqual(dets[0]["y_min"], 0.1)
        self.assertAlmostEqual(dets[0]["x_max"], 0.8)
        self.assertAlmostEqual(dets[0]["y_max"], 0.6)

    def test_pixel_fallback_and_clamping_and_inversion(self):
        # Model returned pixel coords on a 200x100 image, with inverted x
        raw = json.dumps(
            {
                "detections": [
                    {"label": "car", "x_min": 150, "y_min": 20, "x_max": 50, "y_max": 80},
                    {"label": "degenerate", "x_min": 0.5, "y_min": 0.5, "x_max": 0.5, "y_max": 0.9},
                ]
            }
        )
        dets = _parse_detections(raw, 200, 100, ["car"])
        self.assertEqual(len(dets), 1)
        self.assertAlmostEqual(dets[0]["x_min"], 0.25)
        self.assertAlmostEqual(dets[0]["x_max"], 0.75)
        self.assertAlmostEqual(dets[0]["y_min"], 0.2)
        self.assertAlmostEqual(dets[0]["y_max"], 0.8)


class TestMultimodalBackendsHTTP(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.img_path = _make_test_image(Path(self._tmp.name) / "sample.jpg", (200, 100))

    def tearDown(self):
        self._tmp.cleanup()

    def test_openai_detect_and_caption(self):
        captured = []

        def fake_post(url, payload, headers, timeout=120.0, **kwargs):
            captured.append((url, payload, headers))
            if payload.get("response_format"):
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "detections": [
                                            {"label": "person", "x_min": 0.1, "y_min": 0.2, "x_max": 0.4, "y_max": 0.9}
                                        ]
                                    }
                                )
                            }
                        }
                    ]
                }
            return {"choices": [{"message": {"content": "A blue sky test image."}}]}

        with patch("moonlabel.backends._http_post_json", side_effect=fake_post):
            backend = OpenAICompatibleBackend(provider="openai", model="gpt-4o-mini", api_key="sk-test")
            img, dets = backend.detect(self.img_path, ["person", "car"])
            self.assertEqual(img.size, (200, 100))
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0]["label"], "person")

            _, cap = backend.caption(self.img_path, length="normal")
            self.assertEqual(cap, "A blue sky test image.")

        self.assertEqual(captured[0][0], "https://api.openai.com/v1/chat/completions")
        self.assertEqual(captured[0][2]["Authorization"], "Bearer sk-test")
        self.assertEqual(captured[0][1]["model"], "gpt-4o-mini")

    def test_openai_retries_on_max_completion_tokens(self):
        calls = []

        def fake_post(url, payload, headers, timeout=120.0, **kwargs):
            calls.append(dict(payload))
            if "max_tokens" in payload:
                raise _APIError(400, "Unsupported parameter: 'max_tokens' is not supported; use 'max_completion_tokens'")
            return {"choices": [{"message": {"content": '{"detections": []}'}}]}

        with patch("moonlabel.backends._http_post_json", side_effect=fake_post):
            backend = OpenAICompatibleBackend(provider="openai", model="o4-mini", api_key="sk-test")
            _, dets = backend.detect(self.img_path, ["person"])
            self.assertEqual(dets, [])
            self.assertEqual(len(calls), 2)
            self.assertIn("max_tokens", calls[0])
            self.assertIn("max_completion_tokens", calls[1])

    def test_gemini_detect_skips_thought_parts(self):
        captured = []

        def fake_post(url, payload, headers, timeout=120.0, **kwargs):
            captured.append((url, payload, headers))
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "thinking about bounding boxes..."},
                                {"text": '{"detections": [{"label": "dog", "box_2d": [250, 100, 750, 500]}]}'},
                            ]
                        }
                    }
                ]
            }

        with patch("moonlabel.backends._http_post_json", side_effect=fake_post):
            backend = GeminiBackend(model="gemini-2.5-flash", api_key="AIza-test")
            _, dets = backend.detect(self.img_path, ["dog"])
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0]["label"], "dog")
            self.assertAlmostEqual(dets[0]["x_min"], 0.1)
            self.assertAlmostEqual(dets[0]["y_min"], 0.25)
            self.assertAlmostEqual(dets[0]["x_max"], 0.5)
            self.assertAlmostEqual(dets[0]["y_max"], 0.75)

        self.assertTrue(captured[0][0].endswith("/models/gemini-2.5-flash:generateContent"))
        self.assertEqual(captured[0][2]["x-goog-api-key"], "AIza-test")
        self.assertEqual(captured[0][1]["generationConfig"]["responseMimeType"], "application/json")

    def test_anthropic_detect_and_caption(self):
        captured = []

        def fake_post(url, payload, headers, timeout=120.0, **kwargs):
            captured.append((url, payload, headers))
            return {
                "content": [
                    {
                        "type": "text",
                        "text": '{"detections": [{"label": "cat", "x_min": 0.2, "y_min": 0.3, "x_max": 0.6, "y_max": 0.8}]}',
                    }
                ]
            }

        with patch("moonlabel.backends._http_post_json", side_effect=fake_post):
            backend = AnthropicBackend(model="claude-sonnet-4-20250514", api_key="sk-ant-test")
            _, dets = backend.detect(self.img_path, ["cat"])
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0]["label"], "cat")

        self.assertEqual(captured[0][0], "https://api.anthropic.com/v1/messages")
        self.assertEqual(captured[0][2]["x-api-key"], "sk-ant-test")
        self.assertEqual(captured[0][2]["anthropic-version"], "2023-06-01")

    def test_ollama_does_not_require_api_key(self):
        backend = create_backend(provider="ollama", model="qwen2.5vl")
        self.assertIsInstance(backend, OpenAICompatibleBackend)
        self.assertEqual(backend.base_url, "http://localhost:11434/v1")
        self.assertIsNone(backend.api_key)

    def test_multimodal_inference_facade(self):
        with patch("moonlabel.backends._http_post_json") as mock_post:
            mock_post.return_value = {"choices": [{"message": {"content": "A clean caption"}}]}
            client = MultimodalInference(provider="ollama", model="qwen2.5vl")
            _, cap = client.caption(self.img_path, length="short")
            self.assertEqual(cap, "A clean caption")


class DummyMultiObjectBackend(VisionBackend):
    provider = "dummy-llm"
    supports_multi_object_detect = True

    def __init__(self):
        self.detect_calls = []
        self.caption_calls = []

    def detect(self, image_path, objects, *, prompt=None):
        self.detect_calls.append((str(image_path), list(objects) if not isinstance(objects, str) else [objects], prompt))
        with Image.open(image_path) as im:
            img = im.copy()
        return img, [
            {"label": "person", "x_min": 0.1, "y_min": 0.2, "x_max": 0.5, "y_max": 0.8},
            {"label": "car", "x_min": 0.6, "y_min": 0.3, "x_max": 0.9, "y_max": 0.7},
        ]

    def caption(self, image_path, length="short", *, prompt=None):
        self.caption_calls.append((str(image_path), length, prompt))
        with Image.open(image_path) as im:
            img = im.copy()
        return img, f"Caption ({length}) for {Path(image_path).name}"


class TestDatasetCreation(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.images_dir = Path(self._tmp.name) / "images"
        self.images_dir.mkdir()
        _make_test_image(self.images_dir / "img1.jpg", (200, 100))
        _make_test_image(self.images_dir / "img2.jpg", (400, 200))

    def tearDown(self):
        self._tmp.cleanup()

    def test_create_dataset_yolo_single_call_per_image(self):
        backend = DummyMultiObjectBackend()
        out = create_dataset(
            self.images_dir,
            export_format="yolo",
            output_dir=Path(self._tmp.name) / "out_yolo",
            objects=["person", "car"],
            backend=backend,
            show_progress=False,
        )
        # Multi-object backend should be called ONCE per image, not once per object
        self.assertEqual(len(backend.detect_calls), 2)
        self.assertEqual(backend.detect_calls[0][1], ["person", "car"])
        self.assertTrue((out / "labels" / "img1.txt").exists())
        lines = (out / "labels" / "img1.txt").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("0 "))
        self.assertTrue(lines[1].startswith("1 "))
        self.assertEqual((out / "classes.txt").read_text(encoding="utf-8").splitlines(), ["person", "car"])

    def test_create_dataset_coco_and_voc(self):
        backend = DummyMultiObjectBackend()
        out_coco = create_dataset(
            self.images_dir,
            export_format="coco",
            output_dir=Path(self._tmp.name) / "out_coco",
            objects=["person", "car"],
            backend=backend,
            show_progress=False,
        )
        instances = json.loads((out_coco / "annotations" / "instances.json").read_text(encoding="utf-8"))
        self.assertEqual(len(instances["images"]), 2)
        self.assertEqual(len(instances["annotations"]), 4)

        out_voc = create_dataset(
            self.images_dir,
            export_format="voc",
            output_dir=Path(self._tmp.name) / "out_voc",
            objects=["person", "car"],
            backend=backend,
            show_progress=False,
        )
        self.assertTrue((out_voc / "annotations" / "img1.xml").exists())
        self.assertIn("<name>person</name>", (out_voc / "annotations" / "img1.xml").read_text(encoding="utf-8"))

    def test_create_dataset_caption_with_custom_prompt(self):
        backend = DummyMultiObjectBackend()
        out = create_dataset(
            self.images_dir,
            export_format="caption",
            output_dir=Path(self._tmp.name) / "out_cap",
            backend=backend,
            caption_length="long",
            caption_prompt="Describe all vehicles.",
            show_progress=False,
        )
        lines = (out / "annotations" / "captions.jsonl").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(backend.caption_calls[0][2], "Describe all vehicles.")


class TestFastAPIServer(unittest.TestCase):
    def test_endpoints_with_multimodal_backend(self):
        from fastapi.testclient import TestClient
        from moonlabel.server.api import app

        client = TestClient(app)

        # /api/providers
        res = client.get("/api/providers")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        providers = body["providers"]
        self.assertIn("openai", providers)
        self.assertIn("gemini", providers)
        self.assertIn("anthropic", providers)
        self.assertIn("ollama", providers)
        self.assertIn("env_keys", body)
        self.assertIsInstance(body["env_keys"]["openai"], bool)

        buf = io.BytesIO()
        Image.new("RGB", (100, 100), (255, 0, 0)).save(buf, format="JPEG")
        img_bytes = buf.getvalue()

        dummy = DummyMultiObjectBackend()
        with patch("moonlabel.server.api.create_backend", return_value=dummy):
            det_res = client.post(
                "/api/detect",
                files={"image": ("test.jpg", img_bytes, "image/jpeg")},
                data={"objects": ["person", "car"], "provider": "gemini", "model": "gemini-2.5-flash"},
            )
            self.assertEqual(det_res.status_code, 200)
            dets = det_res.json()["detections"]
            self.assertEqual(len(dets), 2)
            self.assertEqual(dets[0]["label"], "person")

            cap_res = client.post(
                "/api/caption",
                files={"image": ("test.jpg", img_bytes, "image/jpeg")},
                data={"provider": "openai", "model": "gpt-4o-mini", "caption_length": "normal"},
            )
            self.assertEqual(cap_res.status_code, 200)
            self.assertIn("Caption (normal)", cap_res.json()["caption"])

            # /api/test-connection
            test_res = client.post(
                "/api/test-connection",
                data={"provider": "openai", "model": "gpt-4o-mini", "api_key": "sk-test"},
            )
            self.assertEqual(test_res.status_code, 200)
            self.assertTrue(test_res.json()["ok"])

            # Export precomputed captions without calling backend again
            exp_res = client.post(
                "/api/export",
                files=[("images", ("test.jpg", img_bytes, "image/jpeg"))],
                data={
                    "export_format": "caption",
                    "captions": json.dumps({"test.jpg": "Precomputed caption"}),
                },
            )
            self.assertEqual(exp_res.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(exp_res.content)) as zf:
                jsonl = zf.read("annotations/captions.jsonl").decode("utf-8")
                self.assertIn("Precomputed caption", jsonl)


if __name__ == "__main__":
    unittest.main()
