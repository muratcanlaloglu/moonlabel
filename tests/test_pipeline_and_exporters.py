from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib import error as urllib_error
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

from moonlabel import VisionBackend, create_backend, create_dataset
from moonlabel.backends import _APIError, _http_post_json
from moonlabel.cli import main as cli_main
from moonlabel.exporters import (
    build_dataset_zip,
    build_voc_xml_bytes,
    import_dataset_from_dir,
    import_dataset_from_zip,
)
from moonlabel.utils import load_image_normalized


def _save_img(path: Path, size: tuple[int, int] = (200, 100), color=(90, 140, 200)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG")
    return path


class RecordingBackend(VisionBackend):
    provider = "dummy"
    supports_multi_object_detect = True

    def __init__(self, fail_names: set[str] | None = None):
        self.fail_names = set(fail_names or ())
        self.detect_calls: list[str] = []
        self.caption_calls: list[str] = []

    def detect(self, image_path, objects, *, prompt=None):
        p = Path(image_path)
        self.detect_calls.append(p.name)
        if p.name in self.fail_names:
            raise RuntimeError(f"Simulated error for {p.name}")
        img = load_image_normalized(p)
        return img, [
            {"label": "person & rider", "x_min": 0.1, "y_min": 0.2, "x_max": 0.5, "y_max": 0.8},
        ]

    def caption(self, image_path, length="short", *, prompt=None):
        p = Path(image_path)
        self.caption_calls.append(p.name)
        if p.name in self.fail_names:
            raise RuntimeError(f"Simulated caption failure for {p.name}")
        img = load_image_normalized(p)
        return img, f"Caption for {p.name} ({length})"


class TestModelRequirementAndRetries(unittest.TestCase):
    def test_multimodal_providers_require_explicit_model(self):
        for prov in ("openai", "gemini", "anthropic", "ollama", "openrouter", "openai-compatible"):
            with self.assertRaises(ValueError):
                create_backend(provider=prov, api_key="test-key", base_url="http://localhost:8000/v1")

    def test_http_retry_on_429_and_503_then_success(self):
        attempts = {"count": 0}

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": true}'

        def fake_urlopen(req, timeout=120.0):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise urllib_error.HTTPError(
                    req.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, io.BytesIO(b"rate limit")
                )
            if attempts["count"] == 2:
                raise urllib_error.HTTPError(
                    req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"busy")
                )
            return FakeResp()

        with patch("moonlabel.backends.urllib_request.urlopen", side_effect=fake_urlopen), patch(
            "moonlabel.backends.time.sleep"
        ):
            res = _http_post_json("https://example.test/v1", {"a": 1}, {}, max_retries=3, retry_backoff=0.01)
            self.assertEqual(res, {"ok": True})
            self.assertEqual(attempts["count"], 3)

    def test_http_does_not_retry_on_401(self):
        attempts = {"count": 0}

        def fake_urlopen(req, timeout=120.0):
            attempts["count"] += 1
            raise urllib_error.HTTPError(
                req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"error": {"message": "bad key"}}')
            )

        with patch("moonlabel.backends.urllib_request.urlopen", side_effect=fake_urlopen):
            with self.assertRaises(_APIError) as ctx:
                _http_post_json("https://example.test/v1", {}, {}, max_retries=3)
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertEqual(attempts["count"], 1)


class TestExifAndPipelineResilience(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_exif_orientation_transpose_on_dataset_and_loader(self):
        # Create a 200x100 image with EXIF Orientation=6 (rotated 90 deg CW -> visual size 100x200)
        img_path = self.root / "imgs" / "rotated.jpg"
        img_path.parent.mkdir(parents=True)
        raw_img = Image.new("RGB", (200, 100), color=(200, 50, 50))
        exif = raw_img.getexif()
        exif[274] = 6
        raw_img.save(img_path, format="JPEG", exif=exif)

        loaded = load_image_normalized(img_path)
        self.assertEqual(loaded.size, (100, 200))

        backend = RecordingBackend()
        out = create_dataset(
            img_path.parent,
            export_format="coco",
            output_dir=self.root / "out_exif",
            objects=["person & rider"],
            backend=backend,
            show_progress=False,
        )
        instances = json.loads((out / "annotations" / "instances.json").read_text(encoding="utf-8"))
        self.assertEqual(instances["images"][0]["width"], 100)
        self.assertEqual(instances["images"][0]["height"], 200)
        # Saved disk image should also be physically transposed to 100x200
        with Image.open(out / "images" / "rotated.jpg") as saved:
            self.assertEqual(saved.size, (100, 200))

    def test_subdir_filename_collisions_and_output_dir_exclusion(self):
        imgs = self.root / "nested"
        _save_img(imgs / "set_a" / "001.jpg", (120, 80))
        _save_img(imgs / "set_b" / "001.jpg", (160, 90))

        backend = RecordingBackend()
        # output_dir=None writes inside imgs / "moonlabel_out"
        out1 = create_dataset(
            imgs,
            export_format="yolo",
            output_dir=None,
            objects=["person & rider"],
            backend=backend,
            show_progress=False,
        )
        exported_images = sorted(p.name for p in (out1 / "images").iterdir())
        exported_labels = sorted(p.name for p in (out1 / "labels").iterdir())
        self.assertEqual(len(exported_images), 2)
        self.assertEqual(len(exported_labels), 2)
        self.assertTrue((out1 / "data.yaml").exists())

        # Running again with output_dir=None must NOT re-scan moonlabel_out/images!
        backend2 = RecordingBackend()
        create_dataset(
            imgs,
            export_format="yolo",
            output_dir=None,
            objects=["person & rider"],
            backend=backend2,
            show_progress=False,
        )
        self.assertEqual(len(backend2.detect_calls), 2)

    def test_parallel_workers_skip_existing_and_error_logging(self):
        imgs = self.root / "batch"
        for i in range(6):
            _save_img(imgs / f"img_{i}.jpg")

        backend = RecordingBackend(fail_names={"img_2.jpg"})
        out = create_dataset(
            imgs,
            export_format="yolo",
            output_dir=self.root / "out_parallel",
            objects=["person & rider"],
            backend=backend,
            workers=3,
            on_error="skip",
            show_progress=False,
        )
        # 5 succeeded, 1 logged in errors.jsonl
        self.assertEqual(len(list((out / "labels").glob("*.txt"))), 5)
        errors_lines = (out / "errors.jsonl").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(errors_lines), 1)
        self.assertIn("img_2.jpg", errors_lines[0])

        # Resume with skip_existing=True should only process the failed img_2.jpg
        backend_resume = RecordingBackend()
        create_dataset(
            imgs,
            export_format="yolo",
            output_dir=out,
            objects=["person & rider"],
            backend=backend_resume,
            workers=2,
            skip_existing=True,
            show_progress=False,
        )
        self.assertEqual(backend_resume.detect_calls, ["img_2.jpg"])
        self.assertEqual(len(list((out / "labels").glob("*.txt"))), 6)

    def test_train_val_split_yolo_and_coco(self):
        imgs = self.root / "split_imgs"
        for i in range(5):
            _save_img(imgs / f"photo_{i}.jpg")

        out_yolo = create_dataset(
            imgs,
            export_format="yolo",
            output_dir=self.root / "out_yolo_split",
            objects=["person & rider"],
            backend=RecordingBackend(),
            split=(0.8, 0.2),
            seed=7,
            show_progress=False,
        )
        train_imgs = list((out_yolo / "images" / "train").glob("*.jpg"))
        val_imgs = list((out_yolo / "images" / "val").glob("*.jpg"))
        self.assertEqual(len(train_imgs), 4)
        self.assertEqual(len(val_imgs), 1)
        yaml_text = (out_yolo / "data.yaml").read_text(encoding="utf-8")
        self.assertIn("train: images/train", yaml_text)
        self.assertIn("val: images/val", yaml_text)

        out_coco = create_dataset(
            imgs,
            export_format="coco",
            output_dir=self.root / "out_coco_split",
            objects=["person & rider"],
            backend=RecordingBackend(),
            split=(0.6, 0.2, 0.2),
            seed=7,
            show_progress=False,
        )
        self.assertTrue((out_coco / "annotations" / "instances_train.json").exists())
        self.assertTrue((out_coco / "annotations" / "instances_val.json").exists())
        self.assertTrue((out_coco / "annotations" / "instances_test.json").exists())


class TestExportersImportersAndCLI(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_voc_xml_escapes_special_characters(self):
        from moonlabel.types import Detection

        xml_bytes = build_voc_xml_bytes(
            "cat&dog<1>.jpg",
            (200, 100, 3),
            [Detection("person & <rider>", 10, 20, 100, 80)],
        )
        parsed = ET.fromstring(xml_bytes)
        self.assertEqual(parsed.findtext("filename"), "cat&dog<1>.jpg")
        self.assertEqual(parsed.find("object").findtext("name"), "person & <rider>")

    def test_zip_export_split_and_roundtrip_import_all_formats(self):
        buf1 = io.BytesIO()
        Image.new("RGB", (200, 100), (10, 20, 30)).save(buf1, format="JPEG")
        buf2 = io.BytesIO()
        Image.new("RGB", (200, 100), (40, 50, 60)).save(buf2, format="JPEG")

        blobs = {"a.jpg": buf1.getvalue(), "b.jpg": buf2.getvalue()}
        sizes = {"a.jpg": (200, 100), "b.jpg": (200, 100)}
        anns = {
            "a.jpg": [{"label": "car", "x_center": 0.5, "y_center": 0.5, "width": 0.4, "height": 0.4}],
            "b.jpg": [{"label": "dog", "x_center": 0.3, "y_center": 0.4, "width": 0.2, "height": 0.3}],
        }

        for fmt in ("yolo", "coco", "voc"):
            zbytes = build_dataset_zip(
                export_format=fmt,
                image_blobs=blobs,
                image_sizes=sizes,
                ann_map=anns,
                class_list=["car", "dog"],
                val_split=0.5,
                seed=1,
            )
            imported = import_dataset_from_zip(zbytes)
            self.assertEqual(imported["mode"], "detect")
            self.assertEqual(imported["format"], fmt)
            self.assertEqual(len(imported["items"]), 2)
            by_name = {it["filename"]: it["detections"] for it in imported["items"]}
            self.assertEqual(by_name["a.jpg"][0]["label"], "car")
            self.assertEqual(by_name["b.jpg"][0]["label"], "dog")

        # Caption round-trip
        cap_zip = build_dataset_zip(
            export_format="caption",
            image_blobs=blobs,
            image_sizes=sizes,
            ann_map={},
            class_list=[],
            precomputed_captions={"a.jpg": "First caption", "b.jpg": "Second caption"},
        )
        imp_cap = import_dataset_from_zip(cap_zip)
        self.assertEqual(imp_cap["mode"], "caption")
        cap_by_name = {it["filename"]: it["caption"] for it in imp_cap["items"]}
        self.assertEqual(cap_by_name["a.jpg"], "First caption")

    def test_fastapi_import_and_split_export_endpoints(self):
        from fastapi.testclient import TestClient
        from moonlabel.server.api import app

        client = TestClient(app)
        buf1 = io.BytesIO()
        Image.new("RGB", (100, 100), (255, 0, 0)).save(buf1, format="JPEG")
        buf2 = io.BytesIO()
        Image.new("RGB", (100, 100), (0, 255, 0)).save(buf2, format="JPEG")

        exp = client.post(
            "/api/export",
            files=[
                ("images", ("one.jpg", buf1.getvalue(), "image/jpeg")),
                ("images", ("two.jpg", buf2.getvalue(), "image/jpeg")),
            ],
            data={
                "export_format": "yolo",
                "val_split": "0.5",
                "classes": json.dumps(["cat"]),
                "annotations": json.dumps(
                    {
                        "one.jpg": [{"label": "cat", "x_center": 0.5, "y_center": 0.5, "width": 0.4, "height": 0.4}],
                        "two.jpg": [{"label": "cat", "x_center": 0.4, "y_center": 0.4, "width": 0.2, "height": 0.2}],
                    }
                ),
            },
        )
        self.assertEqual(exp.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(exp.content)) as zf:
            names = set(zf.namelist())
            self.assertIn("data.yaml", names)
            self.assertTrue(any(n.startswith("images/train/") for n in names))
            self.assertTrue(any(n.startswith("images/val/") for n in names))

        imp = client.post(
            "/api/import",
            files={"archive": ("dataset.zip", exp.content, "application/zip")},
        )
        self.assertEqual(imp.status_code, 200)
        payload = imp.json()
        self.assertEqual(payload["mode"], "detect")
        self.assertEqual(len(payload["items"]), 2)

    def test_cli_detect_and_local_dir_import(self):
        imgs = self.root / "cli_imgs"
        _save_img(imgs / "x.jpg")
        _save_img(imgs / "y.jpg")
        out_dir = self.root / "cli_out"

        with patch("moonlabel.dataset.create_backend", return_value=RecordingBackend()):
            rc = cli_main(
                [
                    "detect",
                    str(imgs),
                    "--objects",
                    "person & rider",
                    "--format",
                    "yolo",
                    "--split",
                    "0.5,0.5",
                    "--workers",
                    "2",
                    "--no-progress",
                    "-o",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)

        imported = import_dataset_from_dir(out_dir)
        self.assertEqual(imported["mode"], "detect")
        self.assertEqual(len(imported["items"]), 2)


if __name__ == "__main__":
    unittest.main()
