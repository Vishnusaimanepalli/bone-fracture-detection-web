"""Tests for validation, X-ray content screening, inference, and Flask API endpoints."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision import models

from app import create_app
from backend.inference import MEDICAL_DISCLAIMER, UploadedFilePayload
from backend.validation import NON_XRAY_ERROR_MESSAGE, validate_image_bytes


def _make_xray_like_bytes(
    fmt: str = "PNG", size: tuple[int, int] = (256, 256), seed: int = 7
) -> bytes:
    """Create a realistic monochrome bone-radiograph-like test image."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0

    # Smooth soft-tissue attenuation envelope around a dark collimated background
    soft_tissue = 95.0 * np.exp(-(((xx - cx) / (w * 0.24)) ** 2 + ((yy - cy) / (h * 0.48)) ** 2))
    # Dense cortical bone shaft + marrow gradient
    bone = 130.0 * np.exp(-(((xx - cx) / (w * 0.08)) ** 2)) * (
        1.0 - 0.35 * np.exp(-(((xx - cx) / (w * 0.028)) ** 2))
    )
    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 4.5, size=(h, w)).astype(np.float32)
    gray = np.clip(18.0 + soft_tissue + bone + grain, 0, 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def _make_certificate_bytes() -> bytes:
    """Create a white-paper certificate-like image with border, text lines, and seal."""
    img = Image.new("RGB", (400, 300), color=(248, 246, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([14, 14, 386, 286], outline=(35, 55, 110), width=4)
    draw.rectangle([24, 24, 376, 276], outline=(180, 145, 55), width=2)
    for y in (65, 95, 125, 155, 185):
        draw.rectangle([70, y, 330, y + 8], fill=(30, 35, 45))
    draw.ellipse([295, 205, 350, 260], fill=(205, 160, 45), outline=(140, 100, 20), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_color_photo_bytes() -> bytes:
    """Create a typical colorful outdoor-style photograph (sky, greenery, foreground)."""
    arr = np.zeros((240, 320, 3), dtype=np.uint8)
    arr[:110, :, :] = [85, 165, 235]  # sky blue
    arr[110:, :, :] = [55, 145, 65]   # green foliage
    arr[135:210, 110:210, :] = [210, 125, 90]  # warm subject
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG")
    return buf.getvalue()


def _make_dark_screenshot_bytes() -> bytes:
    """Create a synthetic dark UI screenshot with flat panels and crisp lines."""
    img = Image.new("RGB", (400, 280), color=(24, 28, 36))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 400, 32], fill=(42, 48, 60))
    draw.rectangle([16, 48, 120, 260], fill=(34, 40, 52))
    draw.rectangle([136, 48, 384, 260], fill=(18, 22, 28))
    for y in range(68, 230, 16):
        draw.line([(152, y), (350, y)], fill=(215, 225, 235), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_blank_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(110, 110, 110)).save(buf, format="PNG")
    return buf.getvalue()


def _make_inverted_xray_bytes() -> bytes:
    """Create a MONOCHROME1 (bright-background, dark-bone) radiograph-like PNG."""
    raw = _make_xray_like_bytes("PNG", size=(320, 380), seed=19)
    with Image.open(io.BytesIO(raw)) as im:
        arr = 246 - np.asarray(im.convert("L"), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
        return buf.getvalue()


def _make_bw_document_bytes() -> bytes:
    """Create a grayscale scanned text document with crisp lines and border."""
    img = Image.new("L", (600, 800), color=245)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 580, 780], outline=30, width=3)
    for y in range(60, 720, 24):
        draw.text((50, y), "Medical Report Section - Text Line Sample 123456", fill=20)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestValidationAndAPI(unittest.TestCase):
    def test_validation_rejects_corrupted_empty_and_unsupported_files(self) -> None:
        empty_res = validate_image_bytes(b"", "empty.png")
        self.assertFalse(empty_res.is_valid)
        self.assertEqual(empty_res.error_code, "EMPTY_FILE")

        txt_res = validate_image_bytes(b"hello world", "notes.txt")
        self.assertFalse(txt_res.is_valid)
        self.assertEqual(txt_res.error_code, "UNSUPPORTED_FORMAT")

        corrupt_res = validate_image_bytes(b"\xff\xd8\xff\xe0corrupted_jpeg_data", "broken.jpg")
        self.assertFalse(corrupt_res.is_valid)
        self.assertEqual(corrupt_res.error_code, "CORRUPTED_IMAGE")

        oversized_res = validate_image_bytes(
            _make_xray_like_bytes("PNG"), "big.png", max_file_size_bytes=50
        )
        self.assertFalse(oversized_res.is_valid)
        self.assertEqual(oversized_res.error_code, "FILE_TOO_LARGE")

    def test_xray_content_validation_rejects_non_xrays_and_accepts_radiographs(self) -> None:
        xray_res = validate_image_bytes(_make_xray_like_bytes("PNG"), "wrist_xray.png")
        self.assertTrue(xray_res.is_valid, xray_res.error_message)

        inv_res = validate_image_bytes(_make_inverted_xray_bytes(), "inverted_xray.png")
        self.assertTrue(inv_res.is_valid, inv_res.error_message)

        cert_res = validate_image_bytes(_make_certificate_bytes(), "certificate.png")
        self.assertFalse(cert_res.is_valid)
        self.assertEqual(cert_res.error_code, "NON_XRAY_IMAGE")
        self.assertEqual(cert_res.error_message, NON_XRAY_ERROR_MESSAGE)

        bw_doc_res = validate_image_bytes(_make_bw_document_bytes(), "document.png")
        self.assertFalse(bw_doc_res.is_valid)
        self.assertEqual(bw_doc_res.error_code, "NON_XRAY_IMAGE")

        photo_res = validate_image_bytes(_make_color_photo_bytes(), "vacation.jpg")
        self.assertFalse(photo_res.is_valid)
        self.assertEqual(photo_res.error_code, "NON_XRAY_IMAGE")
        self.assertEqual(photo_res.error_message, NON_XRAY_ERROR_MESSAGE)

        screen_res = validate_image_bytes(_make_dark_screenshot_bytes(), "screenshot.png")
        self.assertFalse(screen_res.is_valid)
        self.assertEqual(screen_res.error_code, "NON_XRAY_IMAGE")

        blank_res = validate_image_bytes(_make_blank_bytes(), "blank.png")
        self.assertFalse(blank_res.is_valid)
        self.assertEqual(blank_res.error_code, "NON_XRAY_IMAGE")

    def test_pages_and_health_work_when_checkpoint_missing_and_predict_returns_503(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_ckpt = str(Path(tmpdir) / "missing_fracture_model.pth")
            test_app = create_app(checkpoint_path=missing_ckpt, device="cpu")
            client = test_app.test_client()

            for route in ("/", "/analyze", "/model-information", "/history", "/about"):
                resp = client.get(route)
                self.assertEqual(resp.status_code, 200, f"Route {route} failed")

            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            health_json = health.get_json()
            self.assertFalse(health_json["model_loaded"])
            self.assertEqual(health_json["model_status"], "missing_checkpoint")

            single_resp = client.post(
                "/api/predict",
                data={"image": (io.BytesIO(_make_xray_like_bytes("JPEG")), "scan.jpg")},
                content_type="multipart/form-data",
            )
            self.assertEqual(single_resp.status_code, 503)
            self.assertEqual(single_resp.get_json()["code"], "MODEL_NOT_LOADED")

            batch_resp = client.post(
                "/api/predict/batch",
                data={"images": (io.BytesIO(_make_xray_like_bytes("PNG")), "scan.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(batch_resp.status_code, 503)

    def test_single_and_seven_image_folder_batch_with_mixed_invalid_files(self) -> None:
        model = models.vgg19(weights=None)
        model.classifier = nn.Sequential(
            nn.Linear(25088, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_vgg19.pth"
            torch.save(model.state_dict(), ckpt_path)

            test_app = create_app(checkpoint_path=str(ckpt_path), device="cpu")
            client = test_app.test_client()

            # Valid single X-ray prediction
            resp = client.post(
                "/api/predict",
                data={"image": (io.BytesIO(_make_xray_like_bytes("JPEG")), "wrist_01.jpg")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data["status"], "success")
            self.assertEqual(data["filename"], "wrist_01.jpg")
            self.assertIn(data["predicted_class"], ("fractured", "not_fractured"))
            self.assertIn(data["display_label"], ("Fractured", "Not Fractured"))
            self.assertEqual(data["disclaimer"], MEDICAL_DISCLAIMER)

            # Certificate uploaded as single image returns 422 NON_XRAY_IMAGE
            cert_resp = client.post(
                "/api/predict",
                data={"image": (io.BytesIO(_make_certificate_bytes()), "award.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(cert_resp.status_code, 422)
            cert_json = cert_resp.get_json()
            self.assertEqual(cert_json["status"], "error")
            self.assertIsNone(cert_json["predicted_class"])
            self.assertEqual(cert_json["error"]["code"], "NON_XRAY_IMAGE")
            self.assertEqual(cert_json["error"]["message"], NON_XRAY_ERROR_MESSAGE)

            # 7-image folder upload (including nested subfolder) with relative paths
            folder_files = []
            folder_paths = []
            for idx in range(1, 8):
                rel = f"Test/nested/xray_{idx}.png" if idx > 5 else f"Test/xray_{idx}.jpg"
                fmt = "PNG" if idx > 5 else "JPEG"
                folder_files.append((io.BytesIO(_make_xray_like_bytes(fmt, seed=idx)), f"xray_{idx}.{fmt.lower()}"))
                folder_paths.append(rel)

            folder_resp = client.post(
                "/api/predict/batch",
                data={"images": folder_files, "paths": folder_paths},
                content_type="multipart/form-data",
            )
            self.assertEqual(folder_resp.status_code, 200)
            folder_json = folder_resp.get_json()
            self.assertEqual(folder_json["total"], 7)
            self.assertEqual(folder_json["succeeded"], 7)
            self.assertEqual(folder_json["failed"], 0)
            returned_names = [item["filename"] for item in folder_json["results"]]
            self.assertEqual(returned_names, folder_paths)

            # Mixed batch: valid X-rays + certificate + color photo + corrupted + unsupported TXT
            mixed_resp = client.post(
                "/api/predict/batch",
                data={
                    "images": [
                        (io.BytesIO(_make_xray_like_bytes("JPEG", seed=11)), "img1.jpg"),
                        (io.BytesIO(_make_certificate_bytes()), "cert.png"),
                        (io.BytesIO(_make_color_photo_bytes()), "photo.jpg"),
                        (io.BytesIO(b"corrupt_bytes"), "corrupt.png"),
                        (io.BytesIO(b"plain text"), "readme.txt"),
                        (io.BytesIO(_make_xray_like_bytes("PNG", seed=12)), "img2.png"),
                    ],
                    "paths": [
                        "Mix/img1.jpg",
                        "Mix/cert.png",
                        "Mix/photo.jpg",
                        "Mix/corrupt.png",
                        "Mix/readme.txt",
                        "Mix/img2.png",
                    ],
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(mixed_resp.status_code, 200)
            mixed_json = mixed_resp.get_json()
            self.assertEqual(mixed_json["total"], 6)
            self.assertEqual(mixed_json["succeeded"], 2)
            self.assertEqual(mixed_json["failed"], 4)

            by_name = {item["filename"]: item for item in mixed_json["results"]}
            self.assertEqual(by_name["Mix/img1.jpg"]["status"], "success")
            self.assertEqual(by_name["Mix/img2.png"]["status"], "success")
            self.assertEqual(by_name["Mix/cert.png"]["error"]["code"], "NON_XRAY_IMAGE")
            self.assertEqual(by_name["Mix/photo.jpg"]["error"]["code"], "NON_XRAY_IMAGE")
            self.assertEqual(by_name["Mix/corrupt.png"]["error"]["code"], "CORRUPTED_IMAGE")
            self.assertEqual(by_name["Mix/readme.txt"]["error"]["code"], "UNSUPPORTED_FORMAT")
            self.assertIsNone(by_name["Mix/cert.png"]["predicted_class"])

    def test_one_logit_sigmoid_confidence_matches_predicted_class(self) -> None:
        model = models.vgg19(weights=None)
        model.classifier = nn.Sequential(nn.Linear(25088, 1))
        with torch.no_grad():
            model.classifier[0].weight.zero_()
            model.classifier[0].bias.fill_(-3.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "sigmoid.pth"
            torch.save(model.state_dict(), ckpt_path)
            test_app = create_app(checkpoint_path=str(ckpt_path), device="cpu")
            svc = test_app.extensions["fracture_inference_service"]

            res = svc.predict_single(
                UploadedFilePayload(filename="arm.png", content=_make_xray_like_bytes("PNG"))
            )
            self.assertEqual(res["predicted_class"], "fractured")
            self.assertEqual(res["display_label"], "Fractured")
            self.assertGreater(res["confidence"], 0.9)


if __name__ == "__main__":
    unittest.main()
