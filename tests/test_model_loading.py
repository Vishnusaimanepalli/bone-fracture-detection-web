"""Tests for PyTorch VGG19 checkpoint inspection and model loading."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from backend.model_loader import (
    DEFAULT_CHECKPOINT_REL_PATH,
    load_fracture_model,
    resolve_checkpoint_path,
)


class TestModelLoading(unittest.TestCase):
    def test_default_checkpoint_path_resolves_to_models_dir(self) -> None:
        old_env = os.environ.pop("FRACTURE_MODEL_PATH", None)
        try:
            resolved = resolve_checkpoint_path()
            self.assertTrue(str(resolved).endswith(DEFAULT_CHECKPOINT_REL_PATH))
        finally:
            if old_env is not None:
                os.environ["FRACTURE_MODEL_PATH"] = old_env

    def test_missing_checkpoint_returns_missing_status_without_fake_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = str(Path(tmpdir) / "does_not_exist.pth")
            bundle = load_fracture_model(checkpoint_path=missing_path, device_override="cpu")
            self.assertFalse(bundle.loaded)
            self.assertEqual(bundle.status, "missing_checkpoint")
            self.assertIsNone(bundle.model)

    def test_loads_raw_vgg19_custom_two_logit_state_dict(self) -> None:
        model = models.vgg19(weights=None)
        model.classifier = nn.Sequential(
            nn.Linear(25088, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 2),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "vgg19_custom.pth"
            torch.save(model.state_dict(), ckpt_path)

            bundle = load_fracture_model(checkpoint_path=str(ckpt_path), device_override="cpu")
            self.assertTrue(bundle.loaded)
            self.assertEqual(bundle.status, "loaded")
            self.assertEqual(bundle.checkpoint_format, "state_dict")
            self.assertEqual(bundle.output_type, "two_logit_softmax")
            self.assertEqual(bundle.num_outputs, 2)
            self.assertFalse(bundle.model.training)

    def test_loads_checkpoint_dict_with_vgg19_bn_one_logit_and_metadata(self) -> None:
        model = models.vgg19_bn(weights=None)
        model.classifier[6] = nn.Linear(4096, 1)
        wrapped = {"module." + k: v for k, v in model.state_dict().items()}
        payload = {
            "model_state_dict": wrapped,
            "class_to_idx": {"fractured": 0, "not_fractured": 1},
            "img_size": 224,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "vgg19_bn_dict.pth"
            torch.save(payload, ckpt_path)

            bundle = load_fracture_model(checkpoint_path=str(ckpt_path), device_override="cpu")
            self.assertTrue(bundle.loaded)
            self.assertEqual(bundle.checkpoint_format, "checkpoint_dict")
            self.assertIn("vgg19_bn", bundle.architecture)
            self.assertEqual(bundle.output_type, "one_logit_sigmoid")
            self.assertEqual(bundle.num_outputs, 1)
            self.assertEqual(bundle.class_names, ("fractured", "not_fractured"))

    def test_rejects_incompatible_non_binary_checkpoint(self) -> None:
        model = models.vgg19(weights=None)  # 1000-class ImageNet head
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "imagenet_1000.pth"
            torch.save(model.state_dict(), ckpt_path)

            bundle = load_fracture_model(checkpoint_path=str(ckpt_path), device_override="cpu")
            self.assertFalse(bundle.loaded)
            self.assertEqual(bundle.status, "incompatible_checkpoint")
            self.assertIsNone(bundle.model)

    def test_rejects_non_vgg_architecture(self) -> None:
        tiny = nn.Sequential(nn.Linear(10, 2))
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "tiny.pth"
            torch.save(tiny.state_dict(), ckpt_path)

            bundle = load_fracture_model(checkpoint_path=str(ckpt_path), device_override="cpu")
            self.assertFalse(bundle.loaded)
            self.assertEqual(bundle.status, "incompatible_checkpoint")

    def test_detects_unresolved_git_lfs_pointer_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "fracture_model.pth"
            ckpt_path.write_text(
                "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 558328321\n",
                encoding="utf-8",
            )
            bundle = load_fracture_model(checkpoint_path=str(ckpt_path), device_override="cpu")
            self.assertFalse(bundle.loaded)
            self.assertEqual(bundle.status, "load_error")
            self.assertIn("Git LFS pointer", bundle.message)


if __name__ == "__main__":
    unittest.main()
