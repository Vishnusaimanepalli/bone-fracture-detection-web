"""Tests for deterministic image preprocessing."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from PIL import Image

from backend.preprocessing import (
    PreprocessingConfig,
    build_preprocessing_config,
    preprocess_batch,
    preprocess_image,
)


class TestPreprocessing(unittest.TestCase):
    def test_converts_grayscale_and_rgba_to_rgb_tensor(self) -> None:
        config = PreprocessingConfig()
        gray = Image.fromarray(np.full((128, 160), 128, dtype=np.uint8), mode="L")
        rgba = Image.fromarray(np.full((128, 160, 4), 200, dtype=np.uint8), mode="RGBA")

        t_gray = preprocess_image(gray, config)
        t_rgba = preprocess_image(rgba, config)

        self.assertEqual(tuple(t_gray.shape), (3, 224, 224))
        self.assertEqual(tuple(t_rgba.shape), (3, 224, 224))
        self.assertEqual(t_gray.dtype, torch.float32)

    def test_preprocessing_is_strictly_deterministic(self) -> None:
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 256, size=(300, 240, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        config = build_preprocessing_config()

        t1 = preprocess_image(img, config)
        t2 = preprocess_image(img, config)
        self.assertTrue(torch.allclose(t1, t2))

    def test_center_crop_strategy_and_batch_stacking(self) -> None:
        config = build_preprocessing_config(
            {"input_size": [224, 224], "resize_strategy": "center_crop", "resize_shorter_side": 256}
        )
        img1 = Image.new("RGB", (400, 300), color=(40, 80, 120))
        img2 = Image.new("RGB", (300, 500), color=(200, 210, 220))

        batch = preprocess_batch([img1, img2], config)
        self.assertEqual(tuple(batch.shape), (2, 3, 224, 224))

    def test_normalization_matches_expected_formula(self) -> None:
        config = PreprocessingConfig(
            input_size=(32, 32),
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        )
        white = Image.new("RGB", (32, 32), color=(255, 255, 255))
        tensor = preprocess_image(white, config)
        self.assertTrue(torch.allclose(tensor, torch.ones_like(tensor), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
