"""Deterministic inference preprocessing for VGG19 bone fracture detection.

Applies strictly deterministic transforms (RGB conversion, resize, tensor
scaling, channel normalization) with zero random training augmentations.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Optional

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

DEFAULT_INPUT_SIZE = (224, 224)
DEFAULT_RESIZE_STRATEGY = "resize"
DEFAULT_RESIZE_SHORTER_SIDE = 256
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration defining deterministic inference preprocessing."""

    input_size: tuple[int, int] = DEFAULT_INPUT_SIZE
    resize_strategy: str = DEFAULT_RESIZE_STRATEGY  # "resize" or "center_crop"
    resize_shorter_side: int = DEFAULT_RESIZE_SHORTER_SIDE
    mean: tuple[float, float, float] = DEFAULT_MEAN
    std: tuple[float, float, float] = DEFAULT_STD
    color_mode: str = "RGB"

    def to_dict(self) -> dict[str, Any]:
        """Serialize preprocessing settings for API responses and model info UI."""
        data = asdict(self)
        data["input_size"] = list(self.input_size)
        data["mean"] = list(self.mean)
        data["std"] = list(self.std)
        return data


def _parse_triple(raw: Optional[str], default: tuple[float, float, float]) -> tuple[float, float, float]:
    """Parse comma-separated 3-float tuple from env var."""
    if not raw:
        return default
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 3:
        return default
    try:
        values = tuple(float(p) for p in parts)
        return (values[0], values[1], values[2])
    except ValueError:
        return default


def _parse_input_size(raw: Optional[Any], default: tuple[int, int]) -> tuple[int, int]:
    """Parse square int or HxW pair into (height, width)."""
    if raw is None:
        return default
    if isinstance(raw, int) and raw > 0:
        return (raw, raw)
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            h, w = int(raw[0]), int(raw[1])
            if h > 0 and w > 0:
                return (h, w)
        except (TypeError, ValueError):
            return default
    if isinstance(raw, str):
        cleaned = raw.lower().replace("x", ",").strip()
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        try:
            if len(parts) == 1:
                v = int(parts[0])
                if v > 0:
                    return (v, v)
            elif len(parts) == 2:
                h, w = int(parts[0]), int(parts[1])
                if h > 0 and w > 0:
                    return (h, w)
        except ValueError:
            return default
    return default


def build_preprocessing_config(
    checkpoint_overrides: Optional[dict[str, Any]] = None,
) -> PreprocessingConfig:
    """Create PreprocessingConfig from checkpoint metadata and environment overrides."""
    overrides = checkpoint_overrides or {}

    size_source = overrides.get("input_size") or os.environ.get("FRACTURE_INPUT_SIZE")
    input_size = _parse_input_size(size_source, DEFAULT_INPUT_SIZE)

    strategy_raw = (
        overrides.get("resize_strategy")
        or os.environ.get("FRACTURE_RESIZE_STRATEGY")
        or DEFAULT_RESIZE_STRATEGY
    )
    resize_strategy = str(strategy_raw).strip().lower()
    if resize_strategy not in {"resize", "center_crop"}:
        resize_strategy = DEFAULT_RESIZE_STRATEGY

    shorter_raw = overrides.get("resize_shorter_side") or os.environ.get(
        "FRACTURE_RESIZE_SHORTER_SIDE"
    )
    resize_shorter_side = DEFAULT_RESIZE_SHORTER_SIDE
    if shorter_raw is not None:
        try:
            val = int(shorter_raw)
            if val >= max(input_size):
                resize_shorter_side = val
        except (TypeError, ValueError):
            pass

    mean_override = overrides.get("mean")
    if isinstance(mean_override, (list, tuple)) and len(mean_override) == 3:
        mean = (float(mean_override[0]), float(mean_override[1]), float(mean_override[2]))
    else:
        mean = _parse_triple(os.environ.get("FRACTURE_NORM_MEAN"), DEFAULT_MEAN)

    std_override = overrides.get("std")
    if isinstance(std_override, (list, tuple)) and len(std_override) == 3:
        std = (float(std_override[0]), float(std_override[1]), float(std_override[2]))
    else:
        std = _parse_triple(os.environ.get("FRACTURE_NORM_STD"), DEFAULT_STD)

    return PreprocessingConfig(
        input_size=input_size,
        resize_strategy=resize_strategy,
        resize_shorter_side=resize_shorter_side,
        mean=mean,
        std=std,
        color_mode="RGB",
    )


def build_inference_transform(config: PreprocessingConfig) -> transforms.Compose:
    """Build deterministic torchvision transform pipeline matching training preprocessing."""
    ops: list[Any] = []
    if config.resize_strategy == "center_crop":
        ops.append(
            transforms.Resize(
                config.resize_shorter_side,
                interpolation=InterpolationMode.BILINEAR,
            )
        )
        ops.append(transforms.CenterCrop(config.input_size))
    else:
        ops.append(
            transforms.Resize(
                config.input_size,
                interpolation=InterpolationMode.BILINEAR,
            )
        )

    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean=config.mean, std=config.std))
    return transforms.Compose(ops)


def preprocess_image(
    image: Image.Image,
    config: PreprocessingConfig,
    transform: Optional[transforms.Compose] = None,
) -> torch.Tensor:
    """Convert PIL Image to normalized CHW float32 tensor."""
    if image.mode != config.color_mode:
        image = image.convert(config.color_mode)
    pipeline = transform or build_inference_transform(config)
    tensor = pipeline(image)
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Preprocessing pipeline did not produce a torch.Tensor.")
    return tensor


def preprocess_batch(
    images: Iterable[Image.Image],
    config: PreprocessingConfig,
    transform: Optional[transforms.Compose] = None,
) -> torch.Tensor:
    """Preprocess multiple PIL images and stack them into an NCHW batch tensor."""
    pipeline = transform or build_inference_transform(config)
    tensors = [preprocess_image(img, config, transform=pipeline) for img in images]
    if not tensors:
        raise ValueError("Cannot build an empty batch tensor.")
    return torch.stack(tensors, dim=0)
