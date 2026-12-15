"""Checkpoint inspection and PyTorch VGG19 model loader for FractureAI.

Loads a user-provided .pth checkpoint once at application startup without
substituting pretrained weights or generating fake models when absent.
"""

from __future__ import annotations

import gc
import logging
import os
import shutil
import tempfile
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torchvision import models

logger = logging.getLogger("fractureai.model_loader")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT_REL_PATH = os.path.join("models", "fracture_model.pth")
DEFAULT_CLASS_NAMES = ("fractured", "not_fractured")
GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


@dataclass
class LoadedModelBundle:
    """Represents the active model loading state and verified metadata."""

    loaded: bool
    status: str  # "loaded", "missing_checkpoint", "incompatible_checkpoint", "load_error"
    message: str
    checkpoint_path: str
    device: str
    model: Optional[nn.Module] = None
    architecture: str = "VGG19 (checkpoint not loaded)"
    checkpoint_format: str = "none"
    output_type: str = "unknown"  # "two_logit_softmax", "one_logit_sigmoid", "unknown"
    num_outputs: Optional[int] = None
    class_names: tuple[str, str] = DEFAULT_CLASS_NAMES
    sigmoid_positive_class: str = "not_fractured"
    classifier_summary: list[str] = field(default_factory=list)
    preprocessing_overrides: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        """Return safe, JSON-serializable metadata for API and UI rendering."""
        return {
            "loaded": self.loaded,
            "status": self.status,
            "message": self.message,
            "checkpoint_path": self.checkpoint_path,
            "device": self.device,
            "architecture": self.architecture,
            "checkpoint_format": self.checkpoint_format,
            "output_type": self.output_type,
            "num_outputs": self.num_outputs,
            "class_names": list(self.class_names),
            "sigmoid_positive_class": (
                self.sigmoid_positive_class
                if self.output_type == "one_logit_sigmoid"
                else None
            ),
            "classifier_summary": list(self.classifier_summary),
            "details": dict(self.details),
        }


def resolve_checkpoint_path(explicit_path: Optional[str] = None) -> Path:
    """Resolve checkpoint path from argument, FRACTURE_MODEL_PATH env var, or default."""
    raw = explicit_path or os.environ.get("FRACTURE_MODEL_PATH") or DEFAULT_CHECKPOINT_REL_PATH
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    return candidate


def resolve_device(explicit_device: Optional[str] = None) -> torch.device:
    """Select CUDA if available (unless overridden), otherwise CPU."""
    if explicit_device:
        return torch.device(explicit_device)
    env_dev = os.environ.get("FRACTURE_DEVICE", "").strip().lower()
    if env_dev in {"cpu", "cuda"}:
        if env_dev == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(env_dev)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _parse_class_names(metadata: dict[str, Any]) -> tuple[str, str]:
    """Resolve binary class ordering from checkpoint metadata or environment."""
    class_to_idx = metadata.get("class_to_idx")
    if isinstance(class_to_idx, dict) and len(class_to_idx) == 2:
        try:
            ordered = sorted(class_to_idx.items(), key=lambda kv: int(kv[1]))
            return (str(ordered[0][0]), str(ordered[1][0]))
        except (TypeError, ValueError):
            pass

    for key in ("class_names", "classes"):
        raw_classes = metadata.get(key)
        if isinstance(raw_classes, (list, tuple)) and len(raw_classes) == 2:
            return (str(raw_classes[0]), str(raw_classes[1]))

    env_classes = os.environ.get("FRACTURE_CLASS_NAMES", "").strip()
    if env_classes:
        parts = [p.strip() for p in env_classes.split(",") if p.strip()]
        if len(parts) == 2:
            return (parts[0], parts[1])

    return DEFAULT_CLASS_NAMES


def _resolve_sigmoid_positive_class(
    class_names: tuple[str, str], metadata: dict[str, Any]
) -> str:
    """Determine which class corresponds to positive logit in 1-output models."""
    meta_pos = metadata.get("positive_class")
    if isinstance(meta_pos, str) and meta_pos in class_names:
        return meta_pos

    env_pos = os.environ.get("FRACTURE_SIGMOID_POSITIVE_CLASS", "").strip()
    if env_pos in class_names:
        return env_pos

    return class_names[1]


def _extract_preprocessing_overrides(metadata: dict[str, Any]) -> dict[str, Any]:
    """Extract optional preprocessing metadata if stored inside a checkpoint dict."""
    overrides: dict[str, Any] = {}
    for key in ("input_size", "img_size", "image_size"):
        if key in metadata and metadata[key] is not None:
            overrides["input_size"] = metadata[key]
            break
    if "resize_strategy" in metadata and metadata["resize_strategy"]:
        overrides["resize_strategy"] = metadata["resize_strategy"]
    if "resize_shorter_side" in metadata and metadata["resize_shorter_side"]:
        overrides["resize_shorter_side"] = metadata["resize_shorter_side"]
    if "mean" in metadata and metadata["mean"] is not None:
        overrides["mean"] = metadata["mean"]
    if "std" in metadata and metadata["std"] is not None:
        overrides["std"] = metadata["std"]
    return overrides


def _strip_common_prefixes(state_dict: dict[str, Any]) -> OrderedDict[str, torch.Tensor]:
    """Normalize DataParallel/wrapper prefixes when consistent across state_dict keys."""
    cleaned: OrderedDict[str, torch.Tensor] = OrderedDict()
    keys = list(state_dict.keys())
    if not keys:
        return cleaned

    prefixes = ("module.", "model.", "backbone.", "net.")
    active_prefix = ""
    for prefix in prefixes:
        if all(k.startswith(prefix) for k in keys):
            active_prefix = prefix
            break

    for k, v in state_dict.items():
        new_key = k[len(active_prefix):] if active_prefix else k
        if isinstance(v, torch.Tensor):
            cleaned[new_key] = v
    return cleaned


def _inspect_and_build_vgg19_from_state_dict(
    raw_state_dict: dict[str, Any],
) -> tuple[nn.Module, str, list[str], int]:
    """Inspect a VGG19 state_dict and reconstruct its exact module structure."""
    state_dict = _strip_common_prefixes(raw_state_dict)
    if not state_dict:
        raise ValueError("Checkpoint state_dict contains no tensor parameters.")

    feature_keys = [k for k in state_dict if k.startswith("features.")]
    classifier_keys = [k for k in state_dict if k.startswith("classifier.")]

    if not feature_keys or not classifier_keys:
        raise ValueError(
            "Checkpoint state_dict does not match torchvision VGG19 structure "
            "(expected 'features.*' and 'classifier.*' keys)."
        )

    # Detect whether BatchNorm2d layers are present in features (vgg19_bn vs vgg19).
    uses_batchnorm = any("running_mean" in k for k in feature_keys)
    base_model = models.vgg19_bn(weights=None) if uses_batchnorm else models.vgg19(weights=None)
    arch_name = "VGG19 with BatchNorm (vgg19_bn)" if uses_batchnorm else "VGG19 (vgg19)"

    expected_feature_keys = {f"features.{k}" for k in base_model.features.state_dict().keys()}
    actual_feature_keys = set(feature_keys)
    if expected_feature_keys != actual_feature_keys:
        missing = sorted(expected_feature_keys - actual_feature_keys)[:5]
        unexpected = sorted(actual_feature_keys - expected_feature_keys)[:5]
        raise ValueError(
            f"Feature extractor keys do not match {arch_name}. "
            f"Missing sample: {missing}; unexpected sample: {unexpected}."
        )

    # Parse classifier layer indices and reconstruct exact nn.Sequential layout.
    layer_params: dict[int, dict[str, torch.Tensor]] = {}
    for key in classifier_keys:
        parts = key.split(".")
        if len(parts) != 3 or not parts[1].isdigit():
            raise ValueError(
                f"Unsupported classifier key format '{key}'. Expected 'classifier.<index>.<param>'."
            )
        idx = int(parts[1])
        param_name = parts[2]
        layer_params.setdefault(idx, {})[param_name] = state_dict[key]

    max_idx = max(layer_params.keys())
    min_idx = min(layer_params.keys())
    first_layer = layer_params[min_idx]
    if "weight" not in first_layer or first_layer["weight"].ndim != 2:
        raise ValueError(
            f"Expected first parameterized classifier layer at index {min_idx} to be nn.Linear."
        )

    first_in_features = int(first_layer["weight"].shape[1])
    if first_in_features == 25088:
        base_model.avgpool = nn.AdaptiveAvgPool2d((7, 7))
    elif first_in_features == 512:
        base_model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    else:
        raise ValueError(
            f"Unexpected classifier input dimension {first_in_features}. "
            "Expected 25088 (7x7 avgpool) or 512 (1x1 avgpool) from VGG19 features."
        )

    classifier_modules: list[nn.Module] = []
    classifier_summary: list[str] = []
    linear_out_features: Optional[int] = None

    # Fast-path: standard torchvision VGG19 classifier with modified final layer (classifier[6]).
    is_standard_vgg_head = (
        set(layer_params.keys()) == {0, 3, 6}
        and "weight" in layer_params[0]
        and "weight" in layer_params[3]
        and "weight" in layer_params[6]
        and tuple(layer_params[0]["weight"].shape) == (4096, 25088)
        and tuple(layer_params[3]["weight"].shape) == (4096, 4096)
        and layer_params[6]["weight"].ndim == 2
        and int(layer_params[6]["weight"].shape[1]) == 4096
    )

    if is_standard_vgg_head:
        out_f = int(layer_params[6]["weight"].shape[0])
        if out_f not in (1, 2):
            raise ValueError(
                f"Final classifier Linear layer has out_features={out_f}; "
                "binary bone fracture classification requires 1 (sigmoid) or 2 (softmax) outputs."
            )
        has_bias_6 = "bias" in layer_params[6]
        base_model.classifier[6] = nn.Linear(4096, out_f, bias=has_bias_6)
        linear_out_features = out_f
        classifier_summary = [
            "[0] Linear(in_features=25088, out_features=4096, bias=True)",
            "[1] ReLU(inplace=True)",
            "[2] Dropout(p=0.5)",
            "[3] Linear(in_features=4096, out_features=4096, bias=True)",
            "[4] ReLU(inplace=True)",
            "[5] Dropout(p=0.5)",
            f"[6] Linear(in_features=4096, out_features={out_f}, bias={has_bias_6})",
        ]
    else:
        placed_relu_in_gap = False
        for idx in range(max_idx + 1):
            params = layer_params.get(idx)
            if params is None:
                # Reconstruct stateless activation/dropout slots between Linear layers.
                if not placed_relu_in_gap and idx > min_idx:
                    classifier_modules.append(nn.ReLU(inplace=True))
                    classifier_summary.append(f"[{idx}] ReLU(inplace=True)")
                    placed_relu_in_gap = True
                else:
                    classifier_modules.append(nn.Dropout(p=0.5))
                    classifier_summary.append(f"[{idx}] Dropout(p=0.5)")
                continue

            placed_relu_in_gap = False
            weight = params.get("weight")
            if weight is None:
                raise ValueError(f"Classifier layer {idx} is missing 'weight' tensor.")

            if "running_mean" in params:
                num_features = int(weight.shape[0])
                bn = nn.BatchNorm1d(num_features)
                classifier_modules.append(bn)
                classifier_summary.append(f"[{idx}] BatchNorm1d({num_features})")
            elif weight.ndim == 2:
                out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
                has_bias = "bias" in params
                linear = nn.Linear(in_f, out_f, bias=has_bias)
                classifier_modules.append(linear)
                classifier_summary.append(
                    f"[{idx}] Linear(in_features={in_f}, out_features={out_f}, bias={has_bias})"
                )
                linear_out_features = out_f
            else:
                raise ValueError(
                    f"Unsupported parameterized classifier layer at index {idx} with weight shape {tuple(weight.shape)}."
                )

        if linear_out_features not in (1, 2):
            raise ValueError(
                f"Final classifier Linear layer has out_features={linear_out_features}; "
                "binary bone fracture classification requires 1 (sigmoid) or 2 (softmax) outputs."
            )

        base_model.classifier = nn.Sequential(*classifier_modules)

    # Strict load with assign=True avoids duplicating 532MB parameter buffers in RAM.
    try:
        base_model.load_state_dict(state_dict, strict=True, assign=True)
    except TypeError:
        base_model.load_state_dict(state_dict, strict=True)
    return base_model, arch_name, classifier_summary, linear_out_features


def _inspect_serialized_module(model: nn.Module) -> tuple[str, list[str], int]:
    """Inspect a full serialized nn.Module checkpoint for binary output shape."""
    summary: list[str] = []
    last_linear: Optional[nn.Linear] = None

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_linear = module
            summary.append(
                f"{name}: Linear(in_features={module.in_features}, "
                f"out_features={module.out_features}, bias={module.bias is not None})"
            )
        elif isinstance(module, nn.BatchNorm1d):
            summary.append(f"{name}: BatchNorm1d({module.num_features})")

    if last_linear is None:
        raise ValueError("Serialized model contains no nn.Linear classification layer.")

    if last_linear.out_features not in (1, 2):
        raise ValueError(
            f"Serialized model final Linear layer has out_features={last_linear.out_features}; "
            "expected 1 or 2 outputs for binary classification."
        )

    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    arch_name = "Serialized VGG19_BN" if has_bn else "Serialized VGG19 / Custom Module"
    return arch_name, summary, int(last_linear.out_features)


def _is_git_lfs_pointer(path: Path) -> bool:
    """Return True if path is an un-fetched Git LFS pointer file instead of binary weights."""
    try:
        if not path.is_file() or path.stat().st_size > 4096:
            return False
        with path.open("rb") as fh:
            header = fh.read(len(GIT_LFS_POINTER_PREFIX))
        return header.startswith(GIT_LFS_POINTER_PREFIX)
    except OSError:
        return False


def _download_checkpoint_if_configured(target_path: Path) -> Optional[str]:
    """Download checkpoint from FRACTURE_MODEL_URL if set. Returns error message on failure."""
    url = os.environ.get("FRACTURE_MODEL_URL", "").strip()
    if not url:
        return None

    target_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading model checkpoint from FRACTURE_MODEL_URL to %s", target_path)
    tmp_path: Optional[Path] = None
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "BoneFractureDetection-ModelBootstrap/1.0"},
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix="fracture_ckpt_", suffix=".tmp", dir=str(target_path.parent)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)

        with urllib.request.urlopen(req, timeout=300) as resp, tmp_path.open("wb") as out:
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in content_type:
                return (
                    "FRACTURE_MODEL_URL returned HTML instead of a binary .pth file. "
                    "Use a direct download URL."
                )
            shutil.copyfileobj(resp, out, length=1024 * 1024)

        if tmp_path.stat().st_size < 1024 or _is_git_lfs_pointer(tmp_path):
            return "Downloaded checkpoint from FRACTURE_MODEL_URL is invalid or too small."

        tmp_path.replace(target_path)
        logger.info("Successfully downloaded checkpoint (%d bytes)", target_path.stat().st_size)
        return None
    except Exception as exc:
        return f"Failed to download checkpoint from FRACTURE_MODEL_URL: {exc}"
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _safe_torch_load(checkpoint_path: Path, device: torch.device) -> Any:
    """Load checkpoint using weights_only=True first, falling back for trusted full checkpoints."""
    try:
        return torch.load(
            checkpoint_path, map_location=device, weights_only=True, mmap=True
        )
    except TypeError:
        return torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception as weights_only_err:
        allow_full = os.environ.get("FRACTURE_TRUST_CHECKPOINT", "true").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if not allow_full:
            raise RuntimeError(
                "Checkpoint could not be loaded with weights_only=True and "
                "FRACTURE_TRUST_CHECKPOINT is disabled."
            ) from weights_only_err
        return torch.load(checkpoint_path, map_location=device, weights_only=False)


def load_fracture_model(
    checkpoint_path: Optional[str] = None,
    device_override: Optional[str] = None,
) -> LoadedModelBundle:
    """Inspect and load the VGG19 bone fracture checkpoint if present."""
    resolved_path = resolve_checkpoint_path(checkpoint_path)
    device = resolve_device(device_override)
    if device.type == "cpu":
        raw_threads = os.environ.get("TORCH_NUM_THREADS", "2").strip()
        try:
            num_threads = max(1, int(raw_threads))
            torch.set_num_threads(num_threads)
        except ValueError:
            pass
    default_classes = _parse_class_names({})

    if (not resolved_path.exists() or _is_git_lfs_pointer(resolved_path)) and os.environ.get(
        "FRACTURE_MODEL_URL", ""
    ).strip():
        dl_err = _download_checkpoint_if_configured(resolved_path)
        if dl_err:
            return LoadedModelBundle(
                loaded=False,
                status="load_error",
                message=dl_err,
                checkpoint_path=str(resolved_path),
                device=str(device),
                class_names=default_classes,
                sigmoid_positive_class=_resolve_sigmoid_positive_class(default_classes, {}),
            )

    if not resolved_path.exists():
        return LoadedModelBundle(
            loaded=False,
            status="missing_checkpoint",
            message=(
                f"Model checkpoint not found at '{resolved_path}'. "
                "Place your trained PyTorch VGG19 checkpoint at models/fracture_model.pth "
                "and restart the Flask application."
            ),
            checkpoint_path=str(resolved_path),
            device=str(device),
            class_names=default_classes,
            sigmoid_positive_class=_resolve_sigmoid_positive_class(default_classes, {}),
            details={"expected_file": str(resolved_path)},
        )

    if _is_git_lfs_pointer(resolved_path):
        return LoadedModelBundle(
            loaded=False,
            status="load_error",
            message=(
                f"Checkpoint at '{resolved_path}' is an unresolved Git LFS pointer file. "
                "Pull Git LFS objects or set FRACTURE_MODEL_URL to a direct download link."
            ),
            checkpoint_path=str(resolved_path),
            device=str(device),
            class_names=default_classes,
            sigmoid_positive_class=_resolve_sigmoid_positive_class(default_classes, {}),
        )

    if not resolved_path.is_file():
        return LoadedModelBundle(
            loaded=False,
            status="load_error",
            message=f"Checkpoint path '{resolved_path}' exists but is not a file.",
            checkpoint_path=str(resolved_path),
            device=str(device),
            class_names=default_classes,
            sigmoid_positive_class=_resolve_sigmoid_positive_class(default_classes, {}),
        )

    try:
        raw_obj = _safe_torch_load(resolved_path, device)
    except Exception as exc:
        return LoadedModelBundle(
            loaded=False,
            status="load_error",
            message=f"Failed to deserialize checkpoint file: {exc}",
            checkpoint_path=str(resolved_path),
            device=str(device),
            class_names=default_classes,
            sigmoid_positive_class=_resolve_sigmoid_positive_class(default_classes, {}),
        )

    metadata: dict[str, Any] = {}
    checkpoint_format = "unknown"
    model: Optional[nn.Module] = None

    try:
        if isinstance(raw_obj, nn.Module):
            checkpoint_format = "serialized_model"
            model = raw_obj
            arch_name, classifier_summary, num_outputs = _inspect_serialized_module(model)
        elif isinstance(raw_obj, dict):
            # Distinguish between checkpoint dict wrapper and raw state_dict.
            state_dict_candidate = None
            for candidate_key in ("model_state_dict", "state_dict", "model", "net", "weights"):
                if candidate_key in raw_obj:
                    val = raw_obj[candidate_key]
                    if isinstance(val, nn.Module):
                        checkpoint_format = "checkpoint_dict (serialized_model)"
                        model = val
                        arch_name, classifier_summary, num_outputs = _inspect_serialized_module(model)
                        metadata = {k: v for k, v in raw_obj.items() if k != candidate_key}
                        break
                    if isinstance(val, dict):
                        checkpoint_format = "checkpoint_dict"
                        state_dict_candidate = val
                        metadata = {k: v for k, v in raw_obj.items() if k != candidate_key}
                        break

            if model is None:
                if state_dict_candidate is None:
                    # Treat as raw state_dict if tensor entries exist.
                    if all(isinstance(v, torch.Tensor) for v in raw_obj.values()):
                        checkpoint_format = "state_dict"
                        state_dict_candidate = raw_obj
                    else:
                        raise ValueError(
                            "Checkpoint dictionary does not contain a recognized 'state_dict' "
                            "or 'model_state_dict' key."
                        )

                model, arch_name, classifier_summary, num_outputs = (
                    _inspect_and_build_vgg19_from_state_dict(state_dict_candidate)
                )
        else:
            raise ValueError(
                f"Unsupported checkpoint object type '{type(raw_obj).__name__}'. "
                "Expected a PyTorch state_dict, checkpoint dict, or nn.Module."
            )
    except Exception as exc:
        return LoadedModelBundle(
            loaded=False,
            status="incompatible_checkpoint",
            message=f"Checkpoint inspection failed: {exc}",
            checkpoint_path=str(resolved_path),
            device=str(device),
            checkpoint_format=checkpoint_format,
            class_names=default_classes,
            sigmoid_positive_class=_resolve_sigmoid_positive_class(default_classes, metadata),
        )

    model = model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    # Free temporary deserialized references to reduce startup peak RSS on CPU containers.
    del raw_obj
    gc.collect()

    class_names = _parse_class_names(metadata)
    sigmoid_positive_class = _resolve_sigmoid_positive_class(class_names, metadata)
    output_type = "two_logit_softmax" if num_outputs == 2 else "one_logit_sigmoid"
    preprocessing_overrides = _extract_preprocessing_overrides(metadata)

    total_params = sum(p.numel() for p in model.parameters())
    file_size_mb = round(resolved_path.stat().st_size / (1024 * 1024), 2)

    return LoadedModelBundle(
        loaded=True,
        status="loaded",
        message="Trained VGG19 bone fracture checkpoint loaded and verified.",
        checkpoint_path=str(resolved_path),
        device=str(device),
        model=model,
        architecture=arch_name,
        checkpoint_format=checkpoint_format,
        output_type=output_type,
        num_outputs=num_outputs,
        class_names=class_names,
        sigmoid_positive_class=sigmoid_positive_class,
        classifier_summary=classifier_summary,
        preprocessing_overrides=preprocessing_overrides,
        details={
            "total_parameters": total_params,
            "checkpoint_size_mb": file_size_mb,
            "metadata_keys": sorted(str(k) for k in metadata.keys()),
        },
    )
