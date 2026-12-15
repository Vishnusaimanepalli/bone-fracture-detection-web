"""Inference service for single and batched bone fracture X-ray classification."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from backend.model_loader import LoadedModelBundle
from backend.preprocessing import (
    PreprocessingConfig,
    build_inference_transform,
    build_preprocessing_config,
    preprocess_batch,
)
from backend.validation import ValidationResult, validate_image_bytes

MEDICAL_DISCLAIMER = (
    "This AI result is for research and educational assistance and is not a medical diagnosis."
)

DISPLAY_LABELS = {
    "fractured": "Fractured",
    "not_fractured": "Not Fractured",
}


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested while no valid model checkpoint is loaded."""

    def __init__(self, bundle: LoadedModelBundle) -> None:
        super().__init__(bundle.message)
        self.bundle = bundle


@dataclass
class UploadedFilePayload:
    """In-memory representation of an uploaded file for validation and inference."""

    filename: str
    content: bytes


def format_display_label(class_name: str) -> str:
    """Map internal class identifier to user-facing prediction label."""
    normalized = class_name.strip().lower()
    if normalized in DISPLAY_LABELS:
        return DISPLAY_LABELS[normalized]
    return class_name.replace("_", " ").title()


class FractureInferenceService:
    """Coordinates validation, deterministic preprocessing, and batched PyTorch inference."""

    def __init__(
        self,
        bundle: LoadedModelBundle,
        preprocessing_config: PreprocessingConfig | None = None,
    ) -> None:
        self.bundle = bundle
        self.preprocessing_config = preprocessing_config or build_preprocessing_config(
            bundle.preprocessing_overrides
        )
        self.transform = build_inference_transform(self.preprocessing_config)

    @property
    def is_ready(self) -> bool:
        """Return True only if a verified PyTorch model is loaded."""
        return bool(self.bundle.loaded and self.bundle.model is not None)

    def ensure_ready(self) -> None:
        """Raise ModelNotLoadedError if the checkpoint is missing or incompatible."""
        if not self.is_ready:
            raise ModelNotLoadedError(self.bundle)

    def _interpret_logits(self, logits: torch.Tensor) -> list[dict[str, Any]]:
        """Convert raw model logits (N, C) into per-sample probabilities and predicted classes."""
        class_0, class_1 = self.bundle.class_names

        if self.bundle.num_outputs == 2:
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            probs = torch.softmax(logits.float(), dim=-1)
            results: list[dict[str, Any]] = []
            for row in probs:
                p0 = float(row[0].item())
                p1 = float(row[1].item())
                pred_idx = 0 if p0 >= p1 else 1
                pred_class = class_0 if pred_idx == 0 else class_1
                confidence = p0 if pred_idx == 0 else p1
                results.append(
                    {
                        "predicted_class": pred_class,
                        "display_label": format_display_label(pred_class),
                        "confidence": round(confidence, 6),
                        "confidence_percent": round(confidence * 100.0, 2),
                        "probabilities": {
                            class_0: round(p0, 6),
                            class_1: round(p1, 6),
                        },
                    }
                )
            return results

        if self.bundle.num_outputs == 1:
            flat_logits = logits.float().view(-1)
            pos_probs = torch.sigmoid(flat_logits)
            pos_class = self.bundle.sigmoid_positive_class
            neg_class = class_0 if pos_class == class_1 else class_1
            results = []
            for p_pos_tensor in pos_probs:
                p_pos = float(p_pos_tensor.item())
                p_neg = 1.0 - p_pos
                if p_pos >= 0.5:
                    pred_class = pos_class
                    confidence = p_pos
                else:
                    pred_class = neg_class
                    confidence = p_neg
                results.append(
                    {
                        "predicted_class": pred_class,
                        "display_label": format_display_label(pred_class),
                        "confidence": round(confidence, 6),
                        "confidence_percent": round(confidence * 100.0, 2),
                        "probabilities": {
                            neg_class: round(p_neg, 6),
                            pos_class: round(p_pos, 6),
                        },
                    }
                )
            return results

        raise ValueError(
            f"Unsupported model output dimension: {self.bundle.num_outputs}."
        )

    def _run_model_batch(self, validations: list[ValidationResult]) -> list[dict[str, Any]]:
        """Run batched forward pass on validated PIL images using torch.inference_mode."""
        self.ensure_ready()
        assert self.bundle.model is not None

        device = torch.device(self.bundle.device)
        images = [v.image for v in validations if v.image is not None]
        if len(images) != len(validations):
            raise ValueError("All items passed to _run_model_batch must hold decoded images.")

        batch_tensor = preprocess_batch(
            images, self.preprocessing_config, transform=self.transform
        ).to(device)

        with torch.inference_mode():
            outputs = self.bundle.model(batch_tensor)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]

        return self._interpret_logits(outputs.detach().cpu())

    def predict_single(self, payload: UploadedFilePayload) -> dict[str, Any]:
        """Validate and classify a single uploaded image."""
        self.ensure_ready()
        results = self.predict_batch([payload])
        return results["results"][0]

    def predict_batch(self, payloads: Sequence[UploadedFilePayload]) -> dict[str, Any]:
        """Validate and classify one or more uploaded images independently."""
        self.ensure_ready()
        started_at = time.perf_counter()

        validations: list[ValidationResult] = [
            validate_image_bytes(item.content, item.filename) for item in payloads
        ]

        valid_indices = [idx for idx, val in enumerate(validations) if val.is_valid]
        predictions_by_idx: dict[int, dict[str, Any]] = {}

        if valid_indices:
            try:
                chunk_size = max(1, int(os.environ.get("FRACTURE_INFERENCE_CHUNK_SIZE", "4")))
            except ValueError:
                chunk_size = 4
            for start in range(0, len(valid_indices), chunk_size):
                chunk_indices = valid_indices[start : start + chunk_size]
                chunk_items = [validations[idx] for idx in chunk_indices]
                try:
                    batch_preds = self._run_model_batch(chunk_items)
                    for idx, pred in zip(chunk_indices, batch_preds):
                        predictions_by_idx[idx] = pred
                except RuntimeError:
                    # Fallback to per-image inference if batch execution hits memory/shape limits.
                    for idx in chunk_indices:
                        try:
                            single_pred = self._run_model_batch([validations[idx]])[0]
                            predictions_by_idx[idx] = single_pred
                        except Exception:
                            validations[idx] = ValidationResult(
                                is_valid=False,
                                filename=validations[idx].filename,
                                safe_name=validations[idx].safe_name,
                                error_code="INFERENCE_ERROR",
                                error_message="Model inference failed for this image.",
                                size_bytes=validations[idx].size_bytes,
                            )

        output_results: list[dict[str, Any]] = []
        succeeded = 0
        failed = 0

        for idx, val in enumerate(validations):
            if val.is_valid and idx in predictions_by_idx:
                pred = predictions_by_idx[idx]
                succeeded += 1
                output_results.append(
                    {
                        "filename": val.filename,
                        "status": "success",
                        "predicted_class": pred["predicted_class"],
                        "display_label": pred["display_label"],
                        "confidence": pred["confidence"],
                        "confidence_percent": pred["confidence_percent"],
                        "probabilities": pred["probabilities"],
                        "image_metadata": {
                            "width": val.width,
                            "height": val.height,
                            "format": val.image_format,
                            "size_bytes": val.size_bytes,
                        },
                        "xray_domain_verified": val.xray_domain_verified,
                        "domain_validation_note": val.domain_validation_note,
                        "disclaimer": MEDICAL_DISCLAIMER,
                        "error": None,
                    }
                )
            else:
                failed += 1
                output_results.append(
                    {
                        "filename": val.filename,
                        "status": "error",
                        "predicted_class": None,
                        "display_label": None,
                        "confidence": None,
                        "confidence_percent": None,
                        "probabilities": None,
                        "image_metadata": None,
                        "xray_domain_verified": False,
                        "domain_validation_note": val.domain_validation_note,
                        "disclaimer": MEDICAL_DISCLAIMER,
                        "error": {
                            "code": val.error_code or "VALIDATION_ERROR",
                            "message": val.error_message or "Image could not be processed.",
                        },
                    }
                )

        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        return {
            "status": "completed",
            "total": len(payloads),
            "succeeded": succeeded,
            "failed": failed,
            "processing_time_ms": elapsed_ms,
            "disclaimer": MEDICAL_DISCLAIMER,
            "model": {
                "architecture": self.bundle.architecture,
                "device": self.bundle.device,
                "output_type": self.bundle.output_type,
            },
            "results": output_results,
        }
