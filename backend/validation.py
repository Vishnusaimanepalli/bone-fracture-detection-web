"""Input validation layer for Bone Fracture Detection uploads.

Validates file presence, extensions, file size limits, and actual image
decodability/integrity via Pillow. Explicitly documents that format validation
does not verify whether an image is clinically an X-ray.
"""

from __future__ import annotations

import io
import logging
import os
import posixpath
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.utils import secure_filename

logger = logging.getLogger("fractureai.validation")

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
DEFAULT_MAX_FILE_SIZE_BYTES = 16 * 1024 * 1024  # 16 MB per file
MIN_IMAGE_DIMENSION = 16
MAX_IMAGE_DIMENSION = 10000

# Guard against decompression bombs while still supporting high-res X-rays.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_DIMENSION * MAX_IMAGE_DIMENSION

NON_XRAY_ERROR_MESSAGE = "Invalid Image — Please upload a valid bone X-ray."

DOMAIN_VALIDATION_LIMITATION = (
    "Image format and non-X-ray content heuristics verified separately from the VGG19 "
    "fracture classifier. Because no dedicated trained X-ray-vs-non-X-ray neural model "
    "is installed, heuristic screening targets color photos, documents, certificates, "
    "screenshots, and blank images, and may not catch every grayscale non-X-ray photograph."
)


@dataclass
class ValidationResult:
    """Structured result from validating a single uploaded file."""

    is_valid: bool
    filename: str
    safe_name: str
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    image: Optional[Image.Image] = None
    width: Optional[int] = None
    height: Optional[int] = None
    image_format: Optional[str] = None
    size_bytes: int = 0
    xray_domain_verified: bool = False
    domain_validation_note: str = DOMAIN_VALIDATION_LIMITATION


def get_max_file_size_bytes() -> int:
    """Return configured per-file upload limit in bytes."""
    raw = os.environ.get("FRACTURE_MAX_FILE_SIZE_MB", "16").strip()
    try:
        mb = float(raw)
        if mb <= 0:
            return DEFAULT_MAX_FILE_SIZE_BYTES
        return int(mb * 1024 * 1024)
    except ValueError:
        return DEFAULT_MAX_FILE_SIZE_BYTES


def sanitize_display_filename(raw_filename: Optional[str]) -> tuple[str, str]:
    """Return (display_filename, safe_basename) without exposing traversal paths."""
    if not raw_filename:
        return "", ""

    normalized = raw_filename.replace("\\", "/").strip()
    base = posixpath.basename(normalized)
    safe_base = secure_filename(base)
    # Preserve folder context cleanly if provided (e.g., folder/img.png) without '..'
    parts = [p for p in normalized.split("/") if p and p not in (".", "..")]
    display_name = "/".join(parts) if parts else safe_base
    if not safe_base:
        safe_base = "uploaded_image"
    return display_name or safe_base, safe_base


def has_allowed_extension(filename: str) -> bool:
    """Check whether filename ends with a supported image extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[-1].lower()
    return ext in ALLOWED_EXTENSIONS


def validate_xray_content(
    rgb_image: Image.Image, filename: str = ""
) -> tuple[bool, Optional[str]]:
    """Screen decoded RGB image content to reject likely non-X-ray images.

    Runs independently of the VGG19 fracture model. Accepts both standard
    dark-background (MONOCHROME2) and inverted bright-background (MONOCHROME1)
    radiographs across rotations, brightness/contrast shifts, and borders.
    Rejects chromatic photographs, text-heavy documents/certificates, UI
    screenshots, and flat/blank images.
    """
    enabled = os.environ.get("FRACTURE_XRAY_CONTENT_CHECK", "true").strip().lower()
    if enabled in {"0", "false", "no"}:
        logger.info("X-ray validation skipped (disabled via env) for '%s'", filename)
        return True, None

    resized = rgb_image.resize((192, 192), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    spread = cmax - cmin
    sat = np.where(cmax > 1e-4, spread / np.maximum(cmax, 1e-4), 0.0)

    # 1. Reject chromatic photos, colorful UI screenshots, and colorful certificates.
    strongly_chromatic_frac = float(np.mean((spread > 0.10) & (sat > 0.18)))
    mean_spread = float(np.mean(spread))
    hue_var = float(np.std(r - g) + np.std(g - b) + np.std(r - b))
    if strongly_chromatic_frac > 0.08 or mean_spread > 0.075 or hue_var > 0.14:
        logger.warning(
            "X-ray validation REJECTED '%s': chromatic_color_content "
            "(chrom=%.3f, mean_spread=%.3f, hue_var=%.3f)",
            filename,
            strongly_chromatic_frac,
            mean_spread,
            hue_var,
        )
        return False, NON_XRAY_ERROR_MESSAGE

    # 2. Reject flat / blank / nearly uniform captures.
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    lum_std = float(np.std(lum))
    p05, p95 = np.percentile(lum, [5, 95])
    dynamic_range = float(p95 - p05)
    if lum_std < 0.032 or dynamic_range < 0.09:
        logger.warning(
            "X-ray validation REJECTED '%s': insufficient_dynamic_range "
            "(std=%.3f, dr=%.3f)",
            filename,
            lum_std,
            dynamic_range,
        )
        return False, NON_XRAY_ERROR_MESSAGE

    # 3. Measure gradient texture and smooth anatomical midtone tissue.
    dx = np.abs(lum[:, 1:] - lum[:, :-1])
    dy = np.abs(lum[1:, :] - lum[:-1, :])
    grad = 0.5 * (dx[:-1, :] + dy[:, :-1])
    grad_pad = np.pad(grad, ((0, 1), (0, 1)))

    sharp08 = float(np.mean(grad > 0.08))
    if sharp08 > 0.065:
        logger.warning(
            "X-ray validation REJECTED '%s': dense_sharp_text_or_graphic_edges "
            "(sharp08=%.4f)",
            filename,
            sharp08,
        )
        return False, NON_XRAY_ERROR_MESSAGE

    # Real radiographs (including inverted polarity and dark/bright exposures) exhibit
    # continuous tissue attenuation gradients rather than flat quantized UI/paper fills.
    smooth_tissue = float(
        np.mean(
            (lum >= 0.14)
            & (lum <= 0.84)
            & (grad_pad > 0.0012)
            & (grad_pad < 0.08)
        )
    )
    hist, _ = np.histogram(lum, bins=64, range=(0.0, 1.0))
    top2_bin = float(np.sort(hist)[-2:].sum() / lum.size)

    if smooth_tissue < 0.06 and (top2_bin > 0.62 or sharp08 > 0.020):
        logger.warning(
            "X-ray validation REJECTED '%s': quantized_document_or_ui_background "
            "(smooth_tissue=%.3f, top2_bin=%.3f, sharp08=%.4f)",
            filename,
            smooth_tissue,
            top2_bin,
            sharp08,
        )
        return False, NON_XRAY_ERROR_MESSAGE

    logger.info(
        "X-ray validation ACCEPTED '%s' "
        "(std=%.3f, smooth_tissue=%.3f, top2_bin=%.3f, sharp08=%.4f)",
        filename,
        lum_std,
        smooth_tissue,
        top2_bin,
        sharp08,
    )
    return True, None


def validate_image_bytes(
    raw_bytes: bytes,
    raw_filename: Optional[str],
    max_file_size_bytes: Optional[int] = None,
) -> ValidationResult:
    """Validate an uploaded image byte payload and decode it into a RGB PIL Image."""
    display_name, safe_name = sanitize_display_filename(raw_filename)
    size_limit = max_file_size_bytes or get_max_file_size_bytes()

    if not display_name:
        return ValidationResult(
            is_valid=False,
            filename="(unnamed file)",
            safe_name="",
            error_code="EMPTY_FILENAME",
            error_message="Uploaded file has an empty or missing filename.",
            size_bytes=len(raw_bytes) if raw_bytes else 0,
        )

    if not has_allowed_extension(display_name):
        return ValidationResult(
            is_valid=False,
            filename=display_name,
            safe_name=safe_name,
            error_code="UNSUPPORTED_FORMAT",
            error_message=(
                "Unsupported file format. Only JPG, JPEG, and PNG images are supported."
            ),
            size_bytes=len(raw_bytes) if raw_bytes else 0,
        )

    if not raw_bytes:
        return ValidationResult(
            is_valid=False,
            filename=display_name,
            safe_name=safe_name,
            error_code="EMPTY_FILE",
            error_message="Uploaded file is empty (0 bytes).",
            size_bytes=0,
        )

    size_bytes = len(raw_bytes)
    if size_bytes > size_limit:
        limit_mb = size_limit / (1024 * 1024)
        return ValidationResult(
            is_valid=False,
            filename=display_name,
            safe_name=safe_name,
            error_code="FILE_TOO_LARGE",
            error_message=(
                f"File exceeds the maximum allowed size of {limit_mb:.1f} MB."
            ),
            size_bytes=size_bytes,
        )

    # First pass: structural header verification.
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_verify:
            detected_format = img_verify.format
            img_verify.verify()
    except Image.DecompressionBombError:
        return ValidationResult(
            is_valid=False,
            filename=display_name,
            safe_name=safe_name,
            error_code="IMAGE_TOO_LARGE",
            error_message="Image pixel dimensions exceed safe processing limits.",
            size_bytes=size_bytes,
        )
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return ValidationResult(
            is_valid=False,
            filename=display_name,
            safe_name=safe_name,
            error_code="CORRUPTED_IMAGE",
            error_message=(
                "Unable to decode image. The file may be corrupted or not a valid JPG/PNG."
            ),
            size_bytes=size_bytes,
        )

    if detected_format not in ALLOWED_PIL_FORMATS:
        return ValidationResult(
            is_valid=False,
            filename=display_name,
            safe_name=safe_name,
            error_code="UNSUPPORTED_IMAGE_CONTENT",
            error_message=(
                f"Detected image content '{detected_format or 'unknown'}' is not supported. "
                "Only valid JPG, JPEG, and PNG files are accepted."
            ),
            size_bytes=size_bytes,
        )

    # Second pass: full pixel decoding and RGB normalization.
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                return ValidationResult(
                    is_valid=False,
                    filename=display_name,
                    safe_name=safe_name,
                    error_code="IMAGE_TOO_SMALL",
                    error_message=(
                        f"Image dimensions ({width}x{height}) are too small. "
                        f"Minimum dimension is {MIN_IMAGE_DIMENSION}px."
                    ),
                    size_bytes=size_bytes,
                )
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                return ValidationResult(
                    is_valid=False,
                    filename=display_name,
                    safe_name=safe_name,
                    error_code="IMAGE_DIMENSIONS_EXCEEDED",
                    error_message=(
                        f"Image dimensions ({width}x{height}) exceed maximum {MAX_IMAGE_DIMENSION}px."
                    ),
                    size_bytes=size_bytes,
                )
            rgb_image = img.convert("RGB")
    except Image.DecompressionBombError:
        return ValidationResult(
            is_valid=False,
            filename=display_name,
            safe_name=safe_name,
            error_code="IMAGE_TOO_LARGE",
            error_message="Image pixel dimensions exceed safe processing limits.",
            size_bytes=size_bytes,
        )
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return ValidationResult(
            is_valid=False,
            filename=display_name,
            safe_name=safe_name,
            error_code="CORRUPTED_IMAGE",
            error_message=(
                "Image pixel data could not be decoded. The file appears truncated or corrupted."
            ),
            size_bytes=size_bytes,
        )

    is_xray_like, xray_err = validate_xray_content(rgb_image, filename=display_name)
    if not is_xray_like:
        return ValidationResult(
            is_valid=False,
            filename=display_name,
            safe_name=safe_name,
            error_code="NON_XRAY_IMAGE",
            error_message=xray_err or NON_XRAY_ERROR_MESSAGE,
            width=width,
            height=height,
            image_format=detected_format,
            size_bytes=size_bytes,
            xray_domain_verified=False,
            domain_validation_note=DOMAIN_VALIDATION_LIMITATION,
        )

    return ValidationResult(
        is_valid=True,
        filename=display_name,
        safe_name=safe_name,
        image=rgb_image,
        width=width,
        height=height,
        image_format=detected_format,
        size_bytes=size_bytes,
        xray_domain_verified=False,
        domain_validation_note=DOMAIN_VALIDATION_LIMITATION,
    )
