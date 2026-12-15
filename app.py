"""FractureAI Flask web application entry point."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import RequestEntityTooLarge

from backend.database import PredictionHistoryStore
from backend.inference import (
    MEDICAL_DISCLAIMER,
    FractureInferenceService,
    ModelNotLoadedError,
    UploadedFilePayload,
)
from backend.model_loader import (
    LoadedModelBundle,
    load_fracture_model,
    resolve_checkpoint_path,
    resolve_device,
)
from backend.validation import get_max_file_size_bytes

logging.basicConfig(
    level=os.environ.get("FRACTURE_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("fractureai")

DEFAULT_MAX_BATCH_FILES = 200
DEFAULT_MAX_CONTENT_MB = 256


def _get_max_batch_files() -> int:
    raw = os.environ.get("FRACTURE_MAX_BATCH_FILES", str(DEFAULT_MAX_BATCH_FILES)).strip()
    try:
        val = int(raw)
        return val if val > 0 else DEFAULT_MAX_BATCH_FILES
    except ValueError:
        return DEFAULT_MAX_BATCH_FILES


def _get_max_content_length() -> int:
    raw = os.environ.get("FRACTURE_MAX_BATCH_SIZE_MB", str(DEFAULT_MAX_CONTENT_MB)).strip()
    try:
        mb = float(raw)
        return int((mb if mb > 0 else DEFAULT_MAX_CONTENT_MB) * 1024 * 1024)
    except ValueError:
        return DEFAULT_MAX_CONTENT_MB * 1024 * 1024


def _extract_uploaded_files() -> list[FileStorage]:
    """Collect uploaded FileStorage items from common form field names."""
    collected: list[FileStorage] = []
    for field_name in ("images", "files", "image", "file"):
        if field_name in request.files:
            for item in request.files.getlist(field_name):
                if item and (item.filename is not None):
                    collected.append(item)
    # Fallback: include any other file field if caller used custom key.
    if not collected and request.files:
        for key in request.files:
            for item in request.files.getlist(key):
                if item and (item.filename is not None):
                    collected.append(item)
    return collected


def _to_payloads(files: list[FileStorage]) -> list[UploadedFilePayload]:
    """Read uploaded file bytes into memory without writing files to disk."""
    relative_paths = request.form.getlist("paths")
    use_paths = len(relative_paths) == len(files)
    payloads: list[UploadedFilePayload] = []
    for idx, storage in enumerate(files):
        content = storage.read()
        raw_name = (
            relative_paths[idx].strip()
            if use_paths and relative_paths[idx].strip()
            else (storage.filename or "")
        )
        payloads.append(
            UploadedFilePayload(
                filename=raw_name,
                content=content,
            )
        )
    return payloads


def create_app(
    checkpoint_path: Optional[str] = None,
    device: Optional[str] = None,
) -> Flask:
    """Create and configure the FractureAI Flask application."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = _get_max_content_length()
    app.config["JSON_SORT_KEYS"] = False

    CORS(app, resources={r"/api/*": {"origins": os.environ.get("FRACTURE_CORS_ORIGINS", "*")}})

    # Load model checkpoint and optional MongoDB Atlas store once at startup.
    history_store = PredictionHistoryStore()
    app.extensions["fracture_history_store"] = history_store

    async_load = (
        checkpoint_path is None
        and os.environ.get("FRACTURE_ASYNC_MODEL_LOAD", "false").strip().lower()
        in {"1", "true", "yes"}
    )

    def _log_bundle(loaded_bundle: LoadedModelBundle) -> None:
        if loaded_bundle.loaded:
            logger.info(
                "Model loaded successfully (%s, %s) on device %s from %s",
                loaded_bundle.architecture,
                loaded_bundle.output_type,
                loaded_bundle.device,
                loaded_bundle.checkpoint_path,
            )
        else:
            logger.warning(
                "Model not loaded [%s]: %s",
                loaded_bundle.status,
                loaded_bundle.message,
            )

    if async_load:
        loading_bundle = LoadedModelBundle(
            loaded=False,
            status="loading",
            message="Model checkpoint is loading into memory. Please retry in a few seconds.",
            checkpoint_path=str(resolve_checkpoint_path(checkpoint_path)),
            device=str(resolve_device(device)),
        )
        app.extensions["fracture_model_bundle"] = loading_bundle
        app.extensions["fracture_inference_service"] = FractureInferenceService(loading_bundle)

        def _background_load() -> None:
            loaded_bundle = load_fracture_model(
                checkpoint_path=checkpoint_path, device_override=device
            )
            app.extensions["fracture_model_bundle"] = loaded_bundle
            app.extensions["fracture_inference_service"] = FractureInferenceService(loaded_bundle)
            _log_bundle(loaded_bundle)

        threading.Thread(target=_background_load, daemon=True).start()
        logger.info("Started asynchronous model initialization thread.")
    else:
        bundle = load_fracture_model(checkpoint_path=checkpoint_path, device_override=device)
        service = FractureInferenceService(bundle)
        app.extensions["fracture_model_bundle"] = bundle
        app.extensions["fracture_inference_service"] = service
        _log_bundle(bundle)

    def _service() -> FractureInferenceService:
        return app.extensions["fracture_inference_service"]

    def _history_store() -> PredictionHistoryStore:
        return app.extensions["fracture_history_store"]

    def _model_unavailable_response(err: ModelNotLoadedError) -> tuple[Any, int]:
        return (
            jsonify(
                {
                    "status": "error",
                    "code": "MODEL_NOT_LOADED",
                    "model_status": err.bundle.status,
                    "message": err.bundle.message,
                    "checkpoint_path": err.bundle.checkpoint_path,
                    "disclaimer": MEDICAL_DISCLAIMER,
                }
            ),
            503,
        )

    # ------------------------------------------------------------------
    # Page routes
    # ------------------------------------------------------------------
    @app.get("/")
    def home_page():
        svc = _service()
        return render_template(
            "index.html",
            active_page="home",
            model_info=svc.bundle.to_public_dict(),
        )

    @app.get("/analyze")
    def analyze_page():
        svc = _service()
        return render_template(
            "analyze.html",
            active_page="analyze",
            model_info=svc.bundle.to_public_dict(),
            preprocessing=svc.preprocessing_config.to_dict(),
            max_file_size_mb=round(get_max_file_size_bytes() / (1024 * 1024), 1),
            max_batch_files=_get_max_batch_files(),
            history_backend=_history_store().backend_name,
            disclaimer=MEDICAL_DISCLAIMER,
        )

    @app.get("/model-information")
    def model_info_page():
        svc = _service()
        return render_template(
            "model_info.html",
            active_page="model_info",
            model_info=svc.bundle.to_public_dict(),
            preprocessing=svc.preprocessing_config.to_dict(),
            disclaimer=MEDICAL_DISCLAIMER,
        )

    @app.get("/history")
    def history_page():
        svc = _service()
        return render_template(
            "history.html",
            active_page="history",
            model_info=svc.bundle.to_public_dict(),
            history_backend=_history_store().backend_name,
            disclaimer=MEDICAL_DISCLAIMER,
        )

    @app.get("/about")
    def about_page():
        svc = _service()
        return render_template(
            "about.html",
            active_page="about",
            model_info=svc.bundle.to_public_dict(),
            disclaimer=MEDICAL_DISCLAIMER,
        )

    # ------------------------------------------------------------------
    # API routes
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def api_health():
        svc = _service()
        bundle_info = svc.bundle.to_public_dict()
        return (
            jsonify(
                {
                    "app_status": "ok",
                    "model_loaded": svc.is_ready,
                    "model_status": bundle_info["status"],
                    "message": bundle_info["message"],
                    "checkpoint_path": bundle_info["checkpoint_path"],
                    "device": bundle_info["device"],
                    "architecture": bundle_info["architecture"],
                    "checkpoint_format": bundle_info["checkpoint_format"],
                    "output_type": bundle_info["output_type"],
                    "class_names": bundle_info["class_names"],
                    "preprocessing": svc.preprocessing_config.to_dict(),
                    "limits": {
                        "max_file_size_mb": round(get_max_file_size_bytes() / (1024 * 1024), 1),
                        "max_batch_files": _get_max_batch_files(),
                        "max_request_mb": round(_get_max_content_length() / (1024 * 1024), 1),
                    },
                    "database": _history_store().status_dict(),
                    "disclaimer": MEDICAL_DISCLAIMER,
                }
            ),
            200,
        )

    @app.post("/api/predict")
    def api_predict_single():
        svc = _service()
        try:
            svc.ensure_ready()
        except ModelNotLoadedError as err:
            return _model_unavailable_response(err)

        files = _extract_uploaded_files()
        if not files or (len(files) == 1 and not files[0].filename and not files[0].content_length):
            # Check raw stream length as well in case content_length header is omitted.
            if not files:
                return (
                    jsonify(
                        {
                            "status": "error",
                            "code": "NO_FILE_UPLOADED",
                            "message": "No image file was provided in the request.",
                            "disclaimer": MEDICAL_DISCLAIMER,
                        }
                    ),
                    400,
                )

        if len(files) > 1:
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "MULTIPLE_FILES_NOT_ALLOWED",
                        "message": "Use /api/predict/batch to analyze multiple images.",
                        "disclaimer": MEDICAL_DISCLAIMER,
                    }
                ),
                400,
            )

        payloads = _to_payloads(files)
        try:
            result = svc.predict_single(payloads[0])
        except ModelNotLoadedError as err:
            return _model_unavailable_response(err)
        except Exception:
            logger.exception("Unexpected error during single prediction.")
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "INTERNAL_INFERENCE_ERROR",
                        "message": "An unexpected error occurred while processing the image.",
                        "disclaimer": MEDICAL_DISCLAIMER,
                    }
                ),
                500,
            )

        if result.get("status") == "success":
            _history_store().save_predictions([result])

        status_code = 200 if result["status"] == "success" else 422
        return jsonify(result), status_code

    @app.post("/api/predict/batch")
    def api_predict_batch():
        svc = _service()
        try:
            svc.ensure_ready()
        except ModelNotLoadedError as err:
            return _model_unavailable_response(err)

        files = _extract_uploaded_files()
        if not files:
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "NO_FILES_UPLOADED",
                        "message": "No image files were provided for batch analysis.",
                        "disclaimer": MEDICAL_DISCLAIMER,
                    }
                ),
                400,
            )

        max_files = _get_max_batch_files()
        if len(files) > max_files:
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "BATCH_LIMIT_EXCEEDED",
                        "message": f"Batch exceeds maximum allowed {max_files} files per request.",
                        "disclaimer": MEDICAL_DISCLAIMER,
                    }
                ),
                400,
            )

        payloads = _to_payloads(files)
        try:
            batch_response = svc.predict_batch(payloads)
        except ModelNotLoadedError as err:
            return _model_unavailable_response(err)
        except Exception:
            logger.exception("Unexpected error during batch prediction.")
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "INTERNAL_INFERENCE_ERROR",
                        "message": "An unexpected error occurred during batch inference.",
                        "disclaimer": MEDICAL_DISCLAIMER,
                    }
                ),
                500,
            )

        _history_store().save_predictions(batch_response.get("results", []))
        return jsonify(batch_response), 200

    @app.get("/api/history")
    def api_get_history():
        store = _history_store()
        return (
            jsonify(
                {
                    "status": "ok",
                    "backend": store.backend_name,
                    "records": store.list_predictions(),
                }
            ),
            200,
        )

    @app.delete("/api/history/<record_id>")
    def api_delete_history_item(record_id: str):
        store = _history_store()
        if not store.connected:
            return jsonify({"status": "ok", "backend": "local_storage", "deleted": False}), 200
        deleted = store.delete_prediction(record_id)
        if not deleted:
            return jsonify({"status": "error", "message": "Record not found."}), 404
        return jsonify({"status": "ok", "backend": "mongodb", "deleted": True}), 200

    @app.delete("/api/history")
    def api_clear_history():
        store = _history_store()
        if not store.connected:
            return jsonify({"status": "ok", "backend": "local_storage", "deleted_count": 0}), 200
        deleted_count = store.clear_predictions()
        return jsonify({"status": "ok", "backend": "mongodb", "deleted_count": deleted_count}), 200

    # ------------------------------------------------------------------
    # Error handlers (never leak internal stack traces)
    # ------------------------------------------------------------------
    @app.errorhandler(RequestEntityTooLarge)
    def handle_request_too_large(_err: RequestEntityTooLarge):
        max_mb = round(_get_max_content_length() / (1024 * 1024), 1)
        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "PAYLOAD_TOO_LARGE",
                        "message": f"Total upload size exceeds the {max_mb} MB request limit.",
                        "disclaimer": MEDICAL_DISCLAIMER,
                    }
                ),
                413,
            )
        return f"Upload exceeds {max_mb} MB limit.", 413

    @app.errorhandler(404)
    def handle_not_found(_err: Any):
        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "NOT_FOUND",
                        "message": "Requested API endpoint does not exist.",
                    }
                ),
                404,
            )
        return (
            render_template(
                "index.html",
                active_page="home",
                model_info=_service().bundle.to_public_dict(),
            ),
            404,
        )

    @app.errorhandler(500)
    def handle_internal_error(_err: Any):
        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "INTERNAL_SERVER_ERROR",
                        "message": "An internal server error occurred.",
                    }
                ),
                500,
            )
        return "An internal server error occurred.", 500

    return app


app = create_app()

if __name__ == "__main__":
    default_host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    host = os.environ.get("FLASK_HOST", default_host)
    port = int(os.environ.get("PORT") or os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").strip().lower() in {"1", "true", "yes"}
    app.run(host=host, port=port, debug=debug)
