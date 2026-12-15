"""MongoDB Atlas persistence layer for prediction history.

Uses MONGODB_URI when configured; otherwise cleanly reports disabled so the
application preserves browser-localStorage history without failing.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import certifi
from pymongo import DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

logger = logging.getLogger("fractureai.database")

DEFAULT_DB_NAME = "bone_fracture_db"
DEFAULT_COLLECTION_NAME = "prediction_history"


class PredictionHistoryStore:
    """Manages optional MongoDB Atlas persistence for bone fracture predictions."""

    def __init__(self, mongo_uri: Optional[str] = None) -> None:
        raw_uri = (
            mongo_uri
            if mongo_uri is not None
            else os.environ.get("MONGODB_URI", "")
        ).strip()
        self.mongo_uri = raw_uri
        self.db_name = os.environ.get("MONGODB_DB_NAME", DEFAULT_DB_NAME).strip() or DEFAULT_DB_NAME
        self.collection_name = (
            os.environ.get("MONGODB_COLLECTION", DEFAULT_COLLECTION_NAME).strip()
            or DEFAULT_COLLECTION_NAME
        )
        self.enabled = bool(raw_uri)
        self.connected = False
        self.status_message = "Not configured (using browser localStorage)."
        self._client: Optional[MongoClient] = None
        self._collection: Optional[Collection] = None

        if self.enabled:
            self._connect()

    def _connect(self) -> None:
        """Establish MongoDB Atlas connection and verify connectivity."""
        try:
            client = MongoClient(
                self.mongo_uri,
                tlsCAFile=certifi.where(),
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
                socketTimeoutMS=10000,
            )
            client.admin.command("ping")
            db = client[self.db_name]
            collection = db[self.collection_name]
            collection.create_index([("created_at", DESCENDING)])
            self._client = client
            self._collection = collection
            self.connected = True
            self.status_message = f"Connected to MongoDB Atlas ({self.db_name}.{self.collection_name})."
            logger.info("%s", self.status_message)
        except Exception as exc:
            self.connected = False
            self._client = None
            self._collection = None
            self.status_message = f"MongoDB Atlas connection failed: {exc}"
            logger.warning("%s", self.status_message)

    @property
    def backend_name(self) -> str:
        """Return active storage mode identifier."""
        return "mongodb" if self.connected else "local_storage"

    def status_dict(self) -> dict[str, Any]:
        """Return safe non-credential database status metadata."""
        return {
            "enabled": self.enabled,
            "connected": self.connected,
            "backend": self.backend_name,
            "database": self.db_name if self.enabled else None,
            "collection": self.collection_name if self.enabled else None,
            "message": self.status_message,
        }

    def save_predictions(self, results: list[dict[str, Any]]) -> list[str]:
        """Persist successful prediction metadata without storing raw image bytes."""
        if not self.connected or self._collection is None:
            return []

        docs: list[dict[str, Any]] = []
        ids: list[str] = []
        now = datetime.now(timezone.utc)
        iso_now = now.isoformat()

        for item in results:
            if item.get("status") != "success":
                continue
            record_id = str(uuid.uuid4())
            ids.append(record_id)
            docs.append(
                {
                    "record_id": record_id,
                    "filename": str(item.get("filename") or "unknown"),
                    "predicted_class": str(item.get("predicted_class") or ""),
                    "display_label": str(item.get("display_label") or ""),
                    "timestamp": iso_now,
                    "created_at": now,
                }
            )

        if not docs:
            return []

        try:
            self._collection.insert_many(docs, ordered=False)
            return ids
        except PyMongoError as exc:
            logger.warning("Failed to write prediction records to MongoDB Atlas: %s", exc)
            return []

    def list_predictions(self, limit: int = 200) -> list[dict[str, Any]]:
        """Return recent saved predictions ordered newest-first."""
        if not self.connected or self._collection is None:
            return []

        try:
            cursor = (
                self._collection.find({}, {"_id": 0, "created_at": 0})
                .sort("created_at", DESCENDING)
                .limit(max(1, limit))
            )
            records: list[dict[str, Any]] = []
            for doc in cursor:
                records.append(
                    {
                        "id": str(doc.get("record_id", "")),
                        "filename": str(doc.get("filename", "unknown")),
                        "predictedClass": str(doc.get("predicted_class", "")),
                        "displayLabel": str(doc.get("display_label", "")),
                        "timestamp": str(doc.get("timestamp", "")),
                    }
                )
            return records
        except PyMongoError as exc:
            logger.warning("Failed to list prediction records from MongoDB Atlas: %s", exc)
            return []

    def delete_prediction(self, record_id: str) -> bool:
        """Delete a single prediction record by record_id."""
        if not self.connected or self._collection is None or not record_id:
            return False
        try:
            res = self._collection.delete_one({"record_id": record_id})
            return res.deleted_count > 0
        except PyMongoError as exc:
            logger.warning("Failed to delete prediction '%s': %s", record_id, exc)
            return False

    def clear_predictions(self) -> int:
        """Delete all saved prediction records from MongoDB Atlas."""
        if not self.connected or self._collection is None:
            return 0
        try:
            res = self._collection.delete_many({})
            return int(res.deleted_count)
        except PyMongoError as exc:
            logger.warning("Failed to clear prediction history: %s", exc)
            return 0
