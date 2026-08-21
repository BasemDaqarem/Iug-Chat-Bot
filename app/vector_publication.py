"""Durable, single-document publication pointers for Qdrant generations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app import config, db


COLLECTION = "rag_vector_publications"


def _collection():
    return db.get_runtime_collection(COLLECTION)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def staged(
    namespace: str,
    generation: str,
    *,
    count: int,
    physical_collection: str,
) -> dict[str, Any] | None:
    """Record a verified but not necessarily active immutable generation."""
    _collection().update_one(
        {"_id": str(namespace)},
        {
            "$set": {
                "staged_generation": str(generation),
                "staged_count": int(count),
                "staged_collection": str(physical_collection),
                "staged_at": _now(),
                "embedding_profile": config.embedding_profile(query=False),
            },
            "$setOnInsert": {"revision": 0},
        },
        upsert=True,
    )
    return _collection().find_one({"_id": str(namespace)})


def activate(
    namespace: str,
    generation: str,
    *,
    count: int,
    physical_collection: str,
) -> dict[str, Any] | None:
    """Atomically move one namespace pointer after Qdrant verification.

    The update pipeline copies the old active generation into ``previous`` and
    advances the revision in the same MongoDB document update.  A crash can
    therefore expose either the old pointer or the complete new pointer, never
    an intermediate mapping.
    """
    key = str(namespace)
    generation = str(generation)
    current = _collection().find_one({"_id": key}) or {}
    if (
        current.get("active_generation") == generation
        and current.get("active_collection") == str(physical_collection)
        and int(current.get("active_count") or -1) == int(count)
    ):
        return current

    _collection().update_one(
        {"_id": key},
        [
            {"$set": {
                "previous_generation": "$active_generation",
                "previous_collection": "$active_collection",
                "active_generation": generation,
                "active_count": int(count),
                "active_collection": str(physical_collection),
                "staged_generation": generation,
                "staged_count": int(count),
                "staged_collection": str(physical_collection),
                "published_at": _now(),
                "embedding_profile": config.embedding_profile(query=False),
                "revision": {"$add": [{"$ifNull": ["$revision", 0]}, 1]},
            }},
        ],
        upsert=True,
    )
    return _collection().find_one({"_id": key})


def retire(namespace: str) -> None:
    """Atomically remove an active source pointer while retaining rollback info."""
    _collection().update_one(
        {"_id": str(namespace)},
        [
            {"$set": {
                "previous_generation": "$active_generation",
                "previous_collection": "$active_collection",
                "active_generation": None,
                "active_count": 0,
                "active_collection": None,
                "retired_at": _now(),
                "revision": {"$add": [{"$ifNull": ["$revision", 0]}, 1]},
            }},
        ],
    )


def get(namespace: str) -> dict[str, Any] | None:
    return _collection().find_one({"_id": str(namespace)})
