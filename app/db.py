"""
Single MongoDB connection manager for three logical databases:

  • main DB     (MONGO_DB_NAME, default "iug_chatbot")       → shared RAG/source data
  • uploaded DB (UPLOADED_DB_NAME, default "uploaded_files") → shared uploaded JSON data
  • runtime DB  (RUNTIME_DB_NAME, default main DB)            → deployment-local
                                                               embedding/session state

All databases live on the same cluster (same MONGO_URI), so ONE shared
MongoClient serves them.  RUNTIME_DB_NAME defaults to MONGO_DB_NAME for full
backward compatibility; a second deployment may point it at a separate DB
while still reading the exact same knowledge data.
"""

from typing import Iterable, Optional

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError

from app.config import MONGO_DB_NAME, MONGO_URI, RUNTIME_DB_NAME, UPLOADED_DB_NAME
from app.log import get_logger

log = get_logger("db")

# Module-level singleton client, opened lazily on first use.
_client: Optional[MongoClient] = None


def _get_client() -> MongoClient:
    global _client
    if _client is None:
        if not MONGO_URI:
            raise RuntimeError(
                "❌ Error: MONGO_URI is not set in .env file — check MONGO_URI inside .env."
            )
        _client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=5_000,
            connectTimeoutMS=10_000,
            socketTimeoutMS=30_000,
            retryWrites=True,
            w="majority",
        )
    return _client


def _get_db() -> Database:
    return _get_client()[MONGO_DB_NAME]


def _get_uploaded_db() -> Database:
    return _get_client()[UPLOADED_DB_NAME]


def _get_runtime_db() -> Database:
    return _get_client()[RUNTIME_DB_NAME]


# ═════════════════════════════════════════════════════════════════════════
# Main DB — shared RAG/source collections
# ═════════════════════════════════════════════════════════════════════════

def get_collection(name: str) -> Collection:
    return _get_db()[name]


_SYSTEM_PREFIXES = ("system.",)


def list_collection_names(exclude: Optional[Iterable[str]] = None) -> list[str]:
    db = _get_db()
    exclude_set = set(exclude or ())
    return [
        name
        for name in db.list_collection_names()
        if name not in exclude_set and not name.startswith(_SYSTEM_PREFIXES)
    ]


def get_all_documents(collection_name: str) -> list[dict]:
    return list(get_collection(collection_name).find({}))


def get_all_collections() -> dict[str, Collection]:
    db = _get_db()
    return {name: db[name] for name in list_collection_names()}


# ═════════════════════════════════════════════════════════════════════════
# Runtime DB — deployment-local index/session persistence
# ═════════════════════════════════════════════════════════════════════════

def get_runtime_collection(name: str) -> Collection:
    return _get_runtime_db()[name]


def list_runtime_collections() -> list[str]:
    return [
        name for name in _get_runtime_db().list_collection_names()
        if not name.startswith(_SYSTEM_PREFIXES)
    ]


# ═════════════════════════════════════════════════════════════════════════
# Connectivity / lifecycle
# ═════════════════════════════════════════════════════════════════════════

def ping() -> bool:
    try:
        _get_client().admin.command("ping")
        return True
    except (ConnectionFailure, ServerSelectionTimeoutError) as exc:
        log.error("❌ [db] ping failed: %s", exc)
        return False


def close() -> None:
    """Close the shared client. Safe to call more than once — any later DB
    access lazily reopens the connection."""
    global _client
    if _client is not None:
        _client.close()
        _client = None
        log.info("🔌 [db] MongoDB connection closed.")


# ═════════════════════════════════════════════════════════════════════════
# Uploaded-files DB — one collection per uploaded JSON file
# ═════════════════════════════════════════════════════════════════════════

def get_uploaded_collection(collection_name: str) -> Collection:
    return _get_uploaded_db()[collection_name]


def list_uploaded_collections() -> list:
    return _get_uploaded_db().list_collection_names()


def drop_uploaded_collection(collection_name: str) -> bool:
    _get_uploaded_db().drop_collection(collection_name)
    return True


def ping_uploaded() -> bool:
    return ping()


def close_uploaded() -> None:
    close()
