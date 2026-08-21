"""Managed file catalog and pre-retrieval access filtering.

Uploaded JSON remains in the existing uploaded-files database.  This module
adds the missing control plane: draft versions, processing state, published
version, classifications, and role/owner access.  The RAG layer asks this
catalog for the permitted collection names *before* ranking any chunks.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Iterable, Optional
from uuid import uuid4

from app import config, data_quality, db
from app.chunking import build_uploaded_chunks
from app.log import get_logger
from app.rbac import Principal, Role, normalize_access_groups


CATALOG = "file_catalog"
VERSIONS = "managed_file_versions"
log = get_logger("file_catalog")

_RUNTIME_CACHE_LOCK = threading.RLock()
_RUNTIME_REFRESHING = False
# A policy/content mutation first installs a per-collection deny fence.  The
# fence is deliberately separate from the cached Mongo snapshot: if Mongo was
# updated but rebuilding the runtime snapshot fails, retrieval must not keep
# serving the previous (possibly public) grant.  Tokens make overlapping
# mutations safe — an older request cannot clear a newer request's fence.
_RUNTIME_DENIAL_FENCES: dict[str, str] = {}
_RUNTIME_CACHE = {
    "entries": None,
    "recency": {},
    "fact_resolutions": {},
    "refreshed_monotonic": None,
    "refreshed_at": None,
    "last_attempt_monotonic": None,
    "last_attempt_at": None,
    "last_refresh_ms": 0,
    "last_error": None,
}


def _fence_runtime_collection(collection: str) -> str:
    token = uuid4().hex
    with _RUNTIME_CACHE_LOCK:
        _RUNTIME_DENIAL_FENCES[str(collection)] = token
    return token


def _clear_runtime_fence(collection: str, token: str) -> None:
    with _RUNTIME_CACHE_LOCK:
        if _RUNTIME_DENIAL_FENCES.get(str(collection)) == token:
            _RUNTIME_DENIAL_FENCES.pop(str(collection), None)


def _runtime_collection_is_fenced(collection: str) -> bool:
    with _RUNTIME_CACHE_LOCK:
        return str(collection) in _RUNTIME_DENIAL_FENCES


def _refresh_succeeded(snapshot: dict) -> bool:
    diagnostics = snapshot.get("diagnostics") or {}
    return (
        diagnostics.get("status") in {"ready", "testing"}
        and not diagnostics.get("last_error")
    )


class UnresolvedDataConflictError(ValueError):
    """Publishing would activate facts that conflict with current evidence."""


def _as_documents(documents: list | dict) -> list[dict]:
    values = documents if isinstance(documents, list) else [documents]
    return [dict(item) for item in values if isinstance(item, dict)]


def _runtime_document_map(
    *, exclude_collections: Iterable[str] = ()
) -> dict[str, list[dict]]:
    """Read current published bytes without changing any collection.

    A managed upload replaces the collection with the same name.  Its current
    bytes are therefore the previous version of the incoming source, not a
    competing authority.  Callers may exclude that collection while retaining
    conflict checks against every other published source.
    """
    # Tests exercise the pure preflight logic with isolated catalog doubles;
    # do not wait for a real Mongo server in that environment.
    if config.API_ENV == "testing":
        return {}
    result: dict[str, list[dict]] = {}
    excluded = {str(name) for name in exclude_collections}
    try:
        for name in db.list_uploaded_collections():
            if (
                name in config.RAG_EXCLUDE_COLLECTIONS
                or str(name) in excluded
            ):
                continue
            docs = []
            for item in db.get_uploaded_collection(name).find({}):
                value = dict(item)
                value.pop("_id", None)
                docs.append(value)
            if docs:
                result[str(name)] = docs
    except Exception as exc:
        # Data-quality publication must fail closed: an unavailable current
        # corpus is not evidence that no conflicts exist.
        raise RuntimeError(
            "تعذر قراءة البيانات المنشورة لإجراء فحص التعارض؛ لم يتم النشر."
        ) from exc
    return result


def preflight(
    collection: str,
    documents: list | dict,
) -> dict:
    docs = _as_documents(documents)
    if not docs:
        raise ValueError("المحتوى يجب أن يكون JSON object أو قائمة objects غير فارغة.")
    return data_quality.preflight_documents(
        docs,
        _runtime_document_map(exclude_collections={str(collection)}),
        incoming_source=str(collection),
    )


def _apply_conflict_resolutions(
    report: dict,
    resolutions: dict[str, dict],
) -> dict:
    unresolved = 0
    for conflict in report.get("conflicts", []):
        resolution = resolutions.get(conflict.get("conflict_id"))
        if resolution:
            conflict["resolution"] = resolution.get("decision")
            conflict["selected_source"] = resolution.get("selected_source")
            conflict["selected_value"] = resolution.get("selected_value")
        else:
            unresolved += 1
    report["unresolved_conflict_count"] = unresolved
    report["can_publish"] = unresolved == 0
    return report

# The MAXIMUM roles each classification may ever grant. A file's allowed_roles
# is intersected with this set, so an over-broad request (e.g. the schema's
# default "all roles" left on an admin_only file) can never widen access beyond
# what the classification means. Enforced on BOTH write and read.
_CLASSIFICATION_MAX_ROLES = {
    "university_public": {"guest", "student", "employee", "admin"},
    # الموظف مخوّل قراءة سجلات الطلاب الأكاديمية بحكم عمله (rbac.can_read_student)
    "student_records":   {"student", "employee", "admin"},
    "employee_internal": {"employee", "admin"},
    "employee_private":  {"employee", "admin"},
    "admin_only":        {"admin"},
}
CLASSIFICATIONS = set(_CLASSIFICATION_MAX_ROLES)

# Classifications that identify ONE person's record: a non-empty owner_id is
# mandatory, else the file would be readable by every same-role user.
_OWNER_REQUIRED = {"student_records", "employee_private"}

# Roles that may read an owner-scoped file WITHOUT being its owner — mirrors
# app.rbac: employees read any student's academic record; only admins read
# another employee's private record.
_OWNER_BYPASS = {
    "student_records":  {Role.ADMIN, Role.EMPLOYEE},
    "employee_private": {Role.ADMIN},
}

# These classifications can contain cross-owner institutional data.  An
# employee role alone is insufficient: the employee's fresh Mongo groups must
# intersect the file policy before the collection is even offered to RAG.
_GROUP_SCOPED_CLASSIFICATIONS = {"student_records", "employee_internal"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _owner_present(owner_id) -> bool:
    return bool(owner_id and str(owner_id).strip())


def _sanitize_policy(classification: str, allowed_roles: Iterable[str], owner_id) -> list[str]:
    """Validate a (classification, roles, owner) triple and return the roles
    actually permitted by the classification. Fails closed on any inconsistency.

    Single source of truth used by create_draft, update_access, publish, and
    the read-time gate — so a policy that is rejected on write can never slip in
    through a different path either."""
    if classification not in CLASSIFICATIONS:
        raise ValueError("تصنيف الملف غير صالح.")
    requested = {Role(str(role)).value for role in allowed_roles}
    roles = sorted(requested & _CLASSIFICATION_MAX_ROLES[classification])
    if not roles:
        raise ValueError("الأدوار المحددة غير متوافقة مع تصنيف الملف.")
    if classification in _OWNER_REQUIRED and not _owner_present(owner_id):
        raise ValueError("هذا التصنيف خاص بطالب/موظف محدد ويتطلب تحديد صاحبه (owner_id).")
    return roles


def _sanitize_access_groups(
    classification: str,
    roles: Iterable[str],
    access_groups: Iterable[str] | None,
) -> list[str]:
    groups = list(normalize_access_groups(access_groups))
    if (
        classification in _GROUP_SCOPED_CLASSIFICATIONS
        and "employee" in {str(role) for role in roles}
        and not groups
    ):
        raise ValueError(
            "هذا التصنيف يسمح للموظفين ويتطلب مجموعة وصول واحدة على الأقل."
        )
    return groups


def _catalog():
    return db.get_collection(CATALOG)


def _versions():
    return db.get_collection(VERSIONS)


def _clean_doc(doc: Optional[dict]) -> Optional[dict]:
    if not doc:
        return None
    out = dict(doc)
    out.pop("_id", None)
    return out


def _mongo_error_category(exc: Exception) -> str:
    """Return a safe operational category without leaking the Mongo URI."""
    text = str(exc).lower()
    if "dns" in text or "name or service" in text or "resolution" in text:
        return "dns"
    if "auth" in text or "not authorized" in text:
        return "authentication"
    if "ssl" in text or "tls" in text or "certificate" in text:
        return "tls"
    if "connection refused" in text:
        return "connection_refused"
    if "timed out" in text or "timeout" in text:
        return "timeout"
    return "mongo_error"


def _runtime_snapshot_locked(*, cache_hit: bool) -> dict:
    now = time.monotonic()
    refreshed = _RUNTIME_CACHE["refreshed_monotonic"]
    age_ms = (
        round((now - refreshed) * 1000)
        if isinstance(refreshed, (int, float))
        else None
    )
    entries = _RUNTIME_CACHE["entries"]
    error = _RUNTIME_CACHE["last_error"]
    if entries is None:
        status = "unavailable"
    elif error:
        status = "stale"
    else:
        status = "ready"
    return {
        "entries": {
            str(key): dict(value)
            for key, value in (entries or {}).items()
        },
        "recency": dict(_RUNTIME_CACHE["recency"]),
        "fact_resolutions": {
            str(key): dict(value)
            for key, value in _RUNTIME_CACHE["fact_resolutions"].items()
        },
        "diagnostics": {
            "status": status,
            "cache_hit": bool(cache_hit and entries is not None),
            "cache_age_ms": age_ms,
            "catalog_entry_count": len(entries or {}),
            "fact_resolution_count": len(
                _RUNTIME_CACHE["fact_resolutions"]
            ),
            "last_refresh_ms": int(
                _RUNTIME_CACHE["last_refresh_ms"] or 0
            ),
            "last_refresh_at": _RUNTIME_CACHE["refreshed_at"],
            "last_attempt_at": _RUNTIME_CACHE["last_attempt_at"],
            "last_error": dict(error) if error else None,
        },
    }


def load_persisted_runtime_governance() -> dict:
    """Load the last valid governance snapshot without contacting Mongo."""
    if config.API_ENV == "testing":
        return runtime_governance_snapshot(schedule_refresh=False)
    path = Path(config.FILE_GOVERNANCE_SNAPSHOT_PATH)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported governance snapshot schema")
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, dict):
            raise ValueError("invalid governance snapshot entries")
        recency = payload.get("recency") or {}
        resolutions = payload.get("fact_resolutions") or {}
        with _RUNTIME_CACHE_LOCK:
            _RUNTIME_CACHE.update({
                "entries": {
                    str(key): dict(value)
                    for key, value in raw_entries.items()
                    if isinstance(value, dict)
                },
                "recency": {
                    str(key): str(value)
                    for key, value in recency.items()
                },
                "fact_resolutions": {
                    str(key): dict(value)
                    for key, value in resolutions.items()
                    if isinstance(value, dict)
                },
                "refreshed_monotonic": time.monotonic(),
                "refreshed_at": payload.get("refreshed_at"),
                "last_refresh_ms": 0,
                "last_error": {
                    "type": "PersistedSnapshot",
                    "category": "startup_fallback",
                    "at": _now(),
                },
            })
            snapshot = _runtime_snapshot_locked(cache_hit=True)
        log.info(
            "Loaded persisted Mongo governance snapshot entries=%d resolutions=%d",
            snapshot["diagnostics"]["catalog_entry_count"],
            snapshot["diagnostics"]["fact_resolution_count"],
        )
        return snapshot
    except FileNotFoundError:
        return runtime_governance_snapshot(schedule_refresh=False)
    except Exception as exc:
        log.warning(
            "Persisted governance snapshot ignored type=%s",
            type(exc).__name__,
        )
        return runtime_governance_snapshot(schedule_refresh=False)


def _persist_runtime_governance(snapshot: dict) -> None:
    """Atomically persist only a successfully refreshed, non-secret snapshot."""
    path = Path(config.FILE_GOVERNANCE_SNAPSHOT_PATH)
    payload = {
        "schema_version": 1,
        "refreshed_at": snapshot["diagnostics"].get("last_refresh_at"),
        "entries": snapshot["entries"],
        "recency": snapshot["recency"],
        "fact_resolutions": snapshot["fact_resolutions"],
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            ),
            encoding="utf-8",
        )
        temporary.replace(path)
    except Exception as exc:
        # Persistence is resilience-only; the verified in-memory snapshot is
        # still usable and chat must not fail because the disk is read-only.
        log.warning(
            "Could not persist governance snapshot type=%s",
            type(exc).__name__,
        )


def refresh_runtime_governance(*, _reserved: bool = False) -> dict:
    """Refresh the chat-time governance snapshot with two Mongo queries.

    The old implementation queried Mongo once for recency and then once per
    published file for conflict decisions on every question.  This loader
    performs one catalog query plus one bulk versions query, and callers serve
    the resulting immutable copies from memory.
    """
    global _RUNTIME_REFRESHING
    if config.API_ENV == "testing":
        return {
            "entries": {},
            "recency": {},
            "fact_resolutions": {},
            "diagnostics": {
                "status": "testing",
                "cache_hit": True,
                "cache_age_ms": 0,
                "catalog_entry_count": 0,
                "fact_resolution_count": 0,
                "last_refresh_ms": 0,
                "last_refresh_at": None,
                "last_attempt_at": None,
                "last_error": None,
            },
        }
    with _RUNTIME_CACHE_LOCK:
        if _RUNTIME_REFRESHING and not _reserved:
            return _runtime_snapshot_locked(cache_hit=True)
        _RUNTIME_REFRESHING = True
        _RUNTIME_CACHE["last_attempt_monotonic"] = time.monotonic()
        _RUNTIME_CACHE["last_attempt_at"] = _now()

    started = time.perf_counter()
    try:
        raw_entries = list(_catalog().find({}))
        entries = [
            item for item in (_clean_doc(value) for value in raw_entries)
            if item
        ]
        published = [
            item for item in entries
            if (
                item.get("status") == "published"
                and item.get("published_version") is not None
                and item.get("file_id")
            )
        ]
        version_query = {
            "$or": [
                {
                    "file_id": item["file_id"],
                    "version": int(item["published_version"]),
                }
                for item in published
            ]
        }
        version_docs = (
            list(_versions().find(version_query))
            if version_query["$or"]
            else []
        )
        by_version = {
            (str(item.get("file_id")), int(item.get("version"))): item
            for item in version_docs
            if item.get("file_id") and item.get("version") is not None
        }
        recency = {
            str(item["collection"]): str(
                item.get("updated_at") or item.get("created_at") or ""
            )
            for item in entries
            if item.get("collection")
        }
        fact_resolutions: dict[str, dict] = {}
        for entry in sorted(
            published, key=lambda item: str(item.get("updated_at") or "")
        ):
            version_doc = by_version.get((
                str(entry["file_id"]),
                int(entry["published_version"]),
            ), {})
            for value in (
                version_doc.get("conflict_resolutions") or {}
            ).values():
                fact_key = value.get("fact_key")
                if fact_key:
                    fact_resolutions[str(fact_key)] = dict(value)

        elapsed_ms = round((time.perf_counter() - started) * 1000)
        with _RUNTIME_CACHE_LOCK:
            refreshed_at = _now()
            _RUNTIME_CACHE.update({
                "entries": {
                    str(item["collection"]): item
                    for item in entries if item.get("collection")
                },
                "recency": recency,
                "fact_resolutions": fact_resolutions,
                "refreshed_monotonic": time.monotonic(),
                "refreshed_at": refreshed_at,
                "last_refresh_ms": elapsed_ms,
                "last_error": None,
            })
            snapshot = _runtime_snapshot_locked(cache_hit=False)
        log.info(
            "Mongo governance cache refreshed entries=%d resolutions=%d latency_ms=%d",
            len(entries), len(fact_resolutions), elapsed_ms,
        )
        _persist_runtime_governance(snapshot)
        return snapshot
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        error = {
            "type": type(exc).__name__,
            "category": _mongo_error_category(exc),
            "at": _now(),
        }
        with _RUNTIME_CACHE_LOCK:
            _RUNTIME_CACHE["last_refresh_ms"] = elapsed_ms
            _RUNTIME_CACHE["last_error"] = error
            snapshot = _runtime_snapshot_locked(cache_hit=False)
        log.warning(
            "Mongo governance refresh failed category=%s type=%s latency_ms=%d stale_available=%s",
            error["category"],
            error["type"],
            elapsed_ms,
            snapshot["diagnostics"]["catalog_entry_count"] > 0,
        )
        return snapshot
    finally:
        with _RUNTIME_CACHE_LOCK:
            _RUNTIME_REFRESHING = False


def _schedule_runtime_refresh_if_needed(*, force: bool = False) -> None:
    global _RUNTIME_REFRESHING
    if config.API_ENV == "testing":
        return
    now = time.monotonic()
    with _RUNTIME_CACHE_LOCK:
        if _RUNTIME_REFRESHING:
            return
        refreshed = _RUNTIME_CACHE["refreshed_monotonic"]
        attempted = _RUNTIME_CACHE["last_attempt_monotonic"]
        reference = refreshed if refreshed is not None else attempted
        threshold = (
            config.FILE_GOVERNANCE_CACHE_TTL_SECONDS
            if refreshed is not None
            else config.FILE_GOVERNANCE_RETRY_SECONDS
        )
        if (
            not force
            and
            isinstance(reference, (int, float))
            and now - reference < max(1, threshold)
        ):
            return
        # Reserve the refresh slot before starting the thread so concurrent
        # requests cannot create a refresh stampede.
        _RUNTIME_REFRESHING = True

    def run() -> None:
        refresh_runtime_governance(_reserved=True)

    threading.Thread(
        target=run,
        name="file-governance-refresh",
        daemon=True,
    ).start()


def schedule_runtime_governance_refresh() -> None:
    """Start a daemon refresh without adding Mongo latency to the caller."""
    _schedule_runtime_refresh_if_needed(force=True)


def runtime_governance_snapshot(*, schedule_refresh: bool = True) -> dict:
    """Return an in-memory snapshot immediately; never wait for Mongo."""
    if config.API_ENV == "testing":
        return refresh_runtime_governance()
    if schedule_refresh:
        _schedule_runtime_refresh_if_needed()
    with _RUNTIME_CACHE_LOCK:
        return _runtime_snapshot_locked(cache_hit=True)


def _reset_runtime_governance_cache_for_tests() -> None:
    """Test isolation helper; production code should invalidate via refresh."""
    global _RUNTIME_REFRESHING
    with _RUNTIME_CACHE_LOCK:
        _RUNTIME_REFRESHING = False
        _RUNTIME_DENIAL_FENCES.clear()
        _RUNTIME_CACHE.update({
            "entries": None,
            "recency": {},
            "fact_resolutions": {},
            "refreshed_monotonic": None,
            "refreshed_at": None,
            "last_attempt_monotonic": None,
            "last_attempt_at": None,
            "last_refresh_ms": 0,
            "last_error": None,
        })


def create_draft(
    collection: str,
    documents: list | dict,
    classification: str,
    allowed_roles: Iterable[str],
    actor_id: str,
    *,
    owner_id: Optional[str] = None,
    access_groups: Iterable[str] = (),
) -> dict:
    docs = documents if isinstance(documents, list) else [documents]
    if not docs or not all(isinstance(item, dict) for item in docs):
        raise ValueError("المحتوى يجب أن يكون JSON object أو قائمة objects غير فارغة.")
    roles = _sanitize_policy(classification, allowed_roles, owner_id)
    groups = _sanitize_access_groups(classification, roles, access_groups)

    existing = _catalog().find_one({"collection": collection})
    now = _now()
    if existing:
        file_id = existing["file_id"]
        version = int(existing.get("latest_version", 0)) + 1
        # A draft is an immutable candidate generation.  Do not replace the
        # currently published generation's status or policy before publish;
        # the version document below carries the candidate policy instead.
        _catalog().update_one(
            {"file_id": file_id},
            {"$set": {
                "latest_version": version,
                "updated_at": now,
                "updated_by": actor_id,
            }},
        )
    else:
        file_id = uuid4().hex
        version = 1
        _catalog().insert_one({
            "file_id": file_id,
            "collection": collection,
            "name": collection,
            "classification": classification,
            "allowed_roles": roles,
            "access_groups": groups,
            "owner_id": owner_id,
            "status": "draft",
            "latest_version": version,
            "published_version": None,
            "created_at": now,
            "created_by": actor_id,
            "updated_at": now,
            "updated_by": actor_id,
        })
    _versions().insert_one({
        "file_id": file_id,
        "version": version,
        "documents": [dict(item) for item in docs],
        # Snapshot the access policy WITH the content, so a later rollback to
        # this version restores its original policy — not whatever the current
        # (possibly broader) policy happens to be (security report finding 3).
        "classification": classification,
        "allowed_roles": roles,
        "access_groups": groups,
        "owner_id": owner_id,
        "status": "draft",
        "created_at": now,
        "created_by": actor_id,
    })
    result = get_file(file_id) or {}
    refresh_runtime_governance()
    return result


def get_file(file_id: str) -> Optional[dict]:
    return _clean_doc(_catalog().find_one({"file_id": str(file_id)}))


def find_by_collection(collection: str) -> Optional[dict]:
    return _clean_doc(_catalog().find_one({"collection": str(collection)}))


def adopt_legacy(collection: str, actor_id: str) -> dict:
    """Bring a pre-catalog (legacy) collection under catalog management so the
    admin can edit its access or delete it like any managed file. The content
    is already uploaded/indexed, so it enters as PUBLISHED with the same open
    policy it effectively had (university_public / all roles)."""
    existing = find_by_collection(collection)
    if existing:
        return existing
    now = _now()
    doc = {
        "file_id": uuid4().hex,
        "collection": collection,
        "name": collection,
        "classification": "university_public",
        "allowed_roles": sorted(_CLASSIFICATION_MAX_ROLES["university_public"]),
        "access_groups": [],
        "owner_id": None,
        "status": "published",
        "publication_state": "stable",
        "latest_version": 1,
        "published_version": 1,
        "adopted_legacy": True,
        "created_at": now,
        "created_by": actor_id,
        "updated_at": now,
        "updated_by": actor_id,
    }
    _catalog().insert_one(doc)
    return _clean_doc(doc)


def adopt_all(available, actor_id: str) -> list:
    """Bring EVERY uncatalogued (pre-catalog) collection under management in
    one shot — the migration step that lets a deployment turn
    LEGACY_UNCATALOGUED_FILES_PUBLIC off without files vanishing. Each file
    enters published/university_public (its effective visibility today), then
    the admin narrows roles per file as needed."""
    adopted = []
    for name in sorted({str(n) for n in available}):
        if find_by_collection(name) is None:
            adopt_legacy(name, actor_id)
            adopted.append(name)
    if adopted:
        refresh_runtime_governance()
    return adopted


def recency_map() -> dict:
    """{collection: آخر تحديث ISO} لكل الملفات المسجّلة — تُستخدم لتفضيل الملف
    الأحدث عند تعارض المعلومات بين مصدرين في الإجابة."""
    if config.API_ENV == "testing":
        return {}
    return runtime_governance_snapshot()["recency"]


def list_files(runtime_files: Optional[list[dict]] = None) -> list[dict]:
    managed = [_clean_doc(doc) for doc in _catalog().find({})]
    by_collection = {doc["collection"]: doc for doc in managed if doc}
    for info in runtime_files or []:
        collection = info.get("collection")
        if collection in by_collection:
            by_collection[collection].update({
                "chunks_count": info.get("chunks_count", 0),
                "indexed": bool(info.get("indexed")),
            })
        else:
            # Existing deployments may have files predating the catalog.
            by_collection[collection] = {
                "file_id": f"legacy:{collection}",
                "collection": collection,
                "name": collection,
                "classification": "university_public",
                "allowed_roles": [role.value for role in Role],
                "access_groups": [],
                "owner_id": None,
                "status": "published",
                "latest_version": 1,
                "published_version": 1,
                "chunks_count": info.get("chunks_count", 0),
                "indexed": bool(info.get("indexed")),
                "legacy": True,
            }
    return sorted(by_collection.values(), key=lambda item: item.get("updated_at", ""), reverse=True)


def update_access(
    file_id: str,
    classification: str,
    allowed_roles: Iterable[str],
    owner_id: Optional[str],
    actor_id: str,
    *,
    access_groups: Iterable[str] = (),
) -> Optional[dict]:
    roles = _sanitize_policy(classification, allowed_roles, owner_id)
    groups = _sanitize_access_groups(classification, roles, access_groups)
    current = get_file(file_id)
    if current is None:
        return None
    collection = str(current["collection"])
    fence = _fence_runtime_collection(collection)
    try:
        result = _catalog().update_one(
            {"file_id": str(file_id)},
            {"$set": {
                "classification": classification,
                "allowed_roles": roles,
                "access_groups": groups,
                "owner_id": owner_id,
                "updated_at": _now(),
                "updated_by": actor_id,
            }},
        )
    except Exception:
        # The authoritative mutation did not complete, so the previous
        # runtime generation remains valid.
        _clear_runtime_fence(collection, fence)
        raise
    item = get_file(file_id) if getattr(result, "matched_count", 0) else None
    if item is not None:
        snapshot = refresh_runtime_governance()
        if _refresh_succeeded(snapshot):
            _clear_runtime_fence(collection, fence)
    else:
        _clear_runtime_fence(collection, fence)
    return item


def process(file_id: str, actor_id: str) -> Optional[dict]:
    entry = get_file(file_id)
    if entry is None:
        return None
    version = int(entry["latest_version"])
    version_doc = _versions().find_one({"file_id": file_id, "version": version})
    docs = list((version_doc or {}).get("documents") or [])
    chunks = build_uploaded_chunks(docs, entry["collection"])
    if not chunks:
        raise ValueError("لم ينتج عن الملف أي مقطع صالح للفهرسة.")
    quality_report = preflight(entry["collection"], docs)
    now = _now()
    _versions().update_one(
        {"file_id": file_id, "version": version},
        {"$set": {
            "status": "ready",
            "chunks_count": len(chunks),
            "processed_at": now,
            "preflight": quality_report,
            "conflict_resolutions": {},
        }},
    )
    _catalog().update_one(
        {"file_id": file_id},
        {"$set": {
            # Processing a candidate must not withdraw the current immutable
            # published generation.  A brand-new file has no such generation
            # and can advance to ready in the catalog.
            "status": (
                "published" if entry.get("published_version") else "ready"
            ),
            "preflight": quality_report,
            "updated_at": now,
            "updated_by": actor_id,
        }},
    )
    result = get_file(file_id)
    refresh_runtime_governance()
    return result


def resolve_conflicts(
    file_id: str,
    actor_id: str,
    *,
    decision: str,
    conflict_ids: list[str] | None = None,
) -> Optional[dict]:
    if decision not in {"keep_existing", "prefer_incoming"}:
        raise ValueError("قرار التعارض غير صالح.")
    entry = get_file(file_id)
    if entry is None:
        return None
    version = int(entry["latest_version"])
    version_doc = _versions().find_one({"file_id": file_id, "version": version})
    if not version_doc:
        return None
    report = preflight(
        entry["collection"], list(version_doc.get("documents") or [])
    )
    requested = set(conflict_ids or [])
    available = {
        conflict["conflict_id"] for conflict in report.get("conflicts", [])
    }
    if requested - available:
        raise ValueError("يتضمن الطلب معرّف تعارض غير موجود في آخر تقرير.")
    targets = requested or available
    resolutions = dict(version_doc.get("conflict_resolutions") or {})
    dates = refresh_runtime_governance()["recency"]
    for conflict in report.get("conflicts", []):
        conflict_id = conflict["conflict_id"]
        if conflict_id not in targets:
            continue
        if decision == "prefer_incoming":
            selected_source = entry["collection"]
            selected_value = conflict.get("incoming_value")
        else:
            candidates = list(conflict.get("existing_candidates") or [])
            candidates.sort(
                key=lambda item: (
                    dates.get(str(item.get("source"))) or "",
                    str(item.get("source") or ""),
                ),
                reverse=True,
            )
            selected = candidates[0] if candidates else {
                "source": (conflict.get("existing_sources") or [None])[0],
                "value": (conflict.get("existing_values") or [None])[0],
            }
            selected_source = selected.get("source")
            selected_value = selected.get("value")
        resolutions[conflict_id] = {
            "conflict_id": conflict_id,
            "fact_key": conflict.get("fact_key"),
            "decision": decision,
            "incoming_source": entry["collection"],
            "incoming_value": conflict.get("incoming_value"),
            "selected_source": selected_source,
            "selected_value": selected_value,
            "resolved_at": _now(),
            "resolved_by": actor_id,
        }
    report = _apply_conflict_resolutions(report, resolutions)
    _versions().update_one(
        {"file_id": file_id, "version": version},
        {"$set": {
            "preflight": report,
            "conflict_resolutions": resolutions,
        }},
    )
    _catalog().update_one(
        {"file_id": file_id},
        {"$set": {
            "preflight": report,
            "updated_at": _now(),
            "updated_by": actor_id,
        }},
    )
    return {
        "file_id": file_id,
        "version": version,
        "decision": decision,
        "resolved_count": len(targets),
        "preflight": report,
    }


def fact_resolution_map() -> dict[str, dict]:
    """Published admin decisions used by runtime evidence conflict handling."""
    if config.API_ENV == "testing":
        return {}
    return runtime_governance_snapshot()["fact_resolutions"]


def _version_documents(file_id: str, version: int) -> list[dict]:
    doc = _versions().find_one({"file_id": file_id, "version": int(version)})
    return list((doc or {}).get("documents") or [])


def publish(file_id: str, bot, actor_id: str, version: Optional[int] = None) -> Optional[dict]:
    entry = get_file(file_id)
    if entry is None:
        return None
    target = int(version or entry["latest_version"])
    target_doc = _versions().find_one({"file_id": file_id, "version": target})
    if not target_doc or target_doc.get("status") not in {"ready", "published", "archived"}:
        raise ValueError("يجب معالجة النسخة بنجاح قبل نشرها.")

    previous = entry.get("published_version")
    documents = list(target_doc.get("documents") or [])
    existing_documents = _runtime_document_map(
        exclude_collections={str(entry["collection"])}
    )
    quality_report = data_quality.preflight_documents(
        documents,
        existing_documents,
        incoming_source=entry["collection"],
    )
    resolutions = dict(target_doc.get("conflict_resolutions") or {})
    # A rollback endpoint is itself an explicit administrative choice to make
    # that archived version authoritative again.
    if version is not None and target != int(entry.get("latest_version") or target):
        for conflict in quality_report.get("conflicts", []):
            conflict_id = conflict["conflict_id"]
            resolutions.setdefault(conflict_id, {
                "conflict_id": conflict_id,
                "fact_key": conflict.get("fact_key"),
                "decision": "prefer_incoming",
                "incoming_source": entry["collection"],
                "incoming_value": conflict.get("incoming_value"),
                "selected_source": entry["collection"],
                "selected_value": conflict.get("incoming_value"),
                "resolved_at": _now(),
                "resolved_by": actor_id,
                "reason": "explicit_rollback",
            })
    quality_report = _apply_conflict_resolutions(
        quality_report, resolutions
    )
    _versions().update_one(
        {"file_id": file_id, "version": target},
        {"$set": {
            "preflight": quality_report,
            "conflict_resolutions": resolutions,
        }},
    )
    if quality_report.get("unresolved_conflict_count", 0):
        raise UnresolvedDataConflictError(
            "يتضمن الملف تعارضات غير محلولة. استخدم resolve-conflicts "
            "واختر الاحتفاظ بالموجود أو اعتماد الوارد قبل النشر."
        )
    runtime_documents = data_quality.apply_keep_existing_overrides(
        documents,
        existing_documents,
        quality_report,
        resolutions,
    )
    # Validate and freeze the candidate policy before publishing any bytes.
    # Every version carries its immutable access snapshot, including the
    # latest one; bytes and policy therefore move as one governed generation.
    policy_set = {}
    if "classification" in target_doc:
        target_roles = _sanitize_policy(
            target_doc["classification"],
            target_doc.get("allowed_roles") or [],
            target_doc.get("owner_id"),
        )
        policy_set = {
            "classification": target_doc["classification"],
            "allowed_roles": target_roles,
            "access_groups": _sanitize_access_groups(
                target_doc["classification"],
                target_roles,
                target_doc.get("access_groups") or [],
            ),
            "owner_id": target_doc.get("owner_id"),
        }

    collection = str(entry["collection"])
    fence = _fence_runtime_collection(collection)
    transition_token = uuid4().hex
    # Persist the deny state before touching runtime bytes.  If the process
    # crashes anywhere below, a restarted process reads `transitioning` from
    # Mongo and continues to fail closed instead of forgetting an in-memory
    # fence and serving bytes under the previous policy.
    transition_result = _catalog().update_one(
        {"file_id": file_id},
        {"$set": {
            "publication_state": "transitioning",
            "publication_token": transition_token,
            "updated_at": _now(),
            "updated_by": actor_id,
        }},
    )
    if not getattr(transition_result, "matched_count", 0):
        _clear_runtime_fence(collection, fence)
        raise RuntimeError(
            "تعذر بدء معاملة النشر؛ لم تتغير النسخة المنشورة."
        )
    bot.upload_json_file(collection, runtime_documents)
    indexed = any(
        item.get("collection") == collection and item.get("indexed")
        for item in bot.get_uploaded_files_list()
    )
    if not indexed:
        # Preserve the last published version if the new index cannot be built.
        if previous:
            bot.upload_json_file(collection, _version_documents(file_id, int(previous)))
        else:
            bot.delete_uploaded_file(collection)
        _catalog().update_one(
            {"file_id": file_id, "publication_token": transition_token},
            {
                "$set": {"publication_state": "stable"},
                "$unset": {"publication_token": ""},
            },
        )
        _clear_runtime_fence(collection, fence)
        raise RuntimeError("فشلت فهرسة النسخة الجديدة؛ بقيت النسخة المنشورة السابقة فعّالة.")

    now = _now()
    _versions().update_many(
        {"file_id": file_id, "status": "published"},
        {"$set": {"status": "archived"}},
    )
    _versions().update_one(
        {"file_id": file_id, "version": target},
        {"$set": {"status": "published", "published_at": now, "published_by": actor_id}},
    )
    _catalog().update_one(
        {"file_id": file_id, "publication_token": transition_token},
        {
            "$set": {
                "status": "published",
                "publication_state": "stable",
                "published_version": target,
                "updated_at": now,
                "updated_by": actor_id,
                "preflight": quality_report,
                **policy_set,
            },
            "$unset": {"publication_token": ""},
        },
    )
    result = get_file(file_id)
    snapshot = refresh_runtime_governance()
    if _refresh_succeeded(snapshot):
        _clear_runtime_fence(collection, fence)
    return result


def purge_versions(file_id: str) -> int:
    """Delete ALL stored version documents (the raw file content) for a
    deleted file. An admin deleting a file expects its content gone — keeping
    full document bodies in `managed_file_versions` would silently retain
    (possibly sensitive) data forever. The catalog entry itself stays as an
    archived tombstone (metadata only) and the audit log records the act."""
    try:
        result = _versions().delete_many({"file_id": str(file_id)})
        return int(getattr(result, "deleted_count", 0))
    except Exception:
        return 0


def archive(file_id: str, actor_id: str) -> Optional[dict]:
    current = get_file(file_id)
    if current is None:
        return None
    collection = str(current["collection"])
    fence = _fence_runtime_collection(collection)
    try:
        result = _catalog().update_one(
            {"file_id": str(file_id)},
            {"$set": {"status": "archived", "updated_at": _now(), "updated_by": actor_id}},
        )
    except Exception:
        _clear_runtime_fence(collection, fence)
        raise
    item = get_file(file_id) if getattr(result, "matched_count", 0) else None
    if item is not None:
        snapshot = refresh_runtime_governance()
        if _refresh_succeeded(snapshot):
            _clear_runtime_fence(collection, fence)
    else:
        _clear_runtime_fence(collection, fence)
    return item


def _record_governance_starvation(diagnostics: dict, names: set[str]) -> None:
    """أثر تشخيصي لتجويع الاسترجاع بسبب الحوكمة — لا يغيّر أي قرار."""
    try:
        from app.retrieval import record_trace
    except Exception:  # pragma: no cover
        return
    record_trace({
        "scope": "governance_starvation",
        "status": diagnostics.get("status"),
        "reason": diagnostics.get("reason"),
        "excluded_collection_count": len(names),
        "api_env": config.API_ENV,
    })


def allowed_collections(principal: Principal, available: Iterable[str]) -> set[str]:
    """Return the only collections that may become retrieval candidates."""
    names = {str(name) for name in available}
    governance_status = "ready"
    if config.API_ENV == "testing":
        try:
            entries = {
                doc["collection"]: doc
                for doc in _catalog().find({
                    "collection": {"$in": list(names)}
                })
            }
        except Exception:
            return set() if config.API_ENV == "production" else names
    else:
        snapshot = runtime_governance_snapshot()
        entries = snapshot["entries"]
        governance_status = snapshot["diagnostics"]["status"]
        if governance_status == "unavailable":
            # Without a trusted snapshot production fails closed for uploaded
            # files, but the main corpus/LLM answer path continues normally.
            result = set() if config.API_ENV == "production" else (
                names if config.LEGACY_UNCATALOGUED_FILES_PUBLIC else set()
            )
            # الفشل المغلق سياسة أمنية صحيحة، لكن صمته كان يظهر للطالب
            # جواباً «المعلومة غير متوفرة» بينما السبب لقطة حوكمة معطّلة.
            # لا يتغيّر القرار — يتغيّر فقط أنه صار مرئياً.
            if not result and names:
                log.error(
                    "❌ لقطة حوكمة الملفات غير متاحة (%s) — أُقصيت %d مجموعة "
                    "من الاسترجاع وسيبدو للمستخدم أن المعلومة غير موجودة.",
                    snapshot["diagnostics"].get("reason") or "unavailable",
                    len(names),
                )
                _record_governance_starvation(snapshot["diagnostics"], names)
            return result

    allowed: set[str] = set()
    for name in names:
        # Admin retains repair visibility, while every other role fails closed
        # during a policy/content transition or after a refresh failure.
        if _runtime_collection_is_fenced(name) and principal.role != Role.ADMIN:
            continue
        entry = entries.get(name)
        if entry is None:
            # Development preserves old projects. Production fails closed:
            # an admin must classify/publish pre-catalog collections first.
            if config.LEGACY_UNCATALOGUED_FILES_PUBLIC:
                allowed.add(name)
            continue
        if entry.get("status") != "published":
            continue
        if (
            entry.get("publication_state", "stable") != "stable"
            and principal.role != Role.ADMIN
        ):
            # Persistent crash/restart fence for a content+policy transition.
            continue
        classification = entry.get("classification", "university_public")
        if (
            governance_status == "stale"
            and classification != "university_public"
            and principal.role != Role.ADMIN
        ):
            # Availability may use a stale public catalog, but revocable or
            # owner-scoped grants must never survive a policy-refresh failure.
            continue
        # Re-derive effective roles from the classification at READ time too:
        # a stored policy that was over-broad (created before this rule, or by a
        # future bug) can never leak beyond what the classification allows.
        max_roles = _CLASSIFICATION_MAX_ROLES.get(classification, {"admin"})
        effective_roles = set(entry.get("allowed_roles") or []) & max_roles
        if principal.role.value not in effective_roles:
            continue
        if (
            principal.role == Role.EMPLOYEE
            and classification in _GROUP_SCOPED_CLASSIFICATIONS
        ):
            try:
                required_groups = normalize_access_groups(
                    entry.get("access_groups") or []
                )
            except ValueError:
                continue
            if not required_groups or not principal.shares_access_group(
                required_groups
            ):
                continue
        owner_id = entry.get("owner_id")
        bypass = _OWNER_BYPASS.get(classification, {Role.ADMIN})
        if classification in _OWNER_REQUIRED and not _owner_present(owner_id):
            # Owner-scoped record with no owner → fail closed for everyone but
            # admin (who needs to see it to fix the misconfiguration).
            if principal.role != Role.ADMIN:
                continue
        elif _owner_present(owner_id) and principal.role not in bypass \
                and str(owner_id) != principal.subject:
            continue
        allowed.add(name)
    return allowed
