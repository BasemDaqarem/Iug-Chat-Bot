"""Qdrant as a secondary/primary dense-search backend.

The migration deliberately keeps chunk production, embeddings, BM25, RRF,
and reranking unchanged.  Qdrant stores the *same* normalized passage vectors
and returns a score per original position.  ``shadow`` mode compares those
scores without affecting answers; ``qdrant`` mode can fail open to the legacy
NumPy scores while the migration is being proven.

No user-controlled value becomes a URL or collection name.  Both come only
from startup configuration, and corpus text is sent solely to that configured
private service.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from threading import RLock
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import requests

from app import config
from app.log import get_logger


log = get_logger("vector_store")


class VectorStoreError(RuntimeError):
    """The configured vector service did not satisfy the retrieval contract."""


@dataclass(frozen=True, slots=True)
class VectorGeneration:
    namespace: str
    generation: str
    count: int
    physical_collection: str


# Only retrieval/citation metadata is duplicated into Qdrant.  In particular,
# the main-corpus ``raw`` document is intentionally excluded: Mongo remains the
# authoritative source and Qdrant is a rebuildable derived index.
_SAFE_METADATA_FIELDS = frozenset({
    "access_groups",
    "academic_year",
    "allowed_roles",
    "branch",
    "canonical_id",
    "chunk_id",
    "chunk_number",
    "classification",
    "degree_level",
    "display_name",
    "doc_id",
    "document_id",
    "faculty",
    "field",
    "item_index",
    "kind",
    "language",
    "owner_id",
    "parent_id",
    "program",
    "record_type",
    "registration_type",
    "sensitive",
    "source",
    "status",
    "transfer_scope",
})

_PAYLOAD_INDEXES: tuple[tuple[str, str], ...] = (
    ("namespace", "keyword"),
    ("generation", "keyword"),
    ("generation_key", "keyword"),
    ("position", "integer"),
    ("chunk_id", "keyword"),
    ("parent_id", "keyword"),
    ("document_id", "keyword"),
    ("collection", "keyword"),
    ("classification", "keyword"),
    ("allowed_roles", "keyword"),
    ("access_groups", "keyword"),
    ("owner_id", "keyword"),
    ("sensitive", "bool"),
    ("degree_level", "keyword"),
    ("record_type", "keyword"),
    ("faculty", "keyword"),
    ("program", "keyword"),
)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
            if str(key) in _SAFE_METADATA_FIELDS
        }
    return str(value)


def _safe_metadata(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if not value:
        return {}
    return {
        str(key): _json_safe(item)
        for key, item in value.items()
        if str(key) in _SAFE_METADATA_FIELDS and item is not None
    }


def _point_id(namespace: str, generation: str, position: int, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return str(uuid5(
        NAMESPACE_URL,
        f"iug-rag\x00{namespace}\x00{generation}\x00{position}\x00{digest}",
    ))


class QdrantVectorStore:
    """Small REST adapter with strict alignment and failover guarantees."""

    def __init__(
        self,
        *,
        mode: str = config.VECTOR_BACKEND,
        url: str = config.QDRANT_URL,
        api_key: str = config.QDRANT_API_KEY,
        physical_collection: str = config.QDRANT_COLLECTION,
        alias: str = config.QDRANT_COLLECTION_ALIAS,
        dimensions: int = config.EMBED_DIMENSIONS,
        timeout: float = config.QDRANT_TIMEOUT_SECONDS,
        batch_size: int = config.QDRANT_BATCH_SIZE,
        exact_search: bool = config.QDRANT_EXACT_SEARCH,
        parity_max_points: int = config.QDRANT_PARITY_MAX_POINTS,
        fail_open: bool = config.QDRANT_FAIL_OPEN,
        tls_verify: bool = config.QDRANT_TLS_VERIFY,
        store_text: bool = config.QDRANT_STORE_TEXT,
        shadow_tolerance: float = config.QDRANT_SHADOW_SCORE_TOLERANCE,
        session: requests.Session | None = None,
    ) -> None:
        self.mode = str(mode).strip().lower()
        self.url = str(url).rstrip("/")
        self.api_key = str(api_key)
        self.physical_collection = str(physical_collection)
        self.alias = str(alias)
        self.dimensions = int(dimensions)
        self.timeout = float(timeout)
        self.batch_size = max(1, int(batch_size))
        self.exact_search = bool(exact_search)
        self.parity_max_points = max(1, int(parity_max_points))
        self.fail_open = bool(fail_open)
        self.tls_verify = bool(tls_verify)
        self.store_text = bool(store_text)
        self.shadow_tolerance = max(0.0, float(shadow_tolerance))
        self._session = session or requests.Session()
        self._init_lock = RLock()
        self._state_lock = RLock()
        self._collection_ready = False
        self._alias_active = False
        self._stats: dict[str, Any] = {
            "staged_generations": 0,
            "staged_points": 0,
            "queries": 0,
            "fallbacks": 0,
            "shadow_comparisons": 0,
            "shadow_mismatches": 0,
            "last_error_category": None,
            "last_score_delta": None,
            "last_top10_overlap": None,
        }

    @property
    def enabled(self) -> bool:
        return self.mode in {"shadow", "qdrant"}

    @property
    def primary(self) -> bool:
        return self.mode == "qdrant"

    def _record_error(self, exc: Exception) -> None:
        with self._state_lock:
            self._stats["last_error_category"] = type(exc).__name__

    def note_failure(self, exc: Exception) -> None:
        """Expose a sanitized diagnostic hook for staging/publication callers."""
        self._record_error(exc)

    def _clear_error(self) -> None:
        with self._state_lock:
            self._stats["last_error_category"] = None

    def diagnostics(self) -> dict[str, Any]:
        with self._state_lock:
            stats = dict(self._stats)
        return {
            "mode": self.mode,
            "configured": bool(self.url) if self.enabled else True,
            "physical_collection": (
                self.physical_collection if self.enabled else None
            ),
            "alias": self.alias if self.enabled else None,
            "collection_ready": self._collection_ready,
            "alias_active": self._alias_active,
            "exact_search": self.exact_search,
            "fail_open": self.fail_open,
            "stores_corpus_text": self.store_text,
            **stats,
        }

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        expected: Iterable[int] = (200,),
    ) -> requests.Response:
        if not self.url:
            raise VectorStoreError("QDRANT_URL is not configured")
        headers = {"Accept": "application/json"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["api-key"] = self.api_key
        try:
            response = self._session.request(
                method,
                f"{self.url}{path}",
                json=payload,
                headers=headers,
                timeout=self.timeout,
                verify=self.tls_verify,
            )
        except requests.RequestException as exc:
            raise VectorStoreError(
                f"Qdrant request failed: {type(exc).__name__}"
            ) from exc
        if response.status_code not in set(expected):
            detail = ""
            try:
                body = response.json()
                detail = str(body.get("status") or body.get("result") or "")
            except (TypeError, ValueError):
                detail = ""
            raise VectorStoreError(
                f"Qdrant returned HTTP {response.status_code}"
                + (f": {detail[:240]}" if detail else "")
            )
        return response

    @staticmethod
    def _json(response: requests.Response) -> dict[str, Any]:
        try:
            value = response.json()
        except ValueError as exc:
            raise VectorStoreError("Qdrant returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise VectorStoreError("Qdrant returned a non-object response")
        return value

    def _collection_path(self, name: str | None = None) -> str:
        return "/collections/" + quote(
            name or self.physical_collection, safe=""
        )

    def ensure_collection(self) -> None:
        if not self.enabled or self._collection_ready:
            return
        if self.dimensions <= 0:
            raise VectorStoreError(
                "EMBED_DIMENSIONS must be explicit for Qdrant"
            )
        with self._init_lock:
            if self._collection_ready:
                return
            response = self._request(
                "GET", self._collection_path(), expected=(200, 404)
            )
            if response.status_code == 404:
                self._request(
                    "PUT",
                    self._collection_path(),
                    payload={
                        "vectors": {
                            "dense": {
                                "size": self.dimensions,
                                "distance": "Cosine",
                            }
                        },
                        "hnsw_config": {"m": 16, "ef_construct": 100},
                    },
                    expected=(200,),
                )
            else:
                body = self._json(response)
                vectors = (
                    body.get("result", {})
                    .get("config", {})
                    .get("params", {})
                    .get("vectors", {})
                )
                dense = vectors.get("dense") if isinstance(vectors, dict) else None
                size = dense.get("size") if isinstance(dense, dict) else None
                distance = dense.get("distance") if isinstance(dense, dict) else None
                if int(size or 0) != self.dimensions or str(distance).lower() != "cosine":
                    raise VectorStoreError(
                        "Qdrant collection vector schema does not match "
                        f"dense/{self.dimensions}/Cosine"
                    )

            # Payload indexes must exist before the filterable HNSW graph is
            # populated. Repeating this call is safe; an existing compatible
            # index may respond with either success or conflict by server version.
            for field_name, schema in _PAYLOAD_INDEXES:
                self._request(
                    "PUT",
                    self._collection_path() + "/index?wait=true",
                    payload={
                        "field_name": field_name,
                        "field_schema": schema,
                    },
                    expected=(200, 409),
                )
            self._collection_ready = True
            self._clear_error()

    def _build_payload(
        self,
        *,
        namespace: str,
        generation: str,
        position: int,
        retrieval_text: str,
        evidence_text: str,
        metadata: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        safe = _safe_metadata(metadata)
        chunk_id = str(safe.get("chunk_id") or hashlib.sha256(
            evidence_text.encode("utf-8")
        ).hexdigest()[:24])
        parent_id = safe.get("parent_id")
        document_id = safe.get("document_id") or safe.get("doc_id")
        payload = {
            **safe,
            "namespace": namespace,
            "generation": generation,
            "generation_key": f"{namespace}:{generation}",
            "position": position,
            "chunk_id": chunk_id,
            "parent_id": str(parent_id) if parent_id is not None else chunk_id,
            "document_id": (
                str(document_id) if document_id is not None
                else str(parent_id) if parent_id is not None else chunk_id
            ),
            "collection": str(safe.get("source") or namespace),
            "embedding_profile": config.embedding_profile(query=False),
            "chunk_sha256": hashlib.sha256(
                retrieval_text.encode("utf-8")
            ).hexdigest(),
        }
        if self.store_text:
            payload.update({
                "retrieval_text": retrieval_text,
                "evidence_text": evidence_text,
            })
        return payload

    def stage_generation(
        self,
        *,
        namespace: str,
        generation: str,
        vectors: np.ndarray,
        retrieval_texts: Sequence[str],
        evidence_texts: Sequence[str] | None = None,
        metadata: Sequence[Mapping[str, Any]] | None = None,
    ) -> VectorGeneration | None:
        if not self.enabled:
            return None
        evidence = list(evidence_texts or retrieval_texts)
        retrieval = list(retrieval_texts)
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise VectorStoreError("passage vectors must be a two-dimensional matrix")
        if matrix.shape[1] != self.dimensions:
            raise VectorStoreError(
                f"vector dimension mismatch: {matrix.shape[1]} != {self.dimensions}"
            )
        if len(matrix) != len(retrieval) or len(evidence) != len(retrieval):
            raise VectorStoreError("vector/text generation lengths do not match")
        if not np.isfinite(matrix).all():
            raise VectorStoreError("generation contains non-finite vectors")
        meta_values: list[Mapping[str, Any]] = list(metadata or ())
        if meta_values and len(meta_values) != len(retrieval):
            raise VectorStoreError("vector/metadata generation lengths do not match")

        self.ensure_collection()
        points: list[dict[str, Any]] = []
        for position, (vector, search_text, evidence_text) in enumerate(zip(
            matrix, retrieval, evidence
        )):
            item_meta = meta_values[position] if meta_values else None
            points.append({
                "id": _point_id(namespace, generation, position, search_text),
                "vector": {"dense": vector.astype(float).tolist()},
                "payload": self._build_payload(
                    namespace=namespace,
                    generation=generation,
                    position=position,
                    retrieval_text=search_text,
                    evidence_text=evidence_text,
                    metadata=item_meta,
                ),
            })

        for start in range(0, len(points), self.batch_size):
            self._request(
                "PUT",
                self._collection_path() + "/points?wait=true",
                payload={"points": points[start:start + self.batch_size]},
                expected=(200,),
            )

        count_response = self._request(
            "POST",
            self._collection_path() + "/points/count",
            payload={
                "filter": self._generation_filter(namespace, generation),
                "exact": True,
            },
            expected=(200,),
        )
        count = int(self._json(count_response).get("result", {}).get("count", -1))
        if count != len(points):
            raise VectorStoreError(
                f"Qdrant generation verification failed: {count} != {len(points)}"
            )
        with self._state_lock:
            self._stats["staged_generations"] += 1
            self._stats["staged_points"] += len(points)
        self._clear_error()
        return VectorGeneration(
            namespace=namespace,
            generation=generation,
            count=len(points),
            physical_collection=self.physical_collection,
        )

    @staticmethod
    def _generation_filter(namespace: str, generation: str) -> dict[str, Any]:
        return {
            "must": [
                {"key": "namespace", "match": {"value": namespace}},
                {"key": "generation", "match": {"value": generation}},
            ]
        }

    def activate_alias(self) -> None:
        """Atomically point the stable schema alias at the staged collection."""
        if not self.enabled:
            return
        self.ensure_collection()
        alias_path = "/aliases/" + quote(self.alias, safe="")
        response = self._request("GET", alias_path, expected=(200, 404))
        current: str | None = None
        if response.status_code == 200:
            aliases = self._json(response).get("result", {}).get("aliases", [])
            for item in aliases if isinstance(aliases, list) else []:
                if item.get("alias_name") == self.alias:
                    current = str(item.get("collection_name") or "")
                    break
        if current == self.physical_collection:
            self._alias_active = True
            return
        actions: list[dict[str, Any]] = []
        if current:
            actions.append({"delete_alias": {"alias_name": self.alias}})
        actions.append({
            "create_alias": {
                "collection_name": self.physical_collection,
                "alias_name": self.alias,
            }
        })
        self._request(
            "POST", "/collections/aliases", payload={"actions": actions},
            expected=(200,),
        )
        self._alias_active = True

    def dense_scores(
        self,
        *,
        namespace: str,
        generation: str,
        query_vector: np.ndarray,
        expected_count: int,
    ) -> np.ndarray:
        if expected_count > self.parity_max_points:
            raise VectorStoreError(
                "generation exceeds QDRANT_PARITY_MAX_POINTS; bounded ANN "
                "cutover requires a separate retrieval evaluation"
            )
        self.ensure_collection()
        vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if len(vector) != self.dimensions or not np.isfinite(vector).all():
            raise VectorStoreError("query vector does not match Qdrant schema")
        target = (
            self.alias if self.primary and self._alias_active
            else self.physical_collection
        )
        response = self._request(
            "POST",
            self._collection_path(target) + "/points/query",
            payload={
                "query": vector.astype(float).tolist(),
                "using": "dense",
                "filter": self._generation_filter(namespace, generation),
                "params": {"exact": self.exact_search},
                "limit": expected_count,
                "with_payload": ["position"],
                "with_vector": False,
            },
            expected=(200,),
        )
        raw_result = self._json(response).get("result", {})
        points = raw_result.get("points", raw_result) if isinstance(raw_result, dict) else raw_result
        if not isinstance(points, list):
            raise VectorStoreError("Qdrant query result has no points list")
        scores = np.full(expected_count, np.nan, dtype=np.float32)
        for point in points:
            if not isinstance(point, dict):
                continue
            payload = point.get("payload") or {}
            position = payload.get("position")
            score = point.get("score")
            if (
                not isinstance(position, int)
                or position < 0
                or position >= expected_count
                or score is None
                or not math.isfinite(float(score))
                or not math.isnan(float(scores[position]))
            ):
                raise VectorStoreError("Qdrant returned a misaligned point")
            scores[position] = float(score)
        if len(points) != expected_count or np.isnan(scores).any():
            raise VectorStoreError(
                f"Qdrant returned {len(points)} aligned scores; expected {expected_count}"
            )
        with self._state_lock:
            self._stats["queries"] += 1
        self._clear_error()
        return scores

    def select_scores(
        self,
        *,
        namespace: str,
        generation: str | None,
        query_vector: np.ndarray,
        legacy_scores: np.ndarray,
    ) -> np.ndarray:
        legacy = np.asarray(legacy_scores, dtype=np.float32)
        if not self.enabled or not generation:
            return legacy
        try:
            remote = self.dense_scores(
                namespace=namespace,
                generation=generation,
                query_vector=query_vector,
                expected_count=len(legacy),
            )
        except Exception as exc:
            self._record_error(exc)
            if self.primary and not self.fail_open:
                raise
            with self._state_lock:
                self._stats["fallbacks"] += 1
            log.warning(
                "⚠️ Qdrant retrieval unavailable for namespace hash=%s; "
                "using the exact legacy score vector (%s).",
                hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:12],
                type(exc).__name__,
            )
            return legacy

        if self.mode == "shadow":
            delta = float(np.max(np.abs(remote - legacy))) if len(legacy) else 0.0
            width = min(10, len(legacy))
            old_top = set(np.argsort(-legacy, kind="stable")[:width].tolist())
            new_top = set(np.argsort(-remote, kind="stable")[:width].tolist())
            overlap = (
                len(old_top & new_top) / width if width else 1.0
            )
            mismatch = delta > self.shadow_tolerance or overlap < 1.0
            with self._state_lock:
                self._stats["shadow_comparisons"] += 1
                self._stats["last_score_delta"] = delta
                self._stats["last_top10_overlap"] = overlap
                if mismatch:
                    self._stats["shadow_mismatches"] += 1
            if mismatch:
                log.warning(
                    "⚠️ Qdrant shadow mismatch namespace hash=%s "
                    "max_delta=%.7f top10_overlap=%.2f",
                    hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:12],
                    delta,
                    overlap,
                )
            return legacy
        return remote

    def delete_namespace(self, namespace: str) -> None:
        if not self.enabled:
            return
        try:
            self.ensure_collection()
            self._request(
                "POST",
                self._collection_path() + "/points/delete?wait=true",
                payload={
                    "filter": {
                        "must": [{
                            "key": "namespace",
                            "match": {"value": namespace},
                        }]
                    }
                },
                expected=(200,),
            )
        except Exception as exc:
            self._record_error(exc)
            if self.primary and not self.fail_open:
                raise
            log.warning(
                "⚠️ Deferred cleanup for Qdrant namespace hash=%s (%s).",
                hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:12],
                type(exc).__name__,
            )

    def delete_generations_except(
        self, namespace: str, generations: Iterable[str]
    ) -> None:
        """Retain only active/rollback generations for one logical source."""
        if not self.enabled:
            return
        keep = sorted({str(value) for value in generations if value})
        if not keep:
            return
        try:
            self.ensure_collection()
            self._request(
                "POST",
                self._collection_path() + "/points/delete?wait=true",
                payload={
                    "filter": {
                        "must": [{
                            "key": "namespace",
                            "match": {"value": namespace},
                        }],
                        "must_not": [{
                            "key": "generation",
                            "match": {"any": keep},
                        }],
                    }
                },
                expected=(200,),
            )
        except Exception as exc:
            self._record_error(exc)
            log.warning(
                "⚠️ Deferred old-generation cleanup for namespace hash=%s (%s).",
                hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:12],
                type(exc).__name__,
            )


_STORE: QdrantVectorStore | None = None
_STORE_LOCK = RLock()


def get_vector_store() -> QdrantVectorStore:
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:
                _STORE = QdrantVectorStore()
    return _STORE


def reset_vector_store_for_tests() -> None:
    global _STORE
    with _STORE_LOCK:
        _STORE = None
