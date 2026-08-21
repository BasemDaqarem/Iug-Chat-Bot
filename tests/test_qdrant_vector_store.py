from __future__ import annotations

from dataclasses import dataclass
import os
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import pytest
import requests

from app import config, vector_publication
from app.vector_store import QdrantVectorStore, VectorStoreError


@dataclass
class _Response:
    status_code: int
    body: dict

    def json(self):
        return self.body


class _FakeQdrant:
    def __init__(self):
        self.collection_exists = False
        self.points: dict[str, dict] = {}
        self.alias_target: str | None = None
        self.indexed_fields: set[str] = set()
        self.fail = False

    @staticmethod
    def _matches(point: dict, query_filter: dict) -> bool:
        payload = point["payload"]
        for condition in query_filter.get("must", []):
            if payload.get(condition["key"]) != condition["match"]["value"]:
                return False
        return True

    def request(self, method, url, *, json=None, **_kwargs):
        if self.fail:
            raise requests.ConnectionError("offline")
        path = urlsplit(url).path
        query = urlsplit(url).query
        if path == "/collections/iug_test" and method == "GET":
            if not self.collection_exists:
                return _Response(404, {"status": "not found"})
            return _Response(200, {
                "result": {"config": {"params": {"vectors": {
                    "dense": {"size": 2, "distance": "Cosine"}
                }}}}
            })
        if path == "/collections/iug_test" and method == "PUT":
            self.collection_exists = True
            return _Response(200, {"result": True})
        if path == "/collections/iug_test/index" and method == "PUT":
            assert query == "wait=true"
            self.indexed_fields.add(json["field_name"])
            return _Response(200, {"result": True})
        if path == "/collections/iug_test/points" and method == "PUT":
            assert query == "wait=true"
            for point in json["points"]:
                self.points[point["id"]] = point
            return _Response(200, {"result": {"status": "completed"}})
        if path == "/collections/iug_test/points/count" and method == "POST":
            count = sum(
                self._matches(point, json["filter"])
                for point in self.points.values()
            )
            return _Response(200, {"result": {"count": count}})
        if path in {
            "/collections/iug_test/points/query",
            "/collections/iug_alias/points/query",
        } and method == "POST":
            query_vector = np.asarray(json["query"], dtype=np.float32)
            values = []
            for point in self.points.values():
                if not self._matches(point, json["filter"]):
                    continue
                vector = np.asarray(point["vector"]["dense"], dtype=np.float32)
                score = float(np.dot(vector, query_vector))
                values.append({
                    "id": point["id"],
                    "score": score,
                    "payload": {"position": point["payload"]["position"]},
                })
            values.sort(key=lambda item: item["score"], reverse=True)
            return _Response(200, {
                "result": {"points": values[:json["limit"]]}
            })
        if path == "/aliases/iug_alias" and method == "GET":
            if self.alias_target is None:
                return _Response(404, {"status": "not found"})
            return _Response(200, {"result": {"aliases": [{
                "alias_name": "iug_alias",
                "collection_name": self.alias_target,
            }]}})
        if path == "/collections/aliases" and method == "POST":
            for action in json["actions"]:
                if "delete_alias" in action:
                    self.alias_target = None
                if "create_alias" in action:
                    self.alias_target = action["create_alias"]["collection_name"]
            return _Response(200, {"result": True})
        raise AssertionError(f"unexpected request: {method} {path}?{query}")


def _store(fake: _FakeQdrant, *, mode="shadow", fail_open=True, parity=100):
    return QdrantVectorStore(
        mode=mode,
        url="http://qdrant:6333",
        api_key="x" * 40,
        physical_collection="iug_test",
        alias="iug_alias",
        dimensions=2,
        batch_size=1,
        exact_search=True,
        parity_max_points=parity,
        fail_open=fail_open,
        session=fake,
    )


def test_shadow_stages_identical_vectors_without_changing_scores():
    fake = _FakeQdrant()
    store = _store(fake)
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    generation = store.stage_generation(
        namespace="uploaded::fees",
        generation="abc",
        vectors=vectors,
        retrieval_texts=["رسوم الهندسة", "رسوم الطب"],
        evidence_texts=["الدليل الأول", "الدليل الثاني"],
        metadata=[
            {"chunk_id": "c1", "parent_id": "p1", "raw": {"secret": 1}},
            {"chunk_id": "c2", "parent_id": "p2"},
        ],
    )

    assert generation is not None
    assert generation.count == 2
    assert {"namespace", "generation", "position", "parent_id"} <= fake.indexed_fields
    assert all("raw" not in point["payload"] for point in fake.points.values())
    assert all(
        "retrieval_text" not in point["payload"]
        and "evidence_text" not in point["payload"]
        for point in fake.points.values()
    )

    legacy = np.asarray([1.0, 0.0], dtype=np.float32)
    selected = store.select_scores(
        namespace="uploaded::fees",
        generation="abc",
        query_vector=np.asarray([[1.0], [0.0]], dtype=np.float32),
        legacy_scores=legacy,
    )
    np.testing.assert_array_equal(selected, legacy)
    diagnostics = store.diagnostics()
    assert diagnostics["shadow_comparisons"] == 1
    assert diagnostics["shadow_mismatches"] == 0


def test_qdrant_primary_returns_aligned_exact_scores_and_activates_alias():
    fake = _FakeQdrant()
    store = _store(fake, mode="qdrant")
    store.stage_generation(
        namespace="main",
        generation="g1",
        vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        retrieval_texts=["a", "b"],
    )
    store.activate_alias()

    selected = store.select_scores(
        namespace="main",
        generation="g1",
        query_vector=np.asarray([0.0, 1.0], dtype=np.float32),
        legacy_scores=np.asarray([0.9, 0.1], dtype=np.float32),
    )

    np.testing.assert_allclose(selected, [0.0, 1.0], atol=1e-7)
    assert fake.alias_target == "iug_test"
    assert store.diagnostics()["alias_active"] is True


def test_qdrant_failure_is_fail_open_during_migration():
    fake = _FakeQdrant()
    fake.fail = True
    store = _store(fake, mode="qdrant", fail_open=True)
    legacy = np.asarray([0.3, 0.2], dtype=np.float32)

    selected = store.select_scores(
        namespace="main",
        generation="missing",
        query_vector=np.asarray([1.0, 0.0], dtype=np.float32),
        legacy_scores=legacy,
    )

    np.testing.assert_array_equal(selected, legacy)
    assert store.diagnostics()["fallbacks"] == 1
    assert store.diagnostics()["last_error_category"] == "VectorStoreError"


def test_qdrant_fail_closed_rejects_unvalidated_large_cutover():
    store = _store(
        _FakeQdrant(), mode="qdrant", fail_open=False, parity=1
    )
    with pytest.raises(VectorStoreError, match="PARITY_MAX_POINTS"):
        store.select_scores(
            namespace="main",
            generation="g1",
            query_vector=np.asarray([1.0, 0.0], dtype=np.float32),
            legacy_scores=np.asarray([0.3, 0.2], dtype=np.float32),
        )


def test_production_qdrant_url_requires_explicit_private_http(monkeypatch):
    monkeypatch.setattr(config, "QDRANT_PRIVATE_NETWORK", False)
    assert "QDRANT_PRIVATE_NETWORK=true" in config.qdrant_url_problem(
        "http://qdrant:6333"
    )
    monkeypatch.setattr(config, "QDRANT_PRIVATE_NETWORK", True)
    assert config.qdrant_url_problem("http://qdrant:6333") is None
    assert "بيانات دخول" in config.qdrant_url_problem(
        "https://user:secret@qdrant.example.edu"
    )


class _PublicationCollection:
    def __init__(self, current=None):
        self.current = current or {}
        self.updates = []

    def find_one(self, _query):
        return dict(self.current)

    def update_one(self, query, update, **kwargs):
        self.updates.append((query, update, kwargs))
        if isinstance(update, list):
            values = update[0]["$set"]
            self.current = {
                "_id": query["_id"],
                "active_generation": values["active_generation"],
                "active_collection": values["active_collection"],
                "active_count": values["active_count"],
            }


def test_generation_pointer_uses_one_atomic_pipeline_update(monkeypatch):
    collection = _PublicationCollection()
    monkeypatch.setattr(vector_publication, "_collection", lambda: collection)

    result = vector_publication.activate(
        "uploaded::fees", "g2", count=3, physical_collection="iug_test"
    )

    assert result["active_generation"] == "g2"
    assert len(collection.updates) == 1
    _query, update, options = collection.updates[0]
    assert isinstance(update, list)
    assert update[0]["$set"]["previous_generation"] == "$active_generation"
    assert "$add" in update[0]["$set"]["revision"]
    assert options["upsert"] is True


@pytest.mark.skipif(
    not os.getenv("QDRANT_TEST_URL"),
    reason="set QDRANT_TEST_URL to run the real Qdrant contract",
)
def test_live_qdrant_rest_contract():
    url = os.environ["QDRANT_TEST_URL"].rstrip("/")
    api_key = os.getenv("QDRANT_TEST_API_KEY", "")
    suffix = uuid4().hex[:12]
    collection = f"iug_contract_{suffix}"
    alias = f"iug_contract_active_{suffix}"
    store = QdrantVectorStore(
        mode="qdrant",
        url=url,
        api_key=api_key,
        physical_collection=collection,
        alias=alias,
        dimensions=2,
        exact_search=True,
        fail_open=False,
    )
    headers = {"api-key": api_key} if api_key else {}
    try:
        generation = store.stage_generation(
            namespace="main",
            generation="live-g1",
            vectors=np.asarray(
                [[1.0, 0.0], [0.0, 1.0]], dtype=np.float32
            ),
            retrieval_texts=["first", "second"],
        )
        assert generation is not None and generation.count == 2
        store.activate_alias()
        scores = store.dense_scores(
            namespace="main",
            generation="live-g1",
            query_vector=np.asarray([0.0, 1.0], dtype=np.float32),
            expected_count=2,
        )
        np.testing.assert_allclose(scores, [0.0, 1.0], atol=1e-6)
    finally:
        requests.delete(
            f"{url}/collections/{collection}",
            headers=headers,
            timeout=10,
        )
