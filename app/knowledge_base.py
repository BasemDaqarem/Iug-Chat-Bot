"""
Main RAG corpus lifecycle: discover MongoDB collections → load documents →
build chunks + metadata → build the semantic index → search.
"""

import hashlib
import json

from typing import List, Optional

import numpy as np
from pymongo.errors import PyMongoError

from app import config, db, index_store, vector_publication
from app.chunking import build_chunks
from app.embeddings import build_index, embed_query
from app.lexical import BM25
from app.log import get_logger
from app.retrieval import hybrid_rank, rank_scored_chunks
from app.vector_store import VectorGeneration, get_vector_store

log = get_logger("knowledge_base")


class KnowledgeBase:

    def __init__(self):
        self._data: Optional[dict] = None             # {collection_name: [raw_docs...]}
        self._chunks: Optional[List[str]] = None      # flat list of chunk texts
        self._chunk_meta: Optional[List[dict]] = None # parallel metadata, same length/order
        self._index: Optional[np.ndarray] = None
        self._bm25: Optional[BM25] = None             # lazy lexical index
        self._bm25_for: Optional[List[str]] = None    # chunks the BM25 was built for
        self._vector_store = get_vector_store()
        self._vector_generation: VectorGeneration | None = None

    # ── public accessors ──────────────────────────────────────────────────

    @property
    def data(self) -> dict:
        """{collection_name: [raw documents]} — fully dynamic, mirrors MongoDB."""
        return self._data

    @property
    def chunks(self) -> List[str]:
        return self._chunks

    @property
    def chunk_meta(self) -> List[dict]:
        return self._chunk_meta

    @property
    def index(self) -> np.ndarray:
        return self._index

    @property
    def document_count(self) -> int:
        return sum(len(items) for items in (self._data or {}).values())

    @property
    def index_version(self) -> str:
        if self._chunks is None:
            return "uninitialized"
        return index_store.fingerprint(self._chunks)

    @property
    def index_ready(self) -> bool:
        chunks = self._chunks
        index = self._index
        return (
            chunks is not None
            and index is not None
            and len(index) == len(chunks)
            and self._bm25 is not None
            and self._bm25_for is chunks
        )

    # ── lifecycle ─────────────────────────────────────────────────────────

    def load(self):
        """Load data, build chunks, build semantic index."""
        log.info("⏳ Discovering & loading MongoDB collections …")
        data = self._load_documents()
        chunks, chunk_meta = build_chunks(data)
        log.info("✅ Built %d chunks from %d collection(s).", len(chunks), len(data))

        log.info("⏳ Using embeddings API — model: '%s' …", config.EMBED_MODEL)
        if not config.EMBED_API_KEY:
            raise RuntimeError("❌ EMBED_API_KEY غير موجود في ملف .env — أضف مفتاح خدمة التضمين.")

        log.info("⏳ Building semantic index …")
        index = index_store.build_or_load("knowledge_base", chunks, build_index)
        if len(index) != len(chunks):
            raise RuntimeError(
                "❌ فهرس قاعدة المعرفة لا يطابق عدد المقاطع؛ أُوقفت الجاهزية."
            )
        bm25 = BM25(chunks)
        lexical_probe = bm25.scores("الجامعة")
        if len(lexical_probe) != len(chunks):
            raise RuntimeError("❌ فشل اختبار warm-up لفهرس BM25.")
        if chunks:
            semantic_probe = (index @ index[0].reshape(-1, 1)).flatten()
            if len(semantic_probe) != len(chunks):
                raise RuntimeError("❌ فشل اختبار warm-up للفهرس الدلالي.")

        vector_generation = None
        if self._vector_store.enabled:
            try:
                vector_generation = self._vector_store.stage_generation(
                    namespace="main",
                    generation=index_store.fingerprint(chunks),
                    vectors=index,
                    retrieval_texts=chunks,
                    evidence_texts=chunks,
                    metadata=chunk_meta,
                )
                if vector_generation is not None:
                    vector_publication.staged(
                        "main",
                        vector_generation.generation,
                        count=vector_generation.count,
                        physical_collection=(
                            vector_generation.physical_collection
                        ),
                    )
            except Exception as exc:
                self._vector_store.note_failure(exc)
                if self._vector_store.primary and not self._vector_store.fail_open:
                    raise RuntimeError(
                        "❌ فشلت تهيئة Qdrant لقاعدة المعرفة."
                    ) from exc
                log.warning(
                    "⚠️ تعذّر staging قاعدة المعرفة في Qdrant؛ "
                    "يبقى فهرس NumPy فعالاً (%s).",
                    type(exc).__name__,
                )

        # Publish one complete immutable generation only after embeddings and
        # lexical indexing both succeeded.  Startup/search can never observe a
        # new chunk list paired with an old matrix.
        self._data = data
        self._chunks = chunks
        self._chunk_meta = chunk_meta
        self._index = index
        self._bm25 = bm25
        self._bm25_for = chunks
        self._vector_generation = vector_generation
        if vector_generation is not None and self._vector_store.primary:
            try:
                publication = vector_publication.activate(
                    "main",
                    vector_generation.generation,
                    count=vector_generation.count,
                    physical_collection=vector_generation.physical_collection,
                )
                self._vector_store.delete_generations_except(
                    "main",
                    {
                        vector_generation.generation,
                        str((publication or {}).get("previous_generation") or ""),
                    },
                )
            except Exception as exc:
                self._vector_store.note_failure(exc)
                self._vector_generation = None
                if not self._vector_store.fail_open:
                    raise RuntimeError(
                        "❌ تعذر نشر مؤشر Qdrant الذري لقاعدة المعرفة."
                    ) from exc
                log.warning(
                    "⚠️ تعذر تحديث Qdrant generation pointer لقاعدة المعرفة "
                    "(%s).",
                    type(exc).__name__,
                )
        log.info("✅ Semantic + BM25 indexes ready — shape: %s", self._index.shape)

    @staticmethod
    def _load_documents() -> dict:
        """
        Discover every collection in MongoDB and load ALL of its documents,
        with no assumption about field names or document shape. Adding a new
        collection to the database is enough for it to show up here — no
        code change required.
        """
        try:
            names = sorted([
                n for n in db.list_collection_names()
                if n not in config.RAG_EXCLUDE_COLLECTIONS
            ])
            data: dict = {}
            for name in names:
                docs = list(db.get_collection(name).find({}))
                docs.sort(key=lambda doc: (
                    str(doc.get("_id", "")),
                    json.dumps(doc, ensure_ascii=False, sort_keys=True, default=str),
                ))
                for doc in docs:
                    if "_id" in doc:
                        doc["_id"] = str(doc["_id"])
                data[name] = docs
        except PyMongoError as exc:
            raise RuntimeError(
                f"❌ MongoDB query failed: {exc}\n"
                "Check MONGO_URI in .env and Atlas network access."
            ) from exc

        total_docs = sum(len(v) for v in data.values())
        log.info("✅ Data loaded from MongoDB — %d collection(s), %d document(s) total.",
                 len(data), total_docs)
        return data

    # ── search ────────────────────────────────────────────────────────────

    def semantic_search(
        self,
        question: str,
        top_k: int = config.TOP_K,
        threshold: float = config.SIM_THRESHOLD,
    ) -> List[str]:
        """Pure dense search over the whole corpus (no access filtering) —
        kept for backward compatibility. Chat uses search_for()."""
        q_vec = embed_query(question)
        legacy_dense = (self._index @ q_vec).flatten()
        dense = self._vector_store.select_scores(
            namespace="main",
            generation=(
                self._vector_generation.generation
                if self._vector_generation is not None else None
            ),
            query_vector=q_vec,
            legacy_scores=legacy_dense,
        )
        return rank_scored_chunks(dense, self._chunks, top_k, threshold)

    def _ensure_bm25(self) -> BM25:
        # Rebuild only when the chunk list itself changed (identity check),
        # so injected test corpora and reloaded data both stay consistent.
        if self._bm25 is None or self._bm25_for is not self._chunks:
            self._bm25 = BM25(self._chunks or [])
            self._bm25_for = self._chunks
        return self._bm25

    def _allowed_indices(self, session_id: str) -> np.ndarray:
        """Indices of chunks visible to this session: every public chunk, plus
        the session-owner's own sensitive record. Everything else is dropped
        BEFORE ranking, so another student's private vectors are never even
        candidates — structural isolation, not post-filtering."""
        sid = str(session_id)
        meta = self._chunk_meta or []
        return np.array(
            [i for i, m in enumerate(meta)
             if (not m.get("sensitive")) or str(m.get("owner_id")) == sid],
            dtype=int,
        )

    def search_for(
        self,
        question: str,
        session_id: str,
        top_k: int = config.TOP_K,
        threshold: float = config.SIM_THRESHOLD,
    ) -> List[str]:
        """Access-filtered hybrid (dense + BM25) search — the retrieval path
        used by chat. Only public chunks and the caller's own sensitive record
        are candidates (they are the only chunks that reach the ranker)."""
        if not self._chunks:
            return []

        allowed = self._allowed_indices(session_id)
        if allowed.size == 0:
            return []

        q_vec = embed_query(question)
        legacy_dense = (self._index @ q_vec).flatten()
        dense_all = self._vector_store.select_scores(
            namespace="main",
            generation=(
                self._vector_generation.generation
                if self._vector_generation is not None else None
            ),
            query_vector=q_vec,
            legacy_scores=legacy_dense,
        )
        dense = dense_all[allowed]

        if config.HYBRID_ENABLED:
            lexical = self._ensure_bm25().scores(question)[allowed]
        else:
            lexical = np.zeros(allowed.size, dtype=np.float32)

        sub_chunks = [self._chunks[i] for i in allowed]
        return hybrid_rank(
            sub_chunks,
            dense,
            lexical,
            top_k,
            threshold,
            trace_meta={
                "scope": "knowledge_base",
                "query": question,
                "session_id_hash": hashlib.sha256(
                    str(session_id).encode("utf-8")
                ).hexdigest()[:12],
            },
        )
