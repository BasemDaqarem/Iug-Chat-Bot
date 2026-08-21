"""
Uploaded-file corpora: each uploaded JSON file lives in its own MongoDB
collection and gets its own chunks + dedicated embeddings index, so chat
can run semantic search over just that file (or across all of them) instead
of sending whole files to the LLM.
"""

import copy
import hashlib
import json
from threading import RLock
from typing import List, Optional

import numpy as np

from app import (
    config,
    index_store,
    kb_v2,
    name_vocabulary,
    vector_publication,
)
from app.admissions import (
    AdmissionCatalog,
    AdmissionResolution,
    EligibilityEvaluation,
    EligibilityResultSet,
    evaluate_eligible_programs,
    evaluate_eligibility,
)
from app.chunking import (
    ChunkRecord,
    build_contextual_uploaded_chunk_records,
    build_uploaded_chunks_with_doc_indexes,
)
from app.db import (
    drop_uploaded_collection,
    get_uploaded_collection,
    list_uploaded_collections,
)
from app.embeddings import build_index, embed_query
from app.lexical import BM25
from app.log import get_logger
from app.retrieval import RetrievalCandidate, hybrid_candidates, hybrid_rank, record_trace
from app.source_catalog import enrich_source_catalog
from app.text_norm import normalize_arabic
from app.vector_store import VectorGeneration, get_vector_store

log = get_logger("uploaded_files")


def _index_name(collection_name: str, *, version: str | None = None) -> str:
    """The ONE key an uploaded file's persisted embedding index lives under
    (disk and Mongo). Build and delete must both use it — a bare name here
    once left orphaned embeddings behind after file deletion."""
    selected = version or ("v2" if config.HIERARCHICAL_CHUNKING_ENABLED else "v1")
    return f"uploaded::{selected}::{collection_name}"


# The two metadata fields that hold a *name*, and are therefore the two the
# corpus spells more than one way.  Everything else in the filter is a code
# value and stays an exact comparison.
_NAME_FIELDS = frozenset({"faculty", "program"})
_STUDY_PLAN_DATA_LINES = tuple(
    f"data.{field}:"
    for field in (
        "study_plan_url", "study_plan_link", "plan_url", "plan_link",
    )
)


def _canonical_name(value: object, *, scan_text: bool = False) -> str | None:
    """The single name behind one spelling, or None if the corpus never said it.

    ``scan_text`` also finds a name *inside* a longer phrase, which suits a
    value the user or the planner wrote.  Stored metadata is matched whole, so
    a record can never be pulled in by a name merely mentioned in its title.
    """
    vocabulary = name_vocabulary.installed()
    if not vocabulary:
        return None
    canonical = vocabulary.resolve(value)
    if canonical or not scan_text:
        return canonical
    return vocabulary.longest_name_in(value)


def _names_conflict(expected: object, actual: object) -> bool:
    """Do a requested name and a stored name refer to different things?

    Students say «كلية التجارة» for the faculty the records file under
    «الاقتصاد والعلوم الإدارية», and half the corpus writes «الهندسة» where the
    other half writes «كلية الهندسة» — comparing the strings dropped the record
    either way.  Identity is decided here by the vocabulary the corpus built
    from its own records.  When either side is a name the corpus never said,
    the exact comparison this replaced still governs, so an unknown value never
    starts matching more than it did before.
    """
    if normalize_arabic(str(expected)) == normalize_arabic(str(actual)):
        return False
    requested = _canonical_name(expected, scan_text=True)
    stored = _canonical_name(actual)
    if not requested or not stored:
        return True
    return requested != stored


def _entity_names_record(entity: object, metadata: dict) -> bool:
    """Is the asked-for entity this record's own faculty or program, spelled
    differently?

    Token containment cannot see that «التجارة» and «الاقتصاد والعلوم
    الإدارية» are one faculty; only the corpus's own vocabulary can say so.
    """
    requested = _canonical_name(entity, scan_text=True)
    if not requested:
        return False
    return any(
        _canonical_name(metadata.get(key)) == requested for key in _NAME_FIELDS
    )


def _program_roster_from_records(records: list[dict]) -> tuple[dict, ...]:
    """Build a content-derived programme roster for one source generation."""
    vocabulary = name_vocabulary.build(records)
    rows: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for faculty, by_degree in vocabulary.programs_by_faculty_degree.items():
        faculty_name = (
            vocabulary.official_name_as(faculty, "faculty") or faculty
        )
        for degree_level, programs in by_degree.items():
            for program in programs:
                program_name = (
                    vocabulary.official_name_as(program, "program") or program
                )
                key = (
                    normalize_arabic(faculty_name),
                    normalize_arabic(program_name),
                    normalize_arabic(degree_level),
                )
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "faculty": faculty_name,
                    "program": program_name,
                    "degree_level": degree_level,
                })
    return tuple(rows)


class UploadedFilesStore:

    def __init__(self):
        self._chunks: dict = {}   # {collection_name: [chunk_text, ...]}
        self._indexes: dict = {}  # {collection_name: np.ndarray}
        self._bm25: dict = {}     # {collection_name: (BM25, chunks_ref)} — lazy
        self._chunk_doc_indexes: dict = {}  # {collection_name: [raw_doc_index, ...]}
        self._chunk_records: dict[str, list[ChunkRecord]] = {}
        # مسار iug_kb_v2: نصا البحث (retrieval_text) بمحاذاة مقاطع الدليل
        # (evidence_text في self._chunks) + خرائط chunk→metadata للسجل.
        self._search_texts: dict[str, list[str]] = {}
        self._lexical_texts: dict[str, list[str]] = {}
        self._v2_meta: dict[str, list[dict]] = {}
        self._v2_level_by_chunk: dict[str, dict[str, str]] = {}
        self._v2_canonical_by_chunk: dict[str, dict[str, str]] = {}
        self._program_rosters: dict[str, tuple[dict, ...]] = {}
        self._planning_catalog_cache: tuple[dict, ...] | None = None
        self._admissions = AdmissionCatalog()
        self._state_lock = RLock()
        self._load_errors: dict[str, str] = {}
        self._refresh_errors: dict[str, str] = {}
        self._vector_store = get_vector_store()
        self._vector_generations: dict[str, VectorGeneration] = {}

    # ── lifecycle ─────────────────────────────────────────────────────────

    def load_all(self):
        try:
            with self._state_lock:
                self._load_errors.pop("__load_all__", None)
            collections = sorted(list_uploaded_collections())
            if not collections:
                log.info("ℹ️  No uploaded files found in MongoDB.")
                return
            for col_name in collections:
                self.load_one(col_name, rebuild_admissions=False)
            self._rebuild_admissions()
            if self._load_errors:
                log.warning(
                    "⚠️ Loaded %d uploaded file(s); %d failed indexing: %s",
                    len(self._chunks), len(self._load_errors),
                    ", ".join(sorted(self._load_errors)),
                )
            else:
                log.info("✅ Loaded %d uploaded file(s).", len(self._chunks))
        except Exception as exc:
            with self._state_lock:
                self._load_errors["__load_all__"] = type(exc).__name__
            log.warning("⚠️  Could not load uploaded files: %s", exc)

    def _rebuild_admissions(self) -> None:
        def vector_for_fact(fact):
            index = self._usable_index(fact.source)
            doc_indexes = self._chunk_doc_indexes.get(fact.source, [])
            if index is None:
                return None
            try:
                chunk_index = doc_indexes.index(fact.doc_index)
            except ValueError:
                return None
            return index[chunk_index]

        try:
            with self._state_lock:
                self._admissions.rebuild(vector_for_fact)
            log.info(
                "✅ Built structured admission catalog (%d facts).",
                len(self._admissions.facts),
            )
        except Exception as exc:
            log.warning("⚠️  Could not build structured admission catalog: %s", exc)

    @staticmethod
    def _stable_doc_key(doc: dict) -> tuple[str, str]:
        return (
            str(doc.get("_id", "")),
            json.dumps(doc, ensure_ascii=False, sort_keys=True, default=str),
        )

    def load_one(
        self, collection_name: str, rebuild_admissions: bool = True
    ) -> bool:
        """
        Load one uploaded file's documents, build its chunks, AND build a
        dedicated embeddings index for it, so search_one() can run semantic
        search over just this file instead of sending it whole.
        """
        col = get_uploaded_collection(collection_name)
        docs = list(col.find({}))
        docs.sort(key=self._stable_doc_key)
        if not docs:
            self._publish_empty(collection_name, rebuild_admissions)
            return True

        try:
            generation = self._build_generation(collection_name, docs)
        except Exception as exc:
            self._record_generation_failure(collection_name, exc)
            return False
        self._publish_generation(
            collection_name, docs, generation, rebuild_admissions
        )
        # The names this collection declares become resolvable only once the
        # collection is actually live, so a failed build never teaches the
        # resolver a name the retriever cannot reach.
        try:
            name_vocabulary.observe(
                collection_name,
                generation.get("derived_docs") or docs,
            )
        except Exception:  # pragma: no cover - name indexing is advisory
            logger.warning(
                "تعذّر تحديث قاموس الأسماء من %s؛ يبقى القاموس السابق فعّالاً",
                collection_name,
                exc_info=True,
            )
        return True

    def _build_generation(self, collection_name: str, docs: list[dict]) -> dict:
        """Build dense+lexical state without mutating the active generation."""
        if kb_v2.is_v2_payload(docs):
            # ── مسار iug_kb_v2: سجلات canonical → إسقاط استرجاع حتمي ──
            # يتحقق من الحقول الإلزامية (ValueError برسالة واضحة عند سجل
            # فاسد)، يستبعد غير النشط (draft/archived/…)، ويبني نصين لكل
            # سجل: retrieval_text (يُبنى منه Embedding+BM25) وevidence_text
            # (ما يراه نموذج الإجابة). المحاذاة 1:1 تُبقي عقد hybrid_rank:
            # الدرجات تُحسب من نص البحث وتُنتقى بها مقاطع الدليل.
            projection = kb_v2.build_projection(docs, collection_name)
            if not projection:
                raise ValueError(
                    "ملف iug_kb_v2 بلا أي سجل active قابل للفهرسة"
                )
            chunks = [item.evidence_text for item in projection]
            search_texts = [item.retrieval_text for item in projection]
            lexical_texts = [item.lexical_text for item in projection]
            doc_indexes = [item.doc_index for item in projection]
            records = [
                ChunkRecord(
                    text=item.evidence_text,
                    chunk_id=item.id,
                    parent_id=item.parent_id,
                    source=collection_name,
                    doc_index=item.doc_index,
                    kind=item.kind,
                    parent_text=item.parent_text,
                    metadata={
                        **item.metadata,
                        "item_index": item.chunk_number,
                    },
                )
                for item in projection
            ]
            v2_meta = [item.metadata for item in projection]
            derived_docs = [
                docs[index] for index in sorted(set(doc_indexes))
            ]
            index_key = _index_name(collection_name, version="kb3")
        else:
            if config.HIERARCHICAL_CHUNKING_ENABLED:
                records = build_contextual_uploaded_chunk_records(docs, collection_name)
                chunks = [record.text for record in records]
                doc_indexes = [record.doc_index for record in records]
            else:
                chunks, doc_indexes = build_uploaded_chunks_with_doc_indexes(docs, collection_name)
                records = []
            search_texts = chunks
            lexical_texts = chunks
            v2_meta = []
            derived_docs = docs
            index_key = _index_name(collection_name)
        if not chunks:
            raise ValueError("no searchable chunks")
        new_index = index_store.build_or_load(
            index_key, search_texts, build_index
        )
        if len(new_index) != len(chunks):
            raise RuntimeError("embedding matrix length mismatch")
        new_bm25 = BM25(lexical_texts)
        if len(new_bm25.scores("الجامعة")) != len(chunks):
            raise RuntimeError("BM25 warm-up length mismatch")
        if chunks and len(
            (new_index @ new_index[0].reshape(-1, 1)).flatten()
        ) != len(chunks):
            raise RuntimeError("semantic warm-up length mismatch")
        vector_generation = None
        if self._vector_store.enabled:
            vector_metadata: list[dict] = []
            for position in range(len(chunks)):
                item: dict = {
                    "source": collection_name,
                    "document_id": str(doc_indexes[position]),
                }
                if records:
                    record = records[position]
                    item.update({
                        "chunk_id": record.chunk_id,
                        "parent_id": record.parent_id,
                        "kind": record.kind,
                        "document_id": str(record.doc_index),
                        **(record.metadata or {}),
                    })
                if v2_meta:
                    item.update(v2_meta[position] or {})
                vector_metadata.append(item)
            try:
                vector_generation = self._vector_store.stage_generation(
                    namespace=f"uploaded::{collection_name}",
                    generation=index_store.fingerprint(search_texts),
                    vectors=new_index,
                    retrieval_texts=search_texts,
                    evidence_texts=chunks,
                    metadata=vector_metadata,
                )
                if vector_generation is not None:
                    vector_publication.staged(
                        vector_generation.namespace,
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
                        f"Qdrant staging failed for '{collection_name}'"
                    ) from exc
                log.warning(
                    "⚠️ تعذر staging المصدر '%s' في Qdrant؛ "
                    "يبقى NumPy فعالاً (%s).",
                    collection_name,
                    type(exc).__name__,
                )
        return {
            "chunks": chunks,
            "index": new_index,
            "bm25": new_bm25,
            "doc_indexes": doc_indexes,
            "records": records,
            "search_texts": search_texts,
            "lexical_texts": lexical_texts,
            "v2_meta": v2_meta,
            # Every derived structure must see the same active projection as
            # dense/BM25.  Otherwise draft/superseded admission rows could
            # influence deterministic eligibility without being searchable.
            "derived_docs": derived_docs,
            "program_roster": _program_roster_from_records(derived_docs),
            "vector_generation": vector_generation,
        }

    def _record_generation_failure(
        self, collection_name: str, exc: Exception
    ) -> None:
        with self._state_lock:
            has_active_generation = bool(
                collection_name in self._chunks
                and collection_name in self._indexes
                and len(self._indexes[collection_name])
                == len(self._chunks[collection_name])
            )
            target = (
                self._refresh_errors
                if has_active_generation else self._load_errors
            )
            target[collection_name] = (
                "no_chunks" if isinstance(exc, ValueError)
                else type(exc).__name__
            )
        log.warning(
            "⚠️ Failed to build indexes for '%s': %s", collection_name, exc
        )

    def _publish_empty(
        self, collection_name: str, rebuild_admissions: bool
    ) -> None:
        with self._state_lock:
            self._chunks.pop(collection_name, None)
            self._indexes.pop(collection_name, None)
            self._bm25.pop(collection_name, None)
            self._chunk_doc_indexes.pop(collection_name, None)
            self._chunk_records.pop(collection_name, None)
            self._search_texts.pop(collection_name, None)
            self._lexical_texts.pop(collection_name, None)
            self._v2_meta.pop(collection_name, None)
            self._v2_level_by_chunk.pop(collection_name, None)
            self._v2_canonical_by_chunk.pop(collection_name, None)
            self._program_rosters.pop(collection_name, None)
            self._vector_generations.pop(collection_name, None)
            self._planning_catalog_cache = None
            self._load_errors.pop(collection_name, None)
            self._refresh_errors.pop(collection_name, None)
            self._admissions.remove_collection(
                collection_name, rebuild=False
            )
        if rebuild_admissions:
            self._rebuild_admissions()
        if self._vector_store.enabled:
            namespace = f"uploaded::{collection_name}"
            try:
                vector_publication.retire(namespace)
                self._vector_store.delete_namespace(namespace)
            except Exception as exc:
                log.warning(
                    "⚠️ تعذر تنظيف Qdrant للمصدر '%s' (%s).",
                    collection_name,
                    type(exc).__name__,
                )

    def _publish_generation(
        self,
        collection_name: str,
        docs: list[dict],
        generation: dict,
        rebuild_admissions: bool,
    ) -> None:
        # One atomic publication point after dense + lexical indexes are both
        # complete. Searches take the same lock and therefore see either the
        # old generation or this new one, never an in-between mixture.
        with self._state_lock:
            # Extraction evaluates before assignment inside AdmissionCatalog;
            # do it before publishing chunk/index dictionaries so malformed
            # structured data cannot leave a half-published generation.
            self._admissions.replace_collection(
                collection_name,
                generation.get("derived_docs") or docs,
                rebuild=False,
            )
            chunks = generation["chunks"]
            self._chunks[collection_name] = chunks
            self._indexes[collection_name] = generation["index"]
            self._bm25[collection_name] = (generation["bm25"], chunks)
            self._chunk_doc_indexes[collection_name] = generation["doc_indexes"]
            records = generation["records"]
            if records:
                self._chunk_records[collection_name] = records
            else:
                self._chunk_records.pop(collection_name, None)
            search_texts = generation.get("search_texts") or chunks
            if search_texts is not chunks:
                self._search_texts[collection_name] = search_texts
            else:
                self._search_texts.pop(collection_name, None)
            lexical_texts = generation.get("lexical_texts") or chunks
            if lexical_texts is not chunks:
                self._lexical_texts[collection_name] = lexical_texts
            else:
                self._lexical_texts.pop(collection_name, None)
            v2_meta = generation.get("v2_meta") or []
            if v2_meta:
                self._v2_meta[collection_name] = v2_meta
                self._v2_level_by_chunk[collection_name] = {
                    chunk: meta["degree_level"]
                    for chunk, meta in zip(chunks, v2_meta)
                    if meta.get("degree_level")
                }
                self._v2_canonical_by_chunk[collection_name] = {
                    chunk: str(meta["canonical_id"])
                    for chunk, meta in zip(chunks, v2_meta)
                    if meta.get("canonical_id")
                }
            else:
                self._v2_meta.pop(collection_name, None)
                self._v2_level_by_chunk.pop(collection_name, None)
                self._v2_canonical_by_chunk.pop(collection_name, None)
            program_roster = tuple(generation.get("program_roster") or ())
            if program_roster:
                self._program_rosters[collection_name] = program_roster
            else:
                self._program_rosters.pop(collection_name, None)
            vector_generation = generation.get("vector_generation")
            if vector_generation is not None:
                self._vector_generations[collection_name] = vector_generation
            else:
                self._vector_generations.pop(collection_name, None)
            self._planning_catalog_cache = None
            self._load_errors.pop(collection_name, None)
            self._refresh_errors.pop(collection_name, None)
        vector_generation = generation.get("vector_generation")
        if vector_generation is not None and self._vector_store.primary:
            try:
                publication = vector_publication.activate(
                    vector_generation.namespace,
                    vector_generation.generation,
                    count=vector_generation.count,
                    physical_collection=vector_generation.physical_collection,
                )
                self._vector_store.delete_generations_except(
                    vector_generation.namespace,
                    {
                        vector_generation.generation,
                        str((publication or {}).get("previous_generation") or ""),
                    },
                )
            except Exception as exc:
                self._vector_store.note_failure(exc)
                with self._state_lock:
                    if (
                        self._vector_generations.get(collection_name)
                        == vector_generation
                    ):
                        self._vector_generations.pop(collection_name, None)
                # The local generation and its exact legacy matrix are already
                # complete. Do not roll back user-visible content merely
                # because the migration pointer is temporarily unavailable.
                log.warning(
                    "⚠️ تعذر تحديث Qdrant generation pointer للمصدر '%s' "
                    "(%s).",
                    collection_name,
                    type(exc).__name__,
                )
        log.info("✅ Indexed uploaded file '%s' (%d chunks).", collection_name, len(chunks))
        if rebuild_admissions:
            self._rebuild_admissions()

    def upload_json(self, collection_name: str, json_data) -> dict:
        col = get_uploaded_collection(collection_name)
        if isinstance(json_data, dict):
            json_data = [json_data]
        if not isinstance(json_data, list):
            raise ValueError("محتوى الملف يجب أن يكون JSON object أو array.")
        cleaned = []
        for item in json_data:
            if isinstance(item, dict):
                item_copy = copy.deepcopy(item)
                item_copy.pop("_id", None)
                cleaned.append(item_copy)
            else:
                cleaned.append({"value": item})
        # تحقق iug_kb_v2 قبل أي بناء: سجل فاسد يرفض الملف كاملاً بـValueError
        # واضحة (رقم السجل + الحقل الناقص) تصل الأدمن كما هي عبر 400 —
        # لا تُبتلع في رسالة الفهرسة العامة.
        if kb_v2.is_v2_payload(cleaned):
            kb_v2.validate_records(cleaned)
        # Build the entire next generation before touching the live Mongo
        # collection. During this potentially slow embeddings call both the
        # database and runtime continue serving the previous version.
        try:
            generation = (
                self._build_generation(collection_name, cleaned)
                if cleaned else None
            )
        except Exception as exc:
            self._record_generation_failure(collection_name, exc)
            raise RuntimeError(
                f"فشلت فهرسة '{collection_name}'؛ بقيت النسخة السابقة فعّالة."
            ) from exc

        previous = [copy.deepcopy(item) for item in col.find({})]
        try:
            col.drop()
            if cleaned:
                col.insert_many(cleaned)
            if generation is None:
                self._publish_empty(collection_name, rebuild_admissions=True)
            else:
                self._publish_generation(
                    collection_name, cleaned, generation,
                    rebuild_admissions=True,
                )
        except Exception as exc:
            # Runtime publication happens only after all potentially failing
            # build work. Restore Mongo if its final commit/publish still fails.
            col.drop()
            if previous:
                col.insert_many(previous)
            raise RuntimeError(
                f"فشلت فهرسة '{collection_name}'؛ بقيت النسخة السابقة فعّالة."
            ) from exc
        return {"inserted": len(cleaned), "collection": collection_name}

    def delete(self, collection_name: str) -> bool:
        drop_uploaded_collection(collection_name)
        name_vocabulary.forget(collection_name)
        with self._state_lock:
            self._chunks.pop(collection_name, None)
            self._indexes.pop(collection_name, None)
            self._bm25.pop(collection_name, None)
            self._chunk_doc_indexes.pop(collection_name, None)
            self._chunk_records.pop(collection_name, None)
            self._search_texts.pop(collection_name, None)
            self._lexical_texts.pop(collection_name, None)
            self._v2_meta.pop(collection_name, None)
            self._v2_level_by_chunk.pop(collection_name, None)
            self._v2_canonical_by_chunk.pop(collection_name, None)
            self._program_rosters.pop(collection_name, None)
            self._vector_generations.pop(collection_name, None)
            self._planning_catalog_cache = None
            self._load_errors.pop(collection_name, None)
            self._refresh_errors.pop(collection_name, None)
            self._admissions.remove_collection(collection_name, rebuild=False)
        self._rebuild_admissions()
        # المتجهات المخزّنة دائمياً (قرص/Mongo) تُحذف مع مصدرها — لا يتيمة تبقى.
        # (بنفس الاسم المسبوق الذي خُزّنت به — الاسم المجرد كان يحذف مفتاحاً خاطئاً)
        index_store.delete(_index_name(collection_name, version="v1"))
        index_store.delete(_index_name(collection_name, version="v2"))
        index_store.delete(_index_name(collection_name, version="kb2"))
        index_store.delete(_index_name(collection_name, version="kb3"))
        if self._vector_store.enabled:
            namespace = f"uploaded::{collection_name}"
            try:
                vector_publication.retire(namespace)
                self._vector_store.delete_namespace(namespace)
            except Exception as exc:
                log.warning(
                    "⚠️ تعذر حذف Qdrant للمصدر '%s' (%s).",
                    collection_name,
                    type(exc).__name__,
                )
        return True

    def reload(self, collection_name: str) -> bool:
        try:
            return self.load_one(collection_name)
        except Exception:
            return False

    # ── state queries ─────────────────────────────────────────────────────

    def is_empty(self) -> bool:
        with self._state_lock:
            return not self._chunks

    def has(self, collection_name: str) -> bool:
        with self._state_lock:
            return collection_name in self._chunks

    def chunks_of(self, collection_name: str) -> List[str]:
        with self._state_lock:
            return list(self._chunks.get(collection_name, []))

    def records_of(self, collection_name: str) -> list[ChunkRecord]:
        with self._state_lock:
            return list(self._chunk_records.get(collection_name, []))

    @property
    def index_ready(self) -> bool:
        with self._state_lock:
            return not self._load_errors and all(
                name in self._indexes
                and len(self._indexes[name]) == len(chunks)
                and name in self._bm25
                and self._bm25[name][1] is chunks
                for name, chunks in self._chunks.items()
            )

    @property
    def failed_sources(self) -> list[str]:
        with self._state_lock:
            return sorted(self._load_errors)

    @property
    def failed_refresh_sources(self) -> list[str]:
        with self._state_lock:
            return sorted(self._refresh_errors)

    @property
    def dense_index_report(self) -> dict:
        """Read-only census of which loaded collections still have a usable
        dense matrix.

        When an embedding-profile change invalidates the persisted matrices,
        retrieval does not fail — ``search_all_candidates`` substitutes a zero
        dense vector and the answer quietly degrades to BM25 alone. Counting
        the gap here is what turns that state into something readiness can
        report instead of something guessed from answer quality.
        """
        with self._state_lock:
            collections = len(self._chunks)
            chunks_total = 0
            covered = 0
            chunks_covered = 0
            for name, chunks in self._chunks.items():
                chunks_total += len(chunks)
                index = self._indexes.get(name)
                if (
                    index is not None
                    and getattr(index, "size", 0)
                    and len(index) == len(chunks)
                ):
                    covered += 1
                    chunks_covered += len(chunks)
        return {
            "collections": collections,
            "collections_with_dense_index": covered,
            "chunks": chunks_total,
            "chunks_with_dense_index": chunks_covered,
        }

    @property
    def index_version(self) -> str:
        with self._state_lock:
            digest = hashlib.sha256()
            digest.update(config.embedding_profile(query=False).encode("utf-8"))
            for name in sorted(self._chunks):
                digest.update(b"\x00")
                digest.update(name.encode("utf-8"))
                digest.update(b"\x00")
                digest.update(
                    index_store.fingerprint(
                        self._search_texts.get(name, self._chunks[name])
                    ).encode("ascii")
                )
            return digest.hexdigest()

    def degree_level_of(self, chunk: str) -> Optional[str]:
        """مرحلة المقطع من metadata سجله (مسار v2) — bachelor/masters/phd.

        ملفات v2 تخلط المراحل في ملف واحد فلا يصلح اسم الملف دليلاً؛
        chatbot._chunk_level يسأل هنا أولاً ثم يسقط لاسم الملف للقديم."""
        with self._state_lock:
            for level_map in self._v2_level_by_chunk.values():
                level = level_map.get(chunk)
                if level:
                    return level
        return None

    def canonical_id_of(self, chunk: str) -> Optional[str]:
        """معرّف السجل القانوني للمقطع (مسار v2) — يُستخدم لإزالة التكرار."""
        with self._state_lock:
            for id_map in self._v2_canonical_by_chunk.values():
                canonical_id = id_map.get(chunk)
                if canonical_id:
                    return canonical_id
        return None

    def _dedupe_by_canonical(
        self, candidates: List[RetrievalCandidate]
    ) -> List[RetrievalCandidate]:
        """Cap canonical dominance without deleting useful hierarchy children."""
        with self._state_lock:
            id_maps = list(self._v2_canonical_by_chunk.values())
            record_by_text = {
                record.text: record
                for records in self._chunk_records.values()
                for record in records
            }
        if not id_maps:
            return candidates
        counts: dict[str, int] = {}
        result: List[RetrievalCandidate] = []
        for candidate in candidates:
            canonical_id = None
            for id_map in id_maps:
                canonical_id = id_map.get(candidate.text)
                if canonical_id:
                    break
            if canonical_id:
                record = record_by_text.get(candidate.text)
                limit = 2 if record and record.kind.startswith("child:") else 1
                if counts.get(canonical_id, 0) >= limit:
                    continue
                counts[canonical_id] = counts.get(canonical_id, 0) + 1
            result.append(candidate)
        return result

    def candidate_metadata_for_chunks(self, chunks: List[str]) -> list[dict]:
        def record_payload(record: ChunkRecord) -> dict:
            return {
                "chunk_id": record.chunk_id,
                "parent_id": record.parent_id,
                "source": record.source,
                "doc_index": record.doc_index,
                "kind": record.kind,
                **record.metadata,
            }

        def v2_payload(name: str, meta: dict) -> dict:
            return {
                "chunk_id": f"{meta.get('canonical_id')}#chunk0",
                "parent_id": meta.get("canonical_id"),
                "source": name,
                "doc_index": None,
                "kind": meta.get("record_type"),
                "canonical_id": meta.get("canonical_id"),
                "record_type": meta.get("record_type"),
                "domain": meta.get("domain"),
                "faculty": meta.get("faculty"),
                "program": meta.get("program"),
                "degree_level": meta.get("degree_level"),
                "verified_at": meta.get("verified_at"),
            }

        def compact(value: str) -> str:
            return " ".join(normalize_arabic(value).split())

        def identity_signature(value: str) -> str:
            """Stable source/title/answer prefix surviving field projection.

            Structured projection, resource redaction and context trimming can
            change an evidence string after retrieval. Exact text lookup then
            loses its canonical ID even though the source record is still
            visibly present. A short semantic-free signature restores only
            observability; it never changes ranking or answer evidence.
            """
            lines = []
            for raw in value.splitlines():
                line = raw.strip()
                if not line:
                    continue
                if line.startswith((
                    "[chunk_id:", "[المقطع ", "[سياق السجل الأب]",
                    "النطاق:", "ملاحظات:", "التواصل:", "المصدر:",
                    "السريان:", "بيانات منظمة:", "data.",
                )):
                    continue
                lines.append(line)
                # Source + title + first answer line are sufficiently specific.
                if len(lines) >= 3:
                    break
            if len(lines) < 2:
                return ""
            if len(lines) >= 3:
                lines[2] = lines[2][:180]
            return compact("\n".join(lines))

        with self._state_lock:
            lookup = {
                record.text: record
                for records in self._chunk_records.values()
                for record in records
            }
            # مسار v2 لا يملك ChunkRecord — هويته القانونية في _v2_meta.
            # بدونها كانت ميتاداتا مرشحي v2 تصل الطبقات العليا فارغةً كلياً
            # فيسقط ربط الكيان إلى مطابقة نصية (تدقيق 2026-07-24، C5).
            v2_lookup = {}
            for name, metas in self._v2_meta.items():
                for chunk_text, meta in zip(self._chunks.get(name, []), metas):
                    v2_lookup[chunk_text] = (name, meta)
            known_entries: list[tuple[str, dict, str]] = []
            known_texts = set()
            for records in self._chunk_records.values():
                for record in records:
                    known_entries.append((
                        record.text,
                        record_payload(record),
                        identity_signature(record.text),
                    ))
                    known_texts.add(record.text)
            for chunk_text, (name, meta) in v2_lookup.items():
                if chunk_text in known_texts:
                    continue
                known_entries.append((
                    chunk_text,
                    v2_payload(name, meta),
                    identity_signature(chunk_text),
                ))
        result = []
        for chunk in chunks:
            record = lookup.get(chunk)
            if record is not None:
                result.append(record_payload(record))
                continue
            v2_hit = v2_lookup.get(chunk)
            if v2_hit is not None:
                name, meta = v2_hit
                result.append(v2_payload(name, meta))
                continue
            # The chunk may be a projected or trimmed envelope containing one
            # or more original evidence records. Keep one aligned metadata row
            # for downstream deduplication and expose every constituent inside
            # it for diagnostics/evaluation.
            compact_chunk = compact(chunk)
            matches: list[tuple[int, int, dict]] = []
            for original, metadata, signature in known_entries:
                position = chunk.find(original)
                strength = len(original)
                if position < 0 and signature:
                    position = compact_chunk.find(signature)
                    strength = len(signature)
                if position >= 0:
                    matches.append((position, -strength, metadata))
            matches.sort(key=lambda item: (item[0], item[1]))
            constituents = []
            seen_ids = set()
            for _position, _strength, metadata in matches:
                identity = (
                    metadata.get("chunk_id")
                    or metadata.get("canonical_id")
                    or (
                        metadata.get("source"),
                        metadata.get("doc_index"),
                        metadata.get("kind"),
                    )
                )
                if identity in seen_ids:
                    continue
                seen_ids.add(identity)
                constituents.append(dict(metadata))
            if constituents:
                primary = dict(constituents[0])
                primary["metadata_match"] = "constituent_signature"
                primary["constituents"] = constituents
                primary["canonical_ids"] = list(dict.fromkeys(
                    str(item.get("canonical_id"))
                    for item in constituents
                    if item.get("canonical_id")
                ))
                result.append(primary)
                continue
            # Structured admission facts are computed from the canonical
            # programme catalogue, so their displayed text is intentionally
            # not an original v2 evidence string. Restore observability by
            # matching only an exact programme + degree inside the same
            # source. This does not affect retrieval scores or prompt content.
            if (
                "نتيجه قبول منظمه" in compact_chunk
                or "الحد الادني" in compact_chunk
            ):
                degree_markers = {
                    "bachelor": ("بكالوريوس", "bachelor"),
                    "masters": ("ماجستير", "masters", "master"),
                    "phd": ("دكتوراه", "phd", "doctorate"),
                }
                structured_matches = []
                for _original, metadata, _signature in known_entries:
                    if metadata.get("record_type") != "academic_program":
                        continue
                    program = compact(str(metadata.get("program") or ""))
                    source = compact(str(metadata.get("source") or ""))
                    degree = str(metadata.get("degree_level") or "")
                    markers = degree_markers.get(degree, (degree,))
                    if (
                        not program
                        or program not in compact_chunk
                        or (source and source not in compact_chunk)
                        or (
                            degree
                            and not any(
                                compact(marker) in compact_chunk
                                for marker in markers if marker
                            )
                        )
                    ):
                        continue
                    structured_matches.append(dict(metadata))
                if structured_matches:
                    primary = dict(structured_matches[0])
                    primary["metadata_match"] = "structured_admission_fact"
                    primary["constituents"] = [
                        dict(item) for item in structured_matches
                    ]
                    primary["canonical_ids"] = list(dict.fromkeys(
                        str(item.get("canonical_id"))
                        for item in structured_matches
                        if item.get("canonical_id")
                    ))
                    result.append(primary)
                    continue
            result.append({
                "chunk_id": None, "parent_id": None, "source": None,
                "doc_index": None, "kind": None,
            })
        return result

    def expand_parent_chunks(
        self,
        chunks: List[str],
        *,
        max_additions: int = 4,
    ) -> tuple[List[str], int]:
        """Expand selected child chunks with bounded same-parent context.

        Search stays precise at child level; after selection the agent may add
        the overview and nearest siblings from the same source document.  This
        is retrieval-time hierarchical RAG rather than metadata-only tagging.
        """
        if max_additions <= 0 or not chunks:
            return list(chunks), 0
        with self._state_lock:
            by_text = {
                record.text: record
                for records in self._chunk_records.values()
                for record in records
            }
            by_parent: dict[str, list[ChunkRecord]] = {}
            for records in self._chunk_records.values():
                for record in records:
                    by_parent.setdefault(record.parent_id, []).append(record)

        result = list(chunks)
        selected = set(result)
        expanded_parents: set[str] = set()
        for chunk in chunks:
            record = by_text.get(chunk)
            if (
                record is None
                or not record.kind.startswith("child:")
                or record.parent_id in expanded_parents
            ):
                continue
            expanded_parents.add(record.parent_id)
            siblings = by_parent.get(record.parent_id, [])
            # A v2 child carries a compact parent summary even when there is
            # no separately indexed overview row.  Surface it only after the
            # precise child wins retrieval; indexing the summary itself would
            # let generic parent wording crowd atomic facts out of the top-k.
            if (
                record.parent_text
                and not any(item.kind == "overview" for item in siblings)
            ):
                parent_context = (
                    f"[ملف: {record.source}]\n"
                    f"[سياق السجل الأب]\n{record.parent_text}"
                )
                if parent_context not in selected:
                    result.append(parent_context)
                    selected.add(parent_context)
                    if len(result) - len(chunks) >= max_additions:
                        return result, len(result) - len(chunks)
            item_index = int(record.metadata.get("item_index", 0))
            siblings = sorted(
                siblings,
                key=lambda item: (
                    0 if item.kind == "overview" else 1,
                    abs(int(item.metadata.get("item_index", item_index)) - item_index),
                    item.chunk_id,
                ),
            )
            for sibling in siblings:
                if sibling.text in selected:
                    continue
                result.append(sibling.text)
                selected.add(sibling.text)
                if len(result) - len(chunks) >= max_additions:
                    return result, len(result) - len(chunks)
        return result, len(result) - len(chunks)

    def admission_context_lines(
        self,
        allowed_collections: Optional[set[str]] = None,
        *,
        branch: str | None = None,
        max_percentage: float | None = None,
    ) -> List[str]:
        """جدول قبول مضغوط مع إبقاء اسم المصدر مرة لكل مجموعة.

        تكرار «المصدر/الدرجة/الكلية…» في 113 سطراً رفع البرومت إلى عشرات
        آلاف المحارف وسبب ثلاث محاولات توليد. كذلك كانت عشرات البرامج ذات
        الشرط نفسه تُرسل كسطر لكل برنامج، فيسقط النموذج كليات كاملة عند
        التلخيص. نجمع البرامج التي تشترك في (المصدر، الكلية، الفروع، المفتاح)
        في سطر واحد؛ الحقائق الذرية تبقى نفسها بلا رسوم، لكن تصبح قابلة
        للمراجعة كليةً كليةً وبزمن توليد أقل.
        """
        with self._state_lock:
            facts = list(self._admissions.facts)
        # This digest is a table of numeric cutoffs.  Branch-only admission
        # constraints are evaluated by the structured eligibility path and do
        # not belong in a percentage table.
        facts = [fact for fact in facts if fact.min_percentage is not None]
        if allowed_collections is not None:
            facts = [f for f in facts if f.source in allowed_collections]
        if branch:
            normalized_branch = normalize_arabic(branch)
            facts = [
                fact for fact in facts
                if fact.branches and any(
                    normalize_arabic(value) == normalized_branch
                    for value in fact.branches
                )
            ]
        if max_percentage is not None:
            facts = [
                fact for fact in facts
                if fact.min_percentage <= max_percentage
            ]

        grouped: dict[
            tuple[str, str, tuple[str, ...], float], list[str]
        ] = {}
        for fact in facts:
            key = (
                fact.source,
                fact.faculty,
                tuple(fact.branches),
                float(fact.min_percentage),
            )
            programs = grouped.setdefault(key, [])
            if fact.program not in programs:
                programs.append(fact.program)

        lines: List[str] = []
        current_source = None
        for (source, faculty, branches_tuple, min_percentage), programs in sorted(
            grouped.items(),
            key=lambda item: (
                item[0][0], item[0][1], item[0][3], item[0][2], item[1],
            ),
        ):
            if source != current_source:
                current_source = source
                lines.append(f"[المصدر: {current_source}]")
            branches = "، ".join(branches_tuple) if branches_tuple else "غير محدد"
            program_text = "، ".join(programs)
            lines.append(
                f"{faculty} | البرامج: {program_text} | الفروع: {branches} | "
                f"الحد الأدنى: {min_percentage:g}%"
            )
        return lines

    def resolve_admission(
        self,
        question: str,
        allowed_collections: Optional[set[str]] = None,
    ) -> Optional[AdmissionResolution]:
        """Resolve an admission question from atomic structured facts, if confident."""
        with self._state_lock:
            collection_names = set(self._chunks)
        if allowed_collections is not None and allowed_collections != collection_names:
            # The structured catalog is a cross-file index. Until it supports
            # source masks, skip this shortcut whenever RBAC narrows sources.
            return None
        try:
            with self._state_lock:
                return self._admissions.resolve(question)
        except Exception as exc:
            log.warning("⚠️  Structured admission lookup failed: %s", exc)
            return None

    def evaluate_admission_eligibility(
        self,
        *,
        target: str,
        target_kind: str,
        rate: float | None,
        branch: str | None,
        degree: str | None,
        question: str,
        allowed_collections: Optional[set[str]] = None,
        provenance: dict | None = None,
    ) -> Optional[EligibilityEvaluation]:
        """Evaluate a named target over the authorized structured catalog."""
        with self._state_lock:
            facts = tuple(self._admissions.facts)
        return evaluate_eligibility(
            facts,
            target=target,
            target_kind=target_kind,
            rate=rate,
            branch=branch,
            degree=degree,
            question=question,
            allowed_collections=allowed_collections,
            provenance=provenance,
        )

    def evaluate_admission_discovery(
        self,
        *,
        rate: float | None,
        branch: str | None,
        degree: str | None,
        question: str = "",
        allowed_collections: Optional[set[str]] = None,
        provenance: dict | None = None,
    ) -> Optional[EligibilityResultSet]:
        """Enumerate authorized programs through the shared eligibility kernel."""
        with self._state_lock:
            facts = tuple(self._admissions.facts)
            permitted = (
                set(self._program_rosters)
                if allowed_collections is None else set(allowed_collections)
            )
            roster = tuple(
                dict(entry)
                for collection, entries in self._program_rosters.items()
                if collection in permitted
                for entry in entries
            )
        return evaluate_eligible_programs(
            facts,
            rate=rate,
            branch=branch,
            degree=degree,
            question=question,
            allowed_collections=allowed_collections,
            provenance=provenance,
            program_roster=roster or None,
        )

    def admission_eligibility_textual_support(
        self,
        evaluation: EligibilityEvaluation,
        *,
        max_chunks: int = 2,
    ) -> List[str]:
        return self.admission_textual_support(
            AdmissionResolution("", evaluation.facts),
            max_chunks=max_chunks,
        )

    def admission_textual_support(
        self,
        resolution: AdmissionResolution,
        *,
        max_chunks: int = 2,
    ) -> List[str]:
        """Return bounded narrative evidence for the exact resolved facts.

        Numeric admission facts deliberately stay compact.  Some programmes,
        however, attach an additional competitive step or aptitude test to
        that number.  When structured lookup short-circuits general search,
        retain the matching source record's narrative so the answer model does
        not present a preliminary threshold as final admission.  Selection is
        by source + raw document index, never by a broad semantic search.
        """
        if max_chunks <= 0 or not resolution.facts:
            return []

        narrative_markers = (
            "تنافسي",
            "تنافسيه",
            "اختبار القدرات",
            "شرط للتقدم",
            "لا يضمن القبول",
            "لا يعني القبول النهائي",
            "لا يوجد معدل ثابت",
            "حسب المنافسه",
        )
        wanted = list(dict.fromkeys(
            (fact.source, fact.doc_index)
            for fact in resolution.facts
            if fact.source and fact.doc_index >= 0
        ))
        support: List[str] = []
        with self._state_lock:
            for source, doc_index in wanted:
                records = self._chunk_records.get(source, [])
                candidates = [
                    record.text
                    for record in records
                    if record.doc_index == doc_index
                ]
                if not candidates:
                    candidates = [
                        chunk
                        for chunk, candidate_doc_index in zip(
                            self._chunks.get(source, []),
                            self._chunk_doc_indexes.get(source, []),
                        )
                        if candidate_doc_index == doc_index
                    ]
                for chunk in candidates:
                    normalized = normalize_arabic(chunk)
                    if not any(
                        marker in normalized for marker in narrative_markers
                    ):
                        continue
                    if chunk not in support:
                        support.append(chunk)
                    if len(support) >= max_chunks:
                        return support
        return support

    def list_files(self) -> List[dict]:
        with self._state_lock:
            return [
                {
                    "collection":   name,
                    "chunks_count": len(chunks),
                    "indexed":      (
                        name in self._indexes
                        and len(self._indexes[name]) == len(chunks)
                    ),
                }
                for name, chunks in sorted(self._chunks.items())
            ]

    def planning_catalog(
        self, allowed_collections: Optional[set[str]] = None
    ) -> List[dict]:
        """Return a bounded, content-free source map for query planning.

        The semantic planner needs to know which authorized sources and schema
        shapes actually exist, but it does not need document bodies.  Keeping
        this aggregate inside the store preserves RBAC and avoids copying the
        knowledge base into a planning prompt.
        """
        safe_metadata_fields = {
            "record_type", "domain", "faculty", "program", "degree_level",
            "academic_year", "branch", "registration_type",
            "transfer_scope",
        }
        with self._state_lock:
            permitted = (
                set(self._chunks)
                if allowed_collections is None
                else set(allowed_collections)
            )
            if self._planning_catalog_cache is None:
                built = []
                for name, chunks in sorted(self._chunks.items()):
                    metadata = list(self._v2_meta.get(name, []))
                    built.append({
                        "collection": name,
                        "chunks_count": len(chunks),
                        "indexed": bool(
                            name in self._indexes
                            and len(self._indexes[name]) == len(chunks)
                        ),
                        "record_types": sorted({
                            str(item.get("record_type")).strip()
                            for item in metadata
                            if item.get("record_type")
                        }),
                        "domains": sorted({
                            str(item.get("domain")).strip()
                            for item in metadata
                            if item.get("domain")
                        }),
                        "metadata_fields": sorted({
                            key
                            for item in metadata
                            for key, value in item.items()
                            if key in safe_metadata_fields
                            and value not in (None, "")
                        }),
                    })
                self._planning_catalog_cache = tuple(built)
            catalog = [
                {
                    **item,
                    "record_types": list(item["record_types"]),
                    "domains": list(item["domains"]),
                    "metadata_fields": list(item["metadata_fields"]),
                }
                for item in self._planning_catalog_cache
                if item["collection"] in permitted
            ]
            return enrich_source_catalog(catalog)

    def study_plan_evidence(
        self,
        question: str,
        *,
        program: str | None = None,
        degree_level: str = "bachelor",
        allowed_collections: Optional[set[str]] = None,
    ) -> List[str]:
        """Return the one exact programme record behind a study-plan claim.

        This is a corpus lookup, not an answer shortcut: the selected record
        is still passed to the final LLM.  Requiring one canonical programme
        and degree prevents a URL from a sibling programme or language
        variant from becoming evidence for the user's programme.
        """
        vocabulary = name_vocabulary.installed()
        requested_program = (
            vocabulary.official_name_as(program, "program")
            if program else vocabulary.official_name_in_as(question, "program")
        )
        expected = (
            vocabulary.resolve_as(requested_program, "program")
            if requested_program else None
        )
        if not expected:
            return []

        wanted_degree = normalize_arabic(str(degree_level or ""))
        with self._state_lock:
            permitted = (
                set(self._chunks)
                if allowed_collections is None
                else set(allowed_collections)
            )
            matches: list[tuple[str, str]] = []
            for collection_name in sorted(permitted):
                chunks = self._chunks.get(collection_name, [])
                metadata = self._v2_meta.get(collection_name, [])
                for chunk, item in zip(chunks, metadata):
                    if item.get("record_type") != "academic_program":
                        continue
                    actual = vocabulary.resolve_as(
                        item.get("program"), "program"
                    )
                    if actual != expected:
                        continue
                    actual_degree = normalize_arabic(str(
                        item.get("degree_level") or ""
                    ))
                    if (
                        wanted_degree
                        and actual_degree
                        and actual_degree != wanted_degree
                    ):
                        continue
                    identity = str(
                        item.get("canonical_id")
                        or item.get("record_id")
                        or hashlib.sha256(chunk.encode("utf-8")).hexdigest()
                    )
                    matches.append((identity, chunk))

        identities = {identity for identity, _chunk in matches}
        if len(identities) != 1:
            return []
        chunks = list(dict.fromkeys(
            chunk for _identity, chunk in matches
        ))
        linked = [
            chunk for chunk in chunks
            if any(marker in chunk for marker in _STUDY_PLAN_DATA_LINES)
        ]
        return linked[:1] or chunks[:1]

    def _usable_index(self, collection_name: str) -> Optional[np.ndarray]:
        """The file's index, only if it exists and still matches its chunks."""
        with self._state_lock:
            chunks = self._chunks.get(collection_name)
            index = self._indexes.get(collection_name)
        if (
            index is not None
            and getattr(index, "size", 0)
            and chunks is not None
            and len(index) == len(chunks)
        ):
            return index
        return None

    # ── search ────────────────────────────────────────────────────────────

    def _dense_values(
        self,
        collection_name: str,
        chunks: list[str],
        index: Optional[np.ndarray],
        query_vector: np.ndarray,
        generation: VectorGeneration | None,
    ) -> np.ndarray:
        if index is None or len(index) != len(chunks):
            return np.zeros(len(chunks), dtype=np.float32)
        legacy = (index @ query_vector).flatten()
        return self._vector_store.select_scores(
            namespace=f"uploaded::{collection_name}",
            generation=(generation.generation if generation is not None else None),
            query_vector=query_vector,
            legacy_scores=legacy,
        )

    def search_one_candidates(
        self,
        question: str,
        collection_name: str,
        top_k: int = config.TOP_K,
        threshold: float = config.SIM_THRESHOLD,
    ) -> List[RetrievalCandidate]:
        with self._state_lock:
            all_chunks = self._chunks[collection_name]
            index = self._indexes.get(collection_name)
            if index is not None and len(index) != len(all_chunks):
                index = None
            cached_bm25 = self._bm25.get(collection_name)
            if cached_bm25 is None or cached_bm25[1] is not all_chunks:
                # لملفات v2 يُبنى BM25 من نص البحث المحشو لا من نص الدليل.
                cached_bm25 = (
                    BM25(self._lexical_texts.get(
                        collection_name,
                        self._search_texts.get(collection_name, all_chunks),
                    )),
                    all_chunks,
                )
                self._bm25[collection_name] = cached_bm25
            lexical_index = cached_bm25[0]
            vector_generation = self._vector_generations.get(collection_name)
        q_vec = embed_query(question) if index is not None else None
        dense = (
            self._dense_values(
                collection_name,
                all_chunks,
                index,
                q_vec,
                vector_generation,
            )
            if index is not None
            else np.zeros(len(all_chunks), dtype=np.float32)
        )
        lexical = (
            lexical_index.scores(question)
            if config.HYBRID_ENABLED
            else np.zeros(len(all_chunks), dtype=np.float32)
        )
        candidates = hybrid_candidates(
            all_chunks, dense, lexical, top_k, threshold
        )
        if index is None:
            for candidate in candidates:
                candidate.metadata["lexical_only_fallback"] = True
        record_trace({
            "scope": "uploaded_file_candidates",
            "query": question,
            "collection": collection_name,
            "index_ready": index is not None,
            "candidates": [candidate.as_metadata() for candidate in candidates],
        })
        return candidates

    def search_one(
        self,
        question: str,
        collection_name: str,
        top_k: int = config.TOP_K,
        threshold: float = config.SIM_THRESHOLD,
    ) -> List[str]:
        return [
            candidate.text
            for candidate in self.search_one_candidates(
                question, collection_name, top_k, threshold
            )
        ]

    def search_all_candidates(
        self,
        question: str,
        top_k: int = config.TOP_K,
        threshold: float = config.SIM_THRESHOLD,
        allowed_collections: Optional[set[str]] = None,
        metadata_filter: Optional[dict] = None,
        query_vector: Optional[np.ndarray] = None,
    ) -> List[RetrievalCandidate]:
        """Search with explicit metadata policies at the store boundary."""
        strict_degree = bool(
            isinstance(metadata_filter, dict)
            and metadata_filter.get("strict_degree_level")
            and metadata_filter.get("degree_level")
        )
        if not strict_degree:
            return self._search_all_candidates_core(
                question,
                top_k,
                threshold,
                allowed_collections,
                metadata_filter,
                query_vector,
            )

        base_filter = dict(metadata_filter)
        base_filter.pop("strict_degree_level", None)
        base_filter.pop("strict_degree_field", None)
        expanded_k = max(int(top_k), min(40, int(top_k) * 4))
        values = self._search_all_candidates_core(
            question,
            expanded_k,
            threshold,
            allowed_collections,
            base_filter,
            query_vector,
        )
        from app.stage3_reliability_contract import (
            filter_strict_degree_candidates,
        )

        return filter_strict_degree_candidates(
            self,
            values,
            metadata_filter=metadata_filter,
            top_k=int(top_k),
        )

    def _search_all_candidates_core(
        self,
        question: str,
        top_k: int = config.TOP_K,
        threshold: float = config.SIM_THRESHOLD,
        allowed_collections: Optional[set[str]] = None,
        metadata_filter: Optional[dict] = None,
        query_vector: Optional[np.ndarray] = None,
    ) -> List[RetrievalCandidate]:
        q_vec = query_vector if query_vector is not None else embed_query(question)
        pool_chunks: List[str] = []
        pool_dense: List[np.ndarray] = []
        pool_lexical: List[np.ndarray] = []
        with self._state_lock:
            snapshot = []
            for name, chunks in sorted(self._chunks.items()):
                cached_bm25 = self._bm25.get(name)
                if cached_bm25 is None or cached_bm25[1] is not chunks:
                    # لملفات v2 يُبنى BM25 من نص البحث المحشو لا من الدليل.
                    cached_bm25 = (
                        BM25(self._lexical_texts.get(
                            name, self._search_texts.get(name, chunks)
                        )),
                        chunks,
                    )
                    self._bm25[name] = cached_bm25
                snapshot.append(
                    (
                        name,
                        chunks,
                        self._indexes.get(name),
                        cached_bm25[0],
                        list(self._v2_meta.get(name, [])),
                        self._vector_generations.get(name),
                    )
                )
        permitted = (
            {name for name, _, _, _, _, _ in snapshot}
            if allowed_collections is None
            else set(allowed_collections)
        )
        filter_used = False
        metadata_excluded = 0
        for (
            collection_name,
            chunks,
            index,
            lexical_index,
            metadata,
            vector_generation,
        ) in snapshot:
            if collection_name not in permitted:
                continue
            dense_values = (
                self._dense_values(
                    collection_name,
                    chunks,
                    index,
                    q_vec,
                    vector_generation,
                )
                if index is not None and len(index) == len(chunks)
                else np.zeros(len(chunks), dtype=np.float32)
            )
            lexical_values = (
                lexical_index.scores(question)
                if config.HYBRID_ENABLED
                else np.zeros(len(chunks), dtype=np.float32)
            )
            selected = list(range(len(chunks)))
            if metadata_filter and len(metadata) == len(chunks):
                selected = [
                    position for position, item in enumerate(metadata)
                    if self._metadata_matches(item, metadata_filter)
                ]
                filter_used = True
                # الاستبعاد قبل الترتيب لا يجوز أن يمرّ صامتاً: هو أكثر
                # أسباب «المعلومة غير متوفرة» خفاءً حين يُقصي سجلاً مطابقاً.
                metadata_excluded += len(chunks) - len(selected)
            pool_chunks.extend(chunks[position] for position in selected)
            pool_dense.append(dense_values[selected])
            pool_lexical.append(lexical_values[selected])

        if pool_chunks:
            dense = np.concatenate(pool_dense)
            lexical = np.concatenate(pool_lexical)
            candidates = hybrid_candidates(
                pool_chunks, dense, lexical, top_k, threshold
            )
            candidates = self._dedupe_by_canonical(candidates)
            confident = [
                candidate for candidate in candidates
                if not candidate.metadata.get("below_threshold")
            ]
            # كان الشرط «صفر مرشحين»: فلترٌ يعيد صفاً واحداً خاطئاً لكنه
            # واثق لم يكن يُطلق إعادة المحاولة أبداً، فيبقى السجل الصحيح
            # مستبعَداً قبل الترتيب أصلاً. صار الشرط «ضعيف» لا «فارغ».
            # كما أن إنقاذ الأرضية (below_threshold) لا يُحتسب ثقةً حتى لا
            # يبطل شبكة الأمان هذه.
            if metadata_filter and (
                len(confident) < config.METADATA_FILTER_MIN_CONFIDENT
            ):
                # A conservative filter may leave a non-empty pool whose
                # remaining rows still miss both confidence thresholds.  This
                # is semantically the same as zero filtered matches: retry the
                # same retrieval once over the full permitted corpus, reusing
                # the already-computed query vector.  It preserves HEAD's
                # anti-starvation safety net while retaining metadata speedups
                # on confident matches.
                record_trace({
                    "scope": "metadata_filter_retry",
                    "metadata_filter": metadata_filter or {},
                    "excluded_rows": metadata_excluded,
                    "confident_candidates": len(confident),
                    "min_confident_required": (
                        config.METADATA_FILTER_MIN_CONFIDENT
                    ),
                    "reason": (
                        "empty" if not candidates else "weak_filtered_result"
                    ),
                })
                return self.search_all_candidates(
                    question,
                    top_k,
                    threshold,
                    allowed_collections,
                    metadata_filter=None,
                    query_vector=q_vec,
                )
            has_usable_index = any(
                name in permitted
                and index is not None
                and len(index) == len(chunks)
                for name, chunks, index, _, _, _ in snapshot
            )
            if not candidates and not has_usable_index:
                # Compatibility/degraded mode for injected or pre-readiness
                # stores only. Production chat is gated by index_ready, so an
                # arbitrary slice can never be mistaken for a complete search.
                candidates = [
                    RetrievalCandidate(
                        text=chunk,
                        original_index=index,
                        dense_score=0.0,
                        bm25_score=0.0,
                        rrf_score=0.0,
                        fused_rank=index + 1,
                        source=name,
                        metadata={"degraded_fallback": True},
                    )
                    for name, chunks, _, _, _, _ in snapshot
                    if name in permitted
                    for index, chunk in enumerate(chunks)
                ][:top_k]
            record_trace({
                "scope": "uploaded_files_all_candidates",
                "query": question,
                "allowed_collection_count": len(permitted),
                "metadata_filter": metadata_filter or {},
                "metadata_filter_applied": filter_used,
                "metadata_filter_excluded_rows": metadata_excluded,
                "floor_rescued_candidates": sum(
                    1 for candidate in candidates
                    if candidate.metadata.get("floor_rescue")
                ),
                "degraded_fallback": bool(
                    candidates
                    and candidates[0].metadata.get("degraded_fallback")
                ),
                "candidates": [candidate.as_metadata() for candidate in candidates],
            })
            return candidates

        if metadata_filter and not pool_chunks:
            return self.search_all_candidates(
                question,
                top_k,
                threshold,
                allowed_collections,
                metadata_filter=None,
                query_vector=q_vec,
            )

        visible = [
            (name, chunks)
            for name, chunks, _, _, _, _ in snapshot
            if name in permitted
        ]
        per_file_quota = max(1, top_k // max(1, len(visible)))
        result: List[RetrievalCandidate] = []
        for collection_name, chunks in visible:
            for chunk in chunks[:per_file_quota]:
                result.append(RetrievalCandidate(
                    text=chunk,
                    original_index=len(result),
                    dense_score=0.0,
                    bm25_score=0.0,
                    rrf_score=0.0,
                    fused_rank=len(result) + 1,
                    source=collection_name,
                    metadata={"degraded_fallback": True},
                ))
                if len(result) >= top_k:
                    return result
        return result

    @staticmethod
    def _metadata_matches(metadata: dict, wanted: dict) -> bool:
        """Conservative pre-filter; callers fall back when it selects nothing."""
        degree = wanted.get("degree_level")
        if degree and metadata.get("degree_level") and (
            normalize_arabic(str(metadata["degree_level"]))
            != normalize_arabic(str(degree))
        ):
            return False

        record_types = {
            normalize_arabic(str(value))
            for value in (wanted.get("record_types") or [])
            if value
        }
        if record_types and metadata.get("record_type") and (
            normalize_arabic(str(metadata["record_type"])) not in record_types
        ):
            return False

        for key in (
            "faculty", "program", "branch", "academic_year",
            "registration_type", "transfer_scope",
        ):
            expected = wanted.get(key)
            actual = metadata.get(key)
            # Missing metadata does not hard-reject a legacy record.  A known
            # contradictory value does, and the caller retries without the
            # whole filter if it yields no confident candidates.
            if not expected or not actual:
                continue
            if key in _NAME_FIELDS:
                if _names_conflict(expected, actual):
                    return False
                continue
            if normalize_arabic(str(expected)) != normalize_arabic(str(actual)):
                return False

        entity = normalize_arabic(str(wanted.get("entity") or ""))
        entity_terms = [
            token[2:] if token.startswith("ال") and len(token) > 4 else token
            for token in entity.split()
            if len(token) >= 3
            and token not in {
                "كليه", "تخصص", "برنامج", "مفتاح", "قبول", "رسوم",
                "سعر", "ساعه", "الحد", "الادنى", "ادرس", "بدي",
            }
        ]
        if entity_terms:
            haystack = normalize_arabic(" ".join(
                str(metadata.get(key) or "")
                for key in ("program", "faculty")
            ))
            if wanted.get("strict_entity") and not haystack:
                return False
            if (
                haystack
                and not all(term in haystack for term in entity_terms)
                and not _entity_names_record(wanted.get("entity"), metadata)
            ):
                return False
        return True

    def search_all(
        self,
        question: str,
        top_k: int = config.TOP_K,
        threshold: float = config.SIM_THRESHOLD,
        allowed_collections: Optional[set[str]] = None,
        metadata_filter: Optional[dict] = None,
        query_vector: Optional[np.ndarray] = None,
    ) -> List[str]:
        return [
            candidate.text
            for candidate in self.search_all_candidates(
                question,
                top_k,
                threshold,
                allowed_collections,
                metadata_filter,
                query_vector,
            )
        ]
