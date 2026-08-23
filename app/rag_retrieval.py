"""Retrieval execution for an already-projected QueryPlan.

This module owns query execution, soft source preferences, metadata filters,
and per-claim result merging. It does not interpret user intent or generate an
answer.
"""

from __future__ import annotations

from typing import List

from app import config, embeddings, query_rewrite
from app import rerank as rerank_mod
from app.text_norm import normalize_arabic


def search_all_for_question(
    self,
    question: str,
    top_k: int,
    allowed_collections: set[str] | None = None,
    metadata_filter: dict | None = None,
) -> List[str]:
    """Retrieve uploaded-file evidence, expanding ambiguous fee queries.

    Values remain fully data-driven: the expansion only asks the existing
    uploaded-files index for each degree level, then interleaves and
    deduplicates its results so both levels fit in the final context.
    """
    queries = [question]
    if self._is_generic_engineering_hourly_fee(question):
        queries.extend((
            f"{question} بكالوريوس",
            f"{question} ماجستير دراسات عليا",
        ))

    per_query_k = max(2, (top_k + len(queries) - 1) // len(queries))
    query_vectors = embeddings.embed_queries(queries)
    batches = []
    for query, query_vector in zip(queries, query_vectors):
        try:
            batches.append(self._uploaded.search_all(
                query,
                per_query_k,
                allowed_collections=allowed_collections,
                metadata_filter=metadata_filter,
                query_vector=query_vector,
            ))
        except TypeError as exc:
            # Backward-compatible adapter for injected stores/wrappers that
            # still implement the pre-v4 search signature.  Never swallow
            # an arbitrary TypeError raised by the search implementation.
            if "unexpected keyword argument" not in str(exc):
                raise
            if allowed_collections is None:
                batches.append(
                    self._uploaded.search_all(query, per_query_k)
                )
            else:
                batches.append(self._uploaded.search_all(
                    query,
                    per_query_k,
                    allowed_collections=allowed_collections,
                ))

    merged: List[str] = []
    seen = set()
    max_batch_size = max((len(batch) for batch in batches), default=0)
    for position in range(max_batch_size):
        for batch in batches:
            if position >= len(batch):
                continue
            chunk = batch[position]
            if chunk in seen:
                continue
            seen.add(chunk)
            merged.append(chunk)
            if len(merged) >= top_k:
                return merged
    return merged


def search_claims_for_plan(
    self,
    plan,
    top_k: int,
    allowed_collections: set[str] | None = None,
) -> List[str]:
    """Retrieve a reserved quota for every requested claim.

    One search *wave* may contain several claim queries; it still counts as
    one bounded retrieval attempt.  Round-robin merging prevents a strong
    fee match from evicting all admission-cutoff evidence (or vice versa).
    """
    claims = list(getattr(plan, "claims", []) or [])
    preferred_collections = set(
        getattr(plan, "preferred_collections", []) or []
    )
    preferred_record_types = set(
        getattr(plan, "preferred_record_types", []) or []
    )
    semantic_metadata_preferences = dict(
        getattr(plan, "semantic_metadata_filters", {}) or {}
    )
    if allowed_collections is not None:
        preferred_collections &= set(allowed_collections)

    def search_with_soft_source_preference(
        query: str,
        limit: int,
        metadata_filter: dict | None,
    ) -> List[str]:
        values = self._search_all_for_question(
            query,
            limit,
            allowed_collections,
            metadata_filter,
        )
        reserve_preferred_wave = bool(
            preferred_collections == {"university_profile"}
            and len(claims) == 1
            and getattr(claims[0], "canonical_field", None) == "general"
        )
        if reserve_preferred_wave:
            # A host-university overview preference cannot help if its source
            # never enters the global top-k window. Reserve one bounded wave
            # only for that general profile claim. Admission/fee preferences
            # keep their established route so neighbouring lifecycle records
            # cannot introduce a false programme-value conflict.
            preferred_values = self._search_all_for_question(
                query,
                limit,
                set(preferred_collections),
                metadata_filter,
            )
            values = list(dict.fromkeys([
                *values[:2],
                *preferred_values,
                *values[2:],
            ]))[:limit]
        has_soft_preferences = bool(
            preferred_collections
            or preferred_record_types
            or semantic_metadata_preferences
        )
        if not has_soft_preferences or len(values) < 2:
            return values
        metadata = self._uploaded.candidate_metadata_for_chunks(values)

        def metadata_values(item: dict, key: str) -> list:
            candidates = [item]
            candidates.extend(
                child for child in (item.get("constituents") or [])
                if isinstance(child, dict)
            )
            return [
                candidate.get(key)
                for candidate in candidates
                if candidate.get(key) not in (None, "")
            ]

        def matches_preference(item: dict, key: str, expected) -> bool:
            wanted = normalize_arabic(str(expected))
            return bool(wanted) and any(
                normalize_arabic(str(value)) == wanted
                for value in metadata_values(item, key)
            )

        def preference_score(item: dict) -> int:
            score = 0
            if any(
                value in preferred_collections
                for value in metadata_values(item, "source")
            ):
                score += 4
            if any(
                value in preferred_record_types
                for value in metadata_values(item, "record_type")
            ):
                score += 2
            score += sum(
                1
                for key, expected in semantic_metadata_preferences.items()
                if matches_preference(item, key, expected)
            )
            return score

        # LLM-owned routing hints may break ties, but they must not evict
        # the strongest semantic/lexical matches.  Keep two retrieval
        # anchors in place and reorder only the remaining candidates.
        # Every original candidate remains in the result exactly once.
        anchor_count = min(2, len(values))
        ranked_tail = sorted(
            range(anchor_count, len(values)),
            key=lambda position: (
                -preference_score(
                    metadata[position]
                    if position < len(metadata) else {}
                ),
                position,
            ),
        )
        return [
            *values[:anchor_count],
            *(values[position] for position in ranked_tail),
        ]

    if len(claims) <= 1:
        query = claims[0].retrieval_query if claims else plan.standalone_query
        try:
            return search_with_soft_source_preference(
                query,
                top_k,
                self._metadata_filter_for_claim(
                    plan, claims[0] if claims else None
                ),
            )
        except TypeError as exc:
            if "positional argument" not in str(exc):
                raise
            return self._search_all_for_question(
                query, top_k, allowed_collections
            )
    quota = max(2, (top_k + len(claims) - 1) // len(claims))
    candidate_k = max(quota, min(config.RERANK_CANDIDATES, quota * 2))
    # Warm all distinct claim-query vectors in one provider request.  Each
    # search below then hits the in-process cache instead of making a
    # sequential remote call.
    embeddings.embed_queries([
        claim.retrieval_query for claim in claims
    ])
    batches = []
    for claim in claims:
        try:
            values = search_with_soft_source_preference(
                claim.retrieval_query,
                candidate_k,
                self._metadata_filter_for_claim(plan, claim),
            )
        except TypeError as exc:
            if "positional argument" not in str(exc):
                raise
            values = self._search_all_for_question(
                claim.retrieval_query,
                candidate_k,
                allowed_collections,
            )
        if (
            config.RERANK_ENABLED
            and len(values) > quota
            and query_rewrite.candidates_support_query(
                claim.retrieval_query, values
            )
        ):
            reordered, status = rerank_mod.rerank_with_status(
                claim.retrieval_query, values, quota
            )
            if status == "applied":
                values = reordered
        batches.append(values[:quota])
    merged: List[str] = []
    seen = set()
    for position in range(max((len(batch) for batch in batches), default=0)):
        for batch in batches:
            if position >= len(batch):
                continue
            chunk = batch[position]
            if chunk in seen:
                continue
            seen.add(chunk)
            merged.append(chunk)
            if len(merged) >= top_k:
                return merged
    return merged


def metadata_filter_for_claim(plan, claim=None) -> dict:
    """Translate reliable planner fields into conservative index filters."""
    entities = getattr(plan, "entities", {}) or {}
    if not isinstance(entities, dict):
        entities = {
            "degree_level": getattr(entities, "degree_level", None),
        }
    field_name = getattr(claim, "canonical_field", None)
    record_types_by_field = {
        # مدوّنة v2 توثّق الرسوم في سجلات faq/admission_knowledge/procedure
        # أيضاً (الرسوم الثابتة الفصلية سجلُ أسئلةٍ شائعة): حصرُ الأنواع في
        # fee/academic_program/payment_method كان يستبعد السجل الموثّق قبل
        # الترتيب أصلاً فيسأل السؤال العام «كم الثوابت؟» بلا أي دليل. لا
        # يتغير top_k هنا: الترتيب هو من يختار، والقائمة تفتح الباب فقط.
        "fee": [
            "fee", "academic_program", "payment_method",
            "faq", "admission_knowledge", "procedure",
        ],
        "admission_cutoff": [
            "academic_program", "program_catalog",
            "admission_knowledge", "admission_rule",
        ],
        "branch": ["academic_program", "program_catalog", "admission_rule"],
        "programs": ["academic_program", "program_catalog"],
        "faculties": [],
        "scholarships": ["scholarship", "scholarship_policy"],
        "scholarship_rate": ["scholarship", "scholarship_policy"],
        "scholarship_retention": ["scholarship", "scholarship_policy"],
        # ملاحظة مثبتة تجريبياً: قصر ادعاءات الأشخاص على سجلات المناصب
        # (person_role/person_role_directory) يُصلح عمادات الخدمات لكنه
        # يُجوّع فرع البريد في الأسئلة المركّبة («مين العميد وشو ايميل
        # الكلية؟») فتتحول من ناجحة إلى مرفوضة — جُرّب وسُحب 2026-07-29.
        # إجراءات القبول الخارجية (التصديق/المعادلة/تصنيف الشهادة)
        # محفوظة أيضاً كسجلات admission_knowledge/admission_rule. حصر
        # الحقل في procedure/faq كان يخفي الدليل المطابق ثم يسمح لسجل
        # FAQ جديد قريب لغوياً أن يحتل السياق.
        "procedures": [
            "procedure", "payment_method", "faq",
            "admission_knowledge", "admission_rule",
        ],
        "documents": ["procedure", "faq", "admission_rule"],
        "requirements": [
            "academic_program", "program_catalog", "admission_rule",
            "admission_knowledge", "faq", "procedure",
        ],
    }
    scope = getattr(claim, "scope", {}) or {}
    raw_entity = getattr(claim, "entity", None)
    cleaned_entity = (
        query_rewrite.strip_admission_intent_tail(raw_entity)
        if raw_entity else None
    )
    # HEAD's fee-starvation fix intentionally keeps retrieved fee rows
    # available when entity matching fails.  A hard entity pre-filter
    # would run before that safety net and could hide the correct row, so
    # fee claims are narrowed only by degree/record type here.  The
    # existing downstream cleanup + loose match + fee fallback remains
    # authoritative.
    # سجلات الأشخاص تحمل جهتها في organizational_unit (وفي نص المنصب
    # نفسه: «عميد كلية الطب»)، لا في حقلي program/faculty اللذين يطابقهما
    # فلتر الكيان — فكان الفلتر يستبعد سجل العميد قبل الترتيب أصلاً
    # فيُجاب «غير موثق» رغم وجود السجل حرفياً (ثبت حياً: 10 من 18 عميداً،
    # بينما سؤال الدليل الجامع بلا كيان كان يسردهم كلهم صحيحين).
    # الترتيب وشروط الكيان في عقد الأدلة تبقى هي الحكم بعد الاسترجاع.
    # Scholarship eligibility labels (امتياز، أبناء الشهداء...) are
    # record categories, while faculty/program mentions describe the
    # student's context.  Binding either as a hard entity filter hid the
    # two authoritative scholarship rows even though lexical/vector
    # retrieval had them.  Category matching remains a ranking concern.
    non_exclusionary_entity_fields = {
        "fee", "people", "contact", "link", "scholarships",
        "scholarship_rate", "scholarship_retention",
    }
    filter_entity = (
        None
        if field_name in non_exclusionary_entity_fields
        else cleaned_entity or raw_entity
    )
    deterministic_record_types = record_types_by_field.get(field_name, [])
    # A link can belong to the named programme (for example a study
    # plan), or to the institution-wide action the user asked for (for
    # example the new-student application portal).  Keep entity/degree in
    # the semantic claim and retrieval query, but do not turn either into
    # a pre-ranking exclusion: doing so hid the authoritative admissions
    # portal from compound programme questions.
    filter_degree_level = None if field_name == "link" else (
        entities.get("degree_level")
        or (
            scope.get("degree_level")
            if isinstance(scope, dict) else None
        )
    )
    # Only code-owned field mappings are exclusionary.  The semantic
    # planner is intentionally advisory: its preferred record types and
    # metadata are applied as soft ordering hints in
    # ``_search_claims_for_plan``.  Turning them into an allow-list can
    # return a non-empty but wrong slice, so the ordinary empty-result
    # fallback never gets a chance to recover the authoritative record.
    result = {
        "degree_level": filter_degree_level,
        "record_types": deterministic_record_types,
        # Reuse HEAD's cleanup for non-fee claims; fee claims deliberately
        # defer entity binding to HEAD's anti-starvation path above.
        "entity": filter_entity,
        "strict_entity": bool(
            filter_entity and field_name == "requirements"
        ),
    }
    from app.stage3_reliability_contract import (
        apply_strict_degree_metadata,
    )

    return apply_strict_degree_metadata(result, plan, claim)

__all__ = [
    "search_all_for_question",
    "search_claims_for_plan",
    "metadata_filter_for_claim",
]
