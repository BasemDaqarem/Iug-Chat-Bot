from types import SimpleNamespace

import pytest

from app import name_vocabulary
from app.semantic_contract import (
    _invalid_reference_surface,
    _valid_history_anchors,
    install_semantic_contract,
)


@pytest.fixture(autouse=True)
def _install_contract_vocabulary():
    previous = name_vocabulary.installed()
    name_vocabulary.install(name_vocabulary.build([
        {
            "scope": {
                "faculty": "كلية الهندسة",
                "program": "هندسة الحاسوب",
            },
            "data": {
                "faculty_name": "كلية الهندسة",
                "program_name": "هندسة الحاسوب",
            },
        },
        {
            "scope": {"program": "التحويل الداخلي"},
            "data": {"program_name": "التحويل الداخلي"},
        },
    ]))
    try:
        yield
    finally:
        name_vocabulary.install(previous)


def _fake_planner_returning(result):
    def planner(*, completion, **kwargs):
        completion("system", '{"question":"placeholder"}', max_tokens=200)
        return {
            "status": "applied",
            "decision": "planned",
            "scope": "university",
            "answer_mode": "rag",
            "context_mode": result.get("context_mode", "independent"),
            "operation": result.get("operation", "lookup"),
            "domains": list(result.get("domains", ["programs"])),
            "requested_fields": list(result.get("requested_fields", ["programs"])),
            "entities": dict(result.get("entities", {})),
            "claims": [dict(item) for item in result.get("claims", [])],
            "metadata_filters": dict(result.get("metadata_filters", {})),
            "standalone_query": result.get("standalone_query", ""),
            "needs_clarification": result.get("needs_clarification", False),
            "unresolved_clauses": [],
        }

    return planner


def test_reference_surfaces_are_not_entities():
    for value in (
        "هادي",
        "الكلية هادي",
        "هذه الكلية",
        "فيها",
        "كم عددهم",
        "جوابك",
        "وضح",
        "بصراحة عندي سؤال",
    ):
        assert _invalid_reference_surface(value) is True

    assert _invalid_reference_surface("كلية الهندسة") is False
    assert _invalid_reference_surface("التحويل الداخلي") is False


def test_conversational_current_surface_is_rejected_through_full_contract():
    poisoned = {
        "context_mode": "independent",
        "operation": "list",
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {"program": "بصراحة عندي سؤال"},
        "claims": [{
            "canonical_field": "programs",
            "entity": "بصراحة عندي سؤال",
            "answer_type": "list",
            "confidence": 0.98,
            "refined_query": "تخصصات بصراحة عندي سؤال",
        }],
        "metadata_filters": {"program": "بصراحة عندي سؤال"},
    }
    module = SimpleNamespace(
        run_semantic_planner=_fake_planner_returning(poisoned)
    )
    install_semantic_contract(module)
    raw = """{
      "decision":"planned","confidence":0.99,"context_mode":"independent",
      "operation":"list","domains":["programs"],
      "requested_fields":["programs"],
      "entities":{"program":"بصراحة عندي سؤال"},
      "claims":[{"canonical_field":"programs","entity":"بصراحة عندي سؤال",
      "answer_type":"list","confidence":0.98}]
    }"""

    result = module.run_semantic_planner(
        question="بصراحة عندي سؤال",
        deterministic_plan={"context_mode": "independent"},
        recent_user_turns=[],
        recent_dialogue=[],
        completion=lambda *args, **kwargs: raw,
    )

    assert "program" not in result["entities"]
    assert result["claims"][0]["entity"] is None
    assert "program" not in result["metadata_filters"]
    assert result["semantic_contract"]["model_subject_valid"] is False


def test_unlisted_conversational_surface_cannot_gain_academic_authority():
    poisoned = {
        "context_mode": "independent",
        "operation": "list",
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {"program": "ممكن اسأل شغلة"},
        "claims": [{
            "canonical_field": "programs",
            "entity": "ممكن اسأل شغلة",
            "answer_type": "list",
            "confidence": 0.99,
        }],
        "metadata_filters": {"program": "ممكن اسأل شغلة"},
    }
    module = SimpleNamespace(
        run_semantic_planner=_fake_planner_returning(poisoned)
    )
    install_semantic_contract(module)
    raw = """{
      "decision":"planned","confidence":0.99,"context_mode":"independent",
      "operation":"list","domains":["programs"],
      "requested_fields":["programs"],
      "entities":{"program":"ممكن اسأل شغلة"},
      "claims":[{"canonical_field":"programs","entity":"ممكن اسأل شغلة",
      "answer_type":"list","confidence":0.99}]
    }"""

    result = module.run_semantic_planner(
        question="ممكن اسأل شغلة",
        deterministic_plan={"context_mode": "independent"},
        recent_user_turns=[],
        recent_dialogue=[],
        completion=lambda *args, **kwargs: raw,
    )

    assert result["entities"] == {}
    assert result["claims"][0]["entity"] is None
    assert result["metadata_filters"] == {}
    assert result["semantic_contract"]["action"] == "none"


def test_history_anchor_skips_poisoned_reference_turns():
    dialogue = [
        {
            "role": "user",
            "text": "ما معدل القبول في كلية الهندسة؟",
            "planning_summary": {
                "domains": ["admissions"],
                "entity_candidates": ["كلية الهندسة"],
                "claims": [
                    {
                        "canonical_field": "admission_cutoff",
                        "entity": "كلية الهندسة",
                    }
                ],
            },
        },
        {"role": "assistant", "text": "80%"},
        {
            "role": "user",
            "text": "كم تخصص في الكلية هادي؟",
            "planning_summary": {
                "domains": ["programs"],
                "entity_candidates": ["هادي"],
                "claims": [
                    {"canonical_field": "programs", "entity": "هادي"}
                ],
            },
        },
        {"role": "assistant", "text": "غير موثق"},
        {
            "role": "user",
            "text": "وضح",
            "planning_summary": {
                "domains": ["general"],
                "entity_candidates": ["وضح"],
                "claims": [
                    {"canonical_field": "general", "entity": "وضح"}
                ],
            },
        },
        {"role": "assistant", "text": "..."},
    ]

    anchors = _valid_history_anchors(dialogue)
    assert anchors
    assert anchors[0]["value"] == "كلية الهندسة"
    assert all(item["value"] not in {"هادي", "وضح"} for item in anchors)


def test_valid_raw_semantic_subject_is_not_overwritten_by_bad_anchor():
    bad_effective = {
        "context_mode": "assistant_reference",
        "operation": "explain",
        "domains": ["admissions", "procedures"],
        "requested_fields": ["requirements"],
        # Simulate the current post-processing bug.
        "entities": {"program": "وضح"},
        "claims": [
            {
                "canonical_field": "requirements",
                "entity": "وضح",
                "answer_type": "text",
                "confidence": 0.95,
                "refined_query": "وضحلي جوابك — وضح",
            }
        ],
        "standalone_query": "وضحلي جوابك — وضح",
    }
    module = SimpleNamespace(
        run_semantic_planner=_fake_planner_returning(bad_effective)
    )
    install_semantic_contract(module)

    raw_model = """{
      "decision": "planned",
      "scope": "university",
      "answer_mode": "rag",
      "context_mode": "followup",
      "operation": "explain",
      "domains": ["admissions", "procedures"],
      "requested_fields": ["requirements"],
      "entities": {"program": "التحويل الداخلي"},
      "standalone_query": "اشرح شروط التحويل الداخلي",
      "needs_clarification": false,
      "claims": [{
        "canonical_field": "requirements",
        "entity": "التحويل الداخلي",
        "answer_type": "text",
        "confidence": 0.95,
        "refined_query": "شروط التحويل الداخلي"
      }]
    }"""

    result = module.run_semantic_planner(
        question="وضحلي جوابك",
        deterministic_plan={"context_mode": "assistant_reference"},
        recent_user_turns=["ما شروط التحويل الداخلي؟", "وضح"],
        recent_dialogue=[
            {
                "role": "user",
                "text": "ما شروط التحويل الداخلي؟",
                "planning_summary": {
                    "domains": ["admissions"],
                    "entity_candidates": ["التحويل الداخلي"],
                    "claims": [
                        {
                            "canonical_field": "requirements",
                            "entity": "التحويل الداخلي",
                        }
                    ],
                },
            },
            {"role": "assistant", "text": "..."},
            {
                "role": "user",
                "text": "وضح",
                "planning_summary": {
                    "domains": ["general"],
                    "entity_candidates": ["وضح"],
                    "claims": [
                        {"canonical_field": "general", "entity": "وضح"}
                    ],
                },
            },
            {"role": "assistant", "text": "..."},
        ],
        completion=lambda *args, **kwargs: raw_model,
    )

    assert result["entities"]["program"] == "التحويل الداخلي"
    assert result["claims"][0]["entity"] == "التحويل الداخلي"
    assert result["context_mode"] == "followup"
    assert result["semantic_contract"]["action"] == "model"
    assert result["semantic_contract"]["model_grounding_source"] == "history"


def test_reference_only_model_entity_falls_back_to_last_valid_anchor():
    poisoned = {
        "context_mode": "independent",
        "operation": "count",
        "domains": ["programs"],
        "requested_fields": ["programs"],
        "entities": {"faculty": "هادي"},
        "claims": [
            {
                "canonical_field": "programs",
                "entity": "هادي",
                "answer_type": "count",
                "confidence": 0.96,
                "refined_query": "عدد التخصصات في كلية هادي",
            }
        ],
        "metadata_filters": {"faculty": "هادي"},
        "standalone_query": "كم تخصص في الكلية هادي؟",
    }
    module = SimpleNamespace(
        run_semantic_planner=_fake_planner_returning(poisoned)
    )
    install_semantic_contract(module)

    raw_model = """{
      "decision": "planned",
      "scope": "university",
      "answer_mode": "rag",
      "context_mode": "independent",
      "operation": "count",
      "domains": ["programs"],
      "requested_fields": ["programs"],
      "entities": {"faculty": "هادي"},
      "standalone_query": "كم تخصص في الكلية هادي؟",
      "needs_clarification": false,
      "claims": [{
        "canonical_field": "programs",
        "entity": "هادي",
        "answer_type": "count",
        "confidence": 0.96,
        "refined_query": "عدد التخصصات في كلية هادي"
      }]
    }"""

    result = module.run_semantic_planner(
        question="كم تخصص في الكلية هادي؟",
        deterministic_plan={"context_mode": "independent"},
        recent_user_turns=["ما معدل القبول في كلية الهندسة؟"],
        recent_dialogue=[
            {
                "role": "user",
                "text": "ما معدل القبول في كلية الهندسة؟",
                "planning_summary": {
                    "domains": ["admissions"],
                    "entity_candidates": ["كلية الهندسة"],
                    "claims": [
                        {
                            "canonical_field": "admission_cutoff",
                            "entity": "كلية الهندسة",
                        }
                    ],
                },
            },
            {"role": "assistant", "text": "80%"},
        ],
        completion=lambda *args, **kwargs: raw_model,
    )

    assert result["entities"]["faculty"] == "كلية الهندسة"
    assert result["claims"][0]["entity"] == "كلية الهندسة"
    assert result["metadata_filters"]["faculty"] == "كلية الهندسة"
    assert result["context_mode"] == "followup"
    assert result["semantic_contract"]["action"] == "history"


def test_corpus_alias_is_canonicalized_before_retrieval_state():
    previous = name_vocabulary.installed()
    vocabulary = name_vocabulary.build(
        [
            {
                "scope": {"faculty": "الاقتصاد والعلوم الإدارية"},
                "data": {"faculty_name": "الاقتصاد والعلوم الإدارية"},
            }
        ],
        texts=[
            "كلية التجارة أصبح اسمها: الاقتصاد والعلوم الإدارية"
        ],
    )
    name_vocabulary.install(vocabulary)
    try:
        surface_result = {
            "context_mode": "independent",
            "operation": "eligibility",
            "domains": ["admissions"],
            "requested_fields": ["admission_cutoff"],
            "entities": {"faculty": "كلية التجارة", "rate": 79.0},
            "claims": [
                {
                    "canonical_field": "admission_cutoff",
                    "entity": "كلية التجارة",
                    "answer_type": "eligibility",
                    "confidence": 0.95,
                    "refined_query": "هل معدل 79 يقبل كلية التجارة",
                }
            ],
            "metadata_filters": {"faculty": "كلية التجارة"},
            "standalone_query": "كلية التجارة معدل 79 قبول",
        }
        module = SimpleNamespace(
            run_semantic_planner=_fake_planner_returning(surface_result)
        )
        install_semantic_contract(module)

        raw_model = """{
          "decision": "planned",
          "scope": "university",
          "answer_mode": "rag",
          "context_mode": "independent",
          "operation": "eligibility",
          "domains": ["admissions"],
          "requested_fields": ["admission_cutoff"],
          "entities": {"faculty": "كلية التجارة", "rate": 79},
          "standalone_query": "هل معدل 79 يقبل كلية التجارة",
          "needs_clarification": false,
          "claims": [{
            "canonical_field": "admission_cutoff",
            "entity": "كلية التجارة",
            "answer_type": "eligibility",
            "confidence": 0.95,
            "refined_query": "هل معدل 79 يقبل كلية التجارة"
          }]
        }"""

        result = module.run_semantic_planner(
            question="طيب لو بدي أخش كلية التجارة ومعدلي 79% بأنقبل",
            deterministic_plan={"context_mode": "independent"},
            recent_user_turns=[],
            recent_dialogue=[],
            completion=lambda *args, **kwargs: raw_model,
        )

        assert result["entities"]["faculty"] == "الاقتصاد والعلوم الإدارية"
        assert result["claims"][0]["entity"] == "الاقتصاد والعلوم الإدارية"
        assert result["metadata_filters"]["faculty"] == "الاقتصاد والعلوم الإدارية"
        assert result["semantic_contract"]["action"] == "current_canonical"
    finally:
        name_vocabulary.install(previous)


def test_prompt_receives_structured_semantic_context_contract():
    seen = {}

    def fake_planner(*, completion, **kwargs):
        completion("base system", '{"question":"x"}')
        return {
            "status": "applied",
            "decision": "planned",
            "scope": "university",
            "answer_mode": "rag",
            "context_mode": "independent",
            "operation": "count",
            "domains": ["programs"],
            "requested_fields": ["programs"],
            "entities": {},
            "claims": [],
            "standalone_query": "",
            "needs_clarification": False,
            "unresolved_clauses": [],
        }

    def completion(system, payload, *args, **kwargs):
        import json

        seen["system"] = system
        seen["payload"] = json.loads(payload)
        return '{"decision":"planned","context_mode":"followup","operation":"count","entities":{},"claims":[]}'

    module = SimpleNamespace(run_semantic_planner=fake_planner)
    install_semantic_contract(module)
    module.run_semantic_planner(
        question="كم عددهم",
        deterministic_plan={"context_mode": "followup"},
        recent_user_turns=["ما تخصصات كلية الهندسة؟"],
        recent_dialogue=[
            {
                "role": "user",
                "text": "ما تخصصات كلية الهندسة؟",
                "planning_summary": {
                    "entity_candidates": ["كلية الهندسة"],
                    "claims": [
                        {"canonical_field": "programs", "entity": "كلية الهندسة"}
                    ],
                },
            }
        ],
        completion=completion,
    )

    contract = seen["payload"]["semantic_context_contract"]
    assert contract["reference_required"] is True
    assert contract["valid_history_anchors"][0]["value"] == "كلية الهندسة"
    assert "deterministic_plan مرجع مساعد فقط" in seen["system"]
