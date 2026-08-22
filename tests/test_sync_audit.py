# -*- coding: utf-8 -*-
"""اختبارات ثوابت مدقق/ناشر تزامن المعرفة — بلا شبكة ولا Mongo (fakes فقط)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "أدوات"
sys.path.insert(0, str(ROOT))

from app.text_norm import normalize_arabic  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def audit():
    return _load("audit_sync", TOOLS / "تدقيق_التزامن.py")


@pytest.fixture(scope="module")
def publisher():
    return _load("publish_sync", TOOLS / "نشر_مفقودات_التزامن.py")


# ── موازنة صيغ التواريخ ────────────────────────────────────────────────────

def test_dmy_token_matches_iso_text(audit):
    variants = audit._token_match_variants(audit.normalize_arabic("19/9/2026"))
    assert "2026-09-19" in variants


def test_iso_date_in_haystack_is_found(audit):
    assert audit._token_in_text(
        audit.normalize_arabic("4/7/2026"), ("الدراسة: 2026-07-04 إلى 2026-08-20",)
    )


def test_non_date_token_unchanged(audit):
    variants = audit._token_match_variants(audit.normalize_arabic("91%"))
    assert "91%" in variants and len(variants) == 1


# ── أحكام المدقق ────────────────────────────────────────────────────────────

def _entry(sig_tokens, topic="معدل قبول الطب"):
    return {
        "file": "x.json",
        "topic": topic,
        "answer": "",
        "facts": [],
        "signature": sig_tokens,
    }


def _corpus(docs_by_col):
    out = {}
    for col, docs in docs_by_col.items():
        out[col] = [
            {
                "collection": col,
                "title": d.get("title", ""),
                "record_id": d.get("record_id", ""),
                "status": "active",
                "text": normalize_arabic(d.get("text", "")),
                "source_files": [],
            }
            for d in docs
        ]
    return out


def test_verdict_present_when_majority_facts_found(audit):
    corpus = _corpus({
        "admissions_and_registration": [
            {"title": "مفتاح الطب", "text": "مفتاح 91% للعام 2025/2026 علمي تنافسي"},
            {"title": "أخرى", "text": "96% أعوام سابقة موازي"},
        ],
    })
    res = audit.audit_entry(_entry(["91%", "96%", "2025/2026"]), corpus, None)
    assert res["verdict"] == "present"


def test_verdict_missing_when_nothing_matches(audit):
    corpus = _corpus({
        "scholarships": [{"title": "منحة", "text": "نسب منح متنوعة"}],
    })
    res = audit.audit_entry(_entry(["91%", "96%"]), corpus, None)
    assert res["verdict"] == "missing"
    # صفر أدلة في كل المجموعات => لا «أفضل مجموعة» أصلاً
    assert res["best_collection"] is None
    assert res["fact_ratio"] == 0.0


def test_zero_signature_uses_topic_overlap_not_auto_missing(audit):
    corpus = _corpus({
        "centers_and_deanships": [
            {"title": "العمادات المساندة في الجامعة",
             "text": "عمادة القبول والتسجيل وعمادة شؤون الطلبة"},
        ],
    })
    res = audit.audit_entry(_entry([], topic="العمادات المساندة في الجامعة"),
                            corpus, None)
    assert res["verdict"] in {"present", "partial"}


# ── دمج الناشر: الإضافية وال Idempotency ────────────────────────────────────

def _rec(cid):
    return {"canonical_id": cid, "record_id": f"{cid}_v1", "title": cid}


def test_merge_is_purely_additive(publisher):
    current = [_rec("a"), _rec("b")]
    merged, fresh, skipped = publisher.merge_additive(
        current, [_rec("c")]
    )
    ids = {r["canonical_id"] for r in merged}
    assert ids == {"a", "b", "c"}
    assert [r["canonical_id"] for r in fresh] == ["c"]
    assert skipped == []


def test_merge_skips_existing_canonical(publisher):
    current = [_rec("a")]
    merged, fresh, skipped = publisher.merge_additive(current, [_rec("a")])
    assert len(merged) == 1 and fresh == [] and skipped == ["a"]


def test_merge_never_duplicates_repeated_incoming(publisher):
    current = []
    merged, _, _ = publisher.merge_additive(
        current, [_rec("x"), _rec("x")]
    )
    assert len(merged) == 1


# ── سلامة مخطط الحزمة الفعلية الملتزمة بالمستودع ────────────────────────────

def test_committed_payload_passes_kb_v2_validation():
    from app import kb_v2

    payloads = sorted((ROOT / "data" / "sync_patches").glob("*.json"))
    assert payloads, "لا توجد حزم نشر ملتزمة — أضف حزمة واحدة على الأقل"
    for path in payloads:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["collection"], path.name
        kb_v2.validate_records(data["records"])
