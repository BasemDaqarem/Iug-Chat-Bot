# -*- coding: utf-8 -*-
"""ثوابت حجب الموارد الدقيقة: التواريخ يجب أن تنجو من حاجب الهواتف.

الانحدار المُصلَح (2026-08-23): كان ``_EXACT_PHONE_RE`` يبتلع التواريخ
بصيغها ISO والميلادي لأن شكلها يطابق نمط الأرقام المتسلسلة، فتصل أدلة
التقويم إلى التوليد مفرغة القيم («الدراسة: إلى ؛») ويجيب البوت بأن
المعلومة «غير موجودة في الأدلة المتاحة» رغم وجودها (L3-05/L3-01 حياً).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.query_rewrite import project_requested_exact_resources  # noqa: E402


def _project(chunk_text: str) -> str:
    out, _removed = project_requested_exact_resources([chunk_text], {"date"})
    return out[0]


def test_iso_dates_survive_contact_redaction():
    chunk = (
        "الفصل الدراسي الأول 2026/2027: الدراسة: 2026-09-19 إلى 2026-12-31؛ "
        "الاختبارات النهائية: 2027-01-02 إلى 2027-01-14؛ "
        "آخر موعد لإدخال الدرجات: 2027-01-21.\n"
        "التواصل: regist@iugaza.edu.ps — 0599123456"
    )
    projected = _project(chunk)
    assert "2026-09-19" in projected
    assert "2027-01-02" in projected
    assert "2027-01-14" in projected
    assert "2027-01-21" in projected


def test_dmy_dates_survive_contact_redaction():
    projected = _project(
        "تبدأ الدراسة يوم السبت 19/9/2026، والنهائيات من 2/1/2027 حتى 14/1/2027."
    )
    assert "19/9/2026" in projected
    assert "2/1/2027" in projected
    assert "14/1/2027" in projected


def test_phone_and_email_still_redacted():
    projected = _project(
        "للاستفسار: 0599123456 أو regist@iugaza.edu.ps"
    )
    assert "0599123456" not in projected
    assert "regist@" not in projected


def test_links_still_kept_when_requested():
    out, _removed = project_requested_exact_resources(
        ["التقويم: https://admission.iugaza.edu.ps/guide/academiccal/"],
        {"link", "contact"},
    )
    assert "https://admission.iugaza.edu.ps/guide/academiccal/" in out[0]
