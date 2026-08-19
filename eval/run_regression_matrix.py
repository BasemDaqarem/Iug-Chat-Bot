# -*- coding: utf-8 -*-
"""مشغّل مصفوفة الانحدار — نوعُ السؤال هو وحدة القياس، لا السؤال.

يقرأ ``eval/regression_matrix.json`` (وهو الموضع الوحيد الذي تسكن فيه نصوص
الأسئلة) ويشغّل كل نوع بصياغاته الأربع، ثم يطبع بطاقة النتيجة:

    ✅ نجحت الصياغات الأربع   ⚠️ بعضها فقط   ❌ فشل

قاعدة القبول: أيّ ✅ في التشغيل «قبل» يصير ❌ في «بعد» يردّ الجولة كلها.

التشغيل:
    PYTHONIOENCODING=utf-8 python eval/run_regression_matrix.py
    ... --rows A2,C4,D1        تشغيل أنواع بعينها
    ... --out reports/x.json   حفظ النتائج الخام
    ... --label before         وسمٌ يُكتب في الملف للمقارنة لاحقاً

الأنواع متعددة الأدوار (A3 و C1–C6) تُشغَّل كتسلسل في جلسة واحدة؛ الدور
الأخير هو الدور المقيس، و``variants`` تعيد التسلسل نفسه بصياغة أخرى له.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# أثر RAG الكامل يُطبع لكل دور؛ في تشغيل المصفوفة يُغرق بطاقة النتيجة.
os.environ.setdefault("LOG_LEVEL", "ERROR")
logging.getLogger().setLevel(logging.ERROR)

from app.chatbot import IUGChatbot  # noqa: E402
from app.sessions import SessionStore  # noqa: E402

MATRIX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "regression_matrix.json")
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_FACULTY_RE = re.compile(r"كلي[ةه]\s+\S+")
_PERCENT_RE = re.compile(r"(\d{2,3})\s*%")


# ── فحوص قابلة للقياس آلياً ──────────────────────────────────────────────
def _lines(answer: str) -> list[str]:
    return [line.strip() for line in answer.splitlines() if line.strip()]


def _list_lines(answer: str) -> list[str]:
    return [
        line for line in _lines(answer)
        if line.startswith(("-", "•", "*", "–")) or re.match(r"^\d+[.)]", line)
    ]


def _group_labels(answer: str) -> set[str]:
    """عناوين التجميع في قائمة: «كلية س» أو ما قبل النقطتين في كل سطر.

    كان العدّ يطابق «كلية …» حرفياً فقط، فيعدّ صفراً في جواب يجمّع
    بالكليات بلا كتابة الكلمة («- أصول الدين: …») — وهو تنسيقٌ صحيح.
    """
    labels = {match.strip() for match in _FACULTY_RE.findall(answer)}
    for line in _list_lines(answer) or _lines(answer):
        head = re.split(r"[:：|]", line, maxsplit=1)[0]
        head = head.lstrip("-•*– ").strip(" *#")
        if 3 <= len(head) <= 60:
            labels.add(head)
    return labels


def _normalized(text: str) -> str:
    from app.text_norm import normalize_arabic

    return normalize_arabic(text)


def _has_marker(answer: str, markers: list[str]) -> str | None:
    for marker in markers:
        if marker in answer:
            return marker
    return None


def _check(name, value, answer, markers, context) -> str | None:
    """تعيد وصف الفشل، أو None عند النجاح."""
    if name == "no_absence" and value:
        hit = _has_marker(answer, markers["absence"])
        return f"ادعاء غياب: «{hit}»" if hit else None
    if name == "no_refusal" and value:
        hit = _has_marker(answer, markers["refusal"])
        return f"امتناع: «{hit}»" if hit else None
    if name == "no_clarification" and value:
        hit = _has_marker(answer, markers["clarification"])
        return f"استيضاح: «{hit}»" if hit else None
    if name == "no_greeting" and value:
        hit = _has_marker(answer, markers["greeting"])
        return f"تحية بدل الجواب: «{hit}»" if hit else None
    if name == "has_excluded_section" and value:
        hit = _has_marker(answer, markers["excluded_section"])
        return None if hit else "لا قسم «غير متاحة»"
    if name == "expect_any_marker":
        hit = _has_marker(answer, markers[value])
        return None if hit else f"لا علامة من «{value}»"
    if name == "expect_any":
        hit = _has_marker(answer, list(value))
        return None if hit else f"لم يظهر أيٌّ من {value}"
    if name == "expect":
        missing = [item for item in value if item not in answer]
        return f"حقائق ناقصة: {missing}" if missing else None
    if name == "expect_not":
        present = [item for item in value if item in answer]
        return f"ظهر ما يجب ألا يظهر: {present}" if present else None
    if name == "min_chars":
        return None if len(answer) >= value else f"أقصر من {value} حرفاً"
    if name == "max_chars":
        return None if len(answer) <= value else f"أطول من {value} حرفاً"
    if name == "min_lines":
        found = len(_list_lines(answer)) or len(_lines(answer))
        return None if found >= value else f"أسطر القائمة {found} < {value}"
    if name == "min_faculties":
        found = len(_group_labels(answer))
        return None if found >= value else f"كليات مذكورة {found} < {value}"
    if name == "no_duplicate_lines" and value:
        items = _list_lines(answer)
        duplicates = len(items) - len(set(items))
        return f"أسطر مكررة: {duplicates}" if duplicates else None
    if name == "no_run_on_list" and value:
        for line in _lines(answer):
            if len(line) > 200 and line.count(" - ") >= 3:
                return "قائمة مسرودة في فقرة واحدة بفواصل «-»"
        return None
    if name == "min_numbers":
        found = len(set(_PERCENT_RE.findall(answer.translate(_ARABIC_INDIC))))
        if found >= value:
            return None
        digits = len(set(re.findall(r"\d{2,3}", answer.translate(_ARABIC_INDIC))))
        return None if digits >= value else f"قيم رقمية مميزة {digits} < {value}"
    if name == "cutoffs_at_most":
        text = answer.translate(_ARABIC_INDIC)
        head = text.split("غير متاح")[0]
        over = [int(m) for m in _PERCENT_RE.findall(head) if int(m) > int(value)]
        return f"مفاتيح أعلى من {value} داخل المتاح: {over}" if over else None
    if name == "both_sides" and value:
        # أسماء المدونة تعود مُطبَّعة؛ مقارنتها بالنص الخام كانت تفشل دائماً.
        entities = context.get("entities") or []
        normalized_answer = _normalized(answer)
        missing = [
            item for item in entities
            if _normalized(item) not in normalized_answer
        ]
        return f"طرف مفقود من المقارنة: {missing}" if missing else None
    if name == "differs_from_turn":
        earlier = context.get("answers", [])
        index = int(value)
        if index < len(earlier) and earlier[index].strip() == answer.strip():
            return f"أعاد جواب الدور {index} حرفياً"
        return None
    if name == "not_shorter_than_tag":
        before = context.get("tags", {}).get(value, "")
        if before and len(answer) < len(before) * 0.6:
            return (f"الجواب بعد الدور الفاشل أقصر بكثير من «{value}» "
                    f"({len(answer)} مقابل {len(before)})")
        return None
    return None


def _run_checks(checks, answer, markers, context) -> list[str]:
    failures = []
    for name, value in (checks or {}).items():
        failure = _check(name, value, answer, markers, context)
        if failure:
            failures.append(failure)
    return failures


# ── تشغيل ────────────────────────────────────────────────────────────────
def _ask(bot, session, question):
    started = time.time()
    try:
        result = bot.chat_with_all_files(question, session)
        return str(result.get("answer") or ""), None, time.time() - started
    except Exception as exc:  # pragma: no cover - يُسجَّل ولا يوقف المصفوفة
        return "", str(exc), time.time() - started


def _comparison_entities(question: str) -> list[str]:
    """طرفا المقارنة كما تعرفهما المدونة — لا قائمة أسماء في الكود."""
    from app import name_vocabulary

    return name_vocabulary.installed().names_in(question)[:2]


def _run_single(bot, row, markers, session_prefix):
    cases = []
    for index, question in enumerate(row["phrasings"]):
        session = f"{session_prefix}_{row['id']}_{index}"
        bot.clear_history(session)
        answer, error, seconds = _ask(bot, session, question)
        context = {"entities": _comparison_entities(question), "answers": []}
        failures = ([f"خطأ: {error}"] if error
                    else _run_checks(row.get("checks"), answer, markers, context))
        cases.append({"question": question, "answer": answer,
                      "failures": failures, "seconds": seconds})
    return cases


def _run_sequence(bot, row, markers, session_prefix):
    cases = []
    variants = [None, *row.get("variants", [])]
    for index, variant in enumerate(variants):
        session = f"{session_prefix}_{row['id']}_{index}"
        bot.clear_history(session)
        turns = [dict(turn) for turn in row["turns"]]
        if variant:
            turns[-1] = {**turns[-1], "q": variant}
        answers: list[str] = []
        tags: dict[str, str] = {}
        failures: list[str] = []
        final_question = turns[-1]["q"]
        final_answer = ""
        for turn in turns:
            answer, error, _ = _ask(bot, session, turn["q"])
            if error:
                failures.append(f"خطأ: {error}")
                break
            if turn.get("tag"):
                tags[turn["tag"]] = answer
            context = {"answers": list(answers), "tags": dict(tags),
                       "entities": _comparison_entities(turn["q"])}
            failures.extend(_run_checks(turn.get("checks"), answer,
                                        markers, context))
            answers.append(answer)
            final_answer = answer
        cases.append({"question": final_question, "answer": final_answer,
                      "failures": failures, "transcript": answers})
    return cases


def run_matrix(bot, matrix, only=None, session_prefix="matrix"):
    markers = matrix["markers"]
    results = []
    for row in matrix["rows"]:
        if only and row["id"] not in only:
            continue
        if row["kind"] == "single":
            cases = _run_single(bot, row, markers, session_prefix)
        else:
            cases = _run_sequence(bot, row, markers, session_prefix)
        passed = sum(1 for case in cases if not case["failures"])
        if passed == len(cases):
            status = "✅"
        elif passed == 0:
            status = "❌"
        else:
            status = "⚠️"
        results.append({"id": row["id"], "title": row["title"],
                        "status": status, "passed": passed,
                        "total": len(cases), "cases": cases})
        print(f"{status} {row['id']} {row['title']} — {passed}/{len(cases)}")
        for case in cases:
            if case["failures"]:
                snippet = case["answer"].replace("\n", " ")[:110]
                print(f"    ✗ «{case['question']}» → {case['failures']}")
                print(f"      🤖 {snippet}")
    return results


def rescore(matrix, stored):
    """أعِد تطبيق الفحوص المصحَّحة على أجوبةٍ محفوظة — بلا استدعاء نموذج.

    حين يتبيّن أن الفحص نفسه كان خاطئاً (لا البوت)، إعادةُ التشغيل تُنفق
    استدعاءاتٍ لتقيس الشيء نفسه. الأجوبة محفوظة، فيُعاد تقييمها كما هي
    ويبقى الطرفان «قبل» و«بعد» مقيسين بالمسطرة نفسها.
    """
    markers = matrix["markers"]
    rows = {row["id"]: row for row in matrix["rows"]}
    results = []
    for entry in stored["results"]:
        row = rows.get(entry["id"])
        if row is None:
            results.append(entry)
            continue
        cases = []
        for case in entry["cases"]:
            answer = case.get("answer") or ""
            if row["kind"] == "single":
                context = {"entities": _comparison_entities(case["question"]),
                           "answers": []}
                failures = _run_checks(row.get("checks"), answer,
                                       markers, context)
            else:
                transcript = case.get("transcript") or []
                tags = {
                    turn["tag"]: transcript[index]
                    for index, turn in enumerate(row["turns"])
                    if turn.get("tag") and index < len(transcript)
                }
                failures = []
                for index, turn in enumerate(row["turns"]):
                    if index >= len(transcript) or not turn.get("checks"):
                        continue
                    context = {"answers": transcript[:index], "tags": tags,
                               "entities": _comparison_entities(turn["q"])}
                    failures.extend(_run_checks(turn["checks"],
                                                transcript[index],
                                                markers, context))
                if len(transcript) < len(row["turns"]):
                    failures.append("تسلسل غير مكتمل (خطأ أثناء التشغيل)")
            cases.append({**case, "failures": failures})
        passed = sum(1 for case in cases if not case["failures"])
        status = "✅" if passed == len(cases) else ("❌" if not passed else "⚠️")
        results.append({**entry, "status": status, "passed": passed,
                        "total": len(cases), "cases": cases})
        print(f"{status} {entry['id']} {entry['title']} — {passed}/{len(cases)}")
        for case in cases:
            if case["failures"]:
                print(f"    ✗ «{case['question']}» → {case['failures']}")
    return results


def print_scorecard(results):
    print("\n" + "═" * 66)
    print("بطاقة النتيجة")
    print("═" * 66)
    for row in results:
        print(f"{row['status']}  {row['id']:<3} {row['title']:<34} "
              f"{row['passed']}/{row['total']}")
    counts = {"✅": 0, "⚠️": 0, "❌": 0}
    for row in results:
        counts[row["status"]] += 1
    print("═" * 66)
    print(f"✅ {counts['✅']}   ⚠️ {counts['⚠️']}   ❌ {counts['❌']}"
          f"   (من {len(results)} نوعاً)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--label", default="")
    parser.add_argument("--rescore", default="",
                        help="أعِد تقييم نتائج محفوظة بالفحوص الحالية")
    args = parser.parse_args()

    with open(MATRIX_PATH, encoding="utf-8") as handle:
        matrix = json.load(handle)
    only = {item.strip() for item in args.rows.split(",") if item.strip()}

    if args.rescore:
        with open(args.rescore, encoding="utf-8") as handle:
            stored = json.load(handle)
        results = rescore(matrix, stored)
        print_scorecard(results)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as handle:
                json.dump({"label": args.label or stored.get("label"),
                           "rescored_from": args.rescore,
                           "results": results},
                          handle, ensure_ascii=False, indent=2)
            print(f"\n💾 {args.out}")
        return

    for name in list(logging.root.manager.loggerDict):
        logging.getLogger(name).setLevel(logging.ERROR)
    print("🚀 تهيئة البوت …")
    bot = IUGChatbot(sessions=SessionStore())
    bot.initialize()
    results = run_matrix(bot, matrix, only or None,
                         session_prefix=args.label or "matrix")
    print_scorecard(results)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"label": args.label, "results": results},
                      handle, ensure_ascii=False, indent=2)
        print(f"\n💾 {args.out}")
    failed = [row for row in results if row["status"] == "❌"]
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
