# -*- coding: utf-8 -*-
"""
مدقق تزامن المعرفة: هل كل مداخل ملفات data/*.json القانونية ممثلة في الكوربس الحي؟

الثابت المعماري الذي يحميه هذا الفحص:
  «كل سجل في ملفات المعرفة المحلية المعتمدة يجب أن يكون منشوراً في الكوربس الحي».

فجوات مزامنة سابقة أثبتت هذه الحاجة (2026-08-22):
  - مواعيد الفصل الصيفي 2027 (التقويم الاكاديمي) كانت غائبة كلياً.
  - سجل مفتاح الطب التاريخي 91% لعام 2025/2026 كان غائباً.

المنهج (حتمي بالكامل، بلا LLM، قراءة-فقط على Mongo):
  1. لكل ملف data/*.json تُستخرج المداخل: الموضوع + حقائق + إجابة + صيغ السؤال.
  2. تُستخرج «بصمات الوقائع»: كل مقطع يحوي رقماً + الإيميلات والروابط.
  3. يُبنى لكل سجل حي نص قابل للبحث (title/answer/contextual/notes/facts/keywords)
     مطبَّع عبر app.text_norm.normalize_arabic نفسها المستخدمة في الاسترجاع.
  4. خريطة ملف←مجموعات تُشتق من البيانات نفسها: governance.source_files و
     sources[].source_title داخل سجلات الكوربس (لا جدول ثابت يُصيان يدوياً).
  5. الحكم لكل مدخل: نسبة بصماته الموجودة بأفضل مجموعة:
        ≥60%  -> present   |  ≥30% -> partial  |  وإلا missing

التشغيل:
    PYTHONIOENCODING=utf-8 python أدوات/تدقيق_التزامن.py
    python أدوات/تدقيق_التزامن.py --json eval/sync_audit_report.json
خروج غير صفري عند وجود missing (جاهز لأي CI).
"""
import argparse
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from pymongo import MongoClient  # noqa: E402

from app.text_norm import normalize_arabic  # noqa: E402
import os  # noqa: E402

DATA_DIR = ROOT / "data"

# حقول النص القابل للبحث في سجل iug_kb_v2 الواحد
_TEXT_FIELDS = ("title", "answer_text", "contextual_text")

_FACT_RE = re.compile(
    r"[^\s]*[0-9\u0660-\u0669][^\s]*%?|[\w.\-]+@[\w.\-]+|https?://\S+"
)

# الكوربس الحي يخزّن مواعيد التقويم بصيغة ISO (2026-07-04) بينما ملفات data/
# تستخدم يوم/شهر/سنة — المطابقة يجب أن توازن الصيغتين وإلا ظهرت فجوات وهمية
# (ثبت حياً 2026-08-22: كل تواريخ الفصول كانت موجودة وصُنّفت مفقودة خطأً).
_DATE_DMY = re.compile(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})")
_DATE_ISO = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")


def _token_match_variants(token_norm: str) -> list[str]:
    """كل الصيغ المكافئة لبصمة رقمية (الأصل + تحويل التواريخ)."""
    variants = {token_norm}
    m = _DATE_DMY.search(token_norm)
    if m:
        d, mo, y = m.group(1), m.group(2), m.group(3)
        try:
            variants.add(f"{int(y)}-{int(mo):02d}-{int(d):02d}")
        except ValueError:
            pass
    m = _DATE_ISO.search(token_norm)
    if m:
        y, mo, d = m.group(1), m.group(2), m.group(3)
        variants.add(normalize_arabic(f"{int(d)}/{int(mo)}/{y}"))
    return sorted(variants)


def _token_in_text(token_norm: str, haystacks) -> bool:
    for variant in _token_match_variants(token_norm):
        if any(variant in hay for hay in haystacks):
            return True
    return False


def load_entries() -> list[dict]:
    entries = []
    for path in sorted(DATA_DIR.glob("*.json")):
        try:
            docs = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"⚠️ تعذر قراءة {path.name}: {exc}")
            continue
        if not isinstance(docs, list):
            continue
        for doc in docs:
            if not isinstance(doc, dict):
                continue
            topic = str(doc.get("الموضوع") or "").strip()
            answer = str(doc.get("الإجابة") or "").strip()
            facts = [str(f) for f in (doc.get("حقائق") or [])]
            questions = [str(q) for q in (doc.get("صيغ_السؤال") or [])]
            if not topic or not answer:
                continue
            signature = _extract_signature(answer, " ".join(facts))
            entries.append({
                "file": path.name,
                "topic": topic,
                "answer": answer,
                "facts": facts,
                "signature": signature,
            })
    return entries


def _extract_signature(*texts: str) -> list[str]:
    """بصمات وقائع مميزة: مقاطع رقمية + تواريخ + نسب + إيميلات + روابط."""
    blob = " ".join(texts)
    raw = _FACT_RE.findall(blob)
    seen, out = set(), []
    for token in raw:
        norm = normalize_arabic(token).strip(".,;:()")
        if len(norm) < 2:
            continue
        if norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    return out


def doc_searchable_text(doc: dict) -> str:
    parts = []
    retrieval = doc.get("retrieval") or {}
    data = doc.get("data") or {}
    parts.append(str(doc.get("title") or ""))
    for field in _TEXT_FIELDS:
        value = doc.get(field)
        if isinstance(value, str):
            parts.append(value)
    for key in ("notes",):
        v = doc.get(key)
        if isinstance(v, list):
            parts.extend(str(x) for x in v)
    facts = data.get("facts")
    if isinstance(facts, list):
        parts.extend(str(x) for x in facts)
    for key in ("keywords", "aliases", "example_queries"):
        v = retrieval.get(key)
        if isinstance(v, list):
            parts.extend(str(x) for x in v)
    return normalize_arabic(" \n ".join(parts))


def load_live_corpus():
    """{collection: [ {text, title, source_files} ]} — قراءة فقط."""
    client = MongoClient(os.environ["MONGO_URI"], serverSelectionTimeoutMS=15000)
    udb = client[os.environ.get("UPLOADED_DB_NAME", "uploaded_files")]
    corpus = {}
    for col_name in sorted(udb.list_collection_names()):
        docs_out = []
        for doc in udb[col_name].find({}):
            gov = doc.get("governance") or {}
            src_titles = [
                s.get("source_title")
                for s in (doc.get("sources") or [])
                if isinstance(s, dict)
            ]
            docs_out.append({
                "collection": col_name,
                "title": str(doc.get("title") or ""),
                "record_id": str(doc.get("record_id") or ""),
                "status": str((doc.get("validity") or {}).get("status") or ""),
                "text": doc_searchable_text(doc),
                "source_files": sorted({
                    *(str(x) for x in (gov.get("source_files") or [])),
                    *(str(x) for x in src_titles if x),
                }),
            })
        corpus[col_name] = docs_out
    client.close()
    return corpus


def derive_file_map(corpus: dict) -> dict[str, set]:
    """ملف محلي ← مجموعات تشير إليه عبر source_files/source_title."""
    mapping: dict[str, set] = defaultdict(set)
    for col_docs in corpus.values():
        for doc in col_docs:
            for fname in doc["source_files"]:
                mapping[fname].add(doc["collection"])
    return mapping


def audit_entry(entry: dict, corpus: dict, candidates: set | None) -> dict:
    sig = entry["signature"]
    topic_norm = normalize_arabic(entry["topic"])
    # كلمات الموضوع المعتبرة (≥4 أحرف بعد التطبيع) لمطابقة العنوان حين تغيب البصمات
    topic_words = [
        w for w in topic_norm.split() if len(w) >= 4
    ]
    best = {
        "ratio": 0.0, "collection": None, "hits": [],
        "titles": [], "topic_best": 0.0,
    }
    # المسح دائماً على كل المجموعات: المحتوى هاجر بين الملفات أثناء الترحيل،
    # وخريطة source_files للتجميع والتقرير فقط — لا لتقييد الفحص.
    for col_name, docs in corpus.items():
        hits = []
        hit_titles = []
        for token in sig:
            found_in = [
                d for d in docs
                if _token_in_text(token, (d["text"],))
            ]
            if found_in:
                hits.append(token)
                hit_titles.extend(d["title"][:48] for d in found_in[:1])
        ratio = (len(hits) / len(sig)) if sig else 0.0
        # تطابق عنواني احتياطي لمداخل بلا بصمات رقمية
        title_scores = []
        for d in docs:
            title_norm = normalize_arabic(d["title"])
            if not topic_words:
                break
            covered = sum(1 for w in topic_words if w in title_norm or w in d["text"][:400])
            title_scores.append(covered / len(topic_words))
        topic_ratio = max(title_scores) if title_scores else 0.0
        combined = max(ratio, topic_ratio * 0.9 if not sig else 0.0)
        score = max(ratio, combined)
        if score > best["ratio"]:
            best = {
                "ratio": round(score, 2),
                "collection": col_name,
                "hits": hits,
                "titles": list(dict.fromkeys(hit_titles))[:4],
                "topic_best": round(topic_ratio, 2),
            }
    if best["ratio"] >= 0.6:
        verdict = "present"
    elif best["ratio"] >= 0.3:
        verdict = "partial"
    else:
        verdict = "missing"
    return {
        "file": entry["file"],
        "topic": entry["topic"],
        "n_signature": len(sig),
        "verdict": verdict,
        "best_collection": best["collection"],
        "fact_ratio": best["ratio"],
        "matched": best["hits"][:8],
        "evidence_titles": best["titles"],
    }


def main():
    parser = argparse.ArgumentParser(description="مدقق تزامن معرفة data/* مقابل الكوربس الحي")
    parser.add_argument("--json", dest="json_out", default="", help="مسار حفظ التقرير JSON")
    args = parser.parse_args()

    entries = load_entries()
    print(f"📄 مداخل محلية: {len(entries)} من {len(list(DATA_DIR.glob('*.json')))} ملفاً")
    corpus = load_live_corpus()
    total_live = sum(len(v) for v in corpus.values())
    print(f"🗄️ الكوربس الحي: {len(corpus)} مجموعة / {total_live} سجلاً (قراءة فقط)")

    file_map = derive_file_map(corpus)

    results = [audit_entry(e, corpus, file_map.get(e["file"])) for e in entries]

    counts = defaultdict(int)
    for r in results:
        counts[r["verdict"]] += 1

    icons = {"present": "✅", "partial": "🟡", "missing": "❌"}
    print("\n" + "═" * 78)
    for r in results:
        if r["verdict"] == "present":
            continue
        print(f"{icons[r['verdict']]} [{r['verdict']:>7}] ({r['file']}) {r['topic']}")
        print(f"     بصمات {r['matched']} من {r['n_signature']} "
              f"@ {r['best_collection']} | أمثلة أدلة: {r['evidence_titles']}")

    print("═" * 78)
    print(f"النتيجة: ✅ present={counts['present']} | "
          f"🟡 partial={counts['partial']} | ❌ missing={counts['missing']}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"counts": dict(counts), "results": results},
                       ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"💾 التقرير: {out_path}")

    sys.exit(1 if counts["missing"] else 0)


if __name__ == "__main__":
    main()
