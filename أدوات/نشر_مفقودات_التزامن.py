# -*- coding: utf-8 -*-
"""
ناشر مفقودات التزامن المعرفة — عبر مسار النشر الرسمي فقط.

المعمارية:
  يقرأ حزم تصحيح من data/sync_patches/*.json بصيغة
      {"collection": "<اسم المجموعة>", "records": [سجلات iug_kb_v2 كاملة]}
  ثم يدمجها مع المستندات الحية **إضافياً بحتاً** ويرفع الحزمة الكاملة عبر
  دورة الأدمن الرسمية (draft -> process -> publish) في kb_admin — بلا أي كتابة
  مباشرة على Mongo من هذه الأداة، وبلا أي لمس لمسار الاسترجاع أو الإجابة.

الأمان:
  - dry-run افتراضياً: بلا --apply لا يخرج عن الطباعة والتحقق.
  - ثابت الإضافية: إن نقص أي canonical_id موجود حالياً من الدمج => رفض قاطع.
  - Idempotent: السجل الذي canonical_id له موجود يُتجاهل تلقائياً.
  - التحقق المسبق: app.kb_v2.validate_records على الحزمة المدمجة كاملة قبل
    أي اتصال شبكي — سجل فاسد يُوقف العملية محلياً.
  - كل محتوى السجلات الجديدة منقول حرفياً من ملفات data/ القانونية
    (answer_text/facts/example_queries) مع مصدرين: الرابط الرسمي + ملف التصدير.

التشغيل:
    PYTHONIOENCODING=utf-8 python أدوات/نشر_مفقودات_التزامن.py \
        --payload data/sync_patches/admissions_medicine_cutoff.json           # dry-run
    ... نفس الأمر مع --apply                                                  # تنفيذ فعلي
"""
import argparse
import io
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from pymongo import MongoClient  # noqa: E402

from app import kb_v2  # noqa: E402
import os  # noqa: E402


def load_payload(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "collection" not in data or "records" not in data:
        raise ValueError(f"حزمة غير صالحة (collection/records): {path}")
    return data


def fetch_current(collection: str) -> list[dict]:
    client = MongoClient(os.environ["MONGO_URI"], serverSelectionTimeoutMS=15000)
    udb = client[os.environ.get("UPLOADED_DB_NAME", "uploaded_files")]
    docs = list(udb[collection].find({}))
    client.close()
    for d in docs:
        d.pop("_id", None)   # نفس ما تفعله دورة الرفع الرسمية قبل insert_many
    return docs


def merge_additive(current: list[dict], incoming: list[dict]):
    """دمج إضافي بحت: يرفض أي فقدان لسجل قائم، ويتجاهل المكرر بـcanonical_id."""
    existing_ids = {
        str(d.get("canonical_id") or d.get("record_id")) for d in current
    }
    fresh, skipped = [], []
    for rec in incoming:
        cid = str(rec.get("canonical_id") or rec.get("record_id"))
        if cid in existing_ids:
            skipped.append(cid)
            continue
        fresh.append(rec)
        existing_ids.add(cid)

    merged = current + fresh
    merged_ids = {
        str(d.get("canonical_id") or d.get("record_id")) for d in merged
    }
    lost = existing_ids_before(current) - merged_ids
    if lost:
        raise RuntimeError(
            f"رفض الدمج: ثابت الإضافية منتهك — سجلات كانت ستضيع: {sorted(lost)[:5]}"
        )
    return merged, fresh, skipped


def existing_ids_before(current: list[dict]) -> set:
    return {
        str(d.get("canonical_id") or d.get("record_id")) for d in current
    }


def main():
    parser = argparse.ArgumentParser(description="نشر مفقودات التزامن عبر المسار الرسمي")
    parser.add_argument("--payload", required=True,
                        help="ملف حزمة داخل data/sync_patches/")
    parser.add_argument("--apply", action="store_true",
                        help="تنفيذ النشر الفعلي (بدونه: فحص وطباعة فقط)")
    args = parser.parse_args()

    payload_path = ROOT / "data" / "sync_patches" / args.payload
    payload = load_payload(payload_path)
    collection = payload["collection"]
    incoming = payload["records"]

    print(f"📦 الحزمة: {payload_path.name} → {collection}")
    print(f"   سجلات واردة: {len(incoming)}")

    current = fetch_current(collection)
    print(f"   السجلات الحية حالياً: {len(current)}")

    try:
        merged, fresh, skipped = merge_additive(current, incoming)
    except RuntimeError as exc:
        print(f"⛔ {exc}")
        sys.exit(2)

    print(f"   سيُضاف فعلياً: {len(fresh)} | متجاهل (موجود): {len(skipped)}")
    for rec in fresh:
        print(f"     ➕ {rec.get('record_id')} | {str(rec.get('title'))[:60]}")
    for cid in skipped:
        print(f"     ⏭️ موجود مسبقاً: {cid}")

    # تحقق iug_kb_v2 محلياً قبل أي شيء شبكي — نفس ما سيطبقه السيرفر عند الرفع
    try:
        kb_v2.validate_records(merged)
        print(f"   ✅ validate_records: الحزمة المدمجة ({len(merged)}) سليمة مخططياً.")
    except ValueError as exc:
        print(f"⛔ فشل تحقق المخطط محلياً — لن يُرفع شيء:\n   {exc}")
        sys.exit(3)

    if not args.apply:
        print("\n🟡 وضع dry-run — لم يُنشر شيء. أضف --apply للتنفيذ عبر المسار الرسمي.")
        return

    from kb_admin import publish_collection, temp_admin_session  # noqa: E402

    print("\n🚀 التنفيذ عبر دورة الأدمن الرسمية (draft→process→publish)…")
    with temp_admin_session("tmp_admin_sync_publish") as headers:
        item = publish_collection(headers, collection, merged)
    print(json.dumps(item, ensure_ascii=False, default=str)[:400])
    print("\n✅ نُشرت الحزمة. للتراجع: لوحة الأدمن → Files → "
          f"{collection} → Rollback للنسخة السابقة.")


if __name__ == "__main__":
    main()
