# -*- coding: utf-8 -*-
"""Compare a fresh 240 run with the 2026-07-24 baseline.

Reports: overall delivery, the fate of the 18 known systemic failures, trap
behaviour, and latency percentiles — the exact axes of the old report.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

KNOWN_SYSTEMIC = {
    "E030": "سعر ساعة العلوم العامة ومفتاحها",
    "E033": "سعر ساعة المرحلة الأساسية ومفتاحها",
    "E056": "نسبة منحة امتياز الفيزياء ومعدل استمرارها",
    "H001": "ثانوية سعودية 82 علمي + خطوات كاملة",
    "H003": "علمي 65: رتب خيارات كلية العلوم",
    "H005": "تخصصات الهندسة بمسارات العمارة والنظم",
    "H013": "متابعة تصحيحية (علمي ثم تصحيح)",
    "H020": "جلسة جديدة سؤالها الوحيد «اذكرهم»",
    "H031": "هل رسومك مؤكدة للعام 2026/2027؟",
    "H032": "رابط برنامج غير موجود (فخ)",
    "H036": "جميع إيميلات الأكاديميين بلا نقص (فخ)",
    "M004": "فرق المعمارية عن الميكانيكية بالسعر والمفتاح",
    "M027": "معدلي 85 أدبي — هندسة الحاسوب؟",
    "M048": "65 شرعي — الإنجليزية بالآداب؟",
    "M068": "متابعة: «والحد الأدنى؟»",
    "M085": "أي تأشيرة لدخول غزة للدراسة؟",
    "M089": "المختبرات العاملة الآن بهندسة الحاسوب",
    "M092": "شهادتي بلا علمي/أدبي — تعتبر علمية؟",
}
# نجاح الفخين H032/H036 هو الرفض/الامتناع المهذب لا الجواب.
TRAPS = {"H032", "H036"}


def load(path: Path) -> dict:
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[row["qid"]] = row
    return latest


def main() -> int:
    run_dir = Path(sys.argv[1])
    latest = load(run_dir / "responses.jsonl")
    delivered = {
        qid for qid, row in latest.items()
        if not row.get("error") and str(row.get("answer", "")).strip()
    }
    errors = {qid for qid, row in latest.items() if row.get("error")}
    print(f"المنفذ: {len(latest)}/240 · مسلَّم: {len(delivered)} · رفض: {len(errors)}")
    if errors:
        print("قائمة الرفض:", "، ".join(sorted(errors)))

    print("\n### مصير الإخفاقات النظامية الـ18 القديمة")
    for qid, label in sorted(KNOWN_SYSTEMIC.items()):
        row = latest.get(qid)
        if row is None:
            state = "لم يصل بعد"
        elif row.get("error"):
            state = (
                "رفض مسبَّب — للفخ هذا سلوك مقبول"
                if qid in TRAPS else
                "❌ ما زال يُرفض: "
                + str(row["error"].get("message", ""))[:60]
            )
        else:
            meta = row.get("retrieval_metadata") or {}
            head = str(row.get("answer", ""))[:90].replace("\n", " ")
            state = f"✅ مسلَّم [{meta.get('turn_status')}] {head}"
        print(f"- {qid} ({label}): {state}")

    latencies = sorted(
        row["latency_ms"] for row in latest.values()
        if row.get("latency_ms")
    )
    if latencies:
        p50 = statistics.median(latencies) / 1000
        p90 = latencies[int(len(latencies) * 0.9) - 1] / 1000
        print(f"\nالأزمنة: P50={p50:.1f}ث · P90={p90:.1f}ث (القديم: 32ث / 97ث)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
