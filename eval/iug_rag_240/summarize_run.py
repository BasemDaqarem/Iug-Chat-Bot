# -*- coding: utf-8 -*-
"""ملخص نهائي سريع لتشغيلة بنش 240 — يُطبع للتقرير ويُحفظ JSON."""
import json
import io
import sys
import collections
import statistics
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
RUN = Path(__file__).with_name("run_after_fixes_2026-07-24")

rows = {}
attempts = collections.Counter()
for line in (RUN / "responses.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        rows[r["qid"]] = r
        attempts[r["qid"]] += 1

ok = {q: r for q, r in rows.items() if not r.get("error") and r.get("answer", "").strip()}
sys_err = {q: r for q, r in rows.items()
           if r.get("error") and r["error"]["type"] != "UpstreamServiceError"}
net_err = {q: r for q, r in rows.items()
           if r.get("error") and r["error"]["type"] == "UpstreamServiceError"}
never = [f"{p}{i:03d}" for p in ("E", "M", "H")
         for i in range(1, {"E": 97, "M": 97, "H": 49}[p])
         if f"{p}{i:03d}" not in rows]

def bucket(qid):
    return {"E": "سهل", "M": "متوسط", "H": "صعب"}[qid[0]]

per_diff = collections.defaultdict(lambda: [0, 0, 0])  # ok, sys, net
for q in ok: per_diff[bucket(q)][0] += 1
for q in sys_err: per_diff[bucket(q)][1] += 1
for q in net_err: per_diff[bucket(q)][2] += 1

lat = sorted(r["latency_ms"] / 1000 for r in ok.values())
p50 = lat[len(lat)//2] if lat else 0
p90 = lat[int(len(lat)*0.9)] if lat else 0

print("═" * 58)
print(f"الحالة النهائية للتشغيلة (أُوقفت بمهلة المستخدم أو اكتملت)")
print(f"✅ ناجحة: {len(ok)}/240")
print(f"❌ نظامية: {len(sys_err)} | 🌐 شبكية غير معادة: {len(net_err)} | لم تُشغل: {len(never)}")
for d in ("سهل", "متوسط", "صعب"):
    o, s, n = per_diff[d]
    total = {"سهل": 96, "متوسط": 96, "صعب": 48}[d]
    print(f"   {d}: {o}/{total} ناجحة | {s} نظامية | {n+total-o-s} متبقية")
print(f"زمن الناجحات: P50={p50:.0f}ث P90={p90:.0f}ث")
print()
print("── الأخطاء النظامية (للتشريح والإصلاح) ──")
fam = collections.Counter()
for q, r in sorted(sys_err.items()):
    issues = (r["error"].get("details") or {}).get("issues") or [r["error"]["message"]]
    first = str(issues[0])[:90]
    f = ("إسقاط الفروع" if "الفروع المسموح" in first or "نطاق فرع" in first
         else "تغطية الادعاءات" if "لم يغط" in first
         else "أخرى")
    fam[f] += 1
    print(f"  [{q}] {r['question'][:55]}")
    print(f"      → {first}")
print("عائلات:", dict(fam))

summary = {
    "ok": len(ok), "systemic": sorted(sys_err), "network_pending": sorted(net_err),
    "never_ran": never, "p50_s": round(p50, 1), "p90_s": round(p90, 1),
    "per_difficulty": {d: per_diff[d] for d in per_diff},
    "families": dict(fam),
}
(RUN / "final_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nحُفظ: final_summary.json")
