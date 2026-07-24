#!/bin/bash
# استئناف بنش 240 مع حارس اتصال: لا تشغيل والشبكة ميتة، ولا حرق حالات.
cd "C:\Users\ASUS\Desktop\باسم نهاية\Iug-Chat-Bot-Merged\Iug-Chat-Bot-Merged"
for round in 1 2 3 4 5 6; do
  # انتظر جاهزية الشبكة (فحص كلا المزودين)
  until curl -s -m 8 -o /dev/null https://api.jina.ai/ && curl -s -m 8 -o /dev/null https://openrouter.ai/; do
    echo "⏸ الشبكة مقطوعة — انتظار 90 ثانية…"
    sleep 90
  done
  echo "▶ جولة استئناف $round"
  CACHE_ENABLED=false INDEX_BACKEND=disk PYTHONIOENCODING=utf-8 python -X utf8 -u \
    eval/iug_rag_240/run_iug_rag_240.py \
    --questions "eval/iug_rag_240/أسئلة_240_نسخة_2026-07-24.md" \
    --output-dir "eval/iug_rag_240/run_after_fixes_2026-07-24" \
    --delay 3
  done_count=$(PYTHONIOENCODING=utf-8 python -c "
import json
rows={}
for l in open(r'eval/iug_rag_240/run_after_fixes_2026-07-24/responses.jsonl',encoding='utf-8'):
    if l.strip():
        r=json.loads(l); rows[r['qid']]=r
print(sum(1 for r in rows.values() if not r.get('error') and r.get('answer','').strip()))
")
  echo "بعد الجولة $round: $done_count/240 ناجحة"
  if [ "$done_count" -ge 232 ]; then
    echo "🏁 الوصول للحد الكافي — الباقي أخطاء نظام حقيقية للتشريح"
    break
  fi
done
echo "COMPLETE_GUARD_EXIT"
