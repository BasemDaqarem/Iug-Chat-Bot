# معمارية RAG الحالية

هذا هو المرجع التنفيذي لتعديل رحلة السؤال. الغرض الأساسي من المعمارية هو أن
يكون لكل قرار مالك واحد، وألا يعتمد السلوك على ترتيب الاستيراد أو تركيب
`wrappers` فوق بعضها.

## رحلة السؤال

```mermaid
flowchart LR
    Q[سؤال + حالة محادثة موثقة] --> S[Semantic Pipeline]
    S --> D[Final Semantic Decision مقفل]
    D --> P[QueryPlan]
    P --> R[RAG Lifecycle]
    R --> H[Hybrid Retrieval]
    H --> E[Evidence Map]
    E --> C[Context Builder]
    C --> L[Answer LLM]
    L --> V[Integrity + Trace]
    V --> T[حالة الدور التالية]
```

### 1. Semantic Pipeline

المالك الوحيد هو `app/semantic_pipeline.py`. ينادي Semantic LLM مرة واحدة،
ثم يشغّل سياسات الفهم بترتيب ثابت:

1. صحة عقد النموذج.
2. معنى المجموعة الأكاديمية.
3. استمرارية التوضيح.
4. معايرة الإحالات.
5. إغلاق مصفوفة المقارنة.
6. إغلاق الحقول والكيانات والقيم الصريحة.
7. اتساق النطاق وحالة المحادثة.
8. استمرارية مفهوم المزايا.
9. التشخيص فقط.

الناتج `final_semantic_decision` نسخة مقفلة ببصمة SHA-256. إسقاط `QueryPlan`
يقرأ هذه النسخة؛ لا يحق لطبقة لاحقة إعادة تفسير سؤال المستخدم.

قواعد السلطة:

- Semantic LLM يملك معنى اللغة عندما يكون قراره كاملًا ومتسقًا.
- الكود الحتمي يتحقق من الاسم الرسمي والقيم الصريحة والعلاقات، ولا يستبدل
  معنى صحيحًا بقراءة كلمات مفتاحية قديمة.
- invariant بنيوي مثل «الخطة الأكاديمية مورد رابط» يجوز له تصحيح حقل
  `programs/documents` إلى `link`، مع إبقاء اسم البرنامج entity.
- المقارنة تُغلق إلى claims من نوع `field × entity` قبل إغلاق القرار.

### 2. QueryPlan

`QueryPlan` هو عقد التنفيذ، وليس محل فهم ثانٍ. يحتوي claims مستقلة، entities،
نطاقات المصدر، ونوع الجواب. كل claim يحدد: الحقل، الكيان، scope، نوع الجواب،
واستعلام الاسترجاع.

### 3. RAG Lifecycle

المالك الوحيد للدوال المشتركة هو `app/rag_lifecycle.py`:

| المرحلة | مسؤوليتها |
|---|---|
| `prepare` | تنفيذ الخطة، ربط result-set موثق، وبناء تعليمات السياق |
| `search` | دمج الأدلة المنظمة مع البحث الهجين الأصلي |
| `generate` | نداء Answer LLM الواحد ثم فحص سلامة الناتج |
| `trace` | تجميع تشخيص آمن دون تغيير السلوك |

العقود تسجّل hooks مسماة. لا يجوز لها إعادة تعيين
`_prepare_all_files` أو `_search_claims_for_plan` أو
`_generate_validated_answer` أو `_build_trace_summary`.

ترتيب hooks ثابت داخل المالك ولا يتغير بترتيب installers. دوال
`install_*_contract` القديمة واجهات توافق للاختبارات/المستدعين الخارجيين؛
الإنتاج يثبت orchestratorين فقط من `app/api/deps.py`، ثم adapterين محدودين
لحدود direct-route وmetadata/store.

### 4. Retrieval

الاسترجاع الهجين في `app/chatbot.py` و`app/uploaded_files.py` يبقى مسؤولًا عن
dense embeddings وBM25 وRRF وreranking. طبقة المعنى لا تغيّر top-k أو العتبات.
الأدلة المنظمة يمكنها الإجابة عن مجموعة موثقة كاملة أو تُضاف قبل نتائج البحث،
لكنها لا تُخلط مع برنامج/variant آخر.

### 5. Evidence Map

`app/evidence_contract.py` يربط كل claim بدليل صالح:

- رابط خطة برنامج لا يُسند إلا بسجل الرابط لنفس البرنامج.
- رسم برنامج يمكن أن يرث من كلية أم وحيدة فقط بعلاقة vocabulary موثقة.
- claim عام داخل مقارنة يحتاج دليلًا يذكر طرفه؛ وجود نص أو URL لأي طرف آخر
  لا يجعل المقارنة `SUPPORTED`.
- evidence map وصفي/تشخيصي؛ الخصوصية والصلاحيات بوابات صلبة قبله.

### 6. Conversation State

الحالة المرجعية ليست نص جواب المساعد. ملخص الدور يخزن result-set منظمًا مع:

- authority/evaluator version؛
- filters (المعدل، الفرع، المرحلة)؛
- members و`unique_count`؛
- completeness وindex/access fingerprints.

`كم عددهم؟` و`في غيرهم؟` تعملان على هذه الحالة. تغيير قيد مثل الفرع يبطل
الأعضاء القديمة ويطلب إعادة الحساب؛ لا يعيد استخدام إجابة المساعد كنص دليل.

## كيف تضيف سلوكًا بأمان

1. حدّد أول طبقة خاطئة من trace.
2. إن كان الخطأ معنى لغة، أضف policy داخل Semantic Pipeline.
3. إن كان تنفيذًا بعد QueryPlan، أضف hook صغيرًا داخل RAG Lifecycle.
4. لا تضف wrapper جديدًا للدوال المشتركة.
5. لا تجعل diagnostics أو context يعيدان تفسير القرار المقفل.
6. أضف حالة إلى `eval/golden_conversation_contracts.json` عندما يكون السلوك
   حواريًا أو عابرًا للطبقات.
7. شغّل `python -m pytest -q` كاملًا قبل الدمج.

## بوابات منع التراجع

- `tests/test_rag_architecture_contract.py`: يفشل عند تكديس wrappers أو نقص
  registry إنتاجي.
- `tests/test_golden_conversation_contracts.py`: خطط + عدّ + exhaustiveness +
  تغيير قيود عبر عدة أدوار.
- `tests/test_comparison_evidence_binding.py`: دليل مستقل لكل طرف مقارنة.
- `tests/test_study_plan_link_regressions.py`: exact programme/variant link.

أي تغيير في embeddings أو BM25/RRF أو top-k أو corpus يحتاج benchmark مستقل؛
ليس إصلاحًا دلاليًا جانبيًا.
