# معمارية RAG v2

هذا الملف هو المرجع التنفيذي لرحلة السؤال. الهدف أن يكون لكل قرار مالك واحد،
وألا يتغير السلوك بسبب ترتيب imports أو استدعاء installers.

## رحلة الدور

```mermaid
flowchart LR
    Q[سؤال + Conversation State موثقة] --> S[SemanticPipeline]
    S --> D[final_semantic_decision مقفل]
    D --> P[QueryPlan typed projection]
    P --> R[Retrieval execution]
    R --> E[EvidenceMap field × entity × variant]
    E --> C[Context projection + budget]
    C --> A[Answer LLM]
    A --> V[Validation + bounded integrity repair]
    V --> T[Trace + next structured state]
```

`app/rag_orchestrator.py` هو منسق الدور المشترك بين blocking وstreaming.
النقل المتدفق يمرر callbacks إلى نداء التوليد نفسه؛ لا يملك مسار تحضير أو
استرجاع أو تحقق منفصلًا.

## Composition root

`app/api/__init__.py` يبني `RAGArchitecture` صراحةً مرة واحدة عند إنشاء
التطبيق ويمرره إلى `IUGChatbot`. أما `app/api/deps.py` فيقرأ الكائن من
`app.state` فقط؛ استيراده لا يثبت contracts ولا يعيد تعيين methods.

```text
create_app
└── build_rag_architecture
    ├── SemanticPipeline (immutable stage set)
    └── RAGLifecycle   (immutable policy set)
```

`IUGChatbot` façade للـpublic API وحالة الفهارس والجلسات. التنفيذ التفصيلي
موزع على خدمات ذات حدود واضحة، ويمكن حقن architecture بديلة في الاختبارات.

## مالك كل طبقة

### 1. Conversation State

`app/sessions.py` يحفظ الأدوار، و`app/conversation_state.py` هو المالك الوحيد
لإسقاط حالة الدور النهائية بعد نجاح Answer LLM. يحفظ القيود والكيانات
والمجموعات بصورة مهيكلة؛ `members` و`unique_count` وfilters ونسخة الفهرس
وبصمة الصلاحية هي مصدر `كم عددهم؟` و`في غيرهم؟` الأكاديميتين، لا نص جواب
المساعد. الحفظ النهائي بعد التوليد يستبدل أي semantic summary مبكرة، ولذلك
لا تعتمد استمرارية guest على imports موجودة مصادفةً في `chatbot.py`.

للقوائم العامة المفتوحة يوجد `presented_list_state` منفصل: يستخرج فقط عدد
بنود Markdown العليا وبصماتها من الجواب النهائي، من دون حفظ نص البنود. هذه
حالة عرض محادثة وليست دليلاً جامعياً، ولا تتغلب على `active_result_set`
الأكاديمية. سؤال العد اللاحق يُربط بهذه الحالة ثم يصوغه Answer LLM المعتاد؛
لا يوجد جواب جاهز أو نداء نموذج إضافي.

تغيير المعدل أو الفرع أو المرحلة يبطل result set السابقة أو يفرض إعادة
حسابها. استرجاع سجل المحادثة في `app/conversation_history_contract.py`
يسقط transcript مهيكلًا داخل prompt؛ لا يحوله إلى دليل جامعي ولا يولد جوابًا
جاهزًا.

### 2. Semantic Pipeline

`app/semantic_pipeline.py` هو المالك الوحيد لترتيب مراحل فهم اللغة. ينادي
Semantic LLM مرة واحدة عند الحاجة، ثم يشغل المراحل بترتيب ثابت:

1. contract validation؛
2. set semantics؛
3. clarification continuity/calibration؛
4. comparison closure؛
5. slot/entity closure؛
6. runtime scope/state invariants، ومنها إغلاق مفهوم مميزات الجامعة وربط
   قائمة عامة معروضة مباشرةً؛
7. advantage evidence continuity؛
8. diagnostics.

الناتج `final_semantic_decision` snapshot ببصمة SHA-256. الإسقاط يقرأ نسخة
منه، وأي تعديل داخل envelope بعد القفل يرفع خطأ واضحًا. لا تنفذ هذه الطبقة
retrieval ولا تبني context.

### 3. QueryPlan

العقود typed موجودة في `app/conversation_frame.py`: `QueryPlan` و
`ClaimRequirement` و`ConversationFrame`. كل claim يحمل field وentity وscope
وanswer type وretrieval query، ويحمل `resource_type` و`entity_kind` عندما
يطلب المستخدم مورداً مرتبطاً بكيان (مثل رابط خطة برنامج). يثبت
`SemanticPipeline.project` هذا النوع في القرار المقفل؛ طبقات retrieval
وevidence وcontext تستهلكه ولا تعيد تفسير ألفاظ السؤال لتخمين نوع المورد.

### 4. Retrieval

`app/rag_retrieval.py` ينفذ الاستعلامات الموجودة في QueryPlan، ويملك quota
لكل claim ودمج النتائج وترشيحات metadata. `app/uploaded_files.py` يملك تنفيذ
dense embeddings + BM25 + RRF والفلاتر الصلبة. reranker يبقى في مكانه وبنفس
thresholds. تفضيلات Semantic للمصدر soft ordering hints ولا تصبح allow-list.

لا تغير v2 corpus أو embeddings أو BM25 أو RRF أو top-k أو reranker limits.

### 5. Evidence Contract

`app/evidence_contract.py` يربط الدليل بكل claim حسب field × entity × variant:

- رابط عام لا يسند رابط خطة برنامج بعينه؛
- variant إنجليزي لا يسند البرنامج العربي والعكس؛
- المقارنة تحتاج دليلًا مستقلًا لكل طرف؛
- diagnostics تصف النقص ولا تعدل النتيجة.

### 6. Context projection

`app/rag_context.py` يستقبل أدلة مختارة مسبقًا، ويرتب الوحدات الكاملة حسب
تغطية claims، ثم يطبق character budget. لا يبحث ولا يصحح semantic plan ولا
يتحقق من الجواب. `app/context_builder.py` مختلف: يبني private RBAC context
المصرح للمستخدم فقط.

### 7. Pre-generation coordinator

`app/rag_preparation.py` ينسق الخدمات السابقة ويبني `PreparedTurn`: النظام،
المقاطع المحدودة، مقاطع التحقق الكاملة، metadata، وحالة النتيجة الموثقة.
لا يستدعي Answer LLM ولا يعيد جوابًا جامعيًا ظاهرًا للمستخدم.

### 8. Answer generation

`app/answer_generation.py` يملك نداء Answer LLM الواحد وبصمة prompt وحساب
حالة الدور. لا ينفذ retrieval ولا يبني QueryPlan. فحوص `answer_check` هنا
advisory؛ لا يوجد verifier LLM أو retry توليد ثانٍ.

الحد الطبيعي للدور الجامعي:

- Semantic LLM: صفر أو واحد؛
- Answer LLM: واحد؛
- Semantic verifier: صفر.

استثناء مقصود للزمن: سؤال عام مستقل، خارج نطاق الجامعة، منخفض المخاطر، وذو
ثقة عالية قد يستخدم `semantic_planner_direct_llm`. هذا المسار يعرض الجواب
العام من نداء Semantic الواحد ولا ينادي Answer LLM. بوابته الصلبة تمنع
الخصوصية، الغموض، السياق الجامعي، والمعلومات الحية/عالية المخاطر. هذا
الاستثناء محفوظ بقرار المنتج؛ إجابات RAG الجامعية لا تستخدمه.

### 9. Validation and integrity

`app/structured_answer_integrity.py` يملك فحص وإصلاح الجواب المهيكل، بينما
`app/semantic_runtime_contract.py` و`app/stage3_reliability_contract.py`
يوصلان سياسات ما بعد التوليد بترتيب صريح داخل `RAGLifecycle`. التحقق لا يعيد
تفسير السؤال ولا ينادي نموذجًا آخر. عند تعارض جواب LLM مع result set موثقة،
يسمح فقط بإصلاح bounded للقيمة المنظمة المتعارضة؛ لا يستبدل الجواب كاملًا
بقالب جاهز.

### 10. Trace

`app/rag_trace.py` دوال إسقاط/redaction وتجميع timings بعد اكتمال المراحل.
Trace لا يغير QueryPlan أو EvidenceMap أو الجواب أو conversation state.

## التوافق المرحلي

دوال `install_*_contract` و`register_*_component` باقية فقط للاختبارات
المعزولة ولمستدعين قدامى يبنون modules وهمية. الإنتاج لا يستدعيها. adapters
تتعرف إلى `IUGChatbot` ذي architecture الصريحة فلا تركب pass ثانية، ولا
تستخدم `__wrapped__` أو registries عامة أو تعتمد على ترتيب الاستيراد.

يمكن حذف هذه الواجهات لاحقًا بعد ترحيل المستدعين الخارجيين؛ حذفها الآن يغير
سطح التوافق دون حاجة.

## إضافة سلوك جديد

1. حدد أول طبقة خاطئة من trace.
2. معنى اللغة أو الإحالة: policy دلالية داخل `SemanticPipeline`.
3. تنفيذ استعلام موجود في QueryPlan: `rag_retrieval`.
4. صلاحية الدليل لكيان/variant: `evidence_contract`.
5. ترتيب الأدلة والميزانية: `rag_context`.
6. سلامة جواب مولد: validation policy محدودة بعد Answer LLM.
7. لا تضف wrapper أو installer إنتاجي أو جوابًا جاهزًا لسؤال/برنامج.

## بوابات منع التراجع

- `tests/test_rag_architecture_contract.py`: composition صريح، لا wrappers أو
  registries، القرار الدلالي مقفل، واسترجاع المحادثة يمر عبر Answer LLM.
- `tests/test_conversation_state.py`: الحفظ النهائي للمجموعة المهيكلة، وحالة
  القائمة المعروضة، وربط عدّها عبر عقد Answer LLM.
- `tests/test_golden_conversation_contracts.py`: plans، count، exhaustiveness،
  وتغيير القيود عبر الأدوار.
- `tests/test_comparison_evidence_binding.py`: دليل مستقل لطرفي المقارنة.
- `tests/test_study_plan_link_regressions.py` و
  `tests/test_study_plan_context_projection.py`: رابط البرنامج/variant الصحيح
  وبقاؤه داخل context budget.
- `tests/test_streaming_transport.py`: deltas حقيقية والنتيجة النهائية من
  orchestrator نفسه.

أي تغيير في corpus أو embeddings أو BM25/RRF أو top-k أو النماذج أو
temperature أو context budgets يحتاج benchmark مستقل، وليس جزءًا من refactor
معماري.
