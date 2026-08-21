# أصغر إصلاح عام — حالة التنفيذ

1. **Observability — منفذ**
   - أضيفت `error_type` و`error_cause_type` و`upstream_status` وقوائمها الآمنة إلى تجميع `llm.components.semantic_planner`، و`semantic_planner_error_type` إلى trace النهائي.
   - اسم provider/route الفعلي غير متاح في حدث OpenRouter الحالي، لذلك بقي بنداً تشغيلياً لاحقاً بدل اختراع قيمة.

2. **تقوية المالك الحالي قبل الاسترجاع — منفذ**
   - أولوية ثابتة: الحقل الصريح الحالي `link`، ثم كيان موثق من دور المستخدم/حالة محادثة ناجحة، ثم semantic proposal، ثم defaults.
   - لا يجوز للـsemantic planner تحويل `followup/assistant_reference` إلى `independent` إذا كان current turn ضمير خطة ومعه programme anchor حديث موثق.
   - لم تُضف طبقة أو wrapper جديد؛ نُفّذ invariant في `conversation_frame` و`semantic_slot_contract` الموجودين.

3. **Typed study-plan resource — منفذ**
   - `resource_type=study_plan`, `canonical_field=link`, `entity_kind=program`, `program=<canonical>`, `degree_level=<canonical>`.
   - exact structured lookup قبل dense retrieval. إذا لم تحل الهوية بشكل فريد، أرسل سؤال توضيح واحداً.

4. **قاعدة fragments — منفذ**
   - fragment قصير مثل «رابط ح» لا يصبح entity جديداً.
   - الجزء الحالي غير المكتمل له أولوية ولا يُفسر من التاريخ؛ يصبح `requires_clarification=true` بلا استرجاع عشوائي.
   - الخطة المحسومة كـfragment ناقص تضبط `needs_semantic_planner=false`، فيسقط نداء LLM الزائد عند تشغيل الوضع `adaptive`.

5. **بوابة حقائق حساسة — غير مطلوبة لهذا السبب الجذري**
   - عند `link/contact/fee/admission_cutoff` وحالة `RELATIONSHIP_UNRESOLVED` أو `INCOMPLETE_EVIDENCE`، امنع النفي والتأكيد. اطلب توضيحاً أو قل إن التحقق تعذر تقنياً، مع إبقاء Answer LLM واحداً.
   - لا تجعل نص جواب المساعد السابق دليلاً؛ استخدمه للإحالة فقط ثم تحقق من exact corpus record.

6. **اختبارات regression — منفذة**
   - يغطي الاختبار fallback الحتمي، وقراءة planner مستقلة بلا entity، وfragmentين مختلفين، وموضوعاً قصيراً لكنه canonical.
   - تتحقق الاختبارات من typed QueryPlan والكيان canonical وحالة الاستيضاح، لا من نص جواب محفوظ.
   - الحزمة الكاملة بعد التغيير: `453 passed, 1 skipped`.

7. **تشغيل المزود — منفذ ومقاس**
   - كشف trace الحي `reasoning_budget_exhausted` على مسار `:nitro` بلا HTTP status أو timeout.
   - أزيل suffix `:nitro` من قيمة `SEMANTIC_PLANNER_MODEL` على Render مع الإبقاء على نفس اسم المتغير؛ أول قياس على النموذج الأساسي عاد `applied` بصفر أخطاء.
   - ضُبط `SEMANTIC_PLANNER_MODE=adaptive` (كما توصي `.env.example`) كي لا يدفع كل دور تكلفة planner حتى عندما تكون الخطة الحتمية مكتملة.

## ما لا يحتاج تغييراً

- Qdrant، embeddings، chunk count، top-k، BM25/RRF، reranker thresholds، وبيانات الروابط نفسها.
