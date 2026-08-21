# تشخيص مشاكل روابط الخطط بعد تفعيل Qdrant

## النتيجة التنفيذية

- Qdrant سليم وليس سبب الإخفاق: `/ready=200`، الخلفية `qdrant`، المجموعة والـalias جاهزان، 208 استعلامات، صفر fallback، ولا `qdrant_last_error_category`.
- قائمة الماجستير المعروضة صحيحة وتطابق سجل القائمة الكاملة (48 برنامجاً).
- بيانات بكالوريوس اللغة العربية صحيحة في corpus: حد أدنى 65%، رسوم الساعة 18 JOD، والرابط `https://tinyurl.com/259jcu89`.
- رابط بكالوريوس هندسة الحاسوب صحيح في corpus: `https://tinyurl.com/22m6pg2j`.
- أول طبقة خاطئة في «رابط خطتها؟» و«رابط ح» هي `conversation_frame`: الكيان الأكاديمي الحديث لا يُربط بالمطالبة `link` بثبات، فيتحول البحث إلى مجموعة واسعة أو كيان سطحي غير صالح.
- توجد مشكلة تشغيلية جديدة مساهمة: منذ نشر اليوم فشل 9 من 12 نداء semantic planner (75%)، ومتوسط النداء 7411ms. في عينة 14 أغسطس نجحت 32 من 32 بمتوسط 1354ms على نفس الموديل والوضع.
- أثبت trace ما بعد النشر أن فشل `openai/gpt-oss-120b:nitro` هو `reasoning_budget_exhausted`، بلا timeout أو HTTP status. بعد إزالة `:nitro` نجح planner (`status=applied`, صفر أخطاء)، ثم ضُبط وضعه إلى `adaptive` لتجنب استدعائه في الأدوار المحسومة.
- لا تسجل Render أخطاء مستوى error/warning لأن الاستثناء يُلتقط داخل planner ويظهر فقط كـ`llm.components.semantic_planner.status=error` في `RAG_TRACE`.
- كان نوع السبب الداخلي وHTTP status مفقودين من التجميع النهائي؛ أضيفا كحقول آمنة بلا نص الطلب أو رسالة المزود.
- بوابة الأدلة `advisory_only`: سمحت باستدعاء Answer LLM مع `RELATIONSHIP_UNRESOLVED` أو `INCOMPLETE_EVIDENCE`. لذلك أعاد نفس سؤال «رابط خطتها؟» جواباً خاطئاً في الجلسة الأصلية ثم جواباً صحيحاً في إعادة الاختبار، بينما بقيت الأدلة غير كافية في المرتين.

## التصنيف

| الحالة | الطبقة الأساسية | طبقات مساهمة | الثقة |
|---|---|---|---|
| رابط خطتها؟ بعد بكالوريوس لغة عربية | `conversation_frame` | `semantic_planner`, `evidence_sufficiency`, `answer_generation` | عالية |
| رابط ح بعد رابط هندسة الحاسوب | `conversation_frame` | `timing_external_service`, `evidence_sufficiency`, `answer_generation` | عالية |
| تدهور semantic planner اليوم | `timing_external_service` | `observability` | عالية لوجود الخطأ، متوسطة لسبب المزود الدقيق |

## دليل عدم ارتباط الخلل بقاعدة المتجهات

- الفهارس 13/13 و642 chunk جاهزة.
- alias `iug_kb_active` فعال.
- Qdrant نفذ الاسترجاع دون fallback أو خطأ.
- نفس عائلة إخفاقات `رابط خطتها؟` موثقة قبل تحويل Qdrant في تقارير 12 و14 أغسطس.
- السؤال الصريح «رابط خطة اللغة العربية؟» استرجع الرابط الصحيح، ما ينفي غياب المتجه أو السجل.

## الأدلة الناقصة

- قبل الإصلاح لم يكن `RAG_TRACE` يحفظ `error_type` و`error_cause_type` و`upstream_status` لكل مكوّن LLM؛ أضيفت الحقول الآن وستظهر في الطلبات التالية بعد النشر.
- لا يحفظ trace اسم endpoint/provider الفعلي الذي اختاره OpenRouter لمسار `:nitro`.
- لا يتوفر baseline رسمي عام؛ استُخدمت عينة Render بتاريخ 14 أغسطس للمقارنة التشغيلية.

## الإصلاح المنفذ محلياً

- ثُبّت كيان برنامج الخطة من أحدث دور مستخدم موثّق عبر corpus vocabulary، بما في ذلك الصيغ التي تحذف أداة التعريف مثل «لغة عربية».
- صار `QueryPlan` يحمل `canonical_field=link`, `resource_type=study_plan`, `entity_kind=program`, والبرنامج/المرحلة canonical قبل الاسترجاع.
- عقد المصالحة الحالي يستخدم المرجع الحتمي الموثّق، فلا تستطيع قراءة semantic مستقلة أو خالية من الكيان محوه.
- fragment الرابط غير المكتمل لا يتحول إلى entity أو بحث واسع؛ يصير `requires_clarification=true` بلا claim قابل للاسترجاع.
- fragment المحسوم حتمياً كطلب ناقص يضبط أيضاً `needs_semantic_planner=false`؛ لا توجد فائدة من LLM إضافي لإعادة اكتشاف ضرورة التوضيح.
- أضيفت أنواع الخطأ والسبب وHTTP status إلى timing لكل مكوّن LLM، و`semantic_planner_error_type` إلى الملخص النهائي، دون تسجيل prompt أو رسالة مزود أو نص حساس.
- لا توجد مكالمات LLM/embedding/retrieval إضافية، ولم تتغير بيانات JSON أو Qdrant أو RBAC.

## التحقق المحلي بعد الإصلاح

- الاختبارات المستهدفة: `45 passed`.
- اختبارات الجوار للمحادثة/semantic/admission/production: `343 passed`.
- الحزمة الكاملة: `453 passed, 1 skipped`.
