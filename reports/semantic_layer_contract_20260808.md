# تقرير تشخيص وإصلاح طبقة Semantic في IUG Chatbot

**التاريخ:** 2026-08-08  
**الفرع:** `agent/semantic-authority-diagnostics`  
**النطاق:** Semantic Planner / Context Resolution / Entity Grounding / Canonicalization

## الملخص التنفيذي

المشكلة ليست أن `openai/gpt-oss-120b` غير كافٍ، وليست مشكلة sampling بالدرجة الأولى. إعدادات النظام أصلًا شبه deterministic (`temperature=0.0`, `top_p=1.0`, `seed=42`). المشكلة الأساسية هي العقد بين الـLLM والكود:

1. لا يوجد فصل صريح بين **عبارة الإحالة** مثل `الكلية هادي` وبين **الكيان المحلول** مثل `كلية الهندسة`.
2. historical anchors يمكن أن تتكون من entity غير صالح وتسمم الأدوار التالية.
3. post-processing يستطيع استبدال semantic entity صحيح بآخر قديم خاطئ.
4. أسماء أو aliases موثقة في corpus مثل `كلية التجارة` لا تمر دائمًا عبر canonical vocabulary قبل أن تصبح retrieval state.

الحل ليس blacklist لكلمات منفردة، بل **Semantic Contract Layer**: الـLLM يفهم اللغة، والكود يتحقق ويؤرّض ويعمل canonicalization، لكنه لا يعيد كتابة معنى صحيح.

## الأدلة التشخيصية

### 1) `كم تخصص في الكلية هادي؟`

بعد سؤال صريح عن كلية الهندسة، وصل history إلى Semantic Planner، لكن القراءة أصبحت تقريبًا:

```text
context_mode = independent
operation = count
faculty = "هادي"
```

`هادي` reference expression وليست اسم كلية، ومع ذلك تحولت إلى entity قابلة للتخزين والاسترجاع.

### 2) `كم عددهم`

الدور التالي صار follow-up لكنه ورث entity الفاسد `هادي`، فتحول الخطأ من فشل لحظي إلى **context poisoning**:

```text
كلية الهندسة
  ↓
الكلية هادي
  ↓
entity = هادي
  ↓
planning_summary.entity_candidates = [هادي]
  ↓
كم عددهم
  ↓
يرث هادي
```

### 3) `وضحلي جوابك`

الـraw Semantic Model فهم المرجع الصحيح (`التحويل الداخلي`) بثقة عالية، ثم post-processing استبدله بـhistorical anchor سيئ (`وضح`). هذه **authority bug** واضحة: الكود تجاوز التحقق إلى إعادة تفسير المعنى.

### 4) `كلية التجارة` مع معدل 79%

الـSemantic Model فهم السؤال كـeligibility وأخرج `faculty="كلية التجارة"`، لكن retrieval state بقي على الاسم السطحي رغم وجود `name_vocabulary.py` المصمم لربط الاسم التاريخي/العام بالاسم الرسمي المستخرج من corpus. النتيجة خلط بين أدلة كلية الاقتصاد والعلوم الإدارية وعبارة أن كلية التجارة غير موثقة.

## لماذا تغيير 120B أو Temperature ليس الحل الأول؟

النموذج نفسه نجح في حالات مثل:

```text
قصدي كم تخصص في الكلية هذه
→ كلية الهندسة
→ 15 تخصصًا
```

كما أن إعدادات sampling أصلًا ثابتة. إذا كان العقد يسمح بـ`faculty="هادي"` فإن `temperature=0` قد يجعل الخطأ أكثر ثباتًا بدل إصلاحه.

## أصل المشكلة المعماري

### Mention vs Entity

المفروض تمثيل:

```json
{
  "reference_expression": "الكلية هادي",
  "resolved_entity": "كلية الهندسة"
}
```

وليس:

```json
{"faculty": "هادي"}
```

### Semantic vs Deterministic authority

المسار الصحيح:

```text
User + structured history
        ↓
120B Semantic Interpreter
        ↓
Semantic Validator / Canonicalizer
        ↓
Query Planner
        ↓
RAG
```

وليس:

```text
Deterministic interpretation
        ↓
120B
        ↓
Deterministic post-processing overwrites meaning
```

## Semantic Contract المقترح

### ترتيب مصادر الكيان

```text
current canonical subject
    >
valid semantic resolved entity
    >
valid historical anchor
    >
clarification
```

### قواعد السلطة

1. reference expressions لا تصبح entities نهائية.
2. semantic entity صالح ومؤرّض لا يستبدل بـhistorical anchor.
3. historical anchor fallback فقط وليس authority أعلى.
4. anchor لا يُعتبر صالحًا إلا إذا كان grounded/canonical وليس conversational filler.
5. aliases والأسماء التاريخية تمر عبر corpus-derived `NameVocabulary` قبل retrieval state.
6. لا نضيف LLM call جديدًا.
7. `deterministic_plan` يصبح hint داخل Prompt وليس حقيقة لغوية واجبة النسخ.

## أمثلة للسلوك المطلوب

### Coreference

```text
ما معدل القبول في كلية الهندسة؟
كم تخصص في الكلية هادي؟
```

المطلوب: `كلية الهندسة`، وليس `هادي`.

### Poison prevention

```text
كم عددهم
```

لا يجوز أن يرث `هادي` أو أي reference surface مشابه.

### Preserve valid semantic output

إذا raw 120B قال `التحويل الداخلي` وكان grounded، لا يجوز للكود استبداله بـ`وضح`.

### Canonical alias

```text
بدي أخش كلية التجارة ومعدلي 79%
```

إذا vocabulary المستخرج من corpus يربط `كلية التجارة` بالاسم الرسمي، تستخدم الطبقة الاسم الرسمي في entities/claims/retrieval بدل اعتبارهما مؤسستين مختلفتين.

## معيار النجاح

> لا يمكن لأي surface reference أو conversational filler أن يتحول إلى historical academic anchor، ولا يمكن لـhistorical anchor أن يستبدل Semantic entity صالحًا، وكل اسم أكاديمي معروف في corpus يمر عبر canonical vocabulary قبل استخدامه في retrieval state.
