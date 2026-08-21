# تشغيل Qdrant على سيرفر الجامعة

هذا المسار لا يغيّر JSON المصدر، أسماء MongoDB collections، chunking، نموذج
Jina، أبعاد المتجهات، BM25، RRF أو reranker. في البداية يعمل Qdrant بوضع
`shadow`: تُرفع إليه نفس المتجهات وتُقارن درجاته، لكن الإجابة تظل مبنية على
درجات NumPy القديمة.

## 1. الإعداد

انسخ `.env.server.example` إلى `.env.server` واضبط القيم الحالية نفسها، ثم
ولّد مفتاح Qdrant منفصلاً لا يقل عن 32 حرفاً:

```bash
openssl rand -hex 32
```

الإعداد الأول يجب أن يحتوي:

```env
INDEX_BACKEND=mongo
VECTOR_BACKEND=shadow
QDRANT_URL=http://qdrant:6333
QDRANT_API_KEY=<random-64-hex>
QDRANT_COLLECTION=iug_kb_dense_d1024_v1
QDRANT_COLLECTION_ALIAS=iug_kb_active
QDRANT_EXACT_SEARCH=true
QDRANT_PARITY_MAX_POINTS=10000
QDRANT_FAIL_OPEN=true
QDRANT_PRIVATE_NETWORK=true
QDRANT_STORE_TEXT=false
```

`QDRANT_PRIVATE_NETWORK=true` صحيح فقط لأن Qdrant لا يملك host port في ملف
Compose ولا يمكن الوصول إليه إلا من شبكة الحاويات. الـAPI وحده مربوط على
`127.0.0.1:8000` كي يمر الوصول العام عبر reverse proxy الجامعة.
`QDRANT_STORE_TEXT=false` يبقي النصوص الأصلية في Mongo فقط؛ Qdrant يستقبل
المتجهات والمعرّفات وmetadata المفلترة وبصمات النص، وهي كافية لمسار المقارنة
والاسترجاع الحالي.

## 2. إنشاء المجلدات والتشغيل

```bash
mkdir -p var/qdrant var/qdrant-snapshots
docker compose --env-file .env.server -f docker-compose.university.yml up -d --build
```

يمكن فحص السجل والجاهزية:

```bash
docker compose --env-file .env.server -f docker-compose.university.yml logs -f api qdrant
curl -fsS http://127.0.0.1:8000/ready
```

## 3. Backfill حتمي

تهيئة الـAPI تنفذ backfill تلقائياً من مصفوفات الفهرس الحالية. ويمكن تشغيل
العملية صراحة دون فتح حركة مستخدمين:

```bash
docker compose --env-file .env.server -f docker-compose.university.yml run --rm \
  api python scripts/migrate_qdrant.py
```

كل generation تُقبل فقط بعد تحقق Qdrant من أن عدد نقاطها يطابق عدد chunks.
النشر يُسجل في Mongo collection اسمها `rag_vector_publications`؛ تبديل المؤشر
يحدث كتحديث ذري لوثيقة واحدة، والجيل السابق يبقى متاحاً للرجوع.

## 4. مرحلة shadow

اترك `VECTOR_BACKEND=shadow` وشغّل الأسئلة الذهبية والحية:

```bash
python -m pytest -q
python scripts/verify_qdrant_shadow.py
PYTHONIOENCODING=utf-8 python eval/run_eval.py
```

فاحص shadow السريع يمرّر متجهات تمثيلية من كل namespace حقيقي عبر المسارين،
ولا يستدعي Jina أو نموذج الإجابة ولا يطبع نصوص المقاطع. نجاحه يتطلب صفراً
في `shadow_mismatches` و`fallbacks`.

راقب من `/ready`:

- `qdrant_shadow_comparisons` يجب أن يزداد.
- `qdrant_shadow_mismatches` يجب أن يبقى صفراً.
- `qdrant_fallbacks` يجب أن يبقى صفراً أثناء سلامة الخدمة.
- `qdrant_last_error_category` يجب أن يكون `null`.

لا يتم cutover إذا تجاوز أي namespace قيمة `QDRANT_PARITY_MAX_POINTS`. ذلك
يتطلب تقييماً منفصلاً لمسار ANN محدود المرشحين بدلاً من تغيير ترتيب الإجابات
ضمن هجرة التخزين.

## 5. التفعيل والرجوع

بعد نجاح shadow غيّر فقط:

```env
VECTOR_BACKEND=qdrant
```

ثم أعد إنشاء خدمة الـAPI:

```bash
docker compose --env-file .env.server -f docker-compose.university.yml up -d --build api
```

يبقى `INDEX_BACKEND=mongo` لفترة الأمان. الرجوع الفوري لا يحتاج ترحيل بيانات:

```env
VECTOR_BACKEND=legacy
```

بعد دورة تشغيل مستقرة ونجاح الاختبارات يمكن إزالة BSON blobs في إصدار منفصل؛
لا تُحذف أثناء أول cutover.

## 6. النسخ الاحتياطي

أنشئ snapshot لكل physical collection، وليس alias فقط:

```bash
docker compose --env-file .env.server -f docker-compose.university.yml exec api \
  python -c "import os,requests; r=requests.post('http://qdrant:6333/collections/iug_kb_dense_d1024_v1/snapshots', headers={'api-key': os.environ['QDRANT_API_KEY']}, timeout=60); r.raise_for_status(); print(r.json())"
```

حاوية Qdrant في الملف الافتراضي لا تنشر 6333 على host؛ الأمر يعمل من حاوية
الـAPI داخل شبكة Compose. انسخ ملفات
`var/qdrant-snapshots` إلى جهاز آخر. Qdrant snapshots لا تحفظ aliases، لذلك
يجب أن تشمل نسخة MongoDB أيضاً `rag_vector_publications`، وتُعاد alias
`iug_kb_active` أثناء الاستعادة.

## 7. حدود التشغيل

- التخزين يجب أن يكون SSD/NVMe محلياً بنظام ملفات POSIX، وليس NFS.
- لا تنشر المنافذ 6333/6334 للإنترنت.
- لا تسجل `QDRANT_API_KEY` أو corpus text في logs.
- السيرفر الواحد ليس HA؛ snapshot يعيد البيانات لكنه لا يمنع downtime.
- أي تغيير في model/task/dimensions يبني physical collection جديدة ثم يبدّل
  `iug_kb_active` ذرياً بعد اكتمال جميع namespaces.
