# النشر على سيرفر الجامعة — دليل كامل من الصفر

مكتوب لمن لم يُدِر سيرفراً من قبل: كل أمر مشروح، ماذا يفعل ولماذا.

> النشر السابق على Render موثّق في [`render.yaml`](render.yaml) ويبقى صالحاً
> كخطة احتياطية. هذا الدليل يخصّ سيرفر الجامعة.

---

## ١. الصورة النهائية

```
سيرفر الجامعة (Ubuntu 24.04 · 16 نواة · 15 جيغا)
│
├── MongoDB           ← خارج الدوكر، مرتبطة بـ127.0.0.1 فقط
│                        (كل المعرفة والفهرس والجلسات)
└── حاوية دوكر
    └── التطبيق (FastAPI + uvicorn) على المنفذ 8000
        │
        └── نداءات خارجية:
            ├── OpenRouter  ← نموذج المحادثة (gpt-oss-20b)
            └── Jina        ← التضمين والريرانكر
```

**لماذا مونغو خارج الدوكر؟** البيانات تبقى بيد مدير السيرفر: حذف الحاوية أو
إعادة بنائها لا تمسّ قاعدة البيانات، والنسخ الاحتياطي أمر واحد مباشر.

**لماذا `network_mode: host`؟** مونغو تُصغي على `127.0.0.1` فقط — وهذا هو
الصواب أمنياً. حاوية على شبكة منفصلة لن تصل إليها، والبديل كان فتح مونغو على
الشبكة. مع شبكة المضيف يعمل `mongodb://127.0.0.1:27017` كما هو، وتبقى مونغو
مغلقة.

---

## ٢. تجهيز السيرفر (مرة واحدة)

### أ. تثبيت دوكر

```bash
curl -fsSL https://get.docker.com | sudo sh
```

ثم اسمح لمستخدمك بتشغيل دوكر بلا `sudo`:

```bash
sudo usermod -aG docker $USER
```

**اخرج من SSH وادخل مجدداً** — العضوية الجديدة لا تسري على جلسة مفتوحة.
تحقق:

```bash
docker run --rm hello-world
```

### ب. التأكد أن مونغو تعمل ومغلقة على الخارج

```bash
sudo systemctl status mongod
```

يجب أن تظهر `active (running)`. ثم:

```bash
sudo ss -tlnp | grep 27017
```

المطلوب أن يظهر `127.0.0.1:27017` — لا `0.0.0.0:27017`. لو ظهر `0.0.0.0`
فمونغو مكشوفة على الشبكة: عدّل `bindIp` في `/etc/mongod.conf` إلى
`127.0.0.1` ثم `sudo systemctl restart mongod`.

### ج. استيراد البيانات

الملف المرفوع سابقاً في `/home/ai/iug-chat-bot/data/`:

```bash
cd /home/ai/iug-chat-bot/data
unzip mongodb_export_20260725_120648.zip -d dump
mongorestore --uri="mongodb://127.0.0.1:27017" dump/
```

تحقق أن البيانات وصلت:

```bash
mongosh --quiet --eval 'db.getSiblingDB("uploaded_files").getCollectionNames()'
```

```bash
mongosh --quiet --eval 'db.getSiblingDB("uploaded_files").academic_programs.countDocuments()'
```

المتوقع: **13** مجموعة معرفة، و**182** مستنداً في `academic_programs`.

---

## ٣. نشر التطبيق

### أ. جلب الكود

```bash
cd /home/ai && git clone https://github.com/BasemDaqarem/Iug-Chat-Bot.git iug-chat-bot-app
```

### ب. إعداد الأسرار

```bash
cd /home/ai/iug-chat-bot-app && cp .env.server.example .env
```

ولّد سرّين قويين واطبعهما:

```bash
echo "JWT_SECRET=$(openssl rand -hex 32)"; echo "ADMIN_API_KEY=$(openssl rand -hex 24)"
```

ثم افتح الملف وعبّئ: السرّين أعلاه، ومفتاح OpenRouter، ومفتاح Jina، وبيانات
أول حساب أدمن.

```bash
nano .env
```

الحفظ: `Ctrl+O` ثم `Enter` ثم `Ctrl+X`.

> `API_ENV=production` يرفض الإقلاع بسرّ JWT أقصر من 32 حرفاً — هذا مقصود
> ومطلوب، لا تخفّفه.

### ج. البناء والتشغيل

```bash
docker compose up -d --build
```

أول بناء يستغرق دقيقتين إلى أربع. `-d` تعني التشغيل في الخلفية.

### د. التحقق

```bash
docker compose logs -f
```

انتظر حتى يستقر السجل ثم اخرج بـ `Ctrl+C`. بعدها:

```bash
curl http://127.0.0.1:8000/health
```

المطلوب `"status":"ok"`. ومن أي جهاز على شبكة الجامعة:

```
http://10.0.0.225:8000/app/            ← واجهة الطلاب
http://10.0.0.225:8000/app/admin.html  ← لوحة الإدارة
```

ادخل بحساب الأدمن، **ثم احذف سطر `ADMIN_BOOTSTRAP_PASSWORD` من `.env`** وأعد
التشغيل بـ `docker compose up -d`.

---

## ٤. التحديث بعد أي تعديل — اقرأ هذا القسم جيداً

**على Render كان كل `git push` إلى `main` ينشر تلقائياً. هنا لا يحدث ذلك،
ولا يجب أن يحدث.**

تعديل يصل الطلاب لحظة دفعه يعني أن أي خطأ ينزل على الإنتاج بلا مراجعة. على
سيرفر الجامعة النشر **خطوة مقصودة**:

```bash
cd /home/ai/iug-chat-bot-app && git pull && docker compose up -d --build
```

تعمل وتدفع على GitHub وقتما شئت، وتنشر حين تكون جاهزاً. الانقطاع أثناء
النشر ثوانٍ.

### الرجوع عن نشر فاشل

```bash
git log --oneline -5
```

اختر آخر كومِت سليم ثم:

```bash
git checkout <رمز-الكومِت> && docker compose up -d --build
```

البيانات لا تتأثر — هي في مونغو خارج الحاوية.

---

## ٥. النسخ الاحتياطي

نسخة يدوية:

```bash
mongodump --uri="mongodb://127.0.0.1:27017" --out=/home/ai/backups/$(date +%F)
```

نسخة يومية تلقائية 2:00 فجراً — افتح `crontab -e` وأضف السطر التالي (يحتفظ
بآخر 14 يوماً ويحذف الأقدم):

```
0 2 * * * mongodump --uri="mongodb://127.0.0.1:27017" --out=/home/ai/backups/$(date +\%F) && find /home/ai/backups -maxdepth 1 -type d -mtime +14 -exec rm -rf {} +
```

---

## ٦. الوصول من خارج شبكة الجامعة (اختياري)

السيرفر الآن على `10.0.0.225` — شبكة داخلية. لفتحه للطلبة من الخارج تحتاج من
إدارة الشبكة اسم نطاق (مثلاً `chatbot.iugaza.edu.ps`) موجّهاً للسيرفر، ثم
Nginx أمام التطبيق مع شهادة HTTPS:

```bash
sudo apt install -y nginx certbot python3-certbot-nginx
```

```bash
sudo certbot --nginx -d chatbot.iugaza.edu.ps
```

> **HTTPS ليس تجميلاً هنا**: التطبيق يرسل كلمات مرور وتوكنات JWT. بدونها
> تنتقل نصاً مكشوفاً على الشبكة.

بعد وضع Nginx أمامه، امنع الوصول المباشر للمنفذ 8000 من الشبكة بالجدار
الناري (يبقى متاحاً لـNginx على نفس السيرفر):

```bash
sudo ufw allow 80,443/tcp && sudo ufw deny 8000/tcp && sudo ufw enable
```

> تعديل `API_HOST` في `.env` **لا يكفي هنا**: أمر التشغيل داخل الحاوية
> يمرّر `--host 0.0.0.0` صراحةً (وهو الصواب للحاويات)، فلا يقرأ uvicorn
> قيمة `API_HOST`. الجدار الناري هو الضابط الصحيح في هذه الحالة.

---

## ٧. أوامر يومية

| المطلوب | الأمر |
|---|---|
| الحالة | `docker compose ps` |
| السجل الحيّ | `docker compose logs -f` |
| آخر 100 سطر | `docker compose logs --tail=100` |
| إعادة تشغيل | `docker compose restart` |
| إيقاف | `docker compose down` |
| استهلاك الموارد | `docker stats iug-chatbot` |

---

## ٨. حين لا يعمل شيء

**الحاوية تُعيد التشغيل باستمرار** — اقرأ `docker compose logs --tail=50`.
السبب الأشيع: سرّ ناقص أو ضعيف في `.env`.

**`/health` لا يستجيب** — أول إقلاع قد يبني فهرس المتجهات. لو ظهرت رسائل
تضمين كثيرة في السجل فإن `embedding_index` لم تُستورد وهو يعيد بناءها (بطيء
ويستهلك حصة Jina). تحقق:

```bash
mongosh --quiet --eval 'db.getSiblingDB("iug_chatbot").embedding_index.countDocuments()'
```

صفر يعني أن الاستيراد لم يشمل الفهرس — أعد `mongorestore` كاملاً.

**خطأ اتصال مونغو** — تأكد أن `MONGO_URI=mongodb://127.0.0.1:27017` وأن
`network_mode: host` موجود في `docker-compose.yml`. بدونه لن تصل الحاوية إلى
مونغو المرتبطة بالمضيف المحلي.

**الجواب بطيء** — التأخير غالباً من المزوّد الخارجي لا من السيرفر: كل سؤال
يستدعي OpenRouter حتى ست مرات (مخطط + توليد + مدقق).

---

## ربط رقم واتساب (اختياري)

التكامل جاهز في المشروع وخامل ما لم تُضبط مفاتيح `WHATSAPP_*`. الخطوات
كاملة — من إنشاء تطبيق Meta حتى أول رسالة — في
[`docs/دليل_ربط_البوت_برقم_واتساب.md`](docs/دليل_ربط_البوت_برقم_واتساب.md).

باختصار:

1. اضبط في `.env` (أو لوحة Render): `WHATSAPP_VERIFY_TOKEN` و
   `WHATSAPP_ACCESS_TOKEN` و`WHATSAPP_PHONE_NUMBER_ID` و`WHATSAPP_APP_SECRET`.
2. في Meta: **WhatsApp → Configuration → Webhook** ← الرابط
   `https://<النطاق>/webhook` ونفس الـ verify token، ثم **Subscribe** لحقل
   `messages`.
3. جرّب برسالة، وراقب سجل الخدمة: `📥 رسالة text …` ثم `📤 أُرسل الجزء 1/1 …`.

النقطتان الوحيدتان المضافتان هما `GET /webhook` و`POST /webhook`؛ لم يتغير أي
مسار قائم، والإجابة تأتي من نفس دالة الشات التي يستعملها الموقع.
