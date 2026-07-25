# ═══════════════════════════════════════════════════════════════════════
#  صورة إنتاج شات بوت الجامعة الإسلامية بغزة
#
#  البناء:    docker compose build
#  التشغيل:   docker compose up -d
#
#  لا يُخبز أي سرّ في الصورة — كل الأسرار تُمرَّر وقت التشغيل عبر .env
# ═══════════════════════════════════════════════════════════════════════

FROM python:3.12-slim

# PYTHONUNBUFFERED: يظهر السجل فوراً في docker logs بدل أن يُحتجز في مخزن.
# PYTHONDONTWRITEBYTECODE: لا ملفات .pyc داخل الحاوية.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONIOENCODING=utf-8 \
    TZ=Asia/Gaza

WORKDIR /app

# طبقة الاعتماديات وحدها أولاً: ما دام requirements.txt لم يتغيّر يعيد
# دوكر استخدام هذه الطبقة المخبأة، فيصبح إعادة البناء بعد تعديل الكود
# ثوانيَ بدل دقائق.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# ثم الكود (يتغيّر كثيراً — لذلك بعد الاعتماديات)
COPY . .

# مستخدم غير جذر: ثغرة في التطبيق لا تعني صلاحيات root داخل الحاوية.
# يملك /app كي يستطيع كتابة .index_cache/ عند INDEX_BACKEND=disk.
RUN useradd --create-home --shell /usr/sbin/nologin iugbot \
    && chown -R iugbot:iugbot /app
USER iugbot

EXPOSE 8000

# فحص الصحة عبر /health — بلا curl (غير موجود في slim) وبلا حزم إضافية.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8).status == 200 else 1)"

# ‏--proxy-headers مع الثقة بالوكيل: بدونها يصبح IP الوكيل هو عنوان كل
# الزوار، فتنهار حدود المعدل (الدخول وشات الزائر) إلى دلو عالمي مشترك.
CMD ["uvicorn", "server:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--proxy-headers", \
     "--forwarded-allow-ips", "*"]
