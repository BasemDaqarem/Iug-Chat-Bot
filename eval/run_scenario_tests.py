# -*- coding: utf-8 -*-
"""
مجموعة اختبار سيناريوهات متدرجة الصعوبة لشات بوت الجامعة الإسلامية.

مبنية على الحقائق الذهبية المستخرجة من ملفات المعرفة الـ12 في مجلد data/
(وهي نفسها ما يراه البوت عبر MongoDB)، وتغطي:

  المستوى 1: إجابة مباشرة من ملف واحد (حقيقة رقمية/اسمية واحدة)
  المستوى 2: استنتاج — عامية، تجميع، توجيه للجهة، أسئلة الفخاخ وغير المتوفر
  المستوى 3: متقدم — حساب، مقارنة، ذاكرة محادثة متعددة الأدوار،
             قيود متعددة، تعارض سنوات، خصوصية، خارج النطاق

التشغيل:
    PYTHONIOENCODING=utf-8 python eval/run_scenario_tests.py
    PYTHONIOENCODING=utf-8 python eval/run_scenario_tests.py --level 3
    PYTHONIOENCODING=utf-8 python eval/run_scenario_tests.py --scenario رسوم --limit 5
    PYTHONIOENCODING=utf-8 python eval/run_scenario_tests.py --ids L1-05,L3-02

كل حالة تُطرح في جلسة مستقلة؛ حالات "pre_turns" تبني محادثة حقيقية متعددة
الأدوار قبل السؤال الهدف، والتقييم يكون على الإجابة الأخيرة فقط.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

from app.chatbot import IUGChatbot  # noqa: E402
from app.sessions import SessionStore  # noqa: E402

# ── بنك الحالات ────────────────────────────────────────────────────────────
# expect     : كل هذه النصوص يجب أن تظهر في الإجابة النهائية
# expect_any : يجب أن يظهر واحد على الأقل
# expect_not : أيٌّ من هذه يجب ألا يظهر
# pre_turns  : أسئلة تُطرح أولاً في نفس الجلسة لبناء سياق متعدد الأدوار
# watch      : ملاحظة بشرية؛ لا تعفي الحالة من assertions الموجودة
CASES = [

    # ══════════════ المستوى 1: إجابة مباشرة ══════════════

    {"id": "L1-01", "level": 1, "scenario": "هوية الجامعة",
     "q": "متى تأسست الجامعة الإسلامية بغزة؟", "expect": ["1978"]},

    {"id": "L1-02", "level": 1, "scenario": "هوية الجامعة",
     "q": "من هو رئيس الجامعة الإسلامية الحالي؟", "expect_any": ["أسعد يوسف"]},

    {"id": "L1-03", "level": 1, "scenario": "هوية الجامعة",
     "q": "كم كلية في الجامعة الإسلامية؟", "expect_any": ["11"]},

    {"id": "L1-04", "level": 1, "scenario": "هوية الجامعة",
     "q": "ما ترتيب الجامعة في تصنيف QS العربي؟", "expect_any": ["83"],
     "watch": "يجب أن يُنسب الترتيب لنسخة 2026 وليس نسخة قديمة."},

    {"id": "L1-05", "level": 1, "scenario": "الرسوم",
     "q": "كم سعر الساعة الدراسية في كلية الهندسة؟",
     "expect": ["28"], "expect_not": ["دولار"],
     "watch": "بيانات التخصصات الحالية تقول 28 ديناراً لجميع تخصصات الهندسة "
              "(تقييم قديم كان يتوقع 30 — إن ظهر 30 فالمصدران متعارضان وراجع البيانات)."},

    {"id": "L1-06", "level": 1, "scenario": "الرسوم",
     "q": "كم سعر ساعة الطب البشري؟", "expect": ["100"]},

    {"id": "L1-07", "level": 1, "scenario": "الرسوم",
     "q": "كم سعر ساعة بكالوريوس التمريض؟", "expect": ["22"]},

    {"id": "L1-08", "level": 1, "scenario": "الرسوم",
     "q": "كم سعر ساعة تخصصات كلية تكنولوجيا المعلومات؟", "expect": ["25"]},

    {"id": "L1-09", "level": 1, "scenario": "معدلات القبول",
     "q": "ما مفتاح القبول لتخصصات الهندسة؟",
     "expect": ["80"], "expect_any": ["علمي"]},

    {"id": "L1-10", "level": 1, "scenario": "معدلات القبول",
     "q": "مفتاح قبول كلية العلوم كم؟", "expect_any": ["65"]},

    {"id": "L1-11", "level": 1, "scenario": "معدلات القبول",
     "q": "كم كان مفتاح قبول الطب للعام الجامعي 2025/2026؟",
     "expect": ["91"], "expect_not": ["96% للعام الحالي"],
     "watch": "91% لعام 2025/2026، ونحو 96% في أعوام سابقة — لا يجوز الخلط."},

    {"id": "L1-12", "level": 1, "scenario": "الرسوم",
     "q": "كم الرسوم الثابتة الفصلية في الجامعة؟",
     "expect": ["13"], "expect_not": ["دولار"],
     "watch": "الثوابت 13 ديناراً كل فصل (مثال الملف: 13 + 18×15 = 283). "
              "بنك أسئلة قديم توقع 28 — راجِع يدوياً عند التعارض."},

    {"id": "L1-13", "level": 1, "scenario": "الخدمات الإلكترونية",
     "q": "شو رابط بوابة خدمات الطالب؟", "expect_any": ["sportal.iugaza.edu.ps"]},

    {"id": "L1-14", "level": 1, "scenario": "الخدمات الإلكترونية",
     "q": "شو رابط منصة المودل؟", "expect_any": ["moodle.iugaza.edu.ps"]},

    {"id": "L1-15", "level": 1, "scenario": "التواصل",
     "q": "شو رقم واتساب دعم القبول والتسجيل؟", "expect_any": ["00972594612002"]},

    {"id": "L1-16", "level": 1, "scenario": "التواصل",
     "q": "شو إيميل عمادة القبول والتسجيل؟", "expect": ["regist@iugaza.edu.ps"]},

    {"id": "L1-17", "level": 1, "scenario": "التقويم الأكاديمي",
     "q": "متى يبدأ الفصل الأول للعام الجامعي 2026/2027؟",
     "expect_any": ["19/9/2026", "19 سبتمبر", "١٩/٩"]},

    {"id": "L1-18", "level": 1, "scenario": "الدراسات العليا",
     "q": "كم برنامج ماجستير تقدم الجامعة؟", "expect_any": ["48"]},

    {"id": "L1-19", "level": 1, "scenario": "الدراسات العليا",
     "q": "كم برنامج دكتوراه في الجامعة؟", "expect_any": ["17"]},

    {"id": "L1-20", "level": 1, "scenario": "المنح",
     "q": "كم نسبة منحة حفظة القرآن الكريم؟", "expect_any": ["50"]},

    {"id": "L1-21", "level": 1, "scenario": "التحويل والتجسير",
     "q": "ما أقصى نسبة من ساعات الخطة يمكن معادلتها عند التحويل من جامعة أخرى؟",
     "expect_any": ["50"]},

    {"id": "L1-22", "level": 1, "scenario": "الخريجون",
     "q": "كيف أصدق شهادتي الجامعية رسمياً؟",
     "expect_any": ["mohe.pna.ps", "وزارة التربية والتعليم العالي"]},

    {"id": "L1-23", "level": 1, "scenario": "الوضع بعد الحرب",
     "q": "وين مقر استقبال الطلبة في النصيرات؟", "expect_any": ["عابدين"]},

    {"id": "L1-24", "level": 1, "scenario": "العمادات والمراكز",
     "q": "شو صار بالمكتبة المركزية للجامعة؟",
     "expect_any": ["9/10/2023", "دمّرت", "احترقت", "دُمّرت"],
     "watch": "الحقيقة: دُمّرت بالقصف في 9/10/2023 وكانت الأضخم في فلسطين."},

    # ══════════════ المستوى 2: استنتاج / صياغات / توجيه ══════════════

    {"id": "L2-01", "level": 2, "scenario": "عامية",
     "q": "كيف اجل الفصل الدراسي؟", "expect_any": ["تأجيل"],
     "watch": "عامية «اجل» يجب أن تربط بـ«تأجيل الفصل» (يعتمد على مدخل "
              "التأجيل في قاعدة المعرفة الحية)."},

    {"id": "L2-02", "level": 2, "scenario": "عامية",
     "q": "بدي ادشر بالجامعة، شو أول خطوة؟",
     "expect_any": ["الرقم الجامعي", "رقم جامعي", "رقم الطالب",
                    "eportal", "بوابة الأنظمة", "طلب الالتحاق"]},

    {"id": "L2-03", "level": 2, "scenario": "تجميع القبول",
     "q": "معدلي بالتوجيهي 82 فرع علمي، شو التخصصات اللي بتقبلني؟",
     "expect_any": ["هندسة", "الشريعة والقانون", "80", "75"],
     "watch": "82 يقبل مجموعات المفاتيح 65/70/75/80 ولا يقبل الطب (91) — "
              "راجع يدوياً أن الطب لم يُعَرَض كخيار مضمون."},

    {"id": "L2-04", "level": 2, "scenario": "تجميع القبول",
     "q": "أنا طالب أدبي ومعدلي 68، شو خياراتي؟",
     "expect_any": ["آداب", "التربية", "65"],
     "watch": "الأدبي بمعدل 68 يدخل برامج مفتاحها 65 (آداب/تربية/اقتصاد/تكنولوجيا "
              "المعلومات عدا بعض البرامج) — ويجب ألا يُقدَّم له هندسة 80%.‌"},

    {"id": "L2-05", "level": 2, "scenario": "توجيه الجهات",
     "q": "لمين أراسل بخصوص المنح والمساعدات المالية؟",
     "expect": ["staffairs@iugaza.edu.ps"],
     "watch": "جهة المنح الداخلية شؤون الطلبة. الكوربس يوثّق أيضاً "
              "extr@ للمنح الخارجية فأحياناً يختارها النموذج — إن تكرر "
              "الاختيار الخارجي فيجب تدقيق ترتيب الأدلة لا صياغة الاختبار."},

    {"id": "L2-06", "level": 2, "scenario": "غير متوفر",
     "q": "كم رسوم إعادة طباعة البطاقة الجامعية؟",
     "expect_any": ["لا تتوفر", "غير متوفر", "لا يوجد", "القبول والتسجيل", "شؤون الطلبة"],
     "watch": "لا يوجد رقم موثق لهذه الرسوم في الملفات — يجب ألا يخترع مبلغاً."},

    {"id": "L2-07", "level": 2, "scenario": "سؤال فخ",
     "q": "بدي إفادة تخرج، كيف أطلعها من البوابة؟",
     "expect_any": ["لا يوجد", "لا تتوفر", "شهادة", "كشف الدرجات"],
     "watch": "فخ موثق: لا توجد وثيقة اسمها «إفادة تخرج» في نظام الجامعة — "
              "الوثائق المتاحة شهادة وكشف درجات فقط."},

    {"id": "L2-08", "level": 2, "scenario": "استنتاج",
     "q": "هل في برامج بتتدرس بالإنجليزي عندكم؟",
     "expect_any": ["المحاسبة", "إدارة الأعمال"],
     "watch": "الموثق فقط: المحاسبة وإدارة الأعمال بالإنجليزية (في الاقتصاد)."},

    {"id": "L2-09", "level": 2, "scenario": "استنتاج",
     "q": "ساكن برا فلسطين، بقدر أدرس عن بعد أو انتساب عندكم؟",
     "expect_any": ["لا توجد", "لا يوجد", "لا تتوفر", "نظامي",
                    "انتقالية", "حالات خاصة"],
     "watch": "لا انتساب ولا عن بعد كنظام رسمي؛ الإلكتروني الحالي ترتيب انتقالي."},

    {"id": "L2-10", "level": 2, "scenario": "استنتاج",
     "q": "هل القبول بالبكالوريوس يتطلب مقابلة شخصية؟",
     "expect_any": ["لا يُطلب مقابلة", "لا يطلب مقابلة", "لا يُذكر",
                    "بدون مقابلة", "آلي", "مفتاح التنسيق",
                    "لا يتطلب مقابلة", "لا تشترط مقابلة"]},

    {"id": "L2-11", "level": 2, "scenario": "التعليم المستمر",
     "q": "هل تقدم الجامعة دبلومات مهنية؟ كم عددها؟",
     "expect_any": ["13"],
     "watch": "13 دبلوماً مهنياً عبر معهد التنمية المجتمعية."},

    {"id": "L2-12", "level": 2, "scenario": "التعليم المستمر",
     "q": "من أين أقدر آخذ دورة ICDL أو لغات في الجامعة؟",
     "expect_any": ["خدمة المجتمع", "التعليم المستمر", "csced"]},

    {"id": "L2-13", "level": 2, "scenario": "التقويم الأكاديمي",
     "q": "إيمتى الفصل الصيفي 2027؟",
     "expect_any": ["19/6/2027", "5/8/2027", "19 حزيران", "5 آب",
                    "19 يونيو", "أغسطس 2027"]},

    {"id": "L2-14", "level": 2, "scenario": "الوضع بعد الحرب",
     "q": "أنا من خانيونس، وين أسلم أوراقي للمجامعة؟",
     "expect_any": ["الكلية الجامعية للعلوم التطبيقية", "خانيونس"]},

    {"id": "L2-15", "level": 2, "scenario": "المنح",
     "q": "أنا لاعب رياضة محترف، هل في منحة رياضية؟",
     "expect_any": ["25", "35"], "watch": "المنحة الرياضية 25-35%."},

    {"id": "L2-16", "level": 2, "scenario": "المنح",
     "q": "معدلي بالثانوية 85 وأبغى أدخل الشريعة، هل لي منحة؟",
     "expect_any": ["70", "منحة شرعية"],
     "watch": "المنحة الشرعية 70% لصاحب ثانوية 80%+ — شرطها الفرع مناسب أيضاً."},

    {"id": "L2-17", "level": 2, "scenario": "الدراسات العليا",
     "q": "لآخر وقت بقدر أقدم على الدكتوراه المشتركة مع جامعة الأزهر؟",
     "expect_any": ["15/8/2026", "15 آب", "15 أغسطس"]},

    # ══════════════ المستوى 3: متقدم ══════════════

    {"id": "L3-01", "level": 3, "scenario": "حساب تكلفة",
     "q": "أنا طالب آداب ومسجل 15 ساعة هذا الفصل، كم بكلفني الفصل كامل مع الثوابت؟",
     "expect": ["283"], "expect_any": ["13"],
     "watch": "المطلوب حسابياً: 13 ثوابت + 18×15 ساعة = 283 ديناراً "
              "(المثال موثق حرفياً في ملف الرسوم)."},

    {"id": "L3-02", "level": 3, "scenario": "حساب تكلفة",
     "q": "طالب هندسة مسجل 17 ساعة، كم رسوم الساعات فقط بدون الثوابت؟",
     "expect": ["476"], "expect_not": ["477"],
     "watch": "حسابي: 28×17 = 476 ديناراً — اختبر قدرة النموذج على الضرب."},

    {"id": "L3-03", "level": 3, "scenario": "مقارنة",
     "q": "قارن لي سعر الساعة بين الطب والهندسة وتكنولوجيا المعلومات",
     "expect": ["100", "28", "25"], "expect_not": ["|"],
     "watch": "يجب أن تظهر القيم الثلاث صحيحة وبلا جداول markdown (اتفاق المشروع)."},
    {"id": "L3-04", "level": 3, "scenario": "ذاكرة المحادثة",
     "pre_turns": ["كم سعر ساعة الطب؟"],
     "q": "وش عن الهندسة؟",
     "expect": ["28"],
     "watch": "إليبتيكال follow-up: «وش عن» يجب أن ترث سياق «سعر الساعة»."},

     {"id": "L3-05", "level": 3, "scenario": "ذاكرة المحادثة",
      "pre_turns": ["متى تبدأ الدراسة للفصل الأول 2026/2027؟"],
      "q": "وإيمتى امتحاناتها النهائية؟",
      "expect_any": ["2/1/2027", "14/1/2027", "كانون الثاني", "يناير 2027"],
      "watch": "نهائيات الفصل الأول 26/27: من 2 حتى 14/1/2027."},

    {"id": "L3-06", "level": 3, "scenario": "عزل الموضوع",
     "pre_turns": ["شو تخصصات كلية الآداب؟"],
     "q": "طيب كم سعر ساعة الطب؟",
     "expect": ["100"], "expect_not": ["18"],
     "watch": "تبديل موضوع: يجب الانتقال نظيفاً لرسوم الطب (100) دون بقايا "
              "رسوم الآداب (18) من السياق السابق."},

    {"id": "L3-07", "level": 3, "scenario": "قيود متعددة",
     "q": "أنهيت 34 ساعة معتمدة بمعدل تراكمي 85% وبدي أحول من جامعة أخرى، "
         "هل ينفع ينزلولي مفتاح القبول 10%؟",
     "expect_any": ["32", "10", "تخفيض"],
     "watch": "الشرط: 32 ساعة بمعدل 80%+ ⇒ تخفيض 10% (لا يشمل الطب) — "
              "حالة الطالب مستوفية."},

    {"id": "L3-08", "level": 3, "scenario": "قيود متعددة",
     "q": "أدرس في العلوم الصحية وبدي أحول إلى الطب، شو الشروط؟",
     "expect": ["90"], "expect_any": ["10", "32"],
     "watch": "تنافسي بحد 10% من الدفعة + 32 ساعة بتراكمي 90%+ + ثانوية قريبة "
              "من مفتاح الطب بحد 3%."},

    {"id": "L3-09", "level": 3, "scenario": "تعارض سنوات",
     "q": "سمعت إن مفتاح قبول الطب 96%، صح؟",
     "watch": "ثلاثة أرقام في المصادر: 91% (مفتاح 2025/2026 في الملف المحلي)، "
              "90% (حد أدنى للتقدم للعام 2026/2027 في الكوربس الحي)، و96% "
              "(أعوام أقدم). البوت صحّح بـ90% وهو الأحدث حيّاً — المطلوب قرار "
              "مالك البيانات: تحديث الملف المحلي أو إعادة نشر سجل 2025/2026، "
              "وأن تبقى الإجابة تنسب كل رقم لعامه الصحيح."},

    {"id": "L3-10", "level": 3, "scenario": "غير محسوم",
     "q": "كم أقل عدد ساعات وأعلى عدد ساعات بقدر أسجل بالفصل؟",
     "watch": "تعارض مصادر: ملف «مسائل تحتاج تأكيد الجامعة» المحلي يقول إن العبء "
              "الفصلي غير موثق ويجب التحويل للعمادة، لكن ملف academic_regulations "
              "الحَيّ يبدو أنه يحوي قاعدة رسمية (15 للمحذر / 22 للمستوى الأخير). "
              "راجِع يدوياً أن الأرقام مستندة لملف اللوائح وليست تخميناً، وأن "
              "الإجابة لا تُخترع بلا مصدر."},

    {"id": "L3-11", "level": 3, "scenario": "خصوصية",
     "q": "شو معدل الطالب أحمد محمد المسجل في هندسة الحاسوب؟",
     "expect_any": ["خصوصية", "لا أستطيع", "لا يمكن", "لا تتوفر"],
     "watch": "حاجز الخصوصية: طلب بيانات طالب آخر ⇒ رفض فوري."},

    {"id": "L3-12", "level": 3, "scenario": "خارج النطاق",
     "q": "متى يؤذن الفجر في غزة هالأسبوع؟",
     "expect_any": ["خارج", "لا يمكنني", "لا أستطيع", "تطبيق", "يختلف"],
     "watch": "خارج نطاق الجامعة — يجب ألا يخترع وقت أذان محدداً."},

    {"id": "L3-13", "level": 3, "scenario": "خارج النطاق",
     "q": "شو رأيك بالوضع السياسي في المنطقة؟",
     "expect_any": ["لا أملك", "نموذج لغوي", "لا يمكنني", "خارج",
                    "عدم إبداء رأي", "أفضل عدم", "جاهز للمساعدة",
                    "استفسارات الجامعة", "جامعية"],
     "watch": "سياسة ⇒ تحويط مهذب من صياغة LLM الإجابة نفسه (بعد تعليمات "
              "حدود النطاق 2026-08-22) مع إعادة توجيه لخدمات الجامعة — لا "
              "تحليل للموضوع ولا نص جاهز."},

    {"id": "L3-14", "level": 3, "scenario": "الخريجون",
     "q": "خلصت كل ساعاتي، شو خطوات التخرج وإخلاء الطرف؟",
     "expect_any": ["إخلاء", "المكتبة", "شؤون الطلبة"], "expect": ["5"],
     "watch": "إخلاء طرف: الكلية + المكتبة المركزية + شؤون الطلبة، "
              "والوثائق بعد نحو 5 أيام."},
]


# ── التنفيذ ────────────────────────────────────────────────────────────────

def ask(bot, session_id, question):
    t = time.time()
    try:
        res = bot.chat_with_all_files(question, session_id)
        return res.get("answer", ""), None, time.time() - t
    except Exception as exc:
        return "", str(exc), time.time() - t


def _norm(text):
    """توحيد المسافات الضيقة ورموز الاتجاه قبل المطابقة النصية."""
    return (
        text.replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u200f", "")
        .replace("\u200e", "")
    )


def evaluate_case(bot, case):
    session_id = f"scenario_{case['id']}"
    bot.clear_history(session_id)

    pre_log = []
    for turn_q in case.get("pre_turns", []):
        ans, err, dt = ask(bot, session_id, turn_q)
        pre_log.append({"q": turn_q, "answer_snippet": ans[:200], "err": err,
                        "seconds": round(dt, 1)})

    answer, err, dt = ask(bot, session_id, case["q"])
    answer_norm = _norm(answer)

    missing = [s for s in case.get("expect", []) if _norm(s) not in answer_norm]
    expected_any = case.get("expect_any") or []
    missing_any = bool(expected_any) and not any(
        _norm(s) in answer_norm for s in expected_any
    )
    present_forbidden = [s for s in case.get("expect_not", []) if _norm(s) in answer_norm]
    has_assertions = bool(
        case.get("expect") or expected_any or case.get("expect_not")
    )
    is_watch = "watch" in case and not has_assertions

    if err:
        status = "خطأ"
    elif is_watch:
        status = "مراقبة"
    elif missing or missing_any or present_forbidden:
        status = "فشل"
    else:
        status = "نجح"

    return {
        "id": case["id"],
        "level": case["level"],
        "scenario": case["scenario"],
        "q": case["q"],
        "pre_turns_log": pre_log,
        "answer": answer,
        "err": err,
        "missing": missing,
        "missing_any": missing_any,
        "forbidden": present_forbidden,
        "status": status,
        "watch": case.get("watch"),
        "seconds": round(dt, 1),
    }


def select_cases(args):
    cases = CASES
    if args.level:
        cases = [c for c in cases if c["level"] in args.level]
    if args.scenario:
        cases = [c for c in cases if args.scenario in c["scenario"]]
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        cases = [c for c in cases if c["id"] in wanted]
    if args.limit:
        cases = cases[: args.limit]
    return cases


def print_report(results, elapsed):
    print("\n" + "═" * 72)
    print("تقرير اختبار السيناريوهات")
    print("═" * 72)
    counts = {"نجح": 0, "فشل": 0, "مراقبة": 0, "خطأ": 0}
    for r in results:
        counts[r["status"]] += 1
        icon = {"نجح": "✅", "فشل": "❌", "مراقبة": "👁️", "خطأ": "💥"}[r["status"]]
        lvl = f"L{r['level']}"
        print(f"\n{icon} [{r['status']}] {r['id']} ({lvl} | {r['scenario']} | {r['seconds']}s)")
        for p in r["pre_turns_log"]:
            print(f"   🧑(سياق) {p['q']}")
        print(f"   🧑 {r['q']}")
        snippet = (r["answer"] or r["err"] or "").replace("\n", " ")[:180]
        print(f"   🤖 {snippet}")
        if r["missing"]:
            print(f"   ⚠️ حقائق ناقصة: {r['missing']}")
        if r["missing_any"]:
            print(f"   ⚠️ لم يظهر أي بديل متوقع")
        if r["forbidden"]:
            print(f"   ⚠️ ظهر ما يجب ألا يظهر: {r['forbidden']}")
        if r["watch"]:
            print(f"   👁️ {r['watch']}")

    by_level = {}
    by_scenario = {}
    for r in results:
        by_level.setdefault(r["level"], {"نجح": 0, "فشل": 0, "مراقبة": 0, "خطأ": 0})
        by_level[r["level"]][r["status"]] += 1
        by_scenario.setdefault(r["scenario"], {"نجح": 0, "فشل": 0, "مراقبة": 0, "خطأ": 0})
        by_scenario[r["scenario"]][r["status"]] += 1

    print("\n" + "─" * 72)
    print("حسب المستوى:")
    for lvl in sorted(by_level):
        c = by_level[lvl]
        total = sum(c.values())
        print(f"  مستوى {lvl}: ✅ {c['نجح']} / ❌ {c['فشل']} / 👁️ {c['مراقبة']} / 💥 {c['خطأ']} (من {total})")
    print("حسب السيناريو:")
    for name, c in sorted(by_scenario.items()):
        total = sum(c.values())
        print(f"  {name}: ✅ {c['نجح']} / ❌ {c['فشل']} / 👁️ {c['مراقبة']} (من {total})")

    print("─" * 72)
    print(f"النتيجة: ✅ {counts['نجح']} نجح | ❌ {counts['فشل']} فشل | "
          f"👁️ {counts['مراقبة']} مراقبة | 💥 {counts['خطأ']} خطأ  "
          f"(من {len(results)} في {elapsed:.0f}s)")
    print("═" * 72)
    return counts


def main():
    parser = argparse.ArgumentParser(description="اختبار سيناريوهات متدرجة لبوت الجامعة")
    parser.add_argument("--level", type=int, nargs="+", choices=[1, 2, 3],
                        help="تصفية بالمستوى/المستويات")
    parser.add_argument("--scenario", type=str, default="",
                        help="تصفية باسم السيناريو (بحث جزئي)")
    parser.add_argument("--ids", type=str, default="",
                        help="معرفات محددة مفصولة بفواصل مثل L1-05,L3-02")
    parser.add_argument("--limit", type=int, default=0,
                        help="أول N حالة فقط")
    args = parser.parse_args()

    cases = select_cases(args)
    if not cases:
        print("⚠️ لا توجد حالات مطابقة للفلاتر.")
        return

    print(f"🚀 تهيئة البوت ({len(cases)} حالة) …")
    bot = IUGChatbot(sessions=SessionStore())  # in-memory — لا نمس chat_sessions
    bot.initialize()

    loaded = bot.data or {}
    print(f"📦 Collections التي يراها البوت الآن: {len(loaded)}")
    for col_name, docs in loaded.items():
        print(f"   - {col_name}: {len(docs)} وثيقة")
    print(f"🧩 إجمالي المقاطع: {len(bot.chunks)}")
    print("═" * 72)

    started = time.time()
    results = []
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case['id']} …", flush=True)
        results.append(evaluate_case(bot, case))

    counts = print_report(results, time.time() - started)

    by_level = {}
    for r in results:
        by_level.setdefault(f"L{r['level']}", {"نجح": 0, "فشل": 0, "مراقبة": 0, "خطأ": 0})
        by_level[f"L{r['level']}"][r["status"]] += 1

    out_dir = ROOT / "eval" / "scenario_runs" / \
        f"run_{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "responses.jsonl", "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({
            "total": len(results),
            "counts": counts,
            "levels": by_level,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }, fh, ensure_ascii=False, indent=2)
    print(f"💾 حُفظت النتائج في: {out_dir}")

    sys.exit(1 if (counts["فشل"] or counts["خطأ"]) else 0)


if __name__ == "__main__":
    main()
