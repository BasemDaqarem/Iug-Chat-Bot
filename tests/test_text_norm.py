import unittest

from app.text_norm import normalize_arabic, tokenize


class TestNormalize(unittest.TestCase):

    def test_folds_alef_variants(self):
        self.assertEqual(normalize_arabic("أإآا"), "اااا")

    def test_folds_ya_ta_marbuta_and_removes_tatweel(self):
        self.assertEqual(normalize_arabic("الادارةى"), "الادارهي")
        self.assertEqual(normalize_arabic("كلـــية"), "كليه")

    def test_strips_diacritics(self):
        self.assertEqual(normalize_arabic("مُحَمَّد"), "محمد")


class TestTokenize(unittest.TestCase):

    def test_keeps_codes_and_numbers(self):
        self.assertEqual(tokenize("رسوم CS202 هي 80 دينار"), ["رسوم", "cs202", "هي", "80", "دينار"])

    def test_variants_tokenize_the_same(self):
        self.assertEqual(tokenize("الإدارة"), tokenize("الاداره"))

    def test_empty(self):
        self.assertEqual(tokenize("   "), [])


if __name__ == "__main__":
    unittest.main()


class TestPhraseVariants(unittest.TestCase):
    """«الذكاء الصناعي» و«الذكاء الاصطناعي» رسمان لمفهوم واحد: أُجيب السؤال
    بصيغة وأُنكر بالأخرى (ثبت حياً من لقطتي المستخدم)."""

    def test_ai_variant_folds_to_the_records_spelling(self):
        self.assertEqual(
            normalize_arabic("ما الفرق بين تخصص الذكاء الصناعي والنظم الذكية؟"),
            "ما الفرق بين تخصص الذكاء الاصطناعي والنظم الذكيه؟",
        )
        self.assertIn("ذكاء اصطناعي", normalize_arabic("هندسة ذكاء صناعي"))
        # «ذكا» بلا همزة شائعة على الجوال
        self.assertIn("ذكاء اصطناعي", normalize_arabic("هندسة ذكا صناعي"))

    def test_industrial_words_are_never_rewritten(self):
        for text in (
            "الهندسة الصناعية",
            "الثانوية الصناعية",
            "الفرع الصناعي",
            "المنطقة الصناعية",
        ):
            self.assertNotIn("اصطناعي", normalize_arabic(text))

    def test_canonical_spelling_stays_stable(self):
        self.assertEqual(
            normalize_arabic("هندسة الذكاء الاصطناعي"),
            "هندسه الذكاء الاصطناعي",
        )
