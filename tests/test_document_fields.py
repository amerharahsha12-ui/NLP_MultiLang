"""Regression tests for document fields in multilingual retrieval chunks.

Run from the project root with:
python -m unittest discover -s tests -p test_document_fields.py
"""

import unittest

from idp_core.text_preprocessing import chunk_text, clean_text


class DocumentFieldTests(unittest.TestCase):
    def test_cleaning_preserves_invoice_fields(self):
        cases = [
            ("ar", "فاتورة\tأ-٠١٢\nالمبلغ  ١٢٫٥٠ د.أ", "فاتورة أ-٠١٢ المبلغ ١٢٫٥٠ د.أ"),
            ("de", "Mu\u0308ller\r\nBetrag:\t1.234,56\u00a0€", "Müller Betrag: 1.234,56 €"),
            ("en", " INV-007\n2026-12-19\t$1,234.50  16% ", "INV-007 2026-12-19 $1,234.50 16%"),
        ]
        for language, raw, expected in cases:
            with self.subTest(language=language):
                self.assertEqual(clean_text(raw), expected)

    def test_overlap_keeps_field_label_with_value(self):
        text = clean_text("Rechnung DE-007\nالمبلغ\t42,50 €")
        self.assertEqual(
            chunk_text(text, chunk_size=3, overlap=1),
            ["Rechnung DE-007 المبلغ", "المبلغ 42,50 €"],
        )

    def test_retrieval_window_preserves_all_words(self):
        words = [f"item-{i}" for i in range(99)] + ["Datum", "19.12.2026"]
        words += ["سطر"] * 18 + ["Total", "$42.50"]
        for length in (119, 120, 121):
            with self.subTest(length=length):
                text = clean_text("\n".join(words[:length]))
                chunks = chunk_text(text, chunk_size=120, overlap=20)
                expected = [" ".join(words[:min(length, 120)])]
                if length == 121:
                    expected.append(" ".join(words[100:121]))
                self.assertEqual(chunks, expected)
