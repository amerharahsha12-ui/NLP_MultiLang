import pytest
from PIL import Image, ImageDraw, ImageFont

from idp_core.ocr import TesseractOCR, detect_language


@pytest.mark.parametrize("text,lang", [
    ("هذه فاتورة رسمية صادرة عن وزارة المالية بتاريخ اليوم", "ar"),
    ("This invoice was issued by the ministry of finance today", "en"),
    ("Diese Rechnung wurde heute vom Finanzministerium ausgestellt", "de"),
])
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_detect_language_empty():
    assert detect_language("  ") == "unknown"


def test_detect_language_numbers_only():
    assert detect_language("123 456 7.50") == "unknown"


def test_detect_language_mixed_dominant_arabic():
    assert detect_language("فاتورة رقم ١٢٣ للسيد أحمد عن خدمات الصيانة الشهرية Invoice") == "ar"


@pytest.mark.slow
def test_tesseract_reads_rendered_english():
    img = Image.new("RGB", (900, 200), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 72)
    except OSError:
        font = ImageFont.load_default(size=72)
    draw.text((40, 50), "INVOICE 2024", fill="black", font=font)
    assert "INVOICE" in TesseractOCR().extract_text(img).upper()
