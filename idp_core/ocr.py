"""OCR (Tesseract) and language detection for Arabic, English and German documents."""
import re

from langdetect import DetectorFactory, LangDetectException, detect_langs

from idp_core.ocr_preprocessing import preprocess_ocr_image

DetectorFactory.seed = 0  # deterministic langdetect results

SUPPORTED_LANGUAGES = ("ar", "en", "de")
_ARABIC_LETTER = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_ANY_LETTER = re.compile(r"[^\W\d_]")


def detect_language(text: str) -> str:
    """Return the dominant language of `text`: "ar", "en", "de" or "unknown"."""
    letters = _ANY_LETTER.findall(text or "")
    if not letters:
        return "unknown"
    arabic = sum(1 for ch in letters if _ARABIC_LETTER.match(ch))
    if arabic / len(letters) >= 0.5:
        return "ar"
    try:
        candidates = detect_langs(text)
    except LangDetectException:
        return "unknown"
    for cand in candidates:  # sorted by probability, highest first
        if cand.lang in ("en", "de"):
            return cand.lang
    return "unknown"


class TesseractOCR:
    """Extract text from a document image with Tesseract (Arabic + German + English)."""

    def __init__(self, langs: str = "ara+deu+eng"):
        self.langs = langs

    def extract_text(self, image) -> str:
        import pytesseract

        processed = preprocess_ocr_image(image)
        text = pytesseract.image_to_string(processed, lang=self.langs, config="--psm 3")
        return text.strip()
