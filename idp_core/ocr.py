import re

from langdetect import DetectorFactory, LangDetectException, detect_langs

from idp_core.ocr_preprocessing import preprocess_ocr_image

DetectorFactory.seed = 0

SUPPORTED_LANGUAGES = ("ar", "en", "de")
_ARABIC_LETTER = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_ANY_LETTER = re.compile(r"[^\W\d_]")


def detect_language(text: str) -> str:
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
    for cand in candidates:
        if cand.lang in ("en", "de"):
            return cand.lang
    return "unknown"


class TesseractOCR:
    def __init__(self, langs: str = "ara+deu+eng", preprocess: bool = False):
        self.langs = langs
        self.preprocess = preprocess

    def extract_text(self, image) -> str:
        import pytesseract

        if self.preprocess:
            image = preprocess_ocr_image(image)
        text = pytesseract.image_to_string(image, lang=self.langs, config="--psm 3")
        return text.strip()
