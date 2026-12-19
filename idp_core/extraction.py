import re

D = r"[0-9٠-٩۰-۹]"
MONTHS = (r"Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember|"
          r"January|February|March|May|June|July|October|December|"
          r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Okt|Nov|Dec|Dez|"
          r"يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر|"
          r"كانون الثاني|شباط|آذار|نيسان|أيار|حزيران|تموز|آب|أيلول|تشرين الأول|تشرين الثاني|كانون الأول")
CURRENCY = r"€|\$|£|EUR|USD|GBP|JOD|SAR|AED|EGP|RM|MYR|ريال|دينار|درهم|جنيه|دولار|يورو|ر\.س|د\.أ"
NUMBER = rf"{D}{{1,3}}(?:[.,٬\s]{D}{{3}})*(?:[.,٫]{D}{{1,2}})?|{D}+(?:[.,٫]{D}{{1,2}})?"

PATTERNS = [
    ("IBAN", r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"),
    ("EMAIL", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    ("DATE", rf"(?<![\d٠-٩۰-۹]){D}{{1,2}}[./\-]{D}{{1,2}}[./\-](?:{D}{{4}}|{D}{{2}})(?![\d٠-٩۰-۹])"),
    ("DATE", rf"(?<![\d٠-٩۰-۹]){D}{{4}}-{D}{{2}}-{D}{{2}}(?![\d٠-٩۰-۹])"),
    ("DATE", rf"\b{D}{{1,2}}\.?\s+(?:{MONTHS})\s+{D}{{4}}"),
    ("DATE", rf"\b(?:{MONTHS})\s+{D}{{1,2}},?\s+{D}{{4}}"),
    ("AMOUNT", rf"(?<![A-Za-z])(?:{CURRENCY})(?![A-Za-z])\s?(?:{NUMBER})"),
    ("AMOUNT", rf"(?:{NUMBER})\s?(?<![A-Za-z])(?:{CURRENCY})(?![A-Za-z])"),
    ("PHONE", r"(?<![\w])(?i:Tel|Telefon|Phone|Fax|Mobil|Handy|Mobile|هاتف|جوال|فاكس|تلفون|موبايل)(?![\w])\.?\s*:?\s*"
              r"(?P<v>\+?[0-9٠-٩][0-9٠-٩\s\-/()]{6,30}[0-9٠-٩])"),
    ("PHONE", r"(?<![\w+])(?P<v>\+\d{1,3}[\s\-]?\(?\d{1,4}\)?(?:[\s\-]?\d{2,5}){1,4})(?!\w)"),
    ("DOC_NUMBER", r"\b[A-Z]{2,}[-/]?\d{3,}[A-Z0-9-]*\b"),
]
_COMPILED = [(kind, re.compile(p)) for kind, p in PATTERNS]


def _only_years(value: str) -> bool:
    groups = re.split(r"[\s\-/]+", value.strip())
    return len(groups) > 1 and all(re.fullmatch(r"(?:19|20)\d\d", g) for g in groups)


def extract_fields(text: str) -> list[dict]:
    found, taken = [], []
    for kind, rx in _COMPILED:
        for m in rx.finditer(text or ""):
            group = "v" if "v" in rx.groupindex else 0
            span = m.span(group)
            value = m.group(group).strip(" ,;:")
            if not value or any(s < span[1] and span[0] < e for s, e in taken):
                continue
            if kind == "PHONE" and (sum(c.isdigit() for c in value) < 7 or _only_years(value)):
                continue
            taken.append(span)
            if kind == "PHONE":
                found.extend({"type": kind, "value": v} for v in _split_phones(value))
            else:
                found.append({"type": kind, "value": value})
    return found


def _split_phones(value: str) -> list[str]:
    groups, current = [], []
    for token in re.split(r"\s*/\s*|\s+", value):
        if not token:
            continue
        current.append(token)
        if sum(c.isdigit() for c in token) >= 7:
            groups.append(" ".join(current))
            current = []
    if current and groups:
        groups[-1] += " " + " ".join(current)
    if len(groups) < 2:
        return [value]
    return list(dict.fromkeys(groups))


def whole_word(text: str, start: int, end: int) -> str:
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    while end < len(text) and text[end].isalnum():
        end += 1
    return text[start:end].strip()


class NERExtractor:
    def __init__(self, model_name_or_dir: str, device: int | None = None):
        from transformers import pipeline

        if device is None:
            try:
                import torch

                device = 0 if torch.cuda.is_available() else -1
            except ImportError:
                device = -1
        self.pipe = pipeline("token-classification", model=model_name_or_dir, aggregation_strategy="simple",
                             device=device)

    def extract(self, text: str, chunk_words: int = 200) -> list[dict]:
        words = text.split()
        seen, out = set(), []
        for i in range(0, len(words), chunk_words):
            chunk = " ".join(words[i:i + chunk_words])
            for ent in self.pipe(chunk):
                word = whole_word(chunk, ent["start"], ent["end"]) if ent.get("start") is not None else ent["word"]
                item = (ent["entity_group"], word.strip())
                if item[1] and item not in seen and ent["score"] > 0.5:
                    seen.add(item)
                    out.append({"type": item[0], "value": item[1]})
        return out
