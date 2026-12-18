"""Evaluation metrics shared by all experiments (OCR, QA, retrieval)."""
import re
import string
import unicodedata
from collections import Counter

from rapidfuzz.distance import Levenshtein

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
_AR_DIACRITICS = re.compile(r"[ً-ْٰـ]")  # harakat, dagger alef, tatweel
_AR_ALEF = re.compile(r"[إأآٱ]")
_PUNCT = set(string.punctuation) | {"،", "؛", "؟", "«", "»", "„", "“", "”", "’", "‘", "–", "—"}
_ARTICLES = {
    "en": {"a", "an", "the"},
    "de": {"der", "die", "das", "des", "dem", "den", "ein", "eine", "einer", "eines", "einem", "einen"},
}


def normalize_text(text: str, lang: str | None = None) -> str:
    """Unicode-normalise, unify digits and (for Arabic) remove diacritics/tatweel, unify alef and ya."""
    text = unicodedata.normalize("NFKC", text or "").translate(_DIGITS)
    if lang == "ar" or re.search(r"[؀-ۿ]", text):
        text = _AR_DIACRITICS.sub("", text)
        text = _AR_ALEF.sub("ا", text).replace("ى", "ي")
    return " ".join(text.split())


def cer(reference: str, hypothesis: str, lang: str | None = None) -> float:
    """Character error rate (edit distance / reference length), capped at 1.0."""
    ref, hyp = normalize_text(reference, lang), normalize_text(hypothesis, lang)
    if not ref:
        return 0.0 if not hyp else 1.0
    return min(1.0, Levenshtein.distance(ref, hyp) / len(ref))


def wer(reference: str, hypothesis: str, lang: str | None = None) -> float:
    """Word error rate, capped at 1.0."""
    ref, hyp = normalize_text(reference, lang).split(), normalize_text(hypothesis, lang).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return min(1.0, Levenshtein.distance(ref, hyp) / len(ref))


def _qa_tokens(text: str, lang: str) -> list[str]:
    """MLQA/SQuAD-style answer normalisation: lowercase, strip punctuation and articles."""
    text = normalize_text(text, lang).lower()
    text = "".join(" " if ch in _PUNCT and ch not in ",." else ch for ch in text)
    text = re.sub(r"(?<!\d)[.,]|[.,](?!\d)", " ", text)  # keep decimal separators like 3,7
    tokens = text.split()
    if lang == "ar":
        tokens = [t[2:] if t.startswith("ال") and len(t) > 3 else t for t in tokens]
    else:
        tokens = [t for t in tokens if t not in _ARTICLES.get(lang, set())]
    return tokens


def exact_match(prediction: str, golds: list[str], lang: str) -> float:
    pred = _qa_tokens(prediction, lang)
    return float(any(pred == _qa_tokens(g, lang) for g in golds))


def token_f1(prediction: str, golds: list[str], lang: str) -> float:
    pred = _qa_tokens(prediction, lang)
    best = 0.0
    for gold in golds:
        gold_tokens = _qa_tokens(gold, lang)
        common = sum((Counter(pred) & Counter(gold_tokens)).values())
        if common == 0:
            continue
        p, r = common / len(pred), common / len(gold_tokens)
        best = max(best, 2 * p * r / (p + r))
    return best


def retrieval_scores(ranked_ids: list[list[str]], gold_ids: list[str], ks=(1, 5, 10)) -> dict:
    """Recall@k for each k and MRR@10 over queries (one relevant document per query)."""
    n = len(gold_ids)
    scores = {f"recall@{k}": sum(g in r[:k] for r, g in zip(ranked_ids, gold_ids)) / n for k in ks}
    rr = [1.0 / (r[:10].index(g) + 1) if g in r[:10] else 0.0 for r, g in zip(ranked_ids, gold_ids)]
    scores["mrr@10"] = sum(rr) / n
    return scores
