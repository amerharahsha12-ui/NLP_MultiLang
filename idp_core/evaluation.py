"""Simple OCR quality metric: share of reference words found in the OCR output."""
import re
from collections import Counter

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_TOKEN = re.compile(r"[^\W_]+(?:[.,][^\W_]+)*")


def _tokens(text: str) -> Counter:
    return Counter(t.lower() for t in _TOKEN.findall(text.translate(_DIGITS)))


def token_recall(reference: str, hypothesis: str) -> float:
    """Fraction of reference tokens (with multiplicity) that appear in the hypothesis."""
    ref, hyp = _tokens(reference), _tokens(hypothesis)
    total = sum(ref.values())
    if total == 0:
        return 1.0
    return sum(min(n, hyp[t]) for t, n in ref.items()) / total
