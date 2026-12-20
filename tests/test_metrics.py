import pytest

from experiments.metrics import cer, exact_match, normalize_text, retrieval_scores, token_f1, wer


def test_cer_identical_and_empty():
    assert cer("Rechnung 2024", "Rechnung 2024") == 0.0
    assert cer("Rechnung", "") == 1.0


def test_cer_one_substitution():
    assert cer("abcd", "abxd") == pytest.approx(0.25)


def test_cer_capped_at_one():
    assert cer("ab", "completely different long text") == 1.0


def test_wer_counts_words():
    assert wer("the total is 5", "the total was 5") == pytest.approx(0.25)


def test_cer_empty_reference():
    assert cer("", "") == 0.0 and cer("", "x") == 1.0


def test_arabic_normalisation():
    assert normalize_text("أَحْمَد", "ar") == normalize_text("احمد", "ar")
    assert normalize_text("مـــدرسة", "ar") == normalize_text("مدرسة", "ar")
    assert normalize_text("٢٠٢٤", "ar") == "2024"


def test_exact_match_ignores_articles_and_punctuation():
    assert exact_match("The Berlin.", ["Berlin"], "en") == 1.0
    assert exact_match("die Hauptstadt", ["Hauptstadt"], "de") == 1.0
    assert exact_match("القاهرة", ["قاهرة"], "ar") == 1.0
    assert exact_match("Paris", ["Berlin"], "en") == 0.0


def test_token_f1_partial_and_empty():
    assert token_f1("3,7 Millionen Menschen", ["3,7 Millionen"], "de") == pytest.approx(0.8)
    assert token_f1("", ["Berlin"], "de") == 0.0


def test_token_f1_takes_best_gold():
    assert token_f1("Berlin", ["Hamburg", "Berlin"], "de") == 1.0


def test_retrieval_scores():
    ranked = [["a", "b", "c"], ["x", "y", "gold2"], ["n", "m", "k"]]
    s = retrieval_scores(ranked, ["a", "gold2", "z"], ks=(1, 3))
    assert s["recall@1"] == pytest.approx(1 / 3)
    assert s["recall@3"] == pytest.approx(2 / 3)
    assert s["mrr@10"] == pytest.approx((1 + 1 / 3 + 0) / 3)
