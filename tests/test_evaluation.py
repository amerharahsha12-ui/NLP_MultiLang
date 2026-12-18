from idp_core.evaluation import token_recall


def test_full_recall():
    assert token_recall("Total 193.00", "TOTAL: 193.00 thanks") == 1.0


def test_partial_recall():
    assert token_recall("a b c d", "a b") == 0.5


def test_arabic_indic_digits_match_western():
    assert token_recall("INV-۱۵۷۶۳", "INV-15763") == 1.0


def test_empty_reference():
    assert token_recall("", "anything") == 1.0
