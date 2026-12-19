import numpy as np

from idp_core.extraction import extract_fields
from idp_core.pipeline import DocumentQA
from idp_core.retrieval import Retriever
from tests.fakes import FakeEmbedder, FakeGenerator, FakeOCR


def values(text, kind):
    return [f["value"] for f in extract_fields(text) if f["type"] == kind]


def test_dates_in_three_languages():
    assert "15/01/2019" in values("Date : 15/01/2019 11:05", "DATE")
    assert "۲۵/۹/۲۰۲۵" in values("تاريخ الإصدار: ۲۵/۹/۲۰۲۵", "DATE")
    assert "15. Januar 2024" in values("Berlin, den 15. Januar 2024", "DATE")
    assert "2024-03-01" in values("issued 2024-03-01", "DATE")


def test_amounts_with_currency():
    assert "1.234,56 €" in values("Gesamtbetrag: 1.234,56 €", "AMOUNT")
    assert "RM 193.00" in values("TOTAL: RM 193.00", "AMOUNT")
    assert "۱۸٬۱۹۲٫۹۴ ريال" in values("الإجمالي ۱۸٬۱۹۲٫۹۴ ريال", "AMOUNT")


def test_iban_email_phone_docnumber():
    text = ("IBAN: DE89 3704 0044 0532 0130 00, E-Mail: info@stadt-berlin.de, Tel: +49 30 1234567, "
            "Invoice No : PEGIV-1030765")
    assert values(text, "IBAN") == ["DE89 3704 0044 0532 0130 00"]
    assert values(text, "EMAIL") == ["info@stadt-berlin.de"]
    assert "+49 30 1234567" in values(text, "PHONE")
    assert "PEGIV-1030765" in values(text, "DOC_NUMBER")


def test_no_fields_in_plain_text():
    assert extract_fields("Dies ist ein kurzer Satz ohne Angaben.") == []


class FakeNER:
    def extract(self, text):
        return [{"type": "PER", "value": "Hans Schnitt"}]


def test_document_extract_merges_ner_and_rules():
    qa = DocumentQA(FakeOCR("Hans Schnitt, Rechnung vom 15.01.2024 über 500,00 EUR"), Retriever(FakeEmbedder()),
                    FakeGenerator(), ner=FakeNER())
    qa.ingest(np.zeros((5, 5, 3), np.uint8), "d")
    out = qa.extract()
    assert {"type": "PER", "value": "Hans Schnitt"} in out["entities"]
    types = {f["type"] for f in out["fields"]}
    assert {"DATE", "AMOUNT"} <= types


def test_extract_before_upload():
    qa = DocumentQA(FakeOCR("x"), Retriever(FakeEmbedder()), FakeGenerator())
    assert qa.extract() == {"entities": [], "fields": []}


def test_number_sequences_are_not_phones():
    assert values("000000111 1 193.00 SR Qty: 1", "PHONE") == []
    assert values("Hochschuljahr 2018 12 1 2019 2000", "PHONE") == []
    assert values("Telefon 17542341232", "PHONE") == ["17542341232"]
    assert values("هاتف: 0791234567", "PHONE") == ["0791234567"]


def test_uppercase_phone_label():
    assert values("TEL:07-388 2218 FAX:07-388 8218", "PHONE") == ["07-388 2218", "07-388 8218"]


def test_currency_codes_need_word_boundaries():
    assert values("FORM 12 attached", "AMOUNT") == []
    assert values("PAYMENT TERM 30 days", "AMOUNT") == []
    assert values("Total RM 30.00", "AMOUNT") == ["RM 30.00"]


def test_phone_labels_need_word_boundaries():
    assert values("Hotel 12345678 rooms", "PHONE") == []
    assert values("Mobile phone 2023 2024 2025 sales", "PHONE") == []


def test_two_numbers_after_one_label_are_split():
    assert values("Telefon 15145099033 15145099 E-Mail", "PHONE") == ["15145099033", "15145099"]
    assert values("هاتف: 032120768 / 03212076", "PHONE") == ["032120768", "03212076"]
    assert values("Tel: +49 30 1234567", "PHONE") == ["+49 30 1234567"]


def test_ner_entities_are_extended_to_whole_words():
    from idp_core.extraction import whole_word

    text = "Adresse Neversstraße 5, Berlin"
    start = text.index("Never")
    assert whole_word(text, start, start + 5) == "Neversstraße"
    assert whole_word(text, text.index("Berlin"), len(text)) == "Berlin"


def test_area_codes_stay_with_their_numbers():
    assert values("Telefon: 030 12345678 / 0171 1234567", "PHONE") == ["030 12345678", "0171 1234567"]
    assert values("Tel 0511 5326711 Fax", "PHONE") == ["0511 5326711"]


def test_repeated_number_is_listed_once():
    assert values("Mobil: 15145099033 15145099033 Schulische", "PHONE") == ["15145099033"]


def test_single_number_keeps_its_format():
    assert values("Tel.: 0511/5326711", "PHONE") == ["0511/5326711"]
