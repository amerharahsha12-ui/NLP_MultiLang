import pytest

from idp_core.retrieval import E5Embedder, Retriever
from tests.fakes import FakeEmbedder


def test_search_returns_relevant_chunk():
    r = Retriever(FakeEmbedder())
    r.add_document("d1", "total amount 500 euro " + "filler " * 300 + "delivery address berlin")
    hits = r.search("delivery address", k=1)
    assert "berlin" in hits[0]["text"] and hits[0]["doc_id"] == "d1"
    assert set(hits[0]) == {"text", "doc_id", "score"}


def test_search_spans_multiple_documents():
    r = Retriever(FakeEmbedder())
    r.add_document("en", "invoice total 120 dollars")
    r.add_document("de", "Lieferadresse Berlin Hauptstrasse")
    assert r.search("Lieferadresse Berlin", k=1)[0]["doc_id"] == "de"


def test_k_larger_than_index():
    r = Retriever(FakeEmbedder())
    r.add_document("d", "one short chunk")
    assert len(r.search("chunk", k=5)) == 1


def test_empty_retriever():
    r = Retriever(FakeEmbedder())
    assert r.is_empty and r.search("anything") == []


def test_add_empty_document_adds_nothing():
    r = Retriever(FakeEmbedder())
    assert r.add_document("d", "   ") == 0 and r.is_empty


@pytest.mark.slow
def test_e5_cross_lingual():
    r = Retriever(E5Embedder())
    r.add_document("a", "Gesamtbetrag: 500 EUR")
    r.add_document("b", "Lieferadresse: Berlin, Hauptstrasse 5")
    assert r.search("ما هو المبلغ الإجمالي؟", k=1)[0]["doc_id"] == "a"


def test_chunks_keep_exact_values():
    r = Retriever(FakeEmbedder())
    r.add_document("d", "Date 15/01/2019 Invoice INV-123 VAT 9% email a@b.de")
    text = r.search("date", k=1)[0]["text"]
    for value in ("15/01/2019", "INV-123", "9%", "a@b.de"):
        assert value in text
