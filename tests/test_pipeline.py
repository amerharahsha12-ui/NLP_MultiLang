import numpy as np

from idp_core.pipeline import DocumentQA
from idp_core.retrieval import Retriever
from tests.fakes import FakeEmbedder, FakeGenerator, FakeOCR

IMG = np.full((10, 10, 3), 255, np.uint8)


def make_qa(ocr_text):
    return DocumentQA(FakeOCR(ocr_text), Retriever(FakeEmbedder()), FakeGenerator())


def test_ingest_then_ask():
    qa = make_qa("Die Rechnung ist fällig. Gesamtbetrag 500 EUR, Lieferadresse Berlin")
    info = qa.ingest(IMG, "doc1")
    assert info["language"] == "de" and info["n_chunks"] >= 1
    assert "Gesamtbetrag" in info["text"]
    res = qa.ask("Gesamtbetrag?")
    assert res["answer"] and res["sources"][0]["doc_id"] == "doc1"


def test_blank_image_not_indexed():
    qa = make_qa("")
    info = qa.ingest(IMG, "blank")
    assert info["n_chunks"] == 0 and "no text" in info["message"].lower()
    assert qa.retriever.is_empty


def test_ask_before_ingest():
    qa = make_qa("x")
    res = qa.ask("anything?")
    assert res["sources"] == [] and "upload" in res["answer"].lower()
    assert qa.generator.calls == 0


def test_empty_question():
    qa = make_qa("invoice total 120 dollars")
    qa.ingest(IMG, "d")
    res = qa.ask("   ")
    assert res["sources"] == [] and qa.generator.calls == 0
