import gradio as gr
import numpy as np

from app import answer_question, build_demo, process_document
from idp_core.pipeline import DocumentQA
from idp_core.retrieval import Retriever
from tests.fakes import FakeEmbedder, FakeGenerator, FakeOCR

IMG = np.full((10, 10, 3), 255, np.uint8)


def make_qa(text):
    return DocumentQA(FakeOCR(text), Retriever(FakeEmbedder()), FakeGenerator())


def test_build_demo_returns_blocks():
    assert isinstance(build_demo(make_qa("x")), gr.Blocks)


def test_process_document_without_image():
    status, text, lang = process_document(make_qa("x"), None)
    assert "upload" in status.lower() and text == ""


def test_process_document_arabic():
    status, text, lang = process_document(make_qa("فاتورة رسمية من وزارة المالية بمبلغ ٥٠٠ دينار"), IMG)
    assert lang == "Arabic" and "فاتورة" in text


def test_answer_lists_sources():
    qa = make_qa("invoice total 120 dollars due in march")
    process_document(qa, IMG)
    answer, sources = answer_question(qa, "invoice total?")
    assert answer and "invoice total" in sources
