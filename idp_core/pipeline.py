"""End-to-end pipeline: document image -> OCR -> index -> question answering."""
from idp_core.extraction import extract_fields
from idp_core.generation import build_messages
from idp_core.ocr import detect_language

LANGUAGE_NAMES = {"ar": "Arabic", "en": "English", "de": "German", "unknown": "Unknown"}
ANSWER_LANGUAGE = {k: v for k, v in LANGUAGE_NAMES.items() if k != "unknown"}


def _has_words(text: str) -> bool:
    """True if the OCR output contains at least one letter or digit (not just stray symbols)."""
    return any(ch.isalnum() for ch in text)


class DocumentQA:
    def __init__(self, ocr, retriever, generator, ner=None):
        self.ocr = ocr
        self.retriever = retriever
        self.generator = generator
        self.ner = ner
        self.last_text = ""

    def ingest(self, image, doc_id: str) -> dict:
        """OCR an image, detect its language and add its text to the search index."""
        text = self.ocr.extract_text(image)
        self.last_text = text
        language = detect_language(text)
        self.retriever.clear()  # questions are about the most recently uploaded document
        n_chunks = self.retriever.add_document(doc_id, text) if _has_words(text) else 0
        if n_chunks == 0:
            return {"text": text, "language": language, "n_chunks": 0,
                    "message": "No text found in this image. Try a clearer or larger scan."}
        return {"text": text, "language": language, "n_chunks": n_chunks,
                "message": f"Indexed '{doc_id}' ({LANGUAGE_NAMES[language]}, {n_chunks} chunks)."}

    def ask(self, question: str, k: int = 3) -> dict:
        """Answer a question (Arabic, English or German) from the indexed documents."""
        if self.retriever.is_empty:
            return {"answer": "Please upload a document first.", "sources": []}
        if not question.strip():
            return {"answer": "Please type a question.", "sources": []}
        sources = self.retriever.search(question, k=k)
        messages = build_messages(question, sources)
        question_language = detect_language(question)
        if question_language in ANSWER_LANGUAGE:
            messages[-1]["content"] += f"\n\nAnswer in {ANSWER_LANGUAGE[question_language]}."
        answer = self.generator.generate(messages)
        return {"answer": answer, "sources": sources}

    def extract(self, text: str | None = None) -> dict:
        """Named entities (NER model, if loaded) and rule-based fields of the current document."""
        text = self.last_text if text is None else text
        if not text.strip():
            return {"entities": [], "fields": []}
        entities = self.ner.extract(text) if self.ner else []
        return {"entities": entities, "fields": extract_fields(text)}
