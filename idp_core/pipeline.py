"""End-to-end pipeline: document image -> OCR -> index -> question answering."""
from idp_core.generation import build_messages
from idp_core.ocr import detect_language

LANGUAGE_NAMES = {"ar": "Arabic", "en": "English", "de": "German", "unknown": "Unknown"}


class DocumentQA:
    def __init__(self, ocr, retriever, generator):
        self.ocr = ocr
        self.retriever = retriever
        self.generator = generator

    def ingest(self, image, doc_id: str) -> dict:
        """OCR an image, detect its language and add its text to the search index."""
        text = self.ocr.extract_text(image)
        language = detect_language(text)
        if not text.strip():
            return {"text": "", "language": language, "n_chunks": 0,
                    "message": "No text found in this image. Try a clearer or larger scan."}
        n_chunks = self.retriever.add_document(doc_id, text)
        return {"text": text, "language": language, "n_chunks": n_chunks,
                "message": f"Indexed '{doc_id}' ({LANGUAGE_NAMES[language]}, {n_chunks} chunks)."}

    def ask(self, question: str, k: int = 3) -> dict:
        """Answer a question (Arabic, English or German) from the indexed documents."""
        if self.retriever.is_empty:
            return {"answer": "Please upload a document first.", "sources": []}
        if not question.strip():
            return {"answer": "Please type a question.", "sources": []}
        sources = self.retriever.search(question, k=k)
        answer = self.generator.generate(build_messages(question, sources))
        return {"answer": answer, "sources": sources}
