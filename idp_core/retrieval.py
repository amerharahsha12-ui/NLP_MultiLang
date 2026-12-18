"""Multilingual dense retrieval: e5 embeddings + FAISS inner-product index."""
import numpy as np

from idp_core.text_preprocessing import chunk_text

CHUNK_SIZE = 120  # words
CHUNK_OVERLAP = 20


class E5Embedder:
    """intfloat/multilingual-e5 sentence embeddings (normalised, with e5 prefixes)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-base", device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            [f"passage: {t}" for t in texts], normalize_embeddings=True
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(f"query: {text}", normalize_embeddings=True).astype(np.float32)


class Retriever:
    """Chunks documents, embeds them and finds the chunks most similar to a question."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.index = None
        self.chunks: list[dict] = []

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    def clear(self) -> None:
        """Forget all indexed documents."""
        self.index = None
        self.chunks = []

    def add_document(self, doc_id: str, text: str) -> int:
        # Only whitespace is normalised: dates, codes, %, @ and currency signs must reach the LLM intact.
        pieces = chunk_text(" ".join(text.split()), CHUNK_SIZE, CHUNK_OVERLAP)
        if not pieces:
            return 0
        import faiss

        vectors = self.embedder.embed_passages(pieces)
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks.extend({"text": p, "doc_id": doc_id} for p in pieces)
        return len(pieces)

    def search(self, query: str, k: int = 3) -> list[dict]:
        if self.is_empty:
            return []
        k = min(k, len(self.chunks))
        q = np.asarray(self.embedder.embed_query(query), np.float32).reshape(1, -1)
        scores, ids = self.index.search(q, k)
        return [
            {**self.chunks[i], "score": float(s)}
            for s, i in zip(scores[0], ids[0])
            if i != -1
        ]
