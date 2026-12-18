"""Light test doubles so the suite runs without GPUs or model downloads."""
import hashlib

import numpy as np


class FakeEmbedder:
    """Bag-of-words hashing embedder (64 dims, L2-normalised)."""

    dim = 64

    def _vec(self, text):
        v = np.zeros(self.dim, np.float32)
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts):
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, text):
        return self._vec(text)


class FakeOCR:
    def __init__(self, text):
        self.text = text

    def extract_text(self, image):
        return self.text


class FakeGenerator:
    """Echoes how many context chunks reached the prompt."""

    def __init__(self):
        self.calls = 0

    def generate(self, messages, max_new_tokens=256):
        self.calls += 1
        self.last_messages = messages
        return f"answer from {messages[-1]['content'].count('[')} chunks"
