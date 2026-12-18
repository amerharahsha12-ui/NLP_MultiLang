"""Experiment 3 — cross-lingual passage retrieval on MLQA (Arabic / German / English).

Compares classical lexical models (TF-IDF, BM25 — course ch. 13), Arabic stemming and stop-word
removal (ch. 4, 6), word embeddings trained with Word2Vec CBOW / Skip-gram (ch. 10) and
multilingual transformer sentence encoders (LaBSE, multilingual-e5, BGE-M3).
"""
import os
import re
import time

import numpy as np
import pandas as pd

from experiments.data import LANGS, load_mlqa_pair
from experiments.metrics import normalize_text, retrieval_scores

ALL_PAIRS = [(q, c) for q in LANGS for c in LANGS]
_WORD = re.compile(r"\w+")
_ARABIC = re.compile(r"[؀-ۿ]")
_stemmer = None


def _isri(token: str) -> str:
    global _stemmer
    if _stemmer is None:
        from nltk.stem.isri import ISRIStemmer

        _stemmer = ISRIStemmer()
    return _stemmer.stem(token)


def tokenize(text: str, stem_ar: bool = False, stopwords: set | None = None) -> list[str]:
    tokens = _WORD.findall(normalize_text(text).lower())
    if stopwords:
        tokens = [t for t in tokens if t not in stopwords]
    if stem_ar:
        tokens = [_isri(t) if _ARABIC.search(t) else t for t in tokens]
    return tokens


def nltk_stopwords() -> set:
    import nltk

    try:
        from nltk.corpus import stopwords
        words = stopwords.words("arabic")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        words = stopwords.words("arabic")
    return {normalize_text(w).lower() for lang in ("arabic", "german", "english") for w in stopwords.words(lang)}


def _top_k(scores: np.ndarray, ids: list[str], k: int) -> list[list[str]]:
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    best = np.take_along_axis(part, order, axis=1)
    return [[ids[j] for j in row] for row in best]


class TfidfRetriever:
    def __init__(self, stem_ar: bool = False, stopwords: bool | set = False):
        self.stem_ar = stem_ar
        self.stopwords = stopwords

    def _tok(self, text):
        sw = self.stopwords if isinstance(self.stopwords, set) else (self._sw if self.stopwords else None)
        return tokenize(text, self.stem_ar, sw)

    def fit(self, ids, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._sw = nltk_stopwords() if self.stopwords is True else None
        self.ids = list(ids)
        self.vec = TfidfVectorizer(tokenizer=self._tok, lowercase=False, token_pattern=None, sublinear_tf=True)
        self.matrix = self.vec.fit_transform(texts)
        return self

    def search(self, queries, k=10):
        scores = (self.vec.transform(queries) @ self.matrix.T).toarray()
        return _top_k(scores, self.ids, k)


class BM25Retriever:
    def __init__(self, stem_ar: bool = False, k1: float = 1.5, b: float = 0.75):
        self.stem_ar, self.k1, self.b = stem_ar, k1, b

    def fit(self, ids, texts):
        from rank_bm25 import BM25Okapi

        self.ids = list(ids)
        self.bm25 = BM25Okapi([tokenize(t, self.stem_ar) or ["<empty>"] for t in texts], k1=self.k1, b=self.b)
        return self

    def search(self, queries, k=10):
        scores = np.stack([self.bm25.get_scores(tokenize(q, self.stem_ar)) for q in queries])
        return _top_k(scores, self.ids, k)


class Word2VecRetriever:
    """Average of Word2Vec vectors (sg=0: CBOW, sg=1: Skip-gram) trained on the corpus itself."""

    def __init__(self, sg: int = 0, dim: int = 100, window: int = 5, epochs: int = 10):
        self.sg, self.dim, self.window, self.epochs = sg, dim, window, epochs

    def _embed(self, texts):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            vecs = [self.model.wv[w] for w in tokenize(t) if w in self.model.wv]
            if vecs:
                v = np.mean(vecs, axis=0)
                out[i] = v / (np.linalg.norm(v) or 1.0)
        return out

    def fit(self, ids, texts):
        from gensim.models import Word2Vec

        self.ids = list(ids)
        self.model = Word2Vec([tokenize(t) for t in texts], vector_size=self.dim, window=self.window,
                              min_count=1, sg=self.sg, epochs=self.epochs, workers=4, seed=42)
        self.doc_vecs = self._embed(texts)
        return self

    def search(self, queries, k=10):
        return _top_k(self._embed(queries) @ self.doc_vecs.T, self.ids, k)


class DenseRetriever:
    """Multilingual sentence encoder (sentence-transformers) with cosine similarity."""

    _models = {}

    def __init__(self, model_name: str, query_prefix: str = "", passage_prefix: str = "", model=None,
                 batch_size: int = 64):
        self.model_name, self.qp, self.pp, self.batch_size = model_name, query_prefix, passage_prefix, batch_size
        self.model = model
        self.cache: dict[str, np.ndarray] = {}

    def _get_model(self):
        if self.model is None:
            if self.model_name not in DenseRetriever._models:
                import torch
                from sentence_transformers import SentenceTransformer

                m = SentenceTransformer(self.model_name, device="cuda" if torch.cuda.is_available() else "cpu")
                if torch.cuda.is_available():
                    m.half()
                DenseRetriever._models[self.model_name] = m
            self.model = DenseRetriever._models[self.model_name]
        return self.model

    def _encode(self, texts, prefix):
        missing = [t for t in dict.fromkeys(texts) if prefix + t not in self.cache]
        if missing:
            vecs = self._get_model().encode([prefix + t for t in missing], normalize_embeddings=True,
                                            batch_size=self.batch_size, show_progress_bar=False)
            self.cache.update({prefix + t: np.asarray(v, np.float32) for t, v in zip(missing, vecs)})
        return np.stack([self.cache[prefix + t] for t in texts])

    def fit(self, ids, texts):
        self.ids = list(ids)
        self.doc_vecs = self._encode(list(texts), self.pp)
        return self

    def search(self, queries, k=10):
        return _top_k(self._encode(list(queries), self.qp) @ self.doc_vecs.T, self.ids, k)


DEFAULT_RETRIEVERS = {
    "TF-IDF": lambda: TfidfRetriever(),
    "TF-IDF + AR stem + stopwords": lambda: TfidfRetriever(stem_ar=True, stopwords=True),
    "BM25": lambda: BM25Retriever(),
    "BM25 + AR stem": lambda: BM25Retriever(stem_ar=True),
    "Word2Vec CBOW": lambda: Word2VecRetriever(sg=0),
    "Word2Vec Skip-gram": lambda: Word2VecRetriever(sg=1),
    "LaBSE": lambda: DenseRetriever("sentence-transformers/LaBSE"),
    "multilingual-e5-base": lambda: DenseRetriever("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "BGE-M3": lambda: DenseRetriever("BAAI/bge-m3", batch_size=16),
}


def run(out_dir: str, quick: bool = False, pairs=None, retrievers=None, loader=load_mlqa_pair,
        n_queries: int = 1000) -> pd.DataFrame:
    """Evaluate every retriever on every (question language, context language) pair."""
    os.makedirs(out_dir, exist_ok=True)
    pairs = pairs or ALL_PAIRS
    retrievers = retrievers or DEFAULT_RETRIEVERS
    limit = 50 if quick else n_queries
    rows = []
    instances = {}
    for q_lang, c_lang in pairs:
        queries, corpus = loader(q_lang, c_lang, split="test", limit=limit)
        ids, texts = list(corpus), list(corpus.values())
        if quick:  # small search space: gold contexts + 200 distractors
            gold = {q["context_id"] for q in queries}
            ids = list(dict.fromkeys([i for i in ids if i in gold] + ids[:200]))
            texts = [corpus[i] for i in ids]
        for name, factory in retrievers.items():
            r = factory()
            if isinstance(r, DenseRetriever):  # reuse the loaded model and its embedding cache
                r = instances.setdefault(name, r)
            t0 = time.time()
            r.fit(ids, texts)
            ranked = r.search([q["question"] for q in queries], k=10)
            scores = retrieval_scores(ranked, [q["context_id"] for q in queries])
            rows.append({"retriever": name, "q_lang": q_lang, "c_lang": c_lang,
                         "cross_lingual": q_lang != c_lang, "n_queries": len(queries), "n_docs": len(ids),
                         **scores, "seconds": round(time.time() - t0, 1)})
            print(f"{q_lang}->{c_lang} {name:30s} R@1={scores['recall@1']:.3f} MRR={scores['mrr@10']:.3f}")
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(out_dir, "retrieval_results.csv"), index=False)
    df = pd.DataFrame(rows)
    plot(df, out_dir)
    return df


def plot(df: pd.DataFrame, out_dir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = df.groupby(["retriever", "cross_lingual"])["mrr@10"].mean().unstack()
    summary.columns = ["same language" if not c else "cross-lingual" for c in summary.columns]
    order = df.groupby("retriever")["mrr@10"].mean().sort_values().index
    ax = summary.loc[order].plot.barh(figsize=(9, 5), color=["#4C72B0", "#DD8452"][: len(summary.columns)])
    ax.set_xlabel("MRR@10 (MLQA)")
    ax.set_title("Retrieval: same-language vs cross-lingual")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "retrieval_mrr.png"), dpi=150)
    plt.close()

    best = df.groupby("retriever")["mrr@10"].mean().idxmax()
    grid = df[df.retriever == best].pivot(index="q_lang", columns="c_lang", values="recall@1")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(grid.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(grid.columns)), grid.columns)
    ax.set_yticks(range(len(grid.index)), grid.index)
    ax.set_xlabel("document language")
    ax.set_ylabel("question language")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid.values[i, j]:.2f}", ha="center", va="center", color="white")
    ax.set_title(f"Recall@1 — {best}")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "retrieval_heatmap_best.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/retrieval")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-queries", type=int, default=1000)
    a = ap.parse_args()
    print(run(a.out, quick=a.quick, n_queries=a.n_queries).groupby("retriever")[["recall@1", "mrr@10"]].mean())
