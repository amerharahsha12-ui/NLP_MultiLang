import numpy as np
import pandas as pd

from experiments.retrieval import (BM25Retriever, DenseRetriever, TfidfRetriever, Word2VecRetriever,
                                   run, tokenize)
from tests.fakes import FakeEmbedder

IDS = ["d1", "d2", "d3"]
DOCS = ["Berlin ist die Hauptstadt von Deutschland",
        "The invoice total is 500 euro",
        "الكتاب موجود في المكتبة العامة"]


def _check_lexical(r):
    r.fit(IDS, DOCS)
    ranked = r.search(["invoice total", "Hauptstadt Deutschland"], k=2)
    assert ranked[0][0] == "d2" and ranked[1][0] == "d1" and len(ranked[0]) == 2


def test_tfidf_finds_overlap():
    _check_lexical(TfidfRetriever())


def test_bm25_finds_overlap():
    _check_lexical(BM25Retriever())


def test_oov_query_returns_k_ids():
    for r in (TfidfRetriever(), BM25Retriever(), Word2VecRetriever(sg=1, epochs=2)):
        r.fit(IDS, DOCS)
        out = r.search(["zzzz qqqq"], k=3)
        assert sorted(out[0]) == sorted(IDS)


def test_arabic_stemming_groups_forms():
    plain = tokenize("الكتب والكاتب", stem_ar=False)
    stemmed = tokenize("الكتب والكاتب", stem_ar=True)
    assert len(set(stemmed)) < len(set(plain))


def test_stopwords_removed():
    assert tokenize("the invoice of the shop", stopwords={"the", "of"}) == ["invoice", "shop"]


def test_word2vec_learns_from_corpus():
    r = Word2VecRetriever(sg=0, epochs=50)
    corpus = ["berlin city germany capital"] * 5 + ["invoice total euro amount"] * 5
    r.fit([f"d{i}" for i in range(10)], corpus)
    assert int(r.search(["invoice amount"], k=1)[0][0][1:]) >= 5


def test_dense_retriever_with_fake_model():
    r = DenseRetriever("fake", model=FakeEmbedderAdapter())
    r.fit(IDS, DOCS)
    assert r.search(["invoice total euro"], k=1)[0][0] == "d2"


class FakeEmbedderAdapter:
    """Mimics SentenceTransformer.encode on top of the bag-of-words fake."""

    def encode(self, texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False, **kw):
        return FakeEmbedder().embed_passages([t.split(": ", 1)[-1] for t in texts])


def test_run_writes_results(tmp_path):
    def loader(q, c, split="test", limit=None):
        queries = [{"id": "q1", "question": "invoice total", "answers": ["500"], "context_id": "d2"},
                   {"id": "q2", "question": "Hauptstadt", "answers": ["Berlin"], "context_id": "d1"}]
        return queries, dict(zip(IDS, DOCS))

    df = run(str(tmp_path), pairs=[("en", "de")], retrievers={"tfidf": TfidfRetriever, "bm25": BM25Retriever},
             loader=loader)
    assert isinstance(df, pd.DataFrame) and set(df["retriever"]) == {"tfidf", "bm25"}
    assert (df["recall@1"] == 1.0).all()
    assert (tmp_path / "retrieval_results.csv").exists()
