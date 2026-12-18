"""Experiment 4 — answer generation with open LLMs on MLQA (cross-lingual QA).

Compares Qwen2.5-3B-Instruct and Qwen2.5-7B-Instruct (4-bit) under three conditions:
  closed-book  — the model only sees the question (what the LLM "knows")
  rag          — the question + top-k passages from a multilingual dense retriever
  oracle       — the question + the correct passage (upper bound for reading comprehension)
Metrics: Exact Match and token F1 against the gold answer span (MLQA-style normalisation).
"""
import json
import os
import time

import pandas as pd

from experiments.data import load_mlqa_pair
from experiments.metrics import exact_match, token_f1

SYSTEM = ("You answer questions using the given context. Reply with the shortest answer only: a short phrase "
          "copied exactly from the context, in the context's language, with no explanation and no full sentence.")
SYSTEM_CLOSED = ("Answer the question with the shortest possible answer: a name, number, date or short phrase. "
                 "No explanation, no full sentence.")

PAIRS = [("ar", "ar"), ("de", "de"), ("en", "en"), ("ar", "de"), ("ar", "en"), ("de", "ar"), ("en", "ar"),
         ("de", "en"), ("en", "de")]


LANGUAGE_NAMES = {"ar": "Arabic", "de": "German", "en": "English"}


def qa_messages(question: str, contexts: list[str] | None, answer_lang: str | None = None) -> list[dict]:
    if contexts is None:
        # MLQA gold answers are in the context language, so the closed-book answer must be too
        hint = f" Answer in {LANGUAGE_NAMES[answer_lang]}." if answer_lang in LANGUAGE_NAMES else ""
        return [{"role": "system", "content": SYSTEM_CLOSED},
                {"role": "user", "content": f"Question: {question}{hint}\nAnswer:"}]
    ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"}]


def evaluate_qa(generator, queries, corpus, mode: str, answer_lang: str, retriever=None, k: int = 3,
                predictions: list | None = None) -> dict:
    ems, f1s, hits = [], [], []
    ranked = retriever.search([q["question"] for q in queries], k=k) if mode == "rag" else None
    for i, q in enumerate(queries):
        if mode == "closed-book":
            contexts = None
        elif mode == "oracle":
            contexts = [corpus[q["context_id"]]]
        else:
            contexts = [corpus[c] for c in ranked[i]]
            hits.append(q["context_id"] in ranked[i])
        pred = generator.generate(qa_messages(q["question"], contexts, answer_lang), max_new_tokens=32).strip()
        pred = pred.splitlines()[0] if pred else ""
        ems.append(exact_match(pred, q["answers"], answer_lang))
        f1s.append(token_f1(pred, q["answers"], answer_lang))
        if predictions is not None:
            predictions.append({"id": q["id"], "mode": mode, "question": q["question"], "prediction": pred,
                                "answers": q["answers"], "em": ems[-1], "f1": f1s[-1]})
    n = len(queries)
    return {"em": sum(ems) / n, "f1": sum(f1s) / n, "n": n,
            "retrieval_hit": (sum(hits) / n) if hits else None}


def _qwen(name):
    def make():
        from idp_core.generation import QwenGenerator

        return QwenGenerator(name)
    return make


DEFAULT_GENERATORS = {"Qwen2.5-3B-Instruct": _qwen("Qwen/Qwen2.5-3B-Instruct"),
                      "Qwen2.5-7B-Instruct": _qwen("Qwen/Qwen2.5-7B-Instruct")}


def _default_retriever():
    from experiments.retrieval import DenseRetriever

    return DenseRetriever("intfloat/multilingual-e5-base", "query: ", "passage: ")


def run(out_dir: str, quick: bool = False, n_per_pair: int = 60, pairs=None, generators=None,
        loader=load_mlqa_pair, retriever_factory=_default_retriever, k: int = 3) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    pairs = pairs or (PAIRS[:3] if quick else PAIRS)
    generators = generators or DEFAULT_GENERATORS
    n = 5 if quick else n_per_pair
    data = {p: loader(p[0], p[1], split="test", limit=n) for p in pairs}
    retrievers = {}
    rows, preds = [], []
    for gen_name, factory in generators.items():
        generator = factory()
        for (q_lang, c_lang), (queries, corpus) in data.items():
            if (q_lang, c_lang) not in retrievers:
                retrievers[(q_lang, c_lang)] = retriever_factory().fit(list(corpus), list(corpus.values()))
            for mode in ("closed-book", "rag", "oracle"):
                t0 = time.time()
                p = []
                res = evaluate_qa(generator, queries, corpus, mode, answer_lang=c_lang,
                                  retriever=retrievers[(q_lang, c_lang)], k=k, predictions=p)
                preds += [{"model": gen_name, "q_lang": q_lang, "c_lang": c_lang, **x} for x in p]
                rows.append({"model": gen_name, "q_lang": q_lang, "c_lang": c_lang, "mode": mode,
                             "cross_lingual": q_lang != c_lang, **res, "seconds": round(time.time() - t0, 1)})
                print(f"{gen_name:22s} {q_lang}->{c_lang} {mode:11s} EM={res['em']:.3f} F1={res['f1']:.3f}")
                pd.DataFrame(rows).to_csv(os.path.join(out_dir, "qa_results.csv"), index=False)
        del generator
        try:
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
        except ImportError:
            pass
    with open(os.path.join(out_dir, "qa_predictions.jsonl"), "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows)
    plot(df, out_dir)
    return df


def plot(df: pd.DataFrame, out_dir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = df.groupby(["model", "mode"])["f1"].mean().unstack()[["closed-book", "rag", "oracle"]]
    ax = grid.plot.bar(figsize=(8, 4.5), rot=0)
    ax.set_ylabel("token F1 (MLQA)")
    ax.set_ylim(0, 1)
    ax.set_title("Answer generation: closed-book vs RAG vs gold context")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "qa_f1.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/qa")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-per-pair", type=int, default=60)
    a = ap.parse_args()
    print(run(a.out, quick=a.quick, n_per_pair=a.n_per_pair))
