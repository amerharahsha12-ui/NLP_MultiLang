"""Experiment 2 — multilingual named-entity recognition (IOB tags, course ch. 5) on WikiANN.

Models, from classical to deep learning:
  * CRF with hand-crafted word features (course ch. 3: word shape, affixes, neighbours)
  * BiLSTM-CRF with word embeddings + character CNN, trained from scratch (PyTorch)
  * mBERT and XLM-RoBERTa-base fine-tuned for token classification (transformers)
Trained on Arabic + German + English together and tested per language; the transformers are also
trained on English only and tested on Arabic / German (zero-shot cross-lingual transfer).
"""
import os
import random
import time
from collections import Counter

import numpy as np
import pandas as pd

LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


def evaluate_tags(gold: list[list[str]], pred: list[list[str]]) -> dict:
    from seqeval.metrics import f1_score, precision_score, recall_score

    return {"precision": float(precision_score(gold, pred, zero_division=0)),
            "recall": float(recall_score(gold, pred, zero_division=0)),
            "f1": float(f1_score(gold, pred, zero_division=0))}


# ------------------------------------------------------------------ CRF (classical ML)
def _shape(word: str) -> str:
    return "".join("X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c for c in word)[:6]


def crf_features(tokens: list[str], i: int) -> dict:
    w = tokens[i]
    f = {"bias": 1.0, "word.lower": w.lower(), "prefix3": w[:3], "suffix3": w[-3:], "suffix2": w[-2:],
         "word.istitle": w.istitle(), "word.isupper": w.isupper(), "word.isdigit": w.isdigit(),
         "word.shape": _shape(w), "word.len": min(len(w), 10),
         "word.arabic": any("؀" <= c <= "ۿ" for c in w), "word.has_al": w.startswith("ال")}
    if i > 0:
        p = tokens[i - 1]
        f.update({"-1:word.lower": p.lower(), "-1:word.istitle": p.istitle(), "-1:suffix3": p[-3:]})
    else:
        f["BOS"] = True
    if i < len(tokens) - 1:
        n = tokens[i + 1]
        f.update({"+1:word.lower": n.lower(), "+1:word.istitle": n.istitle(), "+1:suffix3": n[-3:]})
    else:
        f["EOS"] = True
    return f


class CRFTagger:
    def __init__(self, c1: float = 0.1, c2: float = 0.1, max_iterations: int = 100):
        import sklearn_crfsuite

        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iterations,
                                        all_possible_transitions=True)

    @staticmethod
    def _sent(tokens):
        return [crf_features(tokens, i) for i in range(len(tokens))]

    def fit(self, train: list[dict], dev=None):
        self.crf.fit([self._sent(s["tokens"]) for s in train], [s["tags"] for s in train])
        return self

    def predict(self, sentences: list[list[str]]) -> list[list[str]]:
        return [list(p) for p in self.crf.predict([self._sent(t) for t in sentences])]


# ------------------------------------------------------------------ BiLSTM-CRF (deep learning)
class BiLSTMCRFTagger:
    """Word embeddings + char-CNN -> 2-layer BiLSTM -> CRF output layer."""

    def __init__(self, word_dim=100, char_dim=30, char_filters=50, hidden=128, epochs=5, batch_size=32,
                 lr=1e-3, device=None, seed=42):
        self.cfg = dict(word_dim=word_dim, char_dim=char_dim, char_filters=char_filters, hidden=hidden)
        self.epochs, self.batch_size, self.lr, self.seed = epochs, batch_size, lr, seed
        self.device = device

    def _build(self):
        import torch
        import torch.nn as nn
        from torchcrf import CRF

        cfg, n_words, n_chars, n_tags = self.cfg, len(self.w2i), len(self.c2i), len(self.t2i)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.wemb = nn.Embedding(n_words, cfg["word_dim"], padding_idx=0)
                self.cemb = nn.Embedding(n_chars, cfg["char_dim"], padding_idx=0)
                self.conv = nn.Conv1d(cfg["char_dim"], cfg["char_filters"], kernel_size=3, padding=1)
                self.lstm = nn.LSTM(cfg["word_dim"] + cfg["char_filters"], cfg["hidden"], num_layers=2,
                                    bidirectional=True, batch_first=True, dropout=0.3)
                self.drop = nn.Dropout(0.3)
                self.out = nn.Linear(2 * cfg["hidden"], n_tags)
                self.crf = CRF(n_tags, batch_first=True)

            def emissions(self, words, chars):
                b, t, l = chars.shape
                c = self.cemb(chars.view(b * t, l)).transpose(1, 2)
                c = torch.relu(self.conv(c)).max(dim=2).values.view(b, t, -1)
                x = self.drop(torch.cat([self.wemb(words), c], dim=-1))
                h, _ = self.lstm(x)
                return self.out(self.drop(h))

        return Net()

    def _encode(self, batch_tokens):
        import torch

        t = max(len(s) for s in batch_tokens)
        l = min(20, max(len(w) for s in batch_tokens for w in s))
        words = torch.zeros(len(batch_tokens), t, dtype=torch.long)
        chars = torch.zeros(len(batch_tokens), t, l, dtype=torch.long)
        mask = torch.zeros(len(batch_tokens), t, dtype=torch.bool)
        for i, s in enumerate(batch_tokens):
            for j, w in enumerate(s):
                words[i, j] = self.w2i.get(w.lower(), 1)
                for k, ch in enumerate(w[:l]):
                    chars[i, j, k] = self.c2i.get(ch, 1)
                mask[i, j] = True
        return words.to(self.device), chars.to(self.device), mask.to(self.device)

    def fit(self, train: list[dict], dev=None):
        import torch

        torch.manual_seed(self.seed)
        random.seed(self.seed)
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        counts = Counter(w.lower() for s in train for w in s["tokens"])
        self.w2i = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(w for w, c in counts.items() if c >= 1)}}
        chars = Counter(ch for s in train for w in s["tokens"] for ch in w)
        self.c2i = {"<pad>": 0, "<unk>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
        tags = sorted({t for s in train for t in s["tags"]} | set(LABELS))
        self.t2i = {t: i for i, t in enumerate(tags)}
        self.i2t = {i: t for t, i in self.t2i.items()}
        self.net = self._build().to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        data = [s for s in train if s["tokens"]]
        for epoch in range(self.epochs):
            random.shuffle(data)
            self.net.train()
            total = 0.0
            for b in range(0, len(data), self.batch_size):
                batch = data[b:b + self.batch_size]
                words, chars, mask = self._encode([s["tokens"] for s in batch])
                gold = torch.zeros_like(words)
                for i, s in enumerate(batch):
                    gold[i, :len(s["tags"])] = torch.tensor([self.t2i[t] for t in s["tags"]])
                loss = -self.net.crf(self.net.emissions(words, chars), gold, mask=mask, reduction="mean")
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
                total += loss.item()
        return self

    def predict(self, sentences: list[list[str]]) -> list[list[str]]:
        import torch

        self.net.eval()
        out = []
        with torch.no_grad():
            for b in range(0, len(sentences), 256):
                batch = sentences[b:b + 256]
                nonempty = [s if s else ["."] for s in batch]
                words, chars, mask = self._encode(nonempty)
                paths = self.net.crf.decode(self.net.emissions(words, chars), mask=mask)
                out.extend([[self.i2t[i] for i in p][:len(s)] for p, s in zip(paths, batch)])
        return out


# ------------------------------------------------------------------ transformers
def align_labels(word_ids: list, tags: list[str], label2id: dict) -> list[int]:
    """Label only the first sub-token of each word; other sub-tokens and specials get -100."""
    out, prev = [], None
    for wid in word_ids:
        out.append(-100 if wid is None or wid == prev else label2id[tags[wid]])
        prev = wid
    return out


def train_transformer(model_name: str, train: list[dict], eval_sets: dict[str, list[dict]], out_dir: str,
                      epochs: int = 3, batch_size: int = 32, lr: float = 3e-5, save: bool = False) -> dict:
    """Fine-tune a transformer for token classification; returns {test_name: metrics}."""
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                              Trainer, TrainingArguments)

    label2id = {l: i for i, l in enumerate(LABELS)}
    tok = AutoTokenizer.from_pretrained(model_name)

    def encode(rows):
        enc = tok(rows["tokens"], is_split_into_words=True, truncation=True, max_length=128)
        enc["labels"] = [align_labels(enc.word_ids(i), tags, label2id) for i, tags in enumerate(rows["tags"])]
        return enc

    train_ds = Dataset.from_list(train).map(encode, batched=True, remove_columns=["tokens", "tags"])
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=label2id,
        ignore_mismatched_sizes=True)
    args = TrainingArguments(output_dir=out_dir, num_train_epochs=epochs, per_device_train_batch_size=batch_size,
                             per_device_eval_batch_size=64, learning_rate=lr, weight_decay=0.01,
                             warmup_steps=max(1, int(0.1 * epochs * -(-len(train_ds) // batch_size))),
                             fp16=torch.cuda.is_available(), save_strategy="no", logging_steps=200,
                             report_to=[], seed=42)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      data_collator=DataCollatorForTokenClassification(tok))
    trainer.train()

    results = {}
    for name, rows in eval_sets.items():
        ds = Dataset.from_list(rows).map(encode, batched=True, remove_columns=["tokens", "tags"])
        logits = trainer.predict(ds).predictions
        pred_ids = np.argmax(logits, axis=-1)
        gold, pred = [], []
        for row, p, labels in zip(rows, pred_ids, ds["labels"]):
            g_seq = [LABELS[l] for l in labels if l != -100]
            p_seq = [LABELS[pi] for pi, l in zip(p, labels) if l != -100]
            gold.append(g_seq)
            pred.append(p_seq)
        results[name] = evaluate_tags(gold, pred)
    if save:
        trainer.save_model(out_dir)
        tok.save_pretrained(out_dir)
    del trainer, model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return results


def train_app_model(out_dir: str, model_name: str = "xlm-roberta-base", n_train: int = 6000, epochs: int = 2,
                    loader=None) -> dict:
    """Train (and save) the multilingual NER model used by the app's Extract tab."""
    from experiments.data import LANGS, load_wikiann

    loader = loader or load_wikiann
    train = [s for l in LANGS for s in loader(l, "train", limit=n_train)]
    random.Random(0).shuffle(train)
    tests = {l: loader(l, "test", limit=1000) for l in LANGS}
    return train_transformer(model_name, train, tests, out_dir, epochs=epochs, save=True)


# ------------------------------------------------------------------ experiment
def run(out_dir: str, quick: bool = False, n_train: int = 20000, n_test: int = 3000, loader=None) -> pd.DataFrame:
    from experiments.data import LANGS, load_wikiann

    loader = loader or load_wikiann
    os.makedirs(out_dir, exist_ok=True)
    n_train, n_test = (300, 100) if quick else (n_train, n_test)
    train = {l: loader(l, "train", limit=n_train) for l in LANGS}
    test = {l: loader(l, "test", limit=n_test) for l in LANGS}
    multi = [s for l in LANGS for s in train[l]]
    random.Random(0).shuffle(multi)
    rows = []

    def record(model, train_lang, lang, m, seconds):
        rows.append({"model": model, "train_lang": train_lang, "test_lang": lang, **m, "train_seconds": seconds})
        print(f"{model:22s} train={train_lang:8s} test={lang} F1={m['f1']:.3f}")
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "ner_results.csv"), index=False)

    for name, factory in [("CRF", lambda: CRFTagger(max_iterations=30 if quick else 100)),
                          ("BiLSTM-CRF", lambda: BiLSTMCRFTagger(epochs=2 if quick else 8))]:
        t0 = time.time()
        tagger = factory().fit(multi)
        secs = round(time.time() - t0, 1)
        for l in LANGS:
            record(name, "ar+de+en", l, evaluate_tags([s["tags"] for s in test[l]],
                                                      tagger.predict([s["tokens"] for s in test[l]])), secs)

    epochs = 1 if quick else 3
    for name, hf in [("mBERT", "bert-base-multilingual-cased"), ("XLM-RoBERTa-base", "xlm-roberta-base")]:
        for train_lang, data in [("ar+de+en", multi), ("en (zero-shot)", train["en"])]:
            t0 = time.time()
            save = name == "XLM-RoBERTa-base" and train_lang == "ar+de+en"
            res = train_transformer(hf, data, test, os.path.join(out_dir, "ner_model" if save else "tmp"),
                                    epochs=epochs, save=save)
            secs = round(time.time() - t0, 1)
            for l in LANGS:
                record(name, train_lang, l, res[l], secs)

    df = pd.DataFrame(rows)
    plot(df, out_dir)
    return df


def plot(df: pd.DataFrame, out_dir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = df[df.train_lang == "ar+de+en"].pivot(index="model", columns="test_lang", values="f1")
    order = [m for m in ["CRF", "BiLSTM-CRF", "mBERT", "XLM-RoBERTa-base"] if m in main.index]
    ax = main.loc[order].plot.bar(figsize=(8, 4.5), rot=0)
    ax.set_ylabel("entity F1 (WikiANN test)")
    ax.set_ylim(0, 1)
    ax.set_title("NER: classical ML vs deep learning (trained on AR+DE+EN)")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "ner_f1.png"), dpi=150)
    plt.close()

    zs = df[df.model.isin(["mBERT", "XLM-RoBERTa-base"])].pivot_table(index=["model", "train_lang"],
                                                                         columns="test_lang", values="f1")
    if not zs.empty:
        ax = zs.plot.bar(figsize=(8, 4.5), rot=15)
        ax.set_ylabel("entity F1")
        ax.set_ylim(0, 1)
        ax.set_title("Cross-lingual transfer: multilingual training vs English-only (zero-shot)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "ner_zero_shot.png"), dpi=150)
        plt.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ner")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=3000)
    a = ap.parse_args()
    print(run(a.out, quick=a.quick, n_train=a.n_train, n_test=a.n_test))
