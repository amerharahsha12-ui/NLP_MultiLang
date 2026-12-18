"""Loaders for the real datasets used in the experiments.

MLQA v1 (Lewis et al., 2020)       — cross-lingual QA, Arabic/German/English (CC BY-SA 3.0)
WikiANN (Pan et al., 2017)         — named entities, IOB tags (ODC-BY)
KITAB-Bench (Heakl et al., 2025)   — real Arabic document pages with reviewed ground truth (Apache-2.0)
XFUND-de (Xu et al., 2022)         — real German forms
SROIE (Huang et al., 2019)         — real English receipts (CC BY 4.0)
"""
import hashlib
import io
import json
import os
import re
import zipfile
from urllib.request import urlretrieve

MLQA_URL = "https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip"
LANGS = ("ar", "de", "en")
DEFAULT_CACHE = os.environ.get("AMNLP_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "amnlp"))


# ---------------------------------------------------------------- MLQA
def parse_mlqa_file(path_or_obj, limit: int | None = None):
    """Parse one SQuAD-format MLQA file into (queries, corpus).

    queries: list of {id, question, answers, context_id}; corpus: {context_id: context}.
    The corpus always holds every context in the file (it is the search space); `limit`
    only limits the number of queries.
    """
    data = json.load(open(path_or_obj, encoding="utf-8")) if isinstance(path_or_obj, str) else json.load(path_or_obj)
    queries, corpus = [], {}
    for article in data["data"]:
        for para in article["paragraphs"]:
            ctx = para["context"]
            cid = "c" + hashlib.md5(ctx.encode("utf-8")).hexdigest()[:12]
            corpus[cid] = ctx
            for qa in para["qas"]:
                queries.append({
                    "id": qa["id"],
                    "question": qa["question"],
                    "answers": [a["text"] for a in qa["answers"]],
                    "context_id": cid,
                })
    return (queries[:limit] if limit else queries), corpus


def _mlqa_zip(cache_dir: str = DEFAULT_CACHE) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "MLQA_V1.zip")
    if not os.path.exists(path):
        urlretrieve(MLQA_URL, path)
    return path


def load_mlqa_pair(q_lang: str, c_lang: str, split: str = "test", limit: int | None = None,
                   cache_dir: str = DEFAULT_CACHE):
    """Questions in `q_lang` about contexts in `c_lang` (MLQA v1 dev/test)."""
    name = f"MLQA_V1/{split}/{split}-context-{c_lang}-question-{q_lang}.json"
    with zipfile.ZipFile(_mlqa_zip(cache_dir)) as z, z.open(name) as f:
        return parse_mlqa_file(io.TextIOWrapper(f, encoding="utf-8"), limit=limit)


# ---------------------------------------------------------------- WikiANN
def load_wikiann(lang: str, split: str, limit: int | None = None) -> list[dict]:
    """WikiANN sentences as {tokens, tags} with string IOB tags (PER / ORG / LOC)."""
    from datasets import load_dataset

    ds = load_dataset("unimelb-nlp/wikiann", lang, split=split)
    names = ds.features["ner_tags"].feature.names
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return [{"tokens": r["tokens"], "tags": [names[t] for t in r["ner_tags"]]} for r in ds]


# ---------------------------------------------------------------- OCR pages
def _strip_markdown(md: str) -> str:
    md = re.sub(r"<[^>]+>", " ", md)                    # html tags (tables)
    md = re.sub(r"\bimage here\b", " ", md, flags=re.I)  # KITAB placeholder for figures
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", md)        # images
    md = re.sub(r"^\s{0,3}#{1,6}\s*", "", md, flags=re.M)  # headings
    md = re.sub(r"^[\s|:\-]*-{3,}[\s|:\-]*$", " ", md, flags=re.M)  # table separator rows
    md = re.sub(r"[*_`>|]+", " ", md)                   # emphasis, code, quotes, table pipes
    return " ".join(md.split())


OCR_SOURCES = {
    "ar": dict(path="Misraj/KITAB_pdf_to_markdown_reviewed", split="train",
               ref=lambda r: _strip_markdown(r["markdown"]), keep=lambda r: True,
               source="KITAB-Bench (reviewed)"),
    "de": dict(path="nnul/xfund-multilingual", split="val", ref=lambda r: " ".join(r["words"]),
               keep=lambda r: r["id"].startswith("de"), source="XFUND-de"),
    "en": dict(path="jsdnrs/ICDAR2019-SROIE", split="test", ref=lambda r: " ".join(r["words"]),
               keep=lambda r: True, source="SROIE"),
}


def load_ocr_samples(lang: str, limit: int = 20) -> list[dict]:
    """Real document images with ground-truth text: {id, image (PIL), reference, source, lang}."""
    from datasets import load_dataset

    src = OCR_SOURCES[lang]
    out = []
    for row in load_dataset(src["path"], split=src["split"], streaming=True):
        if not src["keep"](row):
            continue
        out.append({"id": f"{lang}_{len(out) + 1:03d}", "image": row["image"].convert("RGB"),
                    "reference": src["ref"](row), "source": src["source"], "lang": lang})
        if len(out) >= limit:
            break
    return out
