import glob
import json
import os
import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "website")
DATA = os.path.join(SITE, "assets", "data")
IMG = os.path.join(SITE, "assets", "img")


def rows(path, rename=None, keep=None):
    df = pd.read_csv(os.path.join(ROOT, path))
    if rename:
        df = df.rename(columns=rename)
    if keep:
        df = df[keep]
    return json.loads(df.round(4).to_json(orient="records", force_ascii=False))


def write_js(name, var, obj):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name), "w", encoding="utf-8") as f:
        f.write(f"window.{var} = ")
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")


def results():
    ocr_docs = pd.read_csv(os.path.join(ROOT, "results/ocr/ocr_per_document.csv"))
    ret = rows("results/retrieval/retrieval_results.csv",
               {"recall@1": "r1", "recall@5": "r5", "recall@10": "r10", "mrr@10": "mrr", "cross_lingual": "cross"},
               ["retriever", "q_lang", "c_lang", "cross", "n_queries", "n_docs", "r1", "r5", "r10", "mrr", "seconds"])
    return {
        "ocr": rows("results/ocr/ocr_summary.csv"),
        "ocr_pages": {k: int(v) for k, v in ocr_docs.groupby("lang").doc.nunique().items()},
        "ocr_failed": json.loads(ocr_docs.groupby(["engine", "lang"]).error.apply(lambda s: int(s.notna().sum()))
                                 .reset_index().to_json(orient="records")),
        "ner": rows("results/ner/ner_results.csv"),
        "ret": ret,
        "qa": rows("results/qa/qa_results.csv", {"cross_lingual": "cross", "retrieval_hit": "hit"}),
    }


SAMPLE_SOURCE = {"ar": "KITAB-Bench (Arabic document pages)", "de": "XFUND (German forms)",
                 "en": "SROIE (English receipts)"}


def samples():
    out = []
    dest = os.path.join(IMG, "samples")
    os.makedirs(dest, exist_ok=True)
    for img in sorted(glob.glob(os.path.join(ROOT, "samples", "*", "*.jpg"))):
        name = os.path.basename(img)
        txt = img[:-4] + ".txt"
        if not os.path.exists(txt):
            continue
        shutil.copy(img, os.path.join(dest, name))
        lang = name[:2]
        out.append({"id": name[:-4], "lang": lang, "source": SAMPLE_SOURCE[lang],
                    "img": f"assets/img/samples/{name}", "text": open(txt, encoding="utf-8").read().strip()})
    return out


DESCRIPTIONS = {
    "app.py": "The Gradio application: three tabs (Read, Extract, Ask) on top of the pipeline.",
    "main.py": "Builds the pipeline (OCR, NER, retriever, LLM) and offers a command-line interface.",
    "idp_core/ocr_preprocessing.py": "Optional OpenCV clean-up (grayscale, 2× upscaling, denoising, CLAHE). Tested in Experiment 1; off in the app because it hurt German scans.",
    "idp_core/ocr.py": "Tesseract OCR for Arabic + German + English (original image, no preprocessing) and language detection.",
    "idp_core/text_preprocessing.py": "Splits text into overlapping word windows (chunks) for retrieval.",
    "idp_core/extraction.py": "Key-information extraction: XLM-RoBERTa NER plus rule-based matchers (dates, amounts, IBAN, phone, e-mail).",
    "idp_core/retrieval.py": "multilingual-e5 embeddings and a FAISS index over the document's chunks.",
    "idp_core/generation.py": "Prompt building and the Qwen2.5-Instruct generator (4-bit).",
    "idp_core/pipeline.py": "DocumentQA: ingest a document, extract its information, answer questions in the user's language.",
    "idp_core/evaluation.py": "Token recall used by the quick OCR evaluation script.",
    "experiments/data.py": "Loaders for the real datasets: MLQA, WikiANN, KITAB-Bench, XFUND, SROIE.",
    "experiments/metrics.py": "CER, WER, Exact Match, token F1 and retrieval metrics, with Arabic normalization.",
    "experiments/ocr_bench.py": "Experiment 1: Tesseract, EasyOCR and Qwen2.5-VL on real documents.",
    "experiments/ner.py": "Experiment 2: CRF, BiLSTM-CRF, mBERT and XLM-RoBERTa, plus zero-shot transfer.",
    "experiments/retrieval.py": "Experiment 3: TF-IDF, BM25, Word2Vec, LaBSE, e5 and BGE-M3 on 9 language pairs.",
    "experiments/qa.py": "Experiment 4: closed-book vs RAG vs gold context with Qwen2.5-3B and 7B.",
    "scripts/build_notebooks.py": "Generates the Kaggle notebooks, one per experiment plus the demo.",
    "scripts/get_samples.py": "Downloads the real sample documents shown on this site.",
    "scripts/evaluate_ocr.py": "Quick OCR check of the sample documents against their ground truth.",
}


def source_code():
    files = []
    pats = ["app.py", "main.py", "idp_core/*.py", "experiments/*.py", "scripts/*.py", "tests/*.py"]
    for pat in pats:
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            rel = os.path.relpath(p, ROOT).replace("\\", "/")
            if rel.endswith("__init__.py"):
                continue
            code = open(p, encoding="utf-8").read()
            desc = DESCRIPTIONS.get(rel) or ("Unit tests (pytest)." if rel.startswith("tests/") else "")
            files.append({"path": rel, "lines": code.count("\n") + 1, "desc": desc, "code": code})
    return files


def copy_images():
    os.makedirs(IMG, exist_ok=True)
    for src in glob.glob(os.path.join(ROOT, "docs", "screenshots", "*.png")) + [
            os.path.join(ROOT, "docs", "figures", "architecture_dark.png")]:
        shutil.copy(src, os.path.join(IMG, os.path.basename(src)))


if __name__ == "__main__":
    write_js("results.js", "RESULTS", results())
    write_js("samples.js", "SAMPLES", samples())
    write_js("source_code.js", "SOURCE", source_code())
    copy_images()
    print("website data written to", DATA)
