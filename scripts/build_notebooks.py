"""Generate the Kaggle notebooks in notebooks/ (run after changing experiment entry points)."""
import json
import os

REPO = "https://github.com/amerharahsha12-ui/NLP_MultiLang.git"
BRANCH = "AMNLP"
COMMON_PIP = ('rapidfuzz sklearn-crfsuite pytorch-crf rank_bm25 gensim seqeval langdetect pytesseract '
              'faiss-cpu sentence-transformers gradio "bitsandbytes>=0.43"')


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def setup(extra_apt="", extra_pip=""):
    cmds = ["# Setup: get the DocBridge code (branch AMNLP) and the libraries Kaggle does not have",
            "%cd /kaggle/working",
            f"!rm -rf NLP_MultiLang && git clone -q -b {BRANCH} {REPO}",
            "%cd NLP_MultiLang"]
    if extra_apt:
        cmds.append(f"!apt-get -qq update > /dev/null && apt-get -qq install -y {extra_apt} > /dev/null")
    cmds.append(f"!pip install -q {COMMON_PIP} {extra_pip}")
    cmds.append("!python -m pytest -q   # unit tests: should end with 'passed'")
    return code("\n".join(cmds))


def show(result_dir, images, table_code):
    return [code(table_code),
            code("from IPython.display import Image, display\n"
                 + "\n".join(f"display(Image('{result_dir}/{img}'))" for img in images)),
            code(f"# Download this zip from the Output panel (right side) and send it\n"
                 f"!cd /kaggle/working/NLP_MultiLang && zip -qr /kaggle/working/{os.path.basename(result_dir)}_results.zip {result_dir}\n"
                 f"!ls -la /kaggle/working/*.zip")]


HEADER = ("**Before running:** Settings → *Accelerator: GPU T4 x2*, *Internet: On*. Then **Run All**.\n\n"
          "Set `QUICK = True` for a 2-minute smoke run; keep `False` for the real results.")

NOTEBOOKS = {
    "exp1_ocr.ipynb": [
        md("# Experiment 1 — OCR engines on real AR / DE / EN documents\n\nTesseract 5 (LSTM) with and "
           "without preprocessing, EasyOCR (CRNN) and Qwen2.5-VL-3B (vision-language transformer) on "
           "KITAB-Bench (Arabic), XFUND (German) and SROIE (English). Metrics: CER, WER, seconds/page. "
           "≈ 45 min on a T4.\n\n" + HEADER),
        setup("tesseract-ocr tesseract-ocr-ara tesseract-ocr-deu", 'easyocr "transformers>=4.49" accelerate'),
        code("import os\nos.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'  # less GPU fragmentation for the VLM\nQUICK = False\nfrom experiments import ocr_bench\nsummary = ocr_bench.run('results/ocr', quick=QUICK, per_lang=15)"),
        *show("results/ocr", ["ocr_cer.png", "ocr_seconds.png"], "summary"),
    ],
    "exp2_ner.ipynb": [
        md("# Experiment 2 — Named-entity recognition: CRF vs BiLSTM-CRF vs mBERT vs XLM-RoBERTa\n\n"
           "WikiANN (real Wikipedia sentences, IOB tags PER/ORG/LOC) in Arabic, German and English. "
           "Includes zero-shot transfer (train English only → test Arabic/German). Saves the best model "
           "(`results/ner/ner_model`) for the app. ≈ 75 min on a T4.\n\n" + HEADER),
        setup(),
        code("QUICK = False\nfrom experiments import ner\ndf = ner.run('results/ner', quick=QUICK, n_train=20000, n_test=3000)"),
        *show("results/ner", ["ner_f1.png", "ner_zero_shot.png"],
              "df.pivot_table(index=['model', 'train_lang'], columns='test_lang', values='f1').round(3)"),
    ],
    "exp3_retrieval.ipynb": [
        md("# Experiment 3 — Cross-lingual retrieval on MLQA\n\nTF-IDF, BM25 (± Arabic ISRI stemming and "
           "stop words), Word2Vec CBOW / Skip-gram, LaBSE, multilingual-e5 and BGE-M3 on all 9 "
           "question/document language pairs. Metrics: Recall@1/5/10, MRR@10. ≈ 40 min on a T4.\n\n" + HEADER),
        setup(),
        code("QUICK = False\nfrom experiments import retrieval\ndf = retrieval.run('results/retrieval', quick=QUICK, n_queries=1000)"),
        *show("results/retrieval", ["retrieval_mrr.png", "retrieval_heatmap_best.png"],
              "df.pivot_table(index='retriever', columns='cross_lingual', values=['recall@1', 'mrr@10']).round(3)"),
    ],
    "exp4_qa.ipynb": [
        md("# Experiment 4 — Answer generation: Qwen2.5-3B vs 7B, closed-book vs RAG vs gold context\n\n"
           "MLQA questions over 9 language pairs; metrics Exact Match and token F1. ≈ 60 min on a T4.\n\n" + HEADER),
        setup(),
        code("QUICK = False\nfrom experiments import qa\ndf = qa.run('results/qa', quick=QUICK, n_per_pair=60)"),
        *show("results/qa", ["qa_f1.png"],
              "df.pivot_table(index=['model', 'mode'], columns='cross_lingual', values=['em', 'f1']).round(3)"),
    ],
    "demo_app.ipynb": [
        md("# DocBridge demo app — Read · Extract · Ask\n\nOpens a public Gradio link. If you add the output of "
           "`exp2_ner` as an input to this notebook, its trained NER model is used; otherwise a smaller "
           "XLM-RoBERTa NER model is trained here first (≈ 10 min).\n\n" + HEADER.split('\n\n')[0]),
        setup("tesseract-ocr tesseract-ocr-ara tesseract-ocr-deu"),
        code("import glob, os\n"
             "found = glob.glob('/kaggle/input/**/ner_model/config.json', recursive=True)\n"
             "if found:\n"
             "    os.environ['AMNLP_NER_MODEL'] = os.path.dirname(found[0])\n"
             "else:\n"
             "    from experiments.ner import train_app_model\n"
             "    print(train_app_model('results/ner/ner_model'))\n"
             "    os.environ['AMNLP_NER_MODEL'] = 'results/ner/ner_model'\n"
             "print('NER model:', os.environ['AMNLP_NER_MODEL'])"),
        code("LLM = 'Qwen/Qwen2.5-7B-Instruct'   # 'Qwen/Qwen2.5-3B-Instruct' if memory is tight\n"
             "from main import build_pipeline\nfrom app import build_demo\n"
             "qa = build_pipeline(LLM)\nbuild_demo(qa).launch(share=True)"),
    ],
}


def main():
    os.makedirs("notebooks", exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                          "name": "python3"},
                                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        with open(os.path.join("notebooks", name), "w", encoding="utf-8") as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print("wrote notebooks/" + name)


if __name__ == "__main__":
    main()
