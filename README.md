<div align="center">

# DocBridge

### Cross-lingual Understanding of Official Documents in Arabic, German and English

**OCR · Named-Entity Recognition · Retrieval · LLM answers**

NLP course project (project-based learning)<br>**Amer Harahsheh · Ahmed Alsaqer · Wesam Alkazaleh · Ibrahim Khalaf · Baker Mamon**

[Website](#-the-website) · [Results](#-results) · [Run it](#-run-it) · [Slides & documentation](#-slides-and-documentation) · [Team](#-team)

<img src="docs/screenshots/website_home.jpg" alt="DocBridge website, home page" width="820">

</div>

---

## 💡 The idea

An Arabic speaker in Germany receives a German form. An office receives letters in Arabic.
**DocBridge** takes the scanned page and does three things:

| | Step | How |
|---|---|---|
| 📖 | **Reads** the document | Tesseract (LSTM) in Arabic + German + English, on the original image |
| 🏷️ | **Extracts** the key facts | XLM-RoBERTa NER (people, organisations, places) + rules (dates, amounts, IBAN, phone, e-mail) |
| 💬 | **Answers** questions in the reader's language | multilingual-e5 retrieval → Qwen2.5-7B, with the source passages shown |

Every stage was chosen by an experiment that compares **classical methods** with **deep-learning
models** on **real, public data** — nothing synthetic.

<p align="center"><img src="docs/figures/architecture.png" alt="DocBridge pipeline" width="760"></p>

## 📊 Results

Four experiments, run on Kaggle (2 × T4 GPU). All numbers come from [`results/`](results).

**1 · NER on WikiANN** (F1, mean of Arabic, German, English)

| CRF | BiLSTM-CRF | mBERT | XLM-RoBERTa |
|:---:|:---:|:---:|:---:|
| 0.764 | 0.786 | **0.875** | 0.857 |

Trained on English only and tested zero-shot, Arabic F1 drops to 0.41 (mBERT) and 0.52 (XLM-RoBERTa).
The app uses XLM-RoBERTa: almost the same mean F1 as mBERT, but it transfers better to Arabic when Arabic labels are missing.

**2 · Retrieval on MLQA** (MRR@10, 9 language pairs, 1,000 questions each)

| Method | same language | across languages |
|---|:---:|:---:|
| Word2Vec Skip-gram | 0.053 | 0.004 |
| TF-IDF | 0.492 | 0.120 |
| BM25 + Arabic stemming | 0.545 | 0.115 |
| LaBSE | 0.346 | 0.350 |
| multilingual-e5 | 0.621 | 0.549 |
| **BGE-M3** | **0.628** | **0.611** |

Word-matching search collapses when the question and the document are in different languages;
multilingual transformers barely notice.
The app uses multilingual-e5: close to BGE-M3, smaller and faster, and the retriever tested inside the full system in the answer experiment below.

**3 · Answers on MLQA** (token F1, 60 questions per language pair)

| Model | LLM alone | **RAG (ours)** | gold paragraph |
|---|:---:|:---:|:---:|
| Qwen2.5-3B | 0.067 | 0.267 | 0.437 |
| Qwen2.5-7B | 0.099 | **0.372** | 0.585 |

Retrieval makes the 7B model's answers **3.8× better**.

**4 · OCR** on KITAB-Bench (Arabic), XFUND (German) and SROIE (English): see the
Experiments tab of the [website](website) or [`results/ocr/`](results/ocr). Lowest character error
rate: EasyOCR on Arabic (0.17), Tesseract on German (0.14). Our OpenCV preprocessing made German worse
(0.14 → 0.18), so the app reads the original image. The Qwen2.5-VL run for Arabic and German
ran out of GPU memory; the fixed version is in `experiments/ocr_bench.py`.

## 🌐 The website

An interactive explainer of the whole project, in English and Arabic:

<p align="center"><img src="docs/screenshots/website_experiments.jpg" alt="Experiments tab" width="760"></p>

- **The idea** — the problem and every method, step by step, with a glossary
- **Try it** — real sample documents; the field extractor runs live in the browser
- **Experiments** — interactive charts of all four experiments
- **Data** and **Code** — the five datasets, and every Python file of the project
- **Present** — a built-in 10-slide presentation

Run it: double-click `website/start_website.bat` (Windows), or open `website/index.html`.
Details in [`website/HOW_TO_RUN.txt`](website/HOW_TO_RUN.txt).

## 🖥️ The application

A Gradio app with three tabs: **Read**, **Extract**, **Ask**.

| Read | Extract | Ask (Arabic question, German document) |
|---|---|---|
| <img src="docs/screenshots/demo_1_read.png" width="260"> | <img src="docs/screenshots/demo_2_extract.png" width="260"> | <img src="docs/screenshots/demo_3_ask_ar.png" width="260"> |

## 🚀 Run it

**On Kaggle (recommended).** Import a notebook from [`notebooks/`](notebooks), set
*Accelerator: GPU T4 x2* and *Internet: On*, then *Run All*.

| Notebook | What it does | Time |
|---|---|---|
| `exp1_ocr.ipynb` | OCR comparison | ≈ 45 min |
| `exp2_ner.ipynb` | NER comparison; saves the app's NER model | ≈ 75 min |
| `exp3_retrieval.ipynb` | Retrieval comparison | ≈ 40 min |
| `exp4_qa.ipynb` | LLM answer comparison | ≈ 60 min |
| `demo_app.ipynb` | The Gradio app with a public link | ≈ 15 min |

**Locally.**

```bash
pip install -r requirements.txt   # plus Tesseract with the Arabic and German language data
python -m pytest -q               # fast test suite, no GPU or downloads needed
python app.py
```

## 📁 Repository

```
app.py, main.py      the Gradio app and the command-line entry point
idp_core/            the pipeline: OCR (+ optional preprocessing), extraction, retrieval, generation
experiments/         data loaders, metrics and the four experiments
notebooks/           Kaggle notebooks (generated by scripts/build_notebooks.py)
results/             experiment outputs: CSV tables and figures
samples/             real sample documents with their ground-truth text
website/             the explainer website (static, no build step)
docs/                slides, documentation, figures, screenshots
tests/               pytest suite
```

## 📑 Slides and documentation

- [`docs/DocBridge_Slides.pptx`](docs/DocBridge_Slides.pptx) — 15 slides with speaker notes
- [`docs/DocBridge_Documentation.docx`](docs/DocBridge_Documentation.docx) — full project report

Both are generated from the result files: `python docs/build_documentation.py`, and
`python docs/slides_data.py` then `node docs/build_slides.js`.
The website's data: `python website/build_site.py`.

## 📚 Data

| Dataset | Used for | Reference |
|---|---|---|
| KITAB-Bench | Arabic OCR | Heakl et al., 2025 |
| XFUND (German) | German OCR, demo | Xu et al., Findings of ACL 2022 |
| SROIE | English OCR | Huang et al., ICDAR 2019 |
| WikiANN | NER in Arabic, German, English | Pan et al., ACL 2017 |
| MLQA | retrieval and answers across languages | Lewis et al., ACL 2020 |

**Course topics covered:** tokenization and Arabic normalization, stop words, stemming (ISRI),
word features, NER with IOB tags, rule-based matchers, bag of words, TF-IDF, BM25, Word2Vec (CBOW,
Skip-gram), RNN/LSTM, CRF, transformers and contextual embeddings, text similarity, language models
and retrieval-augmented generation.

## 👥 Team

| Member | Role | Main files | Branch |
|---|---|---|---|
| **Amer Harahsheh** | Team lead · answers (RAG + LLM) | `app.py`, `idp_core/pipeline.py`, `idp_core/generation.py`, `experiments/qa.py`, docs, website | `AMNLP` |
| **Ibrahim Khalaf** | OCR | `idp_core/ocr.py`, `idp_core/ocr_preprocessing.py`, `experiments/ocr_bench.py` | `Ibrahim` |
| **Wesam Alkazaleh** | Text preprocessing · rule-based extraction | `idp_core/text_preprocessing.py`, `idp_core/extraction.py`, `idp_core/evaluation.py` | `feature/wesam-preprocessing` |
| **Ahmed Alsaqer** | Named-entity recognition | `experiments/ner.py` | `feature/ahmed-ner` |
| **Baker Mamon** | Retrieval · data and metrics | `idp_core/retrieval.py`, `experiments/retrieval.py`, `experiments/data.py`, `experiments/metrics.py` | `feature/baker-retrieval` |

## 📄 Licence

Code: [MIT](LICENSE). The datasets keep their own licences (see [`samples/README.md`](samples/README.md)).
