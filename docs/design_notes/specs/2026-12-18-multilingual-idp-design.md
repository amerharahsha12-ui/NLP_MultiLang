# Multilingual Document Intelligence (AR / EN / DE) — Design

Date: 2026-12-18 · Status: approved by owner in chat

## Intent
Course project for the NLP "project based learning" module. One person, deadline 2026-12-20.
The system reads official/public documents (invoices, government forms, letters) written in
Arabic, English or German, and lets a user ask questions about them in any of the three
languages. The instructor wants one zip with: (1) presentation slides, (2) documentation,
(3) GitHub link.

## Goals
- OCR for Arabic, English and German document images.
- RAG: clean + chunk extracted text, multilingual embeddings, vector search.
- LLM answers grounded in retrieved chunks, cross-lingual (ask in AR about a DE document).
- Live demo (Gradio) usable in class: upload image → extracted text + detected language →
  ask question → answer + source snippet.
- Runs free on Kaggle (owner's usual environment, T4/P100 GPU).
- Data from recognised public datasets (any dataset is fine if it is credible).

## Non-goals
- Training or fine-tuning models.
- Structured field extraction into tables, handwriting, multi-page PDF layout analysis.
- Production deployment, auth, persistence beyond the session.

## Anti-goals
- Paid APIs in the demo path (cost, and an outage would kill the live demo).
- Scope that cannot be finished and rehearsed in two days.

## Approaches considered
1. **Kaggle notebook, all open-source models, Gradio demo** — chosen: free, runs where the
   owner already works, shows every NLP stage explicitly.
2. Same but the LLM through a paid API (e.g. Claude) — better answers, but cost and live-demo
   risk.
3. Run locally on the laptop — no suitable GPU.

## Decided design
- **Code layout:** keep the existing `idp_core` package and extend it; `main.py` stays as a
  CLI smoke test. A Kaggle notebook clones the repo and imports `idp_core`.
- **OCR:** existing OpenCV preprocessing (fix: handle RGB/PIL and grayscale input) →
  Tesseract with `ara+deu+eng` via `pytesseract` (installed with apt on Kaggle).
- **Language detection:** lightweight detector (e.g. `langdetect`) on the OCR text.
- **RAG:** existing `clean_text` / `chunk_text` (fix: guard overlap ≥ chunk_size) →
  `intfloat/multilingual-e5-base` embeddings (with `query:`/`passage:` prefixes) → FAISS
  inner-product index.
- **LLM:** `Qwen/Qwen2.5-7B-Instruct` in 4-bit (bitsandbytes) on Kaggle GPU; prompt tells it
  to answer only from the context, in the language of the question.
- **Demo:** Gradio app with `share=True` link.
- **Data:** small sample set from SROIE (EN receipts), XFUND-de (DE forms) and public Arabic
  official documents/invoices; sources and licences cited in the documentation.
- **Deliverables:** GitHub repo with README, Kaggle notebook, documentation, slide deck,
  zipped together.

## Left to the builder
Exact prompt wording, chunk sizes, number of retrieved chunks, which sample documents to
include, slide visual style. Model choices may be downsized (e.g. Qwen2.5-3B) if the 7B model
does not fit or is too slow on the Kaggle GPU.
