# AMNLP — Multilingual Document Intelligence (AR / DE / EN), expanded design

Date: 2026-12-19 · Status: approved by owner in chat · Supersedes the scope of
`2026-12-18-multilingual-idp-design.md` (its pipeline stays as the product core).

## Intent
A course project (NLP, project-based learning) with a real purpose: help people handle official
documents across Arabic, German and English — e.g. an Arabic speaker in Germany receiving a German
form, or an organisation receiving Arabic documents. The system reads a document (OCR), extracts
key information (named entities + rule-based fields), and answers questions in the user's language
about a document in another language. The owner asked for deep-learning algorithms, real
comparisons, a bigger project, and **only real data** (no synthetic data).

## Deliverables
GitHub branch `AMNLP` (never touch teammates' branches), Kaggle notebooks with results, Gradio
app, documentation, slides, one submission zip. Deadline 2026-12-20.

## Data (all real)
| Use | Arabic | German | English |
|---|---|---|---|
| OCR evaluation | KITAB-Bench real Arabic document pages (`Misraj/KITAB_pdf_to_markdown_reviewed`, Apache-2.0) | XFUND-de forms | SROIE receipts, FUNSD forms |
| NER training/eval | WikiANN `ar` | WikiANN `de` | WikiANN `en` |
| Retrieval + QA | MLQA v1 (all 9 question/context language pairs among ar/de/en) | | |
The synthetic Arabic invoices are removed from the repo.

## Experiments (each a comparison, results as CSV + figures)
1. **OCR**: Tesseract 5 (LSTM) vs EasyOCR (CRNN) vs Qwen2.5-VL-3B (vision-language transformer);
   with/without image preprocessing. Metrics: CER, WER, seconds/page, per language.
2. **NER** (IOB, course ch. 5): CRF with hand-crafted features (course ch. 3) vs BiLSTM-CRF vs
   mBERT vs XLM-RoBERTa-base fine-tuned. Metrics: entity-level precision/recall/F1 (seqeval) per
   language; plus zero-shot cross-lingual transfer (train EN → test AR/DE) for the transformers.
3. **Retrieval** (course ch. 2, 4, 6, 10, 12, 13): TF-IDF, TF-IDF + Arabic stemming/stop words,
   BM25, Word2Vec CBOW and Skip-gram averaged vectors, LaBSE, multilingual-e5-base, BGE-M3.
   Metrics: Recall@1/5/10, MRR@10 for each of the 9 language pairs.
4. **Answer generation**: Qwen2.5-3B vs Qwen2.5-7B (4-bit), closed-book vs RAG (best retriever).
   Metrics: SQuAD-style Exact Match and token F1 with language-aware normalisation.

## Product
Gradio app with tabs: Read (OCR, engine choice) · Extract (NER entities + spaCy-style rule matchers
for dates, amounts, IBAN, e-mail, phone, invoice numbers) · Ask (cross-lingual RAG). Uses the best
models from the experiments (configurable).

## Constraints
- Runs on free Kaggle GPU (T4); every experiment has a `--quick` mode for a fast smoke run.
- Local tests run without GPU or downloads (fakes / tiny fixtures).
- No paid APIs.

## Left to the builder
Sample sizes per experiment (documented in the results), hyper-parameters, plot style.
