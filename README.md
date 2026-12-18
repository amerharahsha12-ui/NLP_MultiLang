# Multilingual Document QA — العربية · English · Deutsch

Course project (NLP, project-based learning). The system reads scanned official documents —
invoices, receipts, government and university forms — written in **Arabic, English or German**,
and answers questions about them in **any** of the three languages (e.g. ask in Arabic about a
German form).

## Pipeline

```
document image
   │  OpenCV: grayscale → denoise → CLAHE contrast           idp_core/ocr_preprocessing.py
   ▼
OCR: Tesseract (ara+deu+eng) + language detection           idp_core/ocr.py
   ▼
clean text → word chunks (120 words, 20 overlap)            idp_core/text_preprocessing.py
   ▼
multilingual-e5-base embeddings → FAISS inner-product index idp_core/retrieval.py
   ▼
top-k chunks + question → Qwen2.5-7B-Instruct (4-bit)       idp_core/generation.py
   ▼
answer in the question's language + source chunks           idp_core/pipeline.py, app.py
```

## Run on Kaggle (recommended)

1. Create a notebook from `notebooks/kaggle_demo.ipynb` (File → Import Notebook).
2. Settings: **Accelerator: GPU T4 x2**, **Internet: On**.
3. Run All. The last cell prints a public `gradio.live` link to the demo.

Use `Qwen/Qwen2.5-3B-Instruct` (set `LLM` in cell 5) if the GPU runs out of memory.

## Run locally

```bash
pip install -r requirements.txt          # plus Tesseract with Arabic + German language data
python -m pytest -q                      # fast tests, no models needed
python main.py samples/de/de_01.jpg "ما هو اسم مقدم الطلب؟"
python app.py                            # Gradio demo
```

## Data

Sample documents per language are in `samples/` (sources and licences in
[samples/README.md](samples/README.md)): SROIE receipts (EN), XFUND forms (DE), synthetic Arabic
tax invoices (AR). Re-download with `python scripts/get_samples.py`, and measure OCR quality with
`python scripts/evaluate_ocr.py`.

## Repository layout

| Path | Purpose |
|---|---|
| `idp_core/` | Pipeline modules (preprocessing, OCR, retrieval, generation, pipeline, evaluation) |
| `app.py` | Gradio web demo |
| `main.py` | Command-line demo |
| `notebooks/kaggle_demo.ipynb` | End-to-end Kaggle notebook |
| `scripts/` | Sample download and OCR evaluation |
| `tests/` | Unit tests (`pytest`); `-m slow` runs tests that need real models |
| `docs/` | Design, plan and project documentation |
