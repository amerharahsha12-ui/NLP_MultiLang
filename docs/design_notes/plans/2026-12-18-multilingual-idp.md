# Multilingual Document QA (AR / EN / DE) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upload an Arabic/English/German document image, OCR it, index it, and answer questions about it in any of the three languages through a Gradio demo on Kaggle.

**Architecture:** `idp_core` package of small, independently testable modules (preprocessing → OCR → retrieval → generation → pipeline). Heavy models (Tesseract, e5, Qwen) sit behind small classes that tests replace with fakes, so the test suite runs on a laptop without GPU. A Kaggle notebook clones the repo, installs dependencies and launches the Gradio app.

**Tech Stack:** Python 3.10+, OpenCV, pytesseract + Tesseract (`ara+deu+eng`), langdetect, sentence-transformers (`intfloat/multilingual-e5-base`), faiss-cpu, transformers + bitsandbytes (`Qwen/Qwen2.5-7B-Instruct`, 4-bit), Gradio, pytest.

**Spec:** `docs/superpowers/specs/2026-12-18-multilingual-idp-design.md`

## Global Constraints

- Deadline 2026-12-20; one developer. Keep every task small.
- No paid APIs anywhere in the demo path.
- Must run on a free Kaggle GPU notebook (T4 16 GB); fall back to `Qwen/Qwen2.5-3B-Instruct` if 7B does not fit or is too slow.
- Tests must run without GPU, Tesseract or model downloads (use fakes); tests needing real models are marked `@pytest.mark.slow` and skipped by default.
- Languages supported: Arabic (`ar`), English (`en`), German (`de`).
- Answers come only from retrieved document text, in the language of the question.

## Review Focus

1. Blank or unreadable image (OCR returns empty text) → user sees a clear "no text found" message, nothing indexed, no crash. (Task 5 test)
2. Question asked before any document is uploaded → clear message, no crash. (Task 5 test)
3. Mixed-language document (Arabic + English on one invoice) → text kept intact, language reported as the dominant one. (Task 2 test)
4. Input image arrives as RGB array (Gradio/PIL) or already grayscale → preprocessing works for both. (Task 1 test)
5. `chunk_text` with `overlap >= chunk_size` or empty text → `ValueError` / empty list, never an infinite loop or crash. (Task 1 test)

---

### Task 1: Fix and test existing preprocessing

**Files:**
- Modify: `idp_core/ocr_preprocessing.py`, `idp_core/text_preprocessing.py`
- Create: `tests/test_preprocessing.py`, `pytest.ini` (registers `slow` marker, `addopts = -m "not slow"`)
- Modify: `requirements.txt` (add `pytest`)

**Interfaces:**
- Produces: `preprocess_ocr_image(image: str | np.ndarray | PIL.Image.Image) -> np.ndarray` (2-D uint8); `clean_text(text: str) -> str`; `chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]`

- [ ] **Step 1: Write failing tests**

```python
def test_preprocess_accepts_rgb_array():
    img = np.full((50, 80, 3), 255, np.uint8)
    out = preprocess_ocr_image(img)
    assert out.ndim == 2 and out.shape == (50, 80)

def test_preprocess_accepts_grayscale_array():
    out = preprocess_ocr_image(np.full((50, 80), 255, np.uint8))
    assert out.ndim == 2

def test_preprocess_accepts_pil_image():
    assert preprocess_ocr_image(Image.new("RGB", (80, 50), "white")).ndim == 2

def test_clean_text_keeps_three_languages():
    assert clean_text("مرحبا  Hello  Grüße ★") == "مرحبا Hello Grüße"

def test_chunk_text_overlap():
    chunks = chunk_text(" ".join(str(i) for i in range(10)), chunk_size=4, overlap=1)
    assert chunks[0] == "0 1 2 3" and chunks[1] == "3 4 5 6"

def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=3, overlap=3)

def test_chunk_text_empty():
    assert chunk_text("") == []
```

- [ ] **Step 2: Run `pytest tests/test_preprocessing.py -v`** — Expected: grayscale/PIL/overlap tests FAIL.
- [ ] **Step 3: Implement fixes** — PIL → `np.array`, then 3-channel arrays from non-path input converted with `COLOR_RGB2GRAY` (paths via `cv2.imread` stay BGR), 2-D arrays used as is; `chunk_text` raises `ValueError` when `overlap >= chunk_size` or `chunk_size <= 0`, and drops a final chunk fully contained in the previous one.
- [ ] **Step 4: Run tests** — Expected: all PASS.
- [ ] **Step 5: Commit** `fix: robust image input and chunking guards`

### Task 2: OCR and language detection

**Files:**
- Create: `idp_core/ocr.py`, `tests/test_ocr.py`
- Modify: `requirements.txt` (add `pytesseract`, `langdetect`)

**Interfaces:**
- Consumes: `preprocess_ocr_image`
- Produces: `class TesseractOCR: __init__(self, langs: str = "ara+deu+eng"); extract_text(self, image) -> str`; `detect_language(text: str) -> str` returning `"ar" | "en" | "de" | "unknown"`

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("text,lang", [
    ("هذه فاتورة رسمية صادرة عن وزارة المالية بتاريخ اليوم", "ar"),
    ("This invoice was issued by the ministry of finance today", "en"),
    ("Diese Rechnung wurde heute vom Finanzministerium ausgestellt", "de"),
])
def test_detect_language(text, lang):
    assert detect_language(text) == lang

def test_detect_language_empty():
    assert detect_language("  ") == "unknown"

def test_detect_language_mixed_dominant_arabic():
    assert detect_language("فاتورة رقم ١٢٣ للسيد أحمد عن خدمات الصيانة الشهرية Invoice") == "ar"

@pytest.mark.slow
def test_tesseract_reads_rendered_english():
    # render "INVOICE 2024" with PIL ImageDraw at large font, then:
    assert "INVOICE" in TesseractOCR().extract_text(img).upper()
```

- [ ] **Step 2: Run `pytest tests/test_ocr.py -v`** — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** — `detect_language`: `langdetect` with `DetectorFactory.seed = 0`, map anything outside {ar,en,de} or exceptions to `"unknown"`. `extract_text`: preprocess then `pytesseract.image_to_string(img, lang=self.langs, config="--psm 3")`, return stripped text.
- [ ] **Step 4: Run tests** — Expected: PASS (slow test skipped).
- [ ] **Step 5: Commit** `feat: tesseract OCR and language detection`

### Task 3: Multilingual retrieval

**Files:**
- Create: `idp_core/retrieval.py`, `tests/test_retrieval.py`
- Modify: `requirements.txt` (add `sentence-transformers`, `faiss-cpu`)

**Interfaces:**
- Consumes: `chunk_text`, `clean_text`
- Produces: `class E5Embedder: __init__(self, model_name="intfloat/multilingual-e5-base"); embed_passages(self, texts: list[str]) -> np.ndarray; embed_query(self, text: str) -> np.ndarray` (L2-normalised float32, prefixes `passage: ` / `query: `); `class Retriever: __init__(self, embedder); add_document(self, doc_id: str, text: str) -> int` (number of chunks); `search(self, query: str, k: int = 3) -> list[dict]` with keys `text, doc_id, score`; `is_empty` property.

- [ ] **Step 1: Write failing tests** using a `FakeEmbedder` (bag-of-words hashing into 64 dims, normalised):

```python
def test_search_returns_relevant_chunk():
    r = Retriever(FakeEmbedder())
    r.add_document("d1", "total amount 500 euro " + "filler " * 300 + "delivery address berlin")
    hits = r.search("delivery address", k=1)
    assert "berlin" in hits[0]["text"] and hits[0]["doc_id"] == "d1"

def test_empty_retriever():
    r = Retriever(FakeEmbedder())
    assert r.is_empty and r.search("anything") == []

def test_add_empty_document_adds_nothing():
    assert Retriever(FakeEmbedder()).add_document("d", "   ") == 0

@pytest.mark.slow
def test_e5_cross_lingual():
    # Arabic query "ما هو المبلغ الإجمالي" ranks German "Gesamtbetrag: 500 EUR" above "Lieferadresse: Berlin"
```

- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement** — `faiss.IndexFlatIP`, created lazily on first add; chunk size 120 words, overlap 20; keep a parallel list of chunk metadata.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat: multilingual e5 + FAISS retriever`

### Task 4: LLM answer generation

**Files:**
- Create: `idp_core/generation.py`, `tests/test_generation.py`
- Modify: `requirements.txt` (add `transformers`, `accelerate`, `bitsandbytes`, `torch`)

**Interfaces:**
- Produces: `build_messages(question: str, chunks: list[dict]) -> list[dict]` (chat messages, `role`/`content`); `class QwenGenerator: __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct", load_in_4bit=True); generate(self, messages: list[dict], max_new_tokens: int = 256) -> str`

- [ ] **Step 1: Write failing tests**

```python
def test_messages_contain_context_and_question():
    msgs = build_messages("ما هو المبلغ؟", [{"text": "Gesamtbetrag 500 EUR", "doc_id": "d1", "score": 0.9}])
    assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
    assert "Gesamtbetrag 500 EUR" in msgs[-1]["content"] and "ما هو المبلغ؟" in msgs[-1]["content"]

def test_system_prompt_rules():
    sys = build_messages("q", [])[0]["content"].lower()
    assert "only" in sys and "same language as the question" in sys
```

- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement** — system prompt (English): answer only from the context, reply in the same language as the question, say you cannot find it if the context lacks the answer. Context chunks numbered `[1]`, `[2]`… `QwenGenerator` uses `apply_chat_template(..., add_generation_prompt=True)`, `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)`, greedy decoding, returns only new tokens decoded.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Commit** `feat: grounded multilingual prompt and Qwen generator`

### Task 5: End-to-end pipeline

**Files:**
- Create: `idp_core/pipeline.py`, `tests/test_pipeline.py`
- Modify: `main.py` (CLI: `python main.py IMAGE "question"` using real components)

**Interfaces:**
- Consumes: `TesseractOCR.extract_text`, `detect_language`, `Retriever`, `build_messages`, `QwenGenerator.generate`
- Produces: `class DocumentQA: __init__(self, ocr, retriever, generator); ingest(self, image, doc_id: str) -> dict` keys `text, language, n_chunks, message`; `ask(self, question: str, k: int = 3) -> dict` keys `answer, sources` (list of chunk dicts)

- [ ] **Step 1: Write failing tests** with fake OCR (returns fixed text), `FakeEmbedder`, fake generator (echoes number of context chunks):

```python
def test_ingest_then_ask():
    qa = make_qa(ocr_text="Gesamtbetrag 500 EUR Lieferadresse Berlin")
    info = qa.ingest(img, "doc1")
    assert info["language"] == "de" and info["n_chunks"] >= 1
    res = qa.ask("Gesamtbetrag?")
    assert res["answer"] and res["sources"][0]["doc_id"] == "doc1"

def test_blank_image_not_indexed():
    qa = make_qa(ocr_text="")
    info = qa.ingest(img, "blank")
    assert info["n_chunks"] == 0 and "no text" in info["message"].lower()

def test_ask_before_ingest():
    res = make_qa(ocr_text="x").ask("anything?")
    assert res["sources"] == [] and "upload" in res["answer"].lower()
```

- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement** — `ask` short-circuits with an "upload a document first" message when `retriever.is_empty`, without calling the generator.
- [ ] **Step 4: Run `pytest -v`** — Expected: all PASS.
- [ ] **Step 5: Commit** `feat: DocumentQA pipeline and CLI`

### Task 6: Gradio demo, sample data and Kaggle notebook

**Files:**
- Create: `app.py`, `scripts/get_samples.py`, `samples/README.md`, `notebooks/kaggle_demo.ipynb`, `tests/test_app.py`
- Modify: `requirements.txt` (add `gradio`, `datasets`)

**Interfaces:**
- Consumes: `DocumentQA`
- Produces: `build_demo(qa: DocumentQA) -> gr.Blocks`; `python app.py` launches with real models and `share=True`

- [ ] **Step 1: Write failing test** — `build_demo(fake_qa)` returns a `gr.Blocks` without launching.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement `app.py`** — left column: image upload + "Process" button, outputs extracted text (`rtl=True` when language is `ar`) and detected language; right column: question box, answer, sources. Example questions in AR/EN/DE.
- [ ] **Step 4: Implement `scripts/get_samples.py`** — saves ~3 images per language into `samples/{en,de,ar}/`: EN from SROIE, DE from XFUND-de (via `datasets`, sources noted in `samples/README.md` with licences); AR: a few public official Arabic documents/invoices, with source links in `samples/README.md`.
- [ ] **Step 5: Build `notebooks/kaggle_demo.ipynb`** — cells: apt-install `tesseract-ocr tesseract-ocr-ara tesseract-ocr-deu`; clone repo; `pip install -r requirements.txt`; run `pytest`; run one sample per language through `DocumentQA`; launch demo.
- [ ] **Step 6: Verify on Kaggle (GPU on, internet on)** — Expected: tests pass, each sample language returns a sensible answer to one question in another language, Gradio public link opens. If 7B OOMs or takes >30 s per answer, switch to 3B.
- [ ] **Step 7: Commit** `feat: Gradio demo, samples and Kaggle notebook`

### Task 7: Documentation, slides and submission zip

**Files:**
- Create: `README.md`, `docs/documentation.md` (+ exported PDF/DOCX), `slides/presentation.pptx`, `scripts/make_submission.ps1`

- [ ] **Step 1: README** — what it does, architecture diagram (text), quick start on Kaggle and locally, repo layout.
- [ ] **Step 2: Documentation** — problem, related datasets and why chosen, system architecture per stage (OCR, preprocessing, chunking, embeddings, FAISS, LLM prompt), example results per language with screenshots, limitations, future work, references.
- [ ] **Step 3: Slides (~10–12)** — title, problem, objectives, architecture, each stage, data, demo screenshots, results, limitations, conclusion.
- [ ] **Step 4: Submission script** — zips slides + documentation + a `github_link.txt` into `submission.zip`.
- [ ] **Step 5: Commit** `docs: documentation, slides and submission packaging`; push only with the owner's go-ahead.
