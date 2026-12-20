import os

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

R = "results"
OUT = "docs/DocBridge_Documentation.docx"
NAVY = RGBColor(0x1B, 0x2A, 0x41)
GREY = RGBColor(0x55, 0x5F, 0x6D)
REPO = "https://github.com/amerharahsha12-ui/NLP_MultiLang/tree/AMNLP"
LANG = {"ar": "Arabic", "de": "German", "en": "English"}

ocr = pd.read_csv(f"{R}/ocr/ocr_summary.csv")
ocr_docs = pd.read_csv(f"{R}/ocr/ocr_per_document.csv")
ner = pd.read_csv(f"{R}/ner/ner_results.csv")
ret = pd.read_csv(f"{R}/retrieval/retrieval_results.csv")
qa = pd.read_csv(f"{R}/qa/qa_results.csv")
import glob as _glob
N_TESTS = sum(open(f, encoding="utf-8").read().count("\ndef test_") for f in _glob.glob("tests/test_*.py"))
QN = int(qa.n.max())
OCR_N = int(ocr_docs.groupby("lang").doc.nunique().max())


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.3))
sec.top_margin = sec.bottom_margin = Cm(2.2)

st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].font.size = Pt(11)
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.12
for name, size, before, after in [("Title", 26, 0, 6), ("Heading 1", 16, 18, 6),
                                  ("Heading 2", 13, 12, 4), ("Heading 3", 11.5, 10, 3)]:
    s = st[name]
    s.font.name, s.font.size, s.font.bold, s.font.color.rgb = "Calibri", Pt(size), True, NAVY
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
    s.paragraph_format.keep_with_next = True
    rpr = s.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), "Calibri")

H = {1: 0, 2: 0, 3: 0}


def heading(text, level=1):
    H[level] += 1
    for deeper in range(level + 1, 4):
        H[deeper] = 0
    num = ".".join(str(H[i]) for i in range(1, level + 1))
    return doc.add_heading(f"{num}  {text}", level)


def para(text="", bold_lead=None, italic=False, size=None, align=None, color=None):
    p = doc.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    if align:
        p.alignment = align
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


FIG = [0]
TAB = [0]


def figure(path, caption, width=15.5):
    if not os.path.exists(path):
        para(f"[missing figure: {path}]", italic=True, color=GREY)
        return
    doc.add_picture(path, width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    FIG[0] += 1
    para(f"Figure {FIG[0]}. {caption}", italic=True, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER, color=GREY)


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(header, rows, caption, widths=None, bold_best=None):
    TAB[0] += 1
    para(f"Table {TAB[0]}. {caption}", italic=True, size=9.5, color=GREY)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        c.text = ""
        r = c.paragraphs[0].add_run(str(h))
        r.bold, r.font.size, r.font.color.rgb = True, Pt(9.5), RGBColor(0xFF, 0xFF, 0xFF)
        shade(c, "1B2A41")
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            c = t.rows[i].cells[j]
            c.text = ""
            r = c.paragraphs[0].add_run(str(v))
            r.font.size = Pt(9.5)
            if bold_best and (i - 1, j) in bold_best:
                r.bold = True
            if i % 2 == 0:
                shade(c, "EEF2F7")
    if widths:
        for row in t.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Cm(w)
    doc.add_paragraph()
    return t


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


ret_m = ret.groupby(["retriever", "cross_lingual"])[["recall@1", "recall@5", "mrr@10"]].mean()
best_ret = ret_m.xs(True, level="cross_lingual")["mrr@10"].idxmax()
qa_m = qa.groupby(["model", "mode"])["f1"].mean()
qa_mc = qa.groupby(["model", "mode", "cross_lingual"])["f1"].mean()
big, small = "Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct"
hit = qa[qa["mode"] == "rag"]["retrieval_hit"].mean()
ner_multi = ner[ner.train_lang == "ar+de+en"]
ner_avg = ner_multi.groupby("model")["f1"].mean()
best_ner = ner_avg.idxmax()
zs = ner[ner.train_lang.str.contains("zero")]
ocr_valid = ocr[ocr.cer < 0.999]
ocr_failed = ocr[ocr.cer >= 0.999]

for _ in range(5):
    doc.add_paragraph()
t = doc.add_paragraph(style="Title")
t.add_run("DocBridge")
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
para("Cross-lingual Understanding of Official Documents\nin Arabic, German and English — reading, extracting and answering questions",
     size=14, align=WD_ALIGN_PARAGRAPH.CENTER, color=GREY)
doc.add_paragraph()
author = para("", bold_lead="Amer Harahsheh · Ahmed Alsaqer · Wesam Alkazaleh · Ibrahim Khalaf · Baker Mamon",
              align=WD_ALIGN_PARAGRAPH.CENTER)
author.runs[0].font.size = Pt(12.5)
para("Project documentation · Natural Language Processing (project-based learning)",
     size=11.5, align=WD_ALIGN_PARAGRAPH.CENTER)
para("OCR · Named-entity recognition · Retrieval-augmented generation · Large language models",
     size=11, align=WD_ALIGN_PARAGRAPH.CENTER, color=GREY)
for _ in range(6):
    doc.add_paragraph()
para("Code: ", size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER).add_run(REPO).font.size = Pt(10.5)
para("All experiments were run on Kaggle (NVIDIA T4 GPUs) on real, public datasets.",
     size=10, align=WD_ALIGN_PARAGRAPH.CENTER, color=GREY)
page_break()

doc.add_heading("Abstract", 1)
para(
    "People and offices increasingly handle official documents written in a language they do not read well — "
    "an Arabic speaker in Germany receiving a German form, or an administration receiving Arabic letters. "
    "We built DocBridge, a system that reads a scanned document (OCR), extracts its key information (people, "
    "organisations, places, dates, amounts, IBANs, phone numbers) and answers questions about it in the "
    "user's own language, even when the document is written in another of the three languages. "
    "Every component was selected by a controlled comparison of classical machine-learning methods and "
    "deep-learning models on real, public benchmarks, with no synthetic data: three OCR engines (four configurations) on "
    "KITAB-Bench, XFUND and SROIE; four NER models on WikiANN; nine retrievers on MLQA across nine language pairs; and two "
    "LLM sizes under three conditions on MLQA."
)
para(
    f"Deep models won wherever languages differ. For cross-lingual retrieval, lexical methods (TF-IDF, BM25) fell "
    f"to an MRR@10 of about {f2(ret_m.loc[('BM25', True), 'mrr@10'])}, while {best_ret} kept "
    f"{f2(ret_m.loc[(best_ret, True), 'mrr@10'])}. For NER, transformers reached an average F1 of up to "
    f"{f2(ner_avg.max())} versus {f2(ner_avg['CRF'])} for a CRF, and training on all three languages was "
    f"essential: an English-only model dropped to F1 {f2(zs[zs.test_lang == 'ar'].f1.min())}–"
    f"{f2(zs[zs.test_lang == 'ar'].f1.max())} on Arabic. Retrieval-augmented generation raised the answer F1 of "
    f"{big} from {f2(qa_m[(big, 'closed-book')])} (closed-book) to {f2(qa_m[(big, 'rag')])}."
)
page_break()

doc.add_heading("Contents", 1)
for line in ["1  Introduction", "2  Course concepts used", "3  Data", "4  System architecture",
             "5  Experiment 1 — OCR", "6  Experiment 2 — Named-entity recognition",
             "7  Experiment 3 — Cross-lingual retrieval", "8  Experiment 4 — Answer generation (RAG + LLM)",
             "9  The application", "10  Discussion and limitations", "11  Conclusion and future work",
             "12  Reproducibility", "References"]:
    para(line)
page_break()

heading("Introduction", 1)
heading("Problem", 2)
para(
    "Official documents — invoices, application forms, ministry letters, certificates — carry information that "
    "people must act on: dates, amounts, names, reference numbers. When the reader does not speak the document's "
    "language, three problems stack up: the document is an image rather than text, the important fields are "
    "buried in it, and the reader cannot ask about it in their own language. Arabic adds its own difficulties: "
    "right-to-left script, connected letter forms, optional diacritics and rich morphology."
)
heading("Goal", 2)
para("Build an end-to-end system for Arabic, German and English that:")
bullets([("Reads ", "a scanned or photographed document (OCR) and detects its language;"),
         ("Extracts ", "its key information — named entities (people, organisations, places) and structured "
                       "fields (dates, amounts, IBAN, e-mail, phone, document numbers);"),
         ("Answers ", "free-form questions about it in the user's language, grounded in the document "
                      "(retrieval-augmented generation), including across languages.")])
heading("Approach and contributions", 2)
bullets([
    "A working application (Gradio) with three tabs — Read, Extract, Ask — running on a free Kaggle GPU.",
    "Four controlled experiments, one per pipeline stage, each comparing classical ML against deep learning "
    "on real public data, which justify every design choice in the application.",
    "A cross-lingual evaluation over all nine question-language × document-language pairs.",
    f"A tested, reproducible code base: {N_TESTS} unit tests, one Kaggle notebook per experiment, results stored as "
    "CSV files and figures in the repository.",
])

heading("Team and roles", 2)
para("Each member owned one stage of the pipeline — its code, its experiment and its tests — and worked on their "
     "own GitHub branch; the branches were merged into AMNLP.")
table(["Member", "Role", "Main files", "Branch"], [
    ["Amer Harahsheh", "Team lead · answers (RAG + LLM)",
     "app.py, idp_core/pipeline.py, idp_core/generation.py, experiments/qa.py (Exp. 4), documentation, slides, website",
     "AMNLP"],
    ["Ibrahim Khalaf", "OCR", "idp_core/ocr.py, idp_core/ocr_preprocessing.py, experiments/ocr_bench.py (Exp. 1)",
     "Ibrahim"],
    ["Wesam Alkazaleh", "Text preprocessing · rule-based extraction",
     "idp_core/text_preprocessing.py, idp_core/extraction.py, idp_core/evaluation.py, sample documents",
     "feature/wesam-preprocessing"],
    ["Ahmed Alsaqer", "Named-entity recognition", "experiments/ner.py (Exp. 2): CRF, BiLSTM-CRF, mBERT, XLM-RoBERTa",
     "feature/ahmed-ner"],
    ["Baker Mamon", "Retrieval · data and metrics",
     "idp_core/retrieval.py, experiments/retrieval.py (Exp. 3), experiments/data.py, experiments/metrics.py",
     "feature/baker-retrieval"],
], "Team members and their parts of the project.", widths=[3.0, 3.4, 7.0, 3.0])

heading("Course concepts used", 1)
para("The project applies the course material at every stage:")
table(["Course topic", "Where it is used"], [
    ["Tokenization, normalization", "Arabic normalization (diacritics, tatweel, alef forms, Arabic-Indic digits) "
                                    "in metrics and retrieval; sub-word tokenization in transformers"],
    ["Stop words, stemming", "Arabic ISRI stemmer and NLTK stop-word lists for TF-IDF / BM25 (Exp. 3)"],
    ["Bag of words, TF-IDF, BM25", "Lexical retrieval baselines (Exp. 3)"],
    ["Word2Vec (CBOW, Skip-gram)", "Averaged word-vector retrieval trained on the corpus (Exp. 3)"],
    ["Text similarity", "Cosine similarity over TF-IDF, Word2Vec and transformer embeddings (Exp. 3, app)"],
    ["POS-style word features", "Hand-crafted CRF features: shape, prefixes/suffixes, capitalization (Exp. 2)"],
    ["NER, IOB tagging", "PER / ORG / LOC tagging with CRF, BiLSTM-CRF and transformers (Exp. 2, app)"],
    ["Rule-based matchers", "Regular-expression matchers for dates, amounts, IBAN, phone, e-mail (app)"],
    ["Neural networks, RNN / LSTM", "BiLSTM-CRF with character CNN (Exp. 2); LSTM and CRNN OCR (Exp. 1)"],
    ["Transformers, contextual embeddings", "mBERT, XLM-RoBERTa, LaBSE, multilingual-e5, BGE-M3, Qwen2.5"],
    ["Language models, RAG", "Qwen2.5-Instruct with and without retrieved context (Exp. 4, app)"],
], "Course concepts and where they appear in DocBridge.", widths=[5, 11.4])

heading("Data", 1)
para("All data are real and publicly available; nothing was generated or synthesised. Sample documents used in "
     "the application (samples/) are taken from the same datasets, with their ground-truth transcriptions.")
table(["Dataset", "Language(s)", "Content", "Used for", "Reference"], [
    ["KITAB-Bench (reviewed PDF→Markdown)", "Arabic", "Pages of Arabic official / academic documents with "
                                                     "human-reviewed transcriptions", "OCR (Exp. 1)", "Heakl et al., 2025"],
    ["XFUND", "German", "Scanned German forms with word-level annotations", "OCR (Exp. 1)", "Xu et al., 2022"],
    ["SROIE", "English", "Scanned shop receipts with transcriptions", "OCR (Exp. 1)", "Huang et al., 2019"],
    ["WikiANN", "AR, DE, EN", "Wikipedia sentences tagged PER / ORG / LOC (IOB)", "NER (Exp. 2), app model",
     "Pan et al., 2017"],
    ["MLQA", "AR, DE, EN", "Human-written questions over Wikipedia paragraphs, parallel across languages",
     "Retrieval (Exp. 3), QA (Exp. 4)", "Lewis et al., 2020"],
], "Datasets.", widths=[3.6, 2.0, 5.0, 3.0, 2.8])
pairs = ret[["q_lang", "c_lang", "n_docs"]].drop_duplicates()
para(f"Sizes. OCR: {ocr_docs.doc.nunique() // 1} pages ({ocr_docs.groupby('lang').doc.nunique().iloc[0]} per "
     f"language). NER: up to 20,000 training and 3,000 test sentences per language. Retrieval: 1,000 questions per "
     f"language pair, searched against the full MLQA context set of that language "
     f"({pairs.n_docs.min():,}–{pairs.n_docs.max():,} paragraphs). QA: {QN} questions per pair, 9 pairs, 2 models, 3 "
     f"conditions ({int(qa.n.sum()):,} generated answers).")

heading("System architecture", 1)
figure("docs/figures/architecture.png", "DocBridge pipeline and the Gradio application.", width=16.4)
bullets([
    ("OCR. ", "The original image is read by Tesseract 5 (LSTM) with the Arabic, German and English models "
              "loaded together. An optional OpenCV clean-up (grayscale, 2× upscaling of small scans, non-local "
              "means denoising, CLAHE contrast) exists, but it is switched off because Experiment 1 showed that it "
              "hurts German scans and barely changes Arabic."),
    ("Language identification. ", "A document is Arabic when at least half of its letters are Arabic; otherwise "
                                  "langdetect decides between German and English."),
    ("Extraction. ", "An XLM-RoBERTa token classifier fine-tuned on WikiANN (AR + DE + EN) tags people, "
                     "organisations and places; regular-expression matchers find dates (numeric, ISO, month names "
                     "in three languages), amounts with currencies, IBANs, e-mails, labelled phone numbers and "
                     "document numbers."),
    ("Retrieval. ", "The text is split into 120-word chunks with 20 words of overlap (only whitespace is "
                    "normalized, so dates and codes stay intact), embedded with multilingual-e5-base and indexed "
                    "with FAISS. Each new document replaces the previous index."),
    ("Generation. ", "The top chunks and the question are given to Qwen2.5-7B-Instruct (4-bit NF4). The system "
                     "prompt requires answering only from the context, and the answer language is set from the "
                     "question's language. When the document is in another language, the prompt also asks the model "
                     "to translate the document's words and keep only names, numbers, dates and codes as written."),
])

heading("Experiment 1 — OCR", 1)
heading("Setup", 2)
para("Research question: which OCR engine reads real Arabic, German and English documents best, and at what "
     "cost? Each engine reads the same pages; output is compared with the human transcription after Unicode "
     "and Arabic normalization.")
bullets([("Tesseract 5 (LSTM). ", "Line-level LSTM recognizer; with and without our OpenCV preprocessing."),
         ("EasyOCR (CRNN). ", "CRAFT text detector + CNN-BiLSTM-CTC recognizer."),
         ("Qwen2.5-VL-3B-Instruct. ", "A vision-language transformer prompted to transcribe the page.")])
para("Metrics: character error rate (CER) and word error rate (WER), both Levenshtein-based (lower is better), "
     "and seconds per page on a T4 GPU.")
heading("Results", 2)
piv = ocr.pivot(index="engine", columns="lang", values="cer")
sec_piv = ocr.pivot(index="engine", columns="lang", values="seconds")
best_cells = set()
engines = list(piv.index)
for j, l in enumerate(["ar", "de", "en"]):
    valid = piv[l][piv[l] < 0.999]
    best_cells.add((engines.index(valid.idxmin()), 1 + j))
ok_sec = ocr_valid.groupby("engine").seconds.mean()
table(["Engine", "CER Arabic", "CER German", "CER English", "s / page (mean)"],
      [[e, *[f3(piv.loc[e, l]) if piv.loc[e, l] < 0.999 else "failed" for l in ["ar", "de", "en"]],
        f"{ok_sec[e]:.1f}"] for e in engines],
      "OCR character error rate per language (best per column in bold; seconds averaged over successful runs).", widths=[6, 2.6, 2.6, 2.6, 2.6],
      bold_best=best_cells)
figure(f"{R}/ocr/ocr_cer.png", "Character error rate by engine and language (lower is better).")
figure(f"{R}/ocr/ocr_seconds.png", "Seconds per page by engine and language.")
heading("Analysis", 2)
obs = []
for l in ["ar", "de", "en"]:
    v = ocr_valid[ocr_valid.lang == l].sort_values("cer")
    if len(v):
        obs.append(f"{LANG[l]}: best {v.iloc[0].engine} (CER {f3(v.iloc[0].cer)})")
para("Best engine per language — " + "; ".join(obs) + ".")
fast = ok_sec.sort_values()
sec_en = ocr[ocr.lang == "en"].set_index("engine").seconds
para(f"Speed differs strongly. On the English pages, where every engine ran, {fast.index[0]} needs "
     f"{sec_en[fast.index[0]]:.1f} s per page and {fast.index[-1]} {sec_en[fast.index[-1]]:.1f} s, about "
     f"{int(sec_en[fast.index[-1]] / sec_en[fast.index[0]])}× slower. The application "
     f"uses Tesseract because it is fast, runs without a GPU and reads all three scripts in one pass; on Arabic, "
     f"EasyOCR is more accurate, which shows where a slower deep model would buy accuracy.")
tp = ocr.set_index(["engine", "lang"]).cer
para(f"Preprocessing did not pay off. On the German XFUND scans it raised Tesseract's CER from "
     f"{f3(tp[('Tesseract (LSTM)', 'de')])} to {f3(tp[('Tesseract (LSTM) + preprocessing', 'de')])}; on Arabic it "
     f"changed CER only from {f3(tp[('Tesseract (LSTM)', 'ar')])} to {f3(tp[('Tesseract (LSTM) + preprocessing', 'ar')])} "
     f"and on English from {f3(tp[('Tesseract (LSTM)', 'en')])} to {f3(tp[('Tesseract (LSTM) + preprocessing', 'en')])}, "
     f"while doubling the time per page. Denoising and upscaling can erase thin strokes on scans that are already "
     f"clean. The application therefore reads the original image.")
para("English CER is high for every engine because SROIE receipts are short, dense and multi-column; the reference "
     "lists words in annotation order, so a correct transcription in a different reading order is still penalized.")
if len(ocr_failed):
    failed_eng = sorted(set(ocr_failed.engine))
    failed_langs = " and ".join(LANG[l] for l in ocr_failed.lang)
    para(f"Note: {', '.join(failed_eng)} failed on every {failed_langs} page (GPU out of memory in fp32 on a 16 GB "
         f"T4). These cells are marked 'failed' and excluded from the comparison and the timing.",
         italic=True, color=GREY)

heading("Experiment 2 — Named-entity recognition", 1)
heading("Setup", 2)
para("Research question: how much do deep and multilingual models improve entity extraction over a classical "
     "sequence model, and does a model trained on English transfer to Arabic and German?")
bullets([
    ("CRF. ", "Linear-chain conditional random field (sklearn-crfsuite) with hand-crafted features: lower-cased "
              "word, prefixes and suffixes, shape, capitalization, digits, and the neighbouring words."),
    ("BiLSTM-CRF. ", "Our own PyTorch model: word embeddings + character CNN, a bidirectional LSTM and a CRF "
                     "output layer, trained for 8 epochs."),
    ("mBERT and XLM-RoBERTa-base. ", "Pre-trained multilingual transformers fine-tuned for token classification; "
                                     "only the first sub-token of each word is labelled."),
    ("Zero-shot transfer. ", "The two transformers were also trained on English only and tested on all three "
                             "languages."),
])
para("Data: WikiANN, IOB tags for PER, ORG and LOC. Metric: entity-level precision, recall and F1 (seqeval) on "
     "the WikiANN test split of each language.")
heading("Results", 2)
order = ["CRF", "BiLSTM-CRF", "mBERT", "XLM-RoBERTa-base"]
rows, best = [], set()
pv = ner_multi.pivot(index="model", columns="test_lang", values="f1").loc[order]
for i, m in enumerate(order):
    rows.append([m, *[f3(pv.loc[m, l]) for l in ["ar", "de", "en"]], f3(pv.loc[m].mean()),
                 f"{ner_multi[ner_multi.model == m].train_seconds.iloc[0] / 60:.0f}"])
for j, l in enumerate(["ar", "de", "en"]):
    best.add((order.index(pv[l].idxmax()), 1 + j))
best.add((order.index(pv.mean(axis=1).idxmax()), 4))
table(["Model (trained on AR+DE+EN)", "F1 Arabic", "F1 German", "F1 English", "F1 mean", "train min"], rows,
      "Entity-level F1 on WikiANN test sets.", widths=[5.4, 2.1, 2.1, 2.1, 2.1, 2.1], bold_best=best)
figure(f"{R}/ner/ner_f1.png", "NER F1 by model and language (all models trained on Arabic + German + English).")
zrows = []
for m in ["mBERT", "XLM-RoBERTa-base"]:
    for tl in ["ar+de+en", "en (zero-shot)"]:
        s = ner[(ner.model == m) & (ner.train_lang == tl)].set_index("test_lang").f1
        zrows.append([m, tl, *[f3(s[l]) for l in ["ar", "de", "en"]]])
table(["Model", "Training data", "F1 Arabic", "F1 German", "F1 English"], zrows,
      "Multilingual training versus English-only (zero-shot) transfer.", widths=[4.4, 3.4, 2.6, 2.6, 2.6])
figure(f"{R}/ner/ner_zero_shot.png", "Cross-lingual transfer: multilingual training vs English-only.")
heading("Analysis", 2)
para(f"Each step towards deeper, pre-trained models helps. The CRF reaches a mean F1 of {f3(ner_avg['CRF'])}; "
     f"the BiLSTM-CRF {f3(ner_avg['BiLSTM-CRF'])}, mostly by improving English and German; the transformers "
     f"{f3(ner_avg['mBERT'])} (mBERT) and {f3(ner_avg['XLM-RoBERTa-base'])} (XLM-RoBERTa). The gain comes from "
     f"pre-training: the transformers already know the words and contexts from large multilingual corpora.")
zsa = zs[zs.test_lang == "ar"].set_index("model").f1
mla = ner_multi[ner_multi.test_lang == "ar"].set_index("model").f1
para(f"Multilingual training is essential for Arabic. Trained on English only, Arabic F1 falls to "
     f"{f3(zsa['mBERT'])} (mBERT) and {f3(zsa['XLM-RoBERTa-base'])} (XLM-RoBERTa), against {f3(mla['mBERT'])} and "
     f"{f3(mla['XLM-RoBERTa-base'])} with Arabic in the training data. German, which shares the Latin script and "
     f"much vocabulary with English, loses far less. This is why the application's NER model is trained on all "
     f"three languages.")
para(f"The application uses XLM-RoBERTa rather than mBERT. mBERT's mean F1 is higher by only "
     f"{f3(ner_multi[ner_multi.model == 'mBERT'].f1.mean() - ner_multi[ner_multi.model == 'XLM-RoBERTa-base'].f1.mean())}, "
     f"while XLM-RoBERTa transfers clearly better to Arabic when Arabic labels are missing ({f3(zsa['XLM-RoBERTa-base'])} "
     f"against {f3(zsa['mBERT'])} zero-shot). Real documents often contain names and terms that WikiANN never shows, "
     f"so the more robust model was preferred over the small in-domain gain.")

heading("Experiment 3 — Cross-lingual retrieval", 1)
heading("Setup", 2)
para("Research question: given a question in one language, which method finds the paragraph that contains the "
     "answer when the documents may be in another language? This is the first half of RAG: if retrieval fails, "
     "the LLM cannot answer correctly.")
para("For each of the nine (question language, document language) pairs of MLQA, 1,000 questions are searched "
     "against all paragraphs of the document language; the paragraph that holds the gold answer is the target.")
table(["Family", "Methods"], [
    ["Lexical (classical IR)", "TF-IDF; TF-IDF + Arabic ISRI stemming + stop words; BM25; BM25 + Arabic stemming"],
    ["Static word embeddings", "Word2Vec CBOW and Skip-gram trained on the corpus, averaged per text"],
    ["Transformer sentence encoders", "LaBSE; multilingual-e5-base (used in the app); BGE-M3"],
], "Retrieval methods compared.", widths=[5, 11.4])
para("Metrics: Recall@k (is the correct paragraph among the top k?) and mean reciprocal rank MRR@10.")
heading("Results", 2)
order_r = ["TF-IDF", "TF-IDF + AR stem + stopwords", "BM25", "BM25 + AR stem", "Word2Vec CBOW",
           "Word2Vec Skip-gram", "LaBSE", "multilingual-e5-base", "BGE-M3"]
rows = []
for m in order_r:
    s, c = ret_m.loc[(m, False)], ret_m.loc[(m, True)]
    rows.append([m, f3(s["recall@1"]), f3(s["mrr@10"]), f3(c["recall@1"]), f3(c["recall@5"]), f3(c["mrr@10"])])
best = {(order_r.index(ret_m.xs(cl, level="cross_lingual")[met].idxmax()), col)
        for cl, met, col in [(False, "recall@1", 1), (False, "mrr@10", 2), (True, "recall@1", 3),
                             (True, "recall@5", 4), (True, "mrr@10", 5)]}
table(["Method", "Same: R@1", "Same: MRR", "Cross: R@1", "Cross: R@5", "Cross: MRR"], rows,
      "Mean over the 3 same-language and 6 cross-language pairs (1,000 questions each).",
      widths=[5.2, 2.2, 2.2, 2.2, 2.2, 2.2], bold_best=best)
figure(f"{R}/retrieval/retrieval_mrr.png", "MRR@10, same-language vs cross-lingual pairs.")
figure(f"{R}/retrieval/retrieval_heatmap_best.png",
       f"Recall@1 of the best retriever ({best_ret}) for every question / document language pair.", width=10)
heading("Analysis", 2)
para(f"Lexical methods are competitive only within one language. BM25 reaches an MRR@10 of "
     f"{f3(ret_m.loc[('BM25', False), 'mrr@10'])} on same-language pairs but {f3(ret_m.loc[('BM25', True), 'mrr@10'])} "
     f"across languages — a question and a paragraph in different languages share almost no words. Arabic "
     f"stemming is a clear win for Arabic: BM25 on Arabic→Arabic rises from "
     f"{f3(ret[(ret.retriever == 'BM25') & (ret.q_lang == 'ar') & (ret.c_lang == 'ar')]['mrr@10'].iloc[0])} to "
     f"{f3(ret[(ret.retriever == 'BM25 + AR stem') & (ret.q_lang == 'ar') & (ret.c_lang == 'ar')]['mrr@10'].iloc[0])}.")
para("Averaged Word2Vec vectors nearly fail (MRR@10 below 0.06 everywhere): averaging blurs the meaning of a long "
     "paragraph, and vectors trained per language live in unrelated spaces.")
para(f"Transformer encoders close the language gap. {best_ret} keeps an MRR@10 of "
     f"{f3(ret_m.loc[(best_ret, True), 'mrr@10'])} across languages, almost the same as within a language "
     f"({f3(ret_m.loc[(best_ret, False), 'mrr@10'])}), and Recall@5 of {f3(ret_m.loc[(best_ret, True), 'recall@5'])}. "
     f"multilingual-e5-base, used in the application, is close ({f3(ret_m.loc[('multilingual-e5-base', True), 'mrr@10'])}) "
     f"and smaller and faster, and it is the retriever measured inside the full system in Experiment 4. LaBSE, trained for sentence translation pairs, is language-robust but weaker on "
     f"question → paragraph matching.")
para("The absolute numbers reflect a hard setting: the correct paragraph must be found among "
     f"{pairs.n_docs.min():,}–{pairs.n_docs.max():,} Wikipedia paragraphs, many on the same topic, where random "
     "guessing would give Recall@1 below 0.001. A single document in the application has only a few dozen "
     "chunks, which makes retrieval much easier.")

heading("Experiment 4 — Answer generation (RAG + LLM)", 1)
heading("Setup", 2)
para("Research question: does retrieval actually improve the answers of an LLM, across languages, and how much "
     f"does model size matter? Two instruction-tuned LLMs (Qwen2.5-3B and Qwen2.5-7B, 4-bit) answer {QN} MLQA "
     "questions for each of the nine language pairs under three conditions:")
bullets([("Closed-book: ", "the question only — what the model knows by itself."),
         ("RAG: ", "the top paragraphs retrieved by multilingual-e5 from the full corpus — the real system."),
         ("Oracle: ", "the gold paragraph — an upper bound for perfect retrieval.")])
para("Metrics follow MLQA: Exact Match (EM) and token F1 after normalization, with answers in the language of the "
     "context, as in the gold annotations.")
heading("Results", 2)
rows = []
for m in [small, big]:
    for mode in ["closed-book", "rag", "oracle"]:
        e = qa[(qa.model == m) & (qa["mode"] == mode)]
        rows.append([m, mode, f3(e.em.mean()), f3(qa_mc[(m, mode, False)]), f3(qa_mc[(m, mode, True)]),
                     f3(qa_m[(m, mode)])])
table(["Model", "Condition", "EM (all)", "F1 same-lang", "F1 cross-lang", "F1 (all)"], rows,
      f"Answer quality on MLQA (mean over 9 language pairs, {QN} questions each).",
      widths=[4.6, 2.6, 2.1, 2.4, 2.4, 2.1], bold_best={(4, 5)})
figure(f"{R}/qa/qa_f1.png", "Mean answer F1 by model and condition (closed-book, RAG, gold context).")
heading("Analysis", 2)
para(f"Retrieval is what makes the LLM useful on documents. Closed-book, {big} reaches an F1 of only "
     f"{f3(qa_m[(big, 'closed-book')])}: it does not know the specific facts. With retrieved context its F1 rises "
     f"to {f3(qa_m[(big, 'rag')])} — about {qa_m[(big, 'rag')] / qa_m[(big, 'closed-book')]:.1f}× higher; for "
     f"{small} from {f3(qa_m[(small, 'closed-book')])} to {f3(qa_m[(small, 'rag')])}.")
para(f"The gap between RAG and oracle is the cost of retrieval errors: the gold paragraph was among the retrieved "
     f"ones for {hit:.0%} of the questions. With the gold paragraph, {big} reaches F1 "
     f"{f3(qa_m[(big, 'oracle')])}. Better retrieval (Experiment 3 shows BGE-M3 ahead of e5) would therefore "
     f"translate directly into better answers.")
para(f"The larger model is better in every condition (RAG F1 {f3(qa_m[(big, 'rag')])} vs "
     f"{f3(qa_m[(small, 'rag')])}), and cross-lingual pairs remain harder than same-language pairs "
     f"({f3(qa_mc[(big, 'rag', True)])} vs {f3(qa_mc[(big, 'rag', False)])} for {big} with RAG): the model must "
     f"read a paragraph in one language and answer about a question asked in another.")
para("EM and F1 are strict: a correct answer phrased differently from the gold span, or with extra words, scores "
     "low. The numbers are best read as a comparison between conditions rather than as absolute accuracy.")

heading("The application", 1)
para("The Gradio application packages the pipeline into three tabs. The screenshots below were taken on Kaggle "
     "with a real German application form from XFUND.")
figure("docs/screenshots/demo_1_read.png", "Read: the scanned German form and the OCR text (language detected).")
figure("docs/screenshots/demo_2_extract.png", "Extract: named entities (XLM-RoBERTa) and rule-based fields.")
figure("docs/screenshots/demo_3_ask_en.png", "Ask: an English question about the German document, with the "
                                             "retrieved passages and their similarity scores.")
figure("docs/screenshots/demo_3_ask_ar.png", "Ask: the same German document questioned in Arabic; the answer is "
                                             "given in Arabic.")
para("These screenshots also show two errors that testing revealed. The street name 'Neversstraße' produced a "
     "spurious location 'Never', because the NER model labelled only part of the word; entities are now extended to "
     "whole words, and a unit test checks this. The Arabic answer kept one German word ('laboratorien'); the prompt "
     "now asks the model to translate document words into the question's language, which still has to be "
     "confirmed in a new run. Errors like these stay visible to the user because the retrieved passages are "
     "always shown next to the answer.")

heading("Discussion and limitations", 1)
bullets([
    ("Classical vs deep learning. ", "Classical methods are strong baselines inside one language (BM25, CRF) and "
                                     "much cheaper; deep multilingual models win clearly whenever languages are "
                                     "mixed, which is the core use case of this system."),
    ("Evaluation scale. ", f"OCR uses {OCR_N} pages per language and QA {QN} questions per pair because of the GPU budget; "
                           "differences of a few points between close models should not be over-interpreted."),
    ("Domain shift. ", "NER is trained on Wikipedia, not on forms or invoices; QA is evaluated on Wikipedia "
                       "paragraphs. Official documents have their own layouts and vocabulary."),
    ("OCR. ", "English OCR is evaluated on receipts only; the application uses Tesseract for speed, although "
              "EasyOCR is more accurate on Arabic, and does not let the user choose the engine."),
    ("Rule-based fields. ", "Date patterns check the format but not the calendar (e.g. day ≤ 31); Arabic "
                            "normalization does not unify ta marbuta or hamza seats."),
    ("Hardware. ", "Qwen2.5-VL needs fp32 on T4 GPUs (fp16 overflows), which makes it slow and memory-hungry."),
])

heading("Conclusion and future work", 1)
para("DocBridge reads, extracts and answers questions about official documents across Arabic, German and English. "
     "Four experiments on real data show where deep learning is necessary: cross-lingual retrieval, multilingual "
     "NER and grounded answer generation. The application follows these results where cost allows: multilingual NER, multilingual-e5 retrieval with an LLM, and Tesseract without preprocessing.")
para("Next steps:")
bullets(["Fine-tune NER on document-specific data (forms, invoices) and add field types such as IBAN owner, "
         "due date and total.",
         "Use BGE-M3 for retrieval in the application, the best retriever in Experiment 3.",
         "Offer the OCR engine as a choice, using the deep models for difficult scans.",
         "Evaluate the full pipeline end to end on documents with question–answer annotations."])

heading("Reproducibility", 1)
para("Code, notebooks, results and this document are in the repository: ").add_run(REPO)
table(["Path", "Content"], [
    ["idp_core/", "Application pipeline: OCR (+ optional preprocessing), extraction, retrieval, generation"],
    ["experiments/", "Data loaders, metrics and the four experiments"],
    ["notebooks/", "One Kaggle notebook per experiment + demo_app.ipynb"],
    ["results/", "CSV tables and figures from the Kaggle runs used in this document"],
    ["tests/", f"{N_TESTS} unit tests (pytest), runnable without a GPU"],
    ["app.py", "Gradio application (Read · Extract · Ask)"],
], "Repository layout.", widths=[3.5, 12.9])
para("To reproduce an experiment: import its notebook on Kaggle, choose GPU T4 x2 and Internet On, and run all "
     "cells; outputs are written to results/<experiment>/.")

doc.add_heading("References", 1)
for ref in [
    "Heakl, A. et al. (2025). KITAB-Bench: A Comprehensive Multi-Domain Benchmark for Arabic OCR and Document Understanding.",
    "Xu, Y. et al. (2022). XFUND: A Benchmark Dataset for Multilingual Visually Rich Form Understanding. Findings of ACL.",
    "Huang, Z. et al. (2019). ICDAR 2019 Competition on Scanned Receipt OCR and Information Extraction (SROIE).",
    "Pan, X. et al. (2017). Cross-lingual Name Tagging and Linking for 282 Languages (WikiANN). ACL.",
    "Lewis, P. et al. (2020). MLQA: Evaluating Cross-lingual Extractive Question Answering. ACL.",
    "Lafferty, J., McCallum, A., Pereira, F. (2001). Conditional Random Fields. ICML.",
    "Lample, G. et al. (2016). Neural Architectures for Named Entity Recognition. NAACL.",
    "Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers. NAACL.",
    "Conneau, A. et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale (XLM-R). ACL.",
    "Mikolov, T. et al. (2013). Efficient Estimation of Word Representations in Vector Space (Word2Vec).",
    "Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.",
    "Feng, F. et al. (2022). Language-agnostic BERT Sentence Embedding (LaBSE). ACL.",
    "Wang, L. et al. (2024). Multilingual E5 Text Embeddings.",
    "Chen, J. et al. (2024). BGE M3-Embedding.",
    "Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.",
    "Qwen Team (2024–2025). Qwen2.5 and Qwen2.5-VL technical reports.",
    "Smith, R. (2007). An Overview of the Tesseract OCR Engine. ICDAR.",
    "Shi, B., Bai, X., Yao, C. (2017). An End-to-End Trainable Neural Network for Image-based Sequence Recognition (CRNN). TPAMI.",
]:
    doc.add_paragraph(ref, style="List Number")

fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run()
for tag, text in [("begin", None), (None, "PAGE"), ("end", None)]:
    if tag:
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), tag)
    else:
        el = OxmlElement("w:instrText")
        el.set(qn("xml:space"), "preserve")
        el.text = text
    run._r.append(el)

doc.save(OUT)
print("wrote", OUT)
