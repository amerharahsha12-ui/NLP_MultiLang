const pptxgen = require("pptxgenjs");
const fs = require("fs");

const D = JSON.parse(fs.readFileSync("docs/slides_data.json", "utf8"));
const BG = "0E0E10", BG2 = "141416", PANEL = "1B1B1E", PANEL3 = "2B2B30", LINE = "2E2E33";
const NAVY = "F4F4F5", ORANGE = "F97316", TEAL = "FDBA74", SLATE = "A1A1AA", LIGHT = "1F1F23", WHITE = "FFFFFF",
  INK = "E4E4E7", MUTED = "8B8B94", GREYBAR = "71717A", LANGC = { ar: "F97316", de: "FACC15", en: "D4D4D8" };
const HEAD = "Cambria", BODY = "Calibri";
const REPO = "github.com/amerharahsha12-ui/NLP_MultiLang  (branch AMNLP)";
const f2 = (x) => x.toFixed(2);

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "DocBridge — Cross-lingual Understanding of Official Documents";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

pres.defineSlideMaster({
  title: "DARK",
  background: { color: BG },
  objects: [],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: BG2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontFace: HEAD,
      fontSize: 30, bold: true, color: NAVY, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "DocBridge · Cross-lingual Document Understanding", options: { x: 0.6, y: 7.0, w: 6, h: 0.3,
      fontFace: BODY, fontSize: 10, color: MUTED, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontFace: BODY, fontSize: 10, color: MUTED, align: "right" },
});

const CHART_BASE = () => ({
  catAxisLabelColor: INK, valAxisLabelColor: MUTED, catAxisLabelFontFace: BODY, valAxisLabelFontFace: BODY,
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontFace: BODY, dataLabelFontSize: 10,
  dataLabelColor: INK, valGridLine: { color: LINE, size: 0.75 }, catGridLine: { style: "none" },
  legendFontFace: BODY, legendFontSize: 12, legendColor: INK, titleFontFace: BODY, titleColor: INK, titleFontSize: 13,
});

function circle(slide, x, y, d, label, fill = ORANGE) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
  slide.addText(label, { x, y, w: d, h: d, align: "center", valign: "middle", fontFace: HEAD, bold: true,
    fontSize: d > 0.7 ? 22 : 16, color: WHITE, margin: 0, isTextBox: true });
}

function card(slide, x, y, w, h, fill = LIGHT) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill },
    line: { color: fill } });
}

function stat(slide, x, y, w, value, label, color = ORANGE) {
  slide.addText(value, { x, y, w, h: 0.95, fontFace: HEAD, fontSize: 44, bold: true, color, margin: 0,
    isTextBox: true });
  slide.addText(label, { x, y: y + 0.95, w, h: 0.8, fontFace: BODY, fontSize: 14, color: INK, margin: 0,
    valign: "top", isTextBox: true });
}

const TEAM = [
  ["Amer Harahsheh", "Lead · RAG answers", "Pipeline and app, LLM answers (Exp. 4), documentation, slides, website", "AMNLP"],
  ["Ibrahim Khalaf", "OCR", "Tesseract, EasyOCR, Qwen-VL, image preprocessing (Exp. 1)", "Ibrahim"],
  ["Wesam Alkazaleh", "Preprocessing · rules", "Text cleaning, chunking, regex field extraction, sample documents", "feature/wesam-preprocessing"],
  ["Ahmed Alsaqer", "NER", "CRF, BiLSTM-CRF, mBERT, XLM-RoBERTa, zero-shot (Exp. 2)", "feature/ahmed-ner"],
  ["Baker Mamon", "Retrieval", "TF-IDF, BM25, Word2Vec, e5, BGE-M3, FAISS retriever (Exp. 3)", "feature/baker-retrieval"],
];

function content(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}

function textBox(slide, text, opts) {
  slide.addText(text, { fontFace: BODY, fontSize: 15, color: INK, margin: 0, valign: "top", isTextBox: true,
    ...opts });
}

{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("DocBridge", { x: 0.8, y: 1.5, w: 11.5, h: 1.2, fontFace: HEAD, fontSize: 66, bold: true, color: WHITE,
    margin: 0, isTextBox: true });
  s.addText("Cross-lingual Understanding of Official Documents", { x: 0.8, y: 2.7, w: 11.5, h: 0.8, fontFace: HEAD,
    fontSize: 32, color: "D4D4D8", margin: 0, isTextBox: true });
  s.addText([
    { text: "Read · Extract · Ask", options: { color: ORANGE, bold: true } },
    { text: "   —   English · Deutsch · ", options: { color: WHITE } },
    { text: "العربية", options: { color: WHITE, rtlMode: true } },
  ], { x: 0.8, y: 3.7, w: 11.5, h: 0.6, fontFace: BODY, fontSize: 22, margin: 0, isTextBox: true });
  s.addText(TEAM.map((m) => m[0]).join("  ·  "), { x: 0.8, y: 4.6, w: 11.5, h: 0.5, fontFace: BODY, fontSize: 18, bold: true,
    color: WHITE, margin: 0, isTextBox: true });
  s.addText("OCR · Named-entity recognition · Retrieval-augmented generation · LLMs\nNLP project-based learning",
    { x: 0.8, y: 5.4, w: 11.5, h: 0.8, fontFace: BODY, fontSize: 15, color: "A1A1AA", margin: 0, isTextBox: true });
  s.addText(REPO, { x: 0.8, y: 6.4, w: 11.5, h: 0.4, fontFace: BODY, fontSize: 13, color: "A1A1AA", margin: 0,
    isTextBox: true });
  s.addNotes("DocBridge reads official documents in Arabic, German and English, extracts their key information and " +
    "answers questions about them in the user's language. Everything shown was run on real public data on Kaggle.");
}

{
  const s = content("Official documents don't speak your language",
    "Example: an Arabic speaker in Germany receives a German form, or an office receives Arabic letters. " +
    "Three problems stack up, and each one maps to a stage of our system.");
  const items = [
    ["It is an image, not text", "Scans and phone photos must be read first — Arabic adds right-to-left script and connected letters.", "OCR"],
    ["The key facts are buried", "Names, dates, amounts, IBANs and reference numbers hide in a full page of text.", "Extraction (NER + rules)"],
    ["You can't ask in your language", "The reader needs answers in Arabic about a German document — or the reverse.", "Cross-lingual RAG + LLM"],
  ];
  items.forEach(([h, b, sol], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.6, 3.8, 4.6);
    circle(s, x + 0.35, 1.95, 0.8, String(i + 1));
    textBox(s, h, { x: x + 0.35, y: 3.0, w: 3.2, h: 0.9, fontFace: HEAD, fontSize: 20, bold: true, color: NAVY });
    textBox(s, b, { x: x + 0.35, y: 3.95, w: 3.2, h: 1.4, fontSize: 15 });
    textBox(s, "→ " + sol, { x: x + 0.35, y: 5.45, w: 3.2, h: 0.5, fontSize: 15, bold: true, color: ORANGE });
  });
}

{
  const s = content("DocBridge: one pipeline, three tabs",
    "Tesseract reads the page, the language is detected, XLM-RoBERTa and regex rules extract the fields, " +
    "e5 embeddings + FAISS retrieve the relevant chunks, and Qwen2.5-7B answers in the question's language.");
  s.addImage({ path: "docs/figures/architecture_dark.png", x: 0.6, y: 1.5, w: 12.1, h: 2.42 });
  const tabs = [
    ["1 · Read", "Upload a scan; get the text and its language."],
    ["2 · Extract", "People, organisations, places + dates, amounts, IBAN, phone."],
    ["3 · Ask", "Question in AR / DE / EN; answer with the passages it used."],
  ];
  tabs.forEach(([h, b], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 4.5, 3.8, 1.9);
    textBox(s, h, { x: x + 0.3, y: 4.7, w: 3.2, h: 0.5, fontFace: HEAD, fontSize: 20, bold: true, color: ORANGE });
    textBox(s, b, { x: x + 0.3, y: 5.25, w: 3.2, h: 1.0, fontSize: 15 });
  });
}

{
  const s = content("Five members, one pipeline",
    "Each member owned one stage of the pipeline, its experiment and its tests, on their own GitHub branch; " +
    "the branches were merged into AMNLP.");
  TEAM.forEach(([name, role, what, branch], i) => {
    const x = 0.6 + i * 2.45;
    card(s, x, 1.55, 2.3, 4.9);
    circle(s, x + 0.25, 1.85, 0.7, String(i + 1));
    textBox(s, name, { x: x + 0.25, y: 2.75, w: 1.9, h: 0.8, fontFace: HEAD, fontSize: 17, bold: true, color: NAVY });
    textBox(s, role, { x: x + 0.25, y: 3.55, w: 1.9, h: 0.75, fontSize: 14, bold: true, color: ORANGE });
    textBox(s, what, { x: x + 0.25, y: 4.3, w: 1.9, h: 1.5, fontSize: 12, color: INK });
    textBox(s, branch, { x: x + 0.25, y: 5.85, w: 1.9, h: 0.4, fontSize: 10, color: MUTED, fontFace: "Consolas" });
  });
}

{
  const s = content("Every stage was tested by an experiment",
    "Each experiment compares classical machine learning with deep learning on real data, for one stage of the pipeline.");
  const ex = [
    ["OCR", "Tesseract (LSTM) ± preprocessing", "EasyOCR (CRNN), Qwen2.5-VL", "CER · WER · s/page"],
    ["NER", "CRF with hand-crafted features", "BiLSTM-CRF, mBERT, XLM-RoBERTa", "entity F1"],
    ["Retrieval", "TF-IDF, BM25 (+ Arabic stemming), Word2Vec", "LaBSE, multilingual-e5, BGE-M3", "Recall@k · MRR"],
    ["Answers", "LLM alone (closed-book)", "RAG and gold context, 3B vs 7B", "Exact Match · F1"],
  ];
  ex.forEach(([task, cls, deep, met], i) => {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.55, 2.85, 4.9);
    circle(s, x + 0.25, 1.8, 0.7, String(i + 1), PANEL3);
    textBox(s, task, { x: x + 1.1, y: 1.85, w: 1.65, h: 0.6, fontFace: HEAD, fontSize: 20, bold: true, color: NAVY,
      valign: "middle" });
    textBox(s, "Classical", { x: x + 0.25, y: 2.8, w: 2.4, h: 0.35, fontSize: 13, bold: true, color: MUTED });
    textBox(s, cls, { x: x + 0.25, y: 3.15, w: 2.4, h: 0.9, fontSize: 15 });
    textBox(s, "Deep learning", { x: x + 0.25, y: 4.1, w: 2.4, h: 0.35, fontSize: 13, bold: true, color: ORANGE });
    textBox(s, deep, { x: x + 0.25, y: 4.45, w: 2.4, h: 0.9, fontSize: 15 });
    textBox(s, met, { x: x + 0.25, y: 5.6, w: 2.4, h: 0.6, fontSize: 14, italic: true, color: SLATE });
  });
}

{
  const s = content("All data is real and public",
    "No synthetic data anywhere. The sample documents in the app come from the same datasets, with their ground truth.");
  const hdr = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: PANEL3 }, fontSize: 15 } });
  const rows = [
    [hdr("Dataset"), hdr("Language"), hdr("What it contains"), hdr("Used for")],
    ["KITAB-Bench", "Arabic", "Official / academic document pages, human-reviewed text", "OCR"],
    ["XFUND", "German", "Scanned German forms", "OCR, demo"],
    ["SROIE", "English", "Scanned receipts", "OCR"],
    ["WikiANN", "AR · DE · EN", "Sentences tagged PER / ORG / LOC", "NER, app model"],
    ["MLQA", "AR · DE · EN", "Human questions over parallel Wikipedia paragraphs", "Retrieval, answers"],
  ];
  s.addTable(rows, { x: 0.6, y: 1.6, w: 12.1, colW: [2.4, 2.0, 5.6, 2.1], fontFace: BODY, fontSize: 15, color: INK,
    border: { type: "solid", color: LINE, pt: 0.75 }, rowH: 0.62, valign: "middle", autoFit: false,
    fill: { color: PANEL } });
  textBox(s, D.ocr_pages + " OCR pages · 60,000 NER training sentences · 9 language pairs × 1,000 retrieval questions · " + D.qa_answers.toLocaleString("en-US") + " generated answers",
    { x: 0.6, y: 5.75, w: 12.1, h: 0.5, fontSize: 15, italic: true, color: SLATE });
}

{
  const all = Object.keys(D.ocr);
  const short = (e) => e.replace("Qwen2.5-VL-3B-Instruct (VLM)", "Qwen2.5-VL (VLM)").replace(" + preprocessing", " + prep.");
  const engines = all.filter((e) => ["ar", "de", "en"].every((l) => D.ocr[e][l] < 0.999));
  const partial = all.filter((e) => !engines.includes(e));
  const data = ["ar", "de", "en"].map((l) => ({
    name: { ar: "Arabic", de: "German", en: "English" }[l], labels: engines.map(short), values: engines.map((e) => D.ocr[e][l]),
  }));
  const tess = "Tesseract (LSTM)", prep = "Tesseract (LSTM) + preprocessing", vlm = partial[0];
  const s = content("Exp 1 · OCR: no engine wins everywhere",
    "Character error rate, lower is better. EasyOCR is best on Arabic, Tesseract on German. Our OpenCV preprocessing " +
    "made German worse (" + f2(D.ocr[tess].de) + " → " + f2(D.ocr[prep].de) + "), so the app reads the original image. " +
    (vlm ? short(vlm) + " ran only on English (CER " + f2(D.ocr[vlm].en) + ", " + D.ocr[vlm].sec_en.toFixed(1) +
      " s per page); on Arabic and German it ran out of GPU memory. " : "") +
    "The app uses Tesseract for speed and because it reads all three scripts in one pass.");
  s.addChart(pres.charts.BAR, data, { x: 0.6, y: 1.45, w: 7.9, h: 5.3, barDir: "col", barGrouping: "clustered",
    chartColors: [LANGC.ar, LANGC.de, LANGC.en], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    showLegend: true, legendPos: "b", showTitle: true, title: "Character error rate (lower is better)",
    valAxisMinVal: 0, valAxisMaxVal: 0.6, ...CHART_BASE() });
  const best = (l) => engines.slice().sort((a, b) => D.ocr[a][l] - D.ocr[b][l])[0];
  stat(s, 8.9, 1.55, 3.9, f2(D.ocr[best("ar")].ar), `best Arabic CER — ${short(best("ar"))}`, TEAL);
  stat(s, 8.9, 3.25, 3.9, `${f2(D.ocr[tess].de)} → ${f2(D.ocr[prep].de)}`,
    "German CER without → with our preprocessing: the app reads the original image", ORANGE);
  textBox(s, vlm
    ? `${short(vlm)}: English only (CER ${f2(D.ocr[vlm].en)}, ${D.ocr[vlm].sec_en.toFixed(0)} s per page vs ${D.ocr[tess].sec_en.toFixed(1)} s for Tesseract); Arabic and German ran out of GPU memory.`
    : "",
    { x: 8.9, y: 5.2, w: 3.9, h: 1.4, fontSize: 14, italic: true, color: SLATE });
}

{
  const order = ["CRF", "BiLSTM-CRF", "mBERT", "XLM-RoBERTa-base"];
  const mean = (m) => (D.ner[m].ar + D.ner[m].de + D.ner[m].en) / 3;
  const s = content("Exp 2 · NER: deeper models extract more entities",
    "Entity-level F1 on WikiANN, all models trained on Arabic + German + English. CRF → BiLSTM-CRF → transformers: " +
    "each step helps. mBERT is slightly ahead; the app keeps XLM-RoBERTa, which transfers better to Arabic (zero-shot " +
    f2(D.ner_zero["XLM-RoBERTa-base"].ar) + " vs " + f2(D.ner_zero.mBERT.ar) + ").");
  s.addChart(pres.charts.BAR, ["ar", "de", "en"].map((l) => ({
    name: { ar: "Arabic", de: "German", en: "English" }[l], labels: order.map((m) => m.replace("-base", "")),
    values: order.map((m) => D.ner[m][l]),
  })), { x: 0.6, y: 1.45, w: 7.9, h: 5.3, barDir: "col", barGrouping: "clustered",
    chartColors: [LANGC.ar, LANGC.de, LANGC.en], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    showLegend: true, legendPos: "b", showTitle: true, title: "Entity F1 (WikiANN test)", valAxisMinVal: 0,
    valAxisMaxVal: 1, ...CHART_BASE() });
  stat(s, 8.9, 1.55, 3.9, `${f2(mean("CRF"))} → ${f2(mean("mBERT"))}`, "mean F1: classical CRF → mBERT transformer");
  stat(s, 8.9, 3.4, 3.9, f2(mean("BiLSTM-CRF")), "our own BiLSTM-CRF (char-CNN, PyTorch) — between the two", NAVY);
  textBox(s, `Classical features already work well on Arabic (${f2(D.ner["CRF"].ar)}); pre-training adds most on German and English.`,
    { x: 8.9, y: 5.3, w: 3.9, h: 1.1, fontSize: 14, italic: true, color: SLATE });
}

{
  const s = content("Training on Arabic is not optional",
    "Same transformers, trained on English only (zero-shot) versus on all three languages. Arabic collapses without " +
    "Arabic training data; German, close to English, loses much less. So the app's NER model is trained on all three.");
  const m = "XLM-RoBERTa-base", b = "mBERT";
  card(s, 0.6, 1.6, 5.6, 4.9);
  textBox(s, "Arabic F1, trained on English only", { x: 0.95, y: 1.85, w: 5, h: 0.5, fontSize: 16, bold: true, color: MUTED });
  stat(s, 0.95, 2.45, 2.4, f2(D.ner_zero[m].ar), "XLM-RoBERTa", ORANGE);
  stat(s, 3.55, 2.45, 2.4, f2(D.ner_zero[b].ar), "mBERT", ORANGE);
  textBox(s, "Arabic F1, trained on AR + DE + EN", { x: 0.95, y: 4.25, w: 5, h: 0.5, fontSize: 16, bold: true, color: MUTED });
  stat(s, 0.95, 4.8, 2.4, f2(D.ner[m].ar), "XLM-RoBERTa", TEAL);
  stat(s, 3.55, 4.8, 2.4, f2(D.ner[b].ar), "mBERT", TEAL);
  s.addChart(pres.charts.BAR, [
    { name: "English only (zero-shot)", labels: ["Arabic", "German", "English"], values: ["ar", "de", "en"].map((l) => D.ner_zero[m][l]) },
    { name: "AR + DE + EN", labels: ["Arabic", "German", "English"], values: ["ar", "de", "en"].map((l) => D.ner[m][l]) },
  ], { x: 6.6, y: 1.5, w: 6.1, h: 5.1, barDir: "col", barGrouping: "clustered", chartColors: [ORANGE, TEAL],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: true, legendPos: "b",
    showTitle: true, title: "XLM-RoBERTa F1 by test language", valAxisMinVal: 0, valAxisMaxVal: 1, ...CHART_BASE() });
}

{
  const order = ["Word2Vec CBOW", "Word2Vec Skip-gram", "TF-IDF", "TF-IDF + AR stem + stopwords", "BM25", "BM25 + AR stem",
    "LaBSE", "multilingual-e5-base", "BGE-M3"];
  const s = content("Exp 3 · Retrieval: across languages, only transformers survive",
    "MRR@10 on MLQA: 1,000 questions per language pair, searched against thousands of paragraphs. Lexical methods " +
    "are fine within one language but collapse across languages; transformer encoders barely notice the language change.");
  s.addChart(pres.charts.BAR, [
    { name: "Same language", labels: order, values: order.map((r) => D.ret[r].same) },
    { name: "Cross-lingual", labels: order, values: order.map((r) => D.ret[r].cross) },
  ], { x: 0.6, y: 1.4, w: 8.2, h: 5.45, barDir: "bar", barGrouping: "clustered", chartColors: [GREYBAR, ORANGE],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: true, legendPos: "b",
    showTitle: true, title: "MRR@10 (higher is better)", valAxisMinVal: 0, valAxisMaxVal: 0.8, ...CHART_BASE(),
    catAxisLabelFontSize: 11 });
  stat(s, 9.2, 1.55, 3.6, `${f2(D.ret["BM25"].cross)} vs ${f2(D.ret["BGE-M3"].cross)}`, "cross-lingual MRR: BM25 vs BGE-M3");
  stat(s, 9.2, 3.35, 3.6, f2(D.ret["BGE-M3"].cross_r5), "BGE-M3 Recall@5 across languages — the answer paragraph is in the top 5", TEAL);
  textBox(s, "The app uses multilingual-e5: almost as good, smaller and faster.",
    { x: 9.2, y: 5.4, w: 3.6, h: 1.0, fontSize: 14, italic: true, color: SLATE });
}

{
  const s = content("BGE-M3 works for every language pair",
    "Recall@1 of BGE-M3 for each question language (rows) and document language (columns). Chance level is below 0.001 " +
    "because each question is searched against 1,500–9,900 paragraphs. Arabic stemming is a clear win for lexical search on Arabic.");
  s.addImage({ path: "docs/figures/retrieval_heatmap_dark.png", x: 0.6, y: 1.4, w: 6.4, h: 5.33 });
  const items = [
    [`${f2(D.bge_r1_range[0])} – ${f2(D.bge_r1_range[1])}`, "Recall@1 on all 9 pairs — no language combination breaks it", ORANGE],
    ["< 0.001", "chance level: the right paragraph among thousands", NAVY],
    [`${f2(D.bm25_ar[0])} → ${f2(D.bm25_ar[1])}`, "BM25 MRR on Arabic → Arabic with ISRI stemming (course topic: stemming)", TEAL],
  ];
  items.forEach(([v, l, c], i) => stat(s, 7.6, 1.5 + i * 1.75, 5.1, v, l, c));
}

{
  const models = Object.keys(D.qa);
  const big = "Qwen2.5-7B-Instruct";
  const s = content("Exp 4 · Retrieval makes the LLM useful",
    "Token F1 on MLQA over 9 language pairs. Closed-book the model does not know the facts; with retrieved context " +
    "its F1 rises several-fold; the gold paragraph (oracle) shows the ceiling. The 7B model beats the 3B in every condition.");
  s.addChart(pres.charts.BAR, ["closed-book", "rag", "oracle"].map((mo) => ({
    name: { "closed-book": "Closed-book (LLM alone)", rag: "RAG (our system)", oracle: "Gold paragraph" }[mo],
    labels: models.map((m) => m.replace("-Instruct", "")), values: models.map((m) => D.qa[m][mo]),
  })), { x: 0.6, y: 1.45, w: 7.9, h: 5.3, barDir: "col", barGrouping: "clustered", chartColors: [GREYBAR, ORANGE, TEAL],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: true, legendPos: "b",
    showTitle: true, title: "Answer F1 (MLQA, 9 language pairs)", valAxisMinVal: 0, valAxisMaxVal: 0.7, ...CHART_BASE() });
  stat(s, 8.9, 1.55, 3.9, `${(D.qa[big].rag / D.qa[big]["closed-book"]).toFixed(1)}×`,
    `higher F1 with RAG (${f2(D.qa[big]["closed-book"])} → ${f2(D.qa[big].rag)}, Qwen2.5-7B)`);
  stat(s, 8.9, 3.35, 3.9, `${Math.round(D.qa_hit * 100)}%`, "of questions had the gold paragraph retrieved — retrieval caps answer quality", NAVY);
  textBox(s, "Cross-lingual pairs stay harder: the model reads one language and answers about another.",
    { x: 8.9, y: 5.3, w: 3.9, h: 1.1, fontSize: 14, italic: true, color: SLATE });
}

{
  const s = content("Demo · Read and Extract a German form",
    "A real German application form from XFUND. Read: Tesseract gives the full text, checkboxes included. Extract: " +
    "XLM-RoBERTa finds people, organisations and places; the rules find dates and phone numbers.");
  s.addImage({ path: "docs/screenshots/demo_1_read.png", x: 0.6, y: 1.45, w: 5.95, h: 3.03 });
  s.addImage({ path: "docs/screenshots/demo_2_extract.png", x: 6.75, y: 1.45, w: 5.95, h: 3.03 });
  textBox(s, "1 · Read — text and language from the scan", { x: 0.6, y: 4.65, w: 5.95, h: 0.4, fontSize: 15, bold: true, color: NAVY });
  textBox(s, "2 · Extract — entities and fields", { x: 6.75, y: 4.65, w: 5.95, h: 0.4, fontSize: 15, bold: true, color: NAVY });
  textBox(s, "Found: Thomas Sonntag (PER), Medizinische Hochschule Hannover (ORG), Berlin, Bayern (LOC), 01.01.1967 (DATE), phone numbers.\n" +
    "Found in testing: 'Never' tagged as a place, a piece of the street name 'Neversstraße'. Fixed: entities now cover whole words.",
    { x: 0.6, y: 5.2, w: 12.1, h: 1.3, fontSize: 15, paraSpaceAfter: 6 });
}

{
  const s = content("Demo · Ask in Arabic about a German document",
    "The question is in Arabic, the document in German. e5 retrieves the German passages, shown with their scores, and " +
    "Qwen2.5 answers in Arabic. One German word leaked into the answer; the prompt now asks the model to translate " +
    "document words into the question's language. This screenshot is from the run before that change.");
  s.addImage({ path: "docs/screenshots/demo_3_ask_ar.png", x: 0.6, y: 1.45, w: 8.1, h: 4.15 });
  card(s, 9.0, 1.45, 3.7, 4.15);
  textBox(s, "Question (Arabic)", { x: 9.3, y: 1.7, w: 3.1, h: 0.4, fontSize: 14, bold: true, color: MUTED });
  textBox(s, "ما هو موضوع هذا المستند؟", { x: 9.3, y: 2.1, w: 3.1, h: 0.5, fontSize: 18, color: INK, align: "right", rtlMode: true });
  textBox(s, "Document", { x: 9.3, y: 2.8, w: 3.1, h: 0.4, fontSize: 14, bold: true, color: MUTED });
  textBox(s, "German application form", { x: 9.3, y: 3.2, w: 3.1, h: 0.5, fontSize: 16 });
  textBox(s, "Answer (Arabic, translated)", { x: 9.3, y: 3.9, w: 3.1, h: 0.4, fontSize: 14, bold: true, color: MUTED });
  textBox(s, "an application form for a training programme at a school for medical laboratory technicians", { x: 9.3, y: 4.3, w: 3.1, h: 1.1, fontSize: 15, italic: true });
  textBox(s, "The same document also answers English questions — every answer shows the passages it used.",
    { x: 0.6, y: 5.85, w: 12.1, h: 0.6, fontSize: 15, color: SLATE, italic: true });
}

{
  const s = content("What we learned",
    "Four take-aways from the experiments, and the limits of what we measured.");
  const L = [
    ["Classical is a strong baseline", "Within one language BM25 and CRF are close to deep models — and far cheaper."],
    ["Mixing languages needs deep models", "Cross-lingual retrieval and Arabic NER only work with multilingual transformers trained on all languages."],
    ["Retrieval caps the answers", `RAG multiplies answer F1, but only ${Math.round(D.qa_hit * 100)}% of gold paragraphs were retrieved — better retrieval means better answers.`],
    ["Honest limits", "Wikipedia-trained NER on forms, " + D.ocr_per_lang + " OCR pages per language and " + D.qa_n + " QA questions per pair, OCR VLM needs fp32 on T4."],
  ];
  L.forEach(([h, b], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.55 + Math.floor(i / 2) * 2.55;
    card(s, x, y, 5.95, 2.3);
    circle(s, x + 0.3, y + 0.3, 0.7, String(i + 1), i === 3 ? PANEL3 : ORANGE);
    textBox(s, h, { x: x + 1.2, y: y + 0.32, w: 4.5, h: 0.65, fontFace: HEAD, fontSize: 19, bold: true, color: NAVY, valign: "middle" });
    textBox(s, b, { x: x + 1.2, y: y + 1.05, w: 4.5, h: 1.15, fontSize: 15 });
  });
}

{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Read · Extract · Ask — across Arabic, German and English", { x: 0.8, y: 0.8, w: 11.7, h: 1.0,
    fontFace: HEAD, fontSize: 32, bold: true, color: WHITE, margin: 0, isTextBox: true });
  s.addText("Four experiments on real data tested every stage; the app runs on a free Kaggle GPU.",
    { x: 0.8, y: 1.9, w: 11.7, h: 0.6, fontFace: BODY, fontSize: 18, color: "D4D4D8", margin: 0, isTextBox: true });
  s.addText("Next steps", { x: 0.8, y: 3.0, w: 6, h: 0.5, fontFace: HEAD, fontSize: 20, bold: true, color: ORANGE,
    margin: 0, isTextBox: true });
  s.addText([
    { text: "Fine-tune NER on forms and invoices, not only Wikipedia", options: { bullet: true, breakLine: true } },
    { text: "Switch the app's retriever to BGE-M3, the best in Experiment 3", options: { bullet: true, breakLine: true } },
    { text: "Let users pick a deep OCR engine for hard scans", options: { bullet: true } },
  ], { x: 0.8, y: 3.55, w: 11.7, h: 1.6, fontFace: BODY, fontSize: 17, color: WHITE, margin: 0, paraSpaceAfter: 8,
    isTextBox: true });
  s.addText("Thank you — questions?", { x: 0.8, y: 5.5, w: 11.7, h: 0.7, fontFace: HEAD, fontSize: 28, bold: true,
    color: WHITE, margin: 0, isTextBox: true });
  s.addText(REPO, { x: 0.8, y: 6.3, w: 11.7, h: 0.4, fontFace: BODY, fontSize: 14, color: "A1A1AA", margin: 0,
    isTextBox: true });
}

pres.writeFile({ fileName: "docs/DocBridge_Slides.pptx" }).then((f) => console.log("wrote", f));
