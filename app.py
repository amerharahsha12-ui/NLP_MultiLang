"""Gradio demo: read, extract from and ask about Arabic / German / English documents.

Run:  python app.py            (real models; on Kaggle use a GPU session)
Environment variables:
  IDP_LLM          LLM for answers (default Qwen/Qwen2.5-7B-Instruct; Qwen/Qwen2.5-3B-Instruct is lighter)
  AMNLP_NER_MODEL  fine-tuned NER model directory from experiment 2 (default results/ner/ner_model)
"""
import itertools
import os

import gradio as gr

from idp_core.pipeline import LANGUAGE_NAMES

_doc_counter = itertools.count(1)

EXAMPLE_QUESTIONS = [
    "ما هو المبلغ الإجمالي في الفاتورة؟",
    "What is the invoice date?",
    "Wer ist der Absender des Dokuments?",
    "ما اسم مقدم الطلب وما عنوانه؟",
]
FIELD_NAMES = {"PER": "Person", "ORG": "Organisation", "LOC": "Location", "DATE": "Date", "AMOUNT": "Amount",
               "IBAN": "IBAN", "EMAIL": "E-mail", "PHONE": "Phone", "DOC_NUMBER": "Document number"}


def process_document(qa, image):
    """Returns (status message, extracted text, language name)."""
    if image is None:
        return "Please upload a document image first.", "", ""
    info = qa.ingest(image, f"document-{next(_doc_counter)}")
    return info["message"], info["text"], LANGUAGE_NAMES[info["language"]]


def extract_info(qa):
    """Returns (entity rows, field rows), each row [type, value]."""
    out = qa.extract()
    return ([[e["type"], e["value"]] for e in out["entities"]],
            [[f["type"], f["value"]] for f in out["fields"]])


def answer_question(qa, question):
    """Returns (answer, sources as markdown)."""
    res = qa.ask(question or "")
    sources = "\n\n".join(
        f"**[{i}] {s['doc_id']}** (score {s['score']:.2f})\n\n> {s['text'][:400]}"
        for i, s in enumerate(res["sources"], 1)
    )
    return res["answer"], sources


def build_demo(qa) -> gr.Blocks:
    with gr.Blocks(title="DocBridge — Cross-lingual Understanding of Official Documents") as demo:
        gr.Markdown(
            "# DocBridge — Cross-lingual Understanding of Official Documents · العربية · Deutsch · English\n"
            "Read an official document, extract its key information, and ask about it in any of the three "
            "languages — even when the document is in another one."
        )
        with gr.Tab("1 · Read (OCR)"):
            with gr.Row():
                with gr.Column():
                    image = gr.Image(type="numpy", label="Document image")
                    process_btn = gr.Button("Read document", variant="primary")
                    status = gr.Markdown()
                    language = gr.Textbox(label="Detected language", interactive=False)
                with gr.Column():
                    text = gr.Textbox(label="Extracted text", lines=22, interactive=False)
        with gr.Tab("2 · Extract"):
            extract_btn = gr.Button("Extract key information", variant="primary")
            with gr.Row():
                entities = gr.Dataframe(headers=["type", "value"], label="Named entities (XLM-RoBERTa NER)",
                                        interactive=False)
                fields = gr.Dataframe(headers=["type", "value"],
                                      label="Fields (rule-based matchers: dates, amounts, IBAN, ...)",
                                      interactive=False)
        with gr.Tab("3 · Ask"):
            question = gr.Textbox(label="Question (العربية / Deutsch / English)", lines=2)
            gr.Examples(EXAMPLE_QUESTIONS, inputs=question)
            ask_btn = gr.Button("Ask", variant="primary")
            answer = gr.Textbox(label="Answer", lines=5, interactive=False)
            sources = gr.Markdown(label="Sources")

        def _process(img):
            msg, txt, lang = process_document(qa, img)
            return msg, lang, gr.update(value=txt, rtl=(lang == "Arabic"))

        process_btn.click(_process, inputs=image, outputs=[status, language, text])
        extract_btn.click(lambda: extract_info(qa), outputs=[entities, fields])
        ask_btn.click(lambda q: answer_question(qa, q), inputs=question, outputs=[answer, sources],
                      concurrency_limit=1)
    return demo


if __name__ == "__main__":
    from main import build_pipeline

    qa = build_pipeline(os.environ.get("IDP_LLM", "Qwen/Qwen2.5-7B-Instruct"))
    build_demo(qa).launch(share=True)
