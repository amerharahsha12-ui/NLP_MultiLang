"""Gradio demo: upload an Arabic / English / German document and ask questions about it.

Run:  python app.py            (real models; on Kaggle use a GPU session)
      IDP_LLM=Qwen/Qwen2.5-3B-Instruct python app.py   (smaller LLM)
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
]


def process_document(qa, image):
    """Returns (status message, extracted text, language name)."""
    if image is None:
        return "Please upload a document image first.", "", ""
    info = qa.ingest(image, f"document-{next(_doc_counter)}")
    return info["message"], info["text"], LANGUAGE_NAMES[info["language"]]


def answer_question(qa, question):
    """Returns (answer, sources as markdown)."""
    res = qa.ask(question or "")
    sources = "\n\n".join(
        f"**[{i}] {s['doc_id']}** (score {s['score']:.2f})\n\n> {s['text'][:400]}"
        for i, s in enumerate(res["sources"], 1)
    )
    return res["answer"], sources


def build_demo(qa) -> gr.Blocks:
    with gr.Blocks(title="Multilingual Document QA") as demo:
        gr.Markdown(
            "# Multilingual Document QA — العربية · English · Deutsch\n"
            "Upload a scanned document (invoice, form, letter), then ask about it in any of the three languages."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="numpy", label="Document image")
                process_btn = gr.Button("1. Read document (OCR + index)", variant="primary")
                status = gr.Markdown()
                language = gr.Textbox(label="Detected language", interactive=False)
                text = gr.Textbox(label="Extracted text", lines=12, interactive=False, rtl=False)
            with gr.Column():
                question = gr.Textbox(label="Question (AR / EN / DE)", lines=2)
                gr.Examples(EXAMPLE_QUESTIONS, inputs=question)
                ask_btn = gr.Button("2. Ask", variant="primary")
                answer = gr.Textbox(label="Answer", lines=5, interactive=False)
                sources = gr.Markdown(label="Sources")

        def _process(img):
            msg, txt, lang = process_document(qa, img)
            return msg, lang, gr.update(value=txt, rtl=(lang == "Arabic"))

        process_btn.click(_process, inputs=image, outputs=[status, language, text])
        ask_btn.click(lambda q: answer_question(qa, q), inputs=question, outputs=[answer, sources])
        question.submit(lambda q: answer_question(qa, q), inputs=question, outputs=[answer, sources])
    return demo


if __name__ == "__main__":
    from main import build_pipeline

    qa = build_pipeline(os.environ.get("IDP_LLM", "Qwen/Qwen2.5-7B-Instruct"))
    build_demo(qa).launch(share=True)
