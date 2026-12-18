"""Command-line demo: python main.py IMAGE "question" [more questions...]

Runs the full pipeline with the real models (needs Tesseract and, for speed, a GPU).
"""
import os
import sys


def build_pipeline(llm_name: str = "Qwen/Qwen2.5-7B-Instruct"):
    from idp_core.generation import QwenGenerator
    from idp_core.ocr import TesseractOCR
    from idp_core.pipeline import DocumentQA
    from idp_core.retrieval import E5Embedder, Retriever

    ner = None
    ner_dir = os.environ.get("AMNLP_NER_MODEL", os.path.join("results", "ner", "ner_model"))
    if os.path.isdir(ner_dir):
        from idp_core.extraction import NERExtractor

        ner = NERExtractor(ner_dir)
    else:
        print(f"No NER model at {ner_dir} (run experiment 2); extraction uses rule-based fields only.")
    return DocumentQA(TesseractOCR(), Retriever(E5Embedder()), QwenGenerator(llm_name), ner=ner)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 1
    qa = build_pipeline(os.environ.get("IDP_LLM", "Qwen/Qwen2.5-7B-Instruct"))
    info = qa.ingest(argv[1], os.path.basename(argv[1]))
    print(info["message"])
    print("--- extracted text ---\n" + info["text"][:1500])
    for question in argv[2:]:
        res = qa.ask(question)
        print(f"\nQ: {question}\nA: {res['answer']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
