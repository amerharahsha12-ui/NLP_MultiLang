"""Measure OCR quality on the downloaded samples.

    python scripts/evaluate_ocr.py --samples samples

For every samples/<lang>/<name>.jpg with a matching .txt reference, prints token recall
(share of reference words the OCR found) per document and the average per language.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from idp_core.evaluation import token_recall  # noqa: E402
from idp_core.ocr import TesseractOCR, detect_language  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="samples")
    args = ap.parse_args()
    ocr = TesseractOCR()
    for lang in ("ar", "de", "en"):
        scores = []
        for img in sorted(glob.glob(os.path.join(args.samples, lang, "*.jpg"))):
            with open(img[:-4] + ".txt", encoding="utf-8") as f:
                reference = f.read()
            text = ocr.extract_text(img)
            score = token_recall(reference, text)
            scores.append(score)
            print(f"{os.path.basename(img):12s} detected={detect_language(text):8s} token_recall={score:.2%}")
        if scores:
            print(f"== {lang}: mean token recall {sum(scores) / len(scores):.2%} over {len(scores)} docs\n")


if __name__ == "__main__":
    main()
