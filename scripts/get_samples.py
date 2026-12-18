"""Download a few real sample documents per language (used by the demo, tests and evaluate_ocr.py).

    python scripts/get_samples.py --per-lang 3 --out samples

Writes samples/<lang>/<lang>_NN.jpg plus a .txt with the dataset's ground-truth text.
Sources (all real documents): KITAB-Bench Arabic pages, XFUND German forms, SROIE English receipts.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.data import LANGS, load_ocr_samples  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=3)
    ap.add_argument("--out", default="samples")
    args = ap.parse_args()
    for lang in LANGS:
        os.makedirs(os.path.join(args.out, lang), exist_ok=True)
        samples = load_ocr_samples(lang, limit=args.per_lang)
        for i, s in enumerate(samples, 1):
            name = os.path.join(args.out, lang, f"{lang}_{i:02d}")
            img = s["image"]
            if max(img.size) > 2000:  # keep the repository small
                img = img.resize((img.width * 2000 // max(img.size), img.height * 2000 // max(img.size)))
            img.save(name + ".jpg", quality=88)
            with open(name + ".txt", "w", encoding="utf-8") as f:
                f.write(s["reference"])
        print(f"{lang}: saved {len(samples)} samples from {samples[0]['source'] if samples else '-'}")


if __name__ == "__main__":
    main()
