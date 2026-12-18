"""Download a few sample documents per language from public Hugging Face datasets.

    python scripts/get_samples.py --per-lang 3 --out samples

Writes samples/<lang>/<name>.jpg plus <name>.txt with the dataset's ground-truth text,
which scripts/evaluate_ocr.py uses to measure OCR quality.
"""
import argparse
import json
import os

from datasets import load_dataset

SOURCES = {
    # English receipts — ICDAR 2019 SROIE (CC BY 4.0)
    "en": dict(path="jsdnrs/ICDAR2019-SROIE", split="test", keep=lambda r: True,
               text=lambda r: " ".join(r["words"])),
    # German forms — XFUND, German subset
    "de": dict(path="nnul/xfund-multilingual", split="val", keep=lambda r: r["id"].startswith("de"),
               text=lambda r: " ".join(r["words"])),
    # Arabic invoices — synthetic tax invoices with ground truth (CC BY 4.0)
    "ar": dict(path="KhalfounMehdi/arabic-latin-invoices-synthetic", split="test",
               keep=lambda r: r["primary_lang"] == "ar", text=lambda r: _arabic_text(r)),
}


def _arabic_text(row):
    """Collect the raw printed values from the invoice's canonical JSON as reference text."""
    values = []

    def walk(node):
        if isinstance(node, dict):
            if "raw" in node and isinstance(node["raw"], str):
                values.append(node["raw"])
            else:
                for v in node.values():
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(json.loads(row["canonical"]))
    return "\n".join(values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=3)
    ap.add_argument("--out", default="samples")
    args = ap.parse_args()

    for lang, src in SOURCES.items():
        ds = load_dataset(src["path"], split=src["split"], streaming=True)
        os.makedirs(os.path.join(args.out, lang), exist_ok=True)
        saved = 0
        for i, row in enumerate(ds):
            if not src["keep"](row):
                continue
            name = f"{lang}_{saved + 1:02d}"
            row["image"].convert("RGB").save(os.path.join(args.out, lang, name + ".jpg"), quality=90)
            with open(os.path.join(args.out, lang, name + ".txt"), "w", encoding="utf-8") as f:
                f.write(src["text"](row))
            saved += 1
            if saved >= args.per_lang:
                break
        print(f"{lang}: saved {saved} samples from {src['path']}")


if __name__ == "__main__":
    main()
