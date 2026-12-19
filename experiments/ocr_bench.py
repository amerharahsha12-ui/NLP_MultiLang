import os
import time

import numpy as np
import pandas as pd

from experiments.metrics import cer, wer

TESS_LANG = {"ar": "ara", "de": "deu", "en": "eng"}
EASY_LANG = {"ar": ["ar", "en"], "de": ["de", "en"], "en": ["en"]}
VLM_PROMPT = ("Transcribe all the text in this document image exactly as written, in its original "
              "language and reading order. Output only the text, without explanations or markdown.")


class TesseractEngine:
    def __init__(self, preprocess: bool = False):
        self.preprocess = preprocess
        self.name = "Tesseract (LSTM)" + (" + preprocessing" if preprocess else "")

    def read(self, image, lang):
        import pytesseract

        img = image
        if self.preprocess:
            from idp_core.ocr_preprocessing import preprocess_ocr_image

            img = preprocess_ocr_image(image)
        return pytesseract.image_to_string(img, lang=TESS_LANG[lang], config="--psm 3")


class EasyOCREngine:
    name = "EasyOCR (CRNN)"

    def __init__(self):
        self.readers = {}

    def read(self, image, lang):
        import easyocr

        if lang not in self.readers:
            self.readers[lang] = easyocr.Reader(EASY_LANG[lang], gpu=_cuda())
        lines = self.readers[lang].readtext(np.asarray(image.convert("RGB")), detail=0, paragraph=True)
        return "\n".join(lines)

    def close(self):
        self.readers = {}


class QwenVLEngine:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct", max_side: int = 1280,
                 max_new_tokens: int = 1024):
        self.model_name, self.max_side, self.max_new_tokens = model_name, max_side, max_new_tokens
        self.name = model_name.split("/")[-1] + " (VLM)"
        self.model = None

    def _load(self):
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as VLM
        except ImportError:
            from transformers import AutoModelForImageTextToText as VLM
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.model = VLM.from_pretrained(self.model_name, torch_dtype=vlm_dtype(),
                                         device_map=vlm_device_map(n_gpus)).eval()

    def read(self, image, lang):
        import torch

        if self.model is None:
            self._load()
        side = self.max_side
        while True:
            img = image.convert("RGB")
            scale = side / max(img.size)
            if scale < 1:
                img = img.resize((int(img.width * scale), int(img.height * scale)))
            try:
                return self._generate(img)
            except torch.cuda.OutOfMemoryError:
                _free_gpu()
                if side <= 640:
                    raise
                side = int(side * 0.75)

    def close(self):
        self.model = None
        _free_gpu()

    def _generate(self, img):
        import torch

        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_PROMPT}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[img], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      repetition_penalty=1.05)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def vlm_device_map(n_gpus: int) -> str:
    return "balanced_low_0" if n_gpus > 1 else "auto"


def _free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def vlm_dtype(bf16_supported: bool | None = None):
    import torch

    if bf16_supported is None:
        bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return torch.bfloat16 if bf16_supported else torch.float32


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def benchmark(engines, samples) -> pd.DataFrame:
    rows = []
    for engine in engines:
        for s in samples:
            t0 = time.time()
            try:
                text, error = engine.read(s["image"], s["lang"]), ""
            except Exception as exc:
                text, error = "", f"{type(exc).__name__}: {exc}"
            secs = time.time() - t0
            rows.append({"engine": engine.name, "lang": s["lang"], "doc": s["id"], "source": s.get("source", ""),
                         "cer": 1.0 if error else cer(s["reference"], text, s["lang"]),
                         "wer": 1.0 if error else wer(s["reference"], text, s["lang"]),
                         "seconds": round(secs, 2), "error": error, "text": text})
            print(f"{engine.name:32s} {s['id']} CER={rows[-1]['cer']:.3f} {secs:.1f}s {error[:60]}")
        if hasattr(engine, "close"):
            engine.close()
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["engine", "lang"])[["cer", "wer", "seconds"]].mean().round(4)


def failed_cells(per_doc: pd.DataFrame) -> set:
    errors = per_doc.assign(failed=per_doc["error"].fillna("").astype(str) != "")
    every = errors.groupby(["engine", "lang"])["failed"].all()
    return set(every[every].index)


def plot_grid(summary: pd.DataFrame, metric: str, failed: set) -> pd.DataFrame:
    grid = summary.pivot(index="engine", columns="lang", values=metric)
    for engine, lang in failed:
        if engine in grid.index and lang in grid.columns:
            grid.loc[engine, lang] = float("nan")
    return grid


def default_engines():
    return [TesseractEngine(False), TesseractEngine(True), EasyOCREngine(), QwenVLEngine()]


def run(out_dir: str, quick: bool = False, per_lang: int = 15, engines=None, loader=None) -> pd.DataFrame:
    from experiments.data import LANGS, load_ocr_samples

    loader = loader or load_ocr_samples
    os.makedirs(out_dir, exist_ok=True)
    samples = [s for lang in LANGS for s in loader(lang, limit=2 if quick else per_lang)]
    df = benchmark(engines or default_engines(), samples)
    df.drop(columns=["text"]).to_csv(os.path.join(out_dir, "ocr_per_document.csv"), index=False)
    df.to_json(os.path.join(out_dir, "ocr_outputs.jsonl"), orient="records", lines=True, force_ascii=False)
    summary = summarize(df)
    summary.to_csv(os.path.join(out_dir, "ocr_summary.csv"))
    plot(summary.reset_index(), out_dir, failed_cells(df))
    return summary


def plot(summary: pd.DataFrame, out_dir: str, failed: set = frozenset()) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for metric, label in [("cer", "Character error rate (lower is better)"), ("seconds", "Seconds per page")]:
        grid = plot_grid(summary, metric, failed)
        ax = grid.plot.bar(figsize=(9, 4.5), rot=10)
        ax.set_ylabel(label)
        ax.set_title(f"OCR on real documents — {metric.upper()}")
        for c, lang in zip(ax.containers, grid.columns):
            ax.bar_label(c, labels=["" if pd.isna(v) else f"{v:.2f}" for v in grid[lang]], fontsize=7)
        langs = list(grid.columns)
        for engine, lang in failed:
            if engine in grid.index and lang in langs:
                x = list(grid.index).index(engine) + (langs.index(lang) - (len(langs) - 1) / 2) * 0.5 / len(langs)
                ax.text(x, ax.get_ylim()[1] * 0.02, "failed (out of memory)", rotation=90, ha="center",
                        va="bottom", fontsize=8, color="#555555")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"ocr_{metric}.png"), dpi=150)
        plt.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ocr")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--per-lang", type=int, default=15)
    a = ap.parse_args()
    print(run(a.out, quick=a.quick, per_lang=a.per_lang))
