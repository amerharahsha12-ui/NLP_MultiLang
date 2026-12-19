import pandas as pd
from PIL import Image

from experiments import ocr_bench
from experiments.ocr_bench import benchmark, summarize

IMG = Image.new("RGB", (20, 20), "white")
SAMPLES = [{"id": "de_001", "image": IMG, "reference": "Rechnung Nummer 42", "lang": "de", "source": "x"},
           {"id": "ar_001", "image": IMG, "reference": "فاتورة رقم 42", "lang": "ar", "source": "y"}]


class Perfect:
    name = "perfect"

    def read(self, image, lang):
        return {s["lang"]: s["reference"] for s in SAMPLES}[lang]


class Broken:
    name = "broken"

    def read(self, image, lang):
        if lang == "ar":
            raise RuntimeError("model crashed")
        return "Rechnung Numer 42"


def test_benchmark_rows_and_scores():
    df = benchmark([Perfect()], SAMPLES)
    assert len(df) == 2 and (df["cer"] == 0).all() and (df["wer"] == 0).all()
    assert {"engine", "lang", "doc", "cer", "wer", "seconds", "error", "text"} <= set(df.columns)


def test_engine_error_is_recorded_and_run_continues():
    df = benchmark([Broken(), Perfect()], SAMPLES)
    bad = df[(df.engine == "broken") & (df.lang == "ar")].iloc[0]
    assert "model crashed" in bad["error"] and bad["cer"] == 1.0
    ok = df[(df.engine == "broken") & (df.lang == "de")].iloc[0]
    assert 0 < ok["cer"] < 0.1 and ok["error"] == ""
    assert len(df) == 4


def test_summarize_means_per_engine_and_language():
    s = summarize(benchmark([Perfect(), Broken()], SAMPLES))
    assert isinstance(s, pd.DataFrame)
    assert s.loc[("broken", "ar"), "cer"] == 1.0 and s.loc[("perfect", "de"), "cer"] == 0.0


def test_run_writes_outputs(tmp_path):
    from experiments.ocr_bench import run

    loader = lambda lang, limit: [s for s in SAMPLES if s["lang"] == lang]
    run(str(tmp_path), engines=[Perfect(), Broken()], loader=loader)
    for f in ("ocr_per_document.csv", "ocr_summary.csv", "ocr_outputs.jsonl", "ocr_cer.png"):
        assert (tmp_path / f).exists()


def test_vlm_dtype_avoids_fp16():
    import torch

    from experiments.ocr_bench import vlm_dtype
    assert vlm_dtype(bf16_supported=True) == torch.bfloat16
    assert vlm_dtype(bf16_supported=False) == torch.float32


def test_benchmark_releases_each_engine_before_the_next():
    events = []

    class Closable(Perfect):
        def __init__(self, name):
            self.name = name

        def read(self, image, lang):
            events.append(("read", self.name))
            return super().read(image, lang)

        def close(self):
            events.append(("close", self.name))

    benchmark([Closable("a"), Closable("b")], SAMPLES)
    assert events.index(("close", "a")) < events.index(("read", "b"))
    assert events[-1] == ("close", "b")


def test_vlm_retries_with_a_smaller_image_after_out_of_memory():
    import torch

    from experiments.ocr_bench import QwenVLEngine

    sizes = []

    class FakeVLM(QwenVLEngine):
        def _generate(self, img):
            sizes.append(max(img.size))
            if len(sizes) == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return "text"

    eng = FakeVLM(max_side=1280)
    eng.model = object()
    assert eng.read(Image.new("RGB", (2000, 1000), "white"), "de") == "text"
    assert sizes[0] == 1280 and sizes[1] < 1280


def test_vlm_keeps_activations_off_the_first_gpu_when_there_are_two():
    from experiments.ocr_bench import vlm_device_map

    assert vlm_device_map(2) == "balanced_low_0"
    assert vlm_device_map(1) == "auto"


def test_failed_engine_language_cells_are_left_out_of_the_plots():
    import pandas as pd

    per_doc = pd.DataFrame([
        {"engine": "VLM", "lang": "ar", "cer": 1.0, "wer": 1.0, "seconds": 1.5, "error": "OutOfMemoryError"},
        {"engine": "VLM", "lang": "en", "cer": 0.4, "wer": 0.6, "seconds": 26.0, "error": ""},
        {"engine": "Tess", "lang": "ar", "cer": 0.3, "wer": 0.4, "seconds": 2.0, "error": ""},
        {"engine": "Tess", "lang": "en", "cer": 0.5, "wer": 0.7, "seconds": 1.0, "error": ""},
    ])
    failed = ocr_bench.failed_cells(per_doc)
    assert failed == {("VLM", "ar")}
    grid = ocr_bench.plot_grid(ocr_bench.summarize(per_doc).reset_index(), "seconds", failed)
    assert pd.isna(grid.loc["VLM", "ar"]) and grid.loc["VLM", "en"] == 26.0
