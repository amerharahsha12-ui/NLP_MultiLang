import numpy as np
import pytest
from PIL import Image

from idp_core.ocr_preprocessing import preprocess_ocr_image
from idp_core.text_preprocessing import clean_text, chunk_text


def test_preprocess_accepts_rgb_array():
    out = preprocess_ocr_image(np.full((50, 80, 3), 255, np.uint8))
    assert out.ndim == 2 and out.shape == (50, 80)


def test_preprocess_accepts_grayscale_array():
    assert preprocess_ocr_image(np.full((50, 80), 255, np.uint8)).ndim == 2


def test_preprocess_accepts_pil_image():
    assert preprocess_ocr_image(Image.new("RGB", (80, 50), "white")).ndim == 2


def test_clean_text_keeps_three_languages():
    assert clean_text("مرحبا  Hello  Grüße ★") == "مرحبا Hello Grüße"


def test_chunk_text_overlap():
    chunks = chunk_text(" ".join(str(i) for i in range(10)), chunk_size=4, overlap=1)
    assert chunks[0] == "0 1 2 3" and chunks[1] == "3 4 5 6"


def test_chunk_text_no_redundant_tail():
    chunks = chunk_text(" ".join(str(i) for i in range(10)), chunk_size=4, overlap=1)
    assert chunks[-1] == "6 7 8 9"


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=3, overlap=3)


def test_chunk_text_empty():
    assert chunk_text("") == []
