import os

import numpy as np
import pytest
from PIL import Image

from idp_core.ocr_preprocessing import preprocess_ocr_image
from idp_core.text_preprocessing import clean_text, chunk_text


def test_preprocess_accepts_rgb_array():
    out = preprocess_ocr_image(np.full((50, 80, 3), 255, np.uint8))
    assert out.ndim == 2 and out.shape == (100, 160)  # small images are upscaled 2x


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


def test_small_image_is_upscaled():
    out = preprocess_ocr_image(np.full((400, 600, 3), 255, np.uint8))
    assert out.shape == (800, 1200)


def test_arabic_sample_ink_survives_preprocessing():
    import cv2
    path = os.path.join(os.path.dirname(__file__), "..", "samples", "ar", "ar_01.jpg")
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    out = preprocess_ocr_image(path)
    out = cv2.resize(out, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_AREA)
    ink = gray < 128
    assert ((out < 128) & ink).sum() / ink.sum() >= 0.995
