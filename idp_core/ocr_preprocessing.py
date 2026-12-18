import cv2
import numpy as np
from PIL import Image

MIN_SHORT_SIDE = 1500  # pixels; smaller images are upscaled 2x before OCR


def _to_gray(image_path_or_obj):
    """Load a path, PIL image or numpy array and return a 2-D uint8 grayscale array."""
    if isinstance(image_path_or_obj, str):
        img = cv2.imread(image_path_or_obj)
        if img is None:
            raise ValueError("Could not load image. Check the file path or format.")
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if isinstance(image_path_or_obj, Image.Image):
        image_path_or_obj = image_path_or_obj.convert("RGB")
    img = np.asarray(image_path_or_obj)
    if img is None or img.size == 0:
        raise ValueError("Empty image.")
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    if img.ndim == 3 and img.shape[2] == 3:
        # Arrays from PIL / Gradio are RGB (OpenCV's own loader is handled above).
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Unsupported image shape: {img.shape}")


def preprocess_ocr_image(image_path_or_obj):
    """
    Image preprocessing pipeline to improve OCR accuracy:
    1. Convert image to grayscale (accepts a file path, PIL image, RGB/RGBA or grayscale array)
       and upscale small images 2x.
    2. Remove noise and artifacts (Denoising).
    3. Enhance contrast (CLAHE) to highlight overlapping characters.
    """
    gray = _to_gray(image_path_or_obj)
    if min(gray.shape) < MIN_SHORT_SIDE:
        # Tesseract reads small glyphs (e.g. Arabic letter dots) much better at higher resolution.
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.fastNlMeansDenoising(gray, h=7)  # mild: strong denoising erases small strokes
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(denoised)
