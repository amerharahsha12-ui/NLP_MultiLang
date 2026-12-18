import cv2
import numpy as np
from PIL import Image

MIN_SHORT_SIDE = 1500


def _to_gray(image_path_or_obj):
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
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Unsupported image shape: {img.shape}")


def preprocess_ocr_image(image_path_or_obj):
    gray = _to_gray(image_path_or_obj)
    if min(gray.shape) < MIN_SHORT_SIDE:
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.fastNlMeansDenoising(gray, h=7)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(denoised)
