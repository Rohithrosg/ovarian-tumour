"""Scan image upload (CT or ultrasound). Research prototype. Not a medical diagnosis.

Honest status: the paper's data are blood tests and tumour markers, with no images. A scan
classifier needs a labelled benign/malignant scan dataset, which this project does not have.
So no scan model is installed, and `analyse_scan` returns NO prediction rather than a made-up
one. If a model is later trained on a real labelled dataset and saved as
`models/scan_model.keras`, `analyse_scan` will use it (input 224x224 grey, output p malignant).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, UnidentifiedImageError

from src import config as C

SCAN_MODEL = C.MODELS_DIR / "scan_model.keras"
MAX_BYTES = 10 * 1024 * 1024
MIN_SIDE = 64
STATUS_NO_MODEL = ("No scan model is installed, so no prediction is made. This project has no "
                   "labelled benign/malignant scan dataset. Use the blood-marker check for a "
                   "prediction.")


@dataclass
class ScanResult:
    ok: bool
    width: int = 0
    height: int = 0
    grayscale_like: bool = False
    warnings: list = field(default_factory=list)
    p: float | None = None          # malignancy probability, only if a real model exists
    message: str = ""
    disclaimer: str = C.DISCLAIMER


def model_available() -> bool:
    return SCAN_MODEL.exists()


def analyse_scan(data: bytes) -> ScanResult:
    """Validate an uploaded image; predict only if a trained scan model exists."""
    if len(data) > MAX_BYTES:
        return ScanResult(False, message="File is larger than 10 MB.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return ScanResult(False, message="This file is not a readable image (use JPG or PNG).")
    w, h = img.size
    if min(w, h) < MIN_SIDE:
        return ScanResult(False, w, h, message=f"Image is too small ({w}x{h}).")
    rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
    gray_like = bool(np.abs(rgb[..., 0] - rgb[..., 1]).mean() < 6 and
                     np.abs(rgb[..., 1] - rgb[..., 2]).mean() < 6)
    res = ScanResult(True, w, h, gray_like)
    if not gray_like:
        res.warnings.append("The image is coloured. Medical scans are normally grey; this may "
                            "be a screenshot or a photo of a screen.")
    if not (2 / 3 <= w / h <= 3 / 2):
        res.warnings.append("Unusual shape. Screenshots with several images or captions cannot "
                            "be analysed; upload one cropped scan.")
    if not model_available():
        res.message = STATUS_NO_MODEL
        return res
    import tensorflow as tf
    model = tf.keras.models.load_model(SCAN_MODEL)
    x = np.asarray(img.convert("L").resize((224, 224)), dtype="float32")[None, ..., None] / 255.0
    res.p = float(model.predict(x, verbose=0).ravel()[0])
    res.message = "Prediction from the scan model. See its validation report for accuracy."
    return res
