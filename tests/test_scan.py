"""Scan upload: validation and the no-fake-prediction rule. Not a medical diagnosis."""
import io

import numpy as np
from PIL import Image

from src import scan


def _png(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="PNG")
    return b.getvalue()


def test_garbage_is_rejected():
    r = scan.analyse_scan(b"not an image")
    assert not r.ok and r.p is None


def test_tiny_image_is_rejected():
    r = scan.analyse_scan(_png(np.zeros((10, 10), dtype=np.uint8)))
    assert not r.ok


def test_no_model_means_no_prediction(monkeypatch, tmp_path):
    monkeypatch.setattr(scan, "SCAN_MODEL", tmp_path / "missing.keras")
    r = scan.analyse_scan(_png(np.zeros((128, 128), dtype=np.uint8)))
    assert r.ok and r.p is None and "no prediction" in r.message.lower()
    assert r.grayscale_like


def test_colour_image_warns(monkeypatch, tmp_path):
    monkeypatch.setattr(scan, "SCAN_MODEL", tmp_path / "missing.keras")
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[..., 0] = 200
    r = scan.analyse_scan(_png(arr))
    assert r.ok and r.warnings
