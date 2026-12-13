"""Tesseract OCR wrapper and CER/WER evaluation helpers."""

from __future__ import annotations

import os
import shutil
import time
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

_COMMON_TESSERACT_PATHS: Tuple[str, ...] = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
)


def find_tesseract_exe() -> Optional[str]:
    """Locate tesseract.exe from PATH or standard Windows install paths."""
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    for candidate in _COMMON_TESSERACT_PATHS:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def configure_tesseract() -> str:
    """Import pytesseract, configure tesseract_cmd, and return the binary path."""
    import pytesseract  # type: ignore

    exe_path = find_tesseract_exe()
    if not exe_path:
        raise FileNotFoundError(
            "tesseract.exe not found. Install Tesseract OCR (UB-Mannheim.TesseractOCR) "
            "or add it to PATH."
        )
    pytesseract.pytesseract.tesseract_cmd = exe_path
    return exe_path


def _to_pil_rgb(img: Union[Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        scale = 255.0 if arr.max(initial=0.0) <= 1.0 + 1e-5 else 1.0
        arr = np.clip(arr * scale, 0.0, 255.0).round().astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L").convert("RGB")
    return Image.fromarray(arr, mode="RGB")


def run_ocr(img: Union[Image.Image, np.ndarray], lang: str = "eng") -> Dict[str, Any]:
    """Extract text, word/char counts, mean token confidence, and latency."""
    import pytesseract  # type: ignore

    configure_tesseract()
    pil_img = _to_pil_rgb(img)

    t0 = time.perf_counter()
    data = pytesseract.image_to_data(
        pil_img,
        lang=lang,
        output_type=pytesseract.Output.DICT,
    )
    text = pytesseract.image_to_string(pil_img, lang=lang).strip()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    confs = []
    words = []
    for raw_txt, raw_conf in zip(data.get("text", []), data.get("conf", [])):
        token = str(raw_txt).strip()
        if token:
            words.append(token)
        try:
            c_val = float(raw_conf)
            if c_val >= 0.0 and token:
                confs.append(c_val)
        except (TypeError, ValueError):
            pass

    mean_conf = float(sum(confs) / len(confs)) if confs else 0.0
    char_count = len("".join(text.split()))
    return {
        "text": text,
        "word_count": len(words),
        "char_count": char_count,
        "mean_conf": mean_conf,
        "latency_ms": latency_ms,
    }


def _levenshtein(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute standard Levenshtein edit distance between two sequences."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i, ca in enumerate(seq_a, start=1):
        curr = [i]
        for j, cb in enumerate(seq_b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[m]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) normalized by reference character length."""
    ref = " ".join(reference.split())
    hyp = " ".join(hypothesis.split())
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(list(ref), list(hyp)) / float(len(ref))


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) normalized by reference word count."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / float(len(ref_words))
