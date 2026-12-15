"""Prior PCD extraction and ONNX 4-Ch shadow removal inference.

Uses bit-exact ``compute_illumination_prior`` (``ref_size=640``,
``mode="legacy_abs"``) matching ``shadowremoval-main/src/classical_prior.py``
and ``training/Training_SD7K_Standalone.ipynb``.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ONNX_PATH = os.environ.get(
    "DOCSHADOW_ONNX_PATH",
    os.path.join(_BASE_DIR, "models", "shadow_removal_sd7k_hybrid.onnx"),
)
DEFAULT_ONNX_3CH_PATH = os.environ.get(
    "DOCSHADOW_ONNX_3CH_PATH",
    os.path.join(_BASE_DIR, "models", "shadow_removal_sd7k_3ch.onnx"),
)


def _odd_kernel(size: float, min_size: int = 3) -> int:
    k = max(min_size, int(round(size)))
    return k if k % 2 == 1 else k + 1


def _to_uint8_rgb(img_rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(img_rgb)
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if arr.max(initial=0.0) <= 1.0 + 1e-5 else 1.0
        return np.clip(arr * scale, 0.0, 255.0).round().astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def compute_illumination_prior(
    img_rgb: np.ndarray,
    ref_size: int = 640,
    mode: str = "legacy_abs",
    bth_abs_thresh: float = 15.0,
    bth_rel_thresh: float = 0.20,
) -> np.ndarray:
    """Compute normalized classical illumination prior map ``Prior_PCD`` in ``[0, 1]``."""
    rgb_u8 = _to_uint8_rgb(img_rgb)
    orig_h, orig_w = rgb_u8.shape[:2]

    scale = min(1.0, float(ref_size) / float(max(orig_h, orig_w)))
    if scale < 1.0:
        work_rgb = cv2.resize(
            rgb_u8,
            (max(16, round(orig_w * scale)), max(16, round(orig_h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work_rgb = rgb_u8

    wh, ww = work_rgb.shape[:2]
    work_ref = float(max(wh, ww))

    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB)
    l_u8 = lab[..., 0]
    l_f = l_u8.astype(np.float32)

    k_text = _odd_kernel(work_ref * (15.0 / 640.0), min_size=5)
    se_text = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_text, k_text))
    l_closed = cv2.morphologyEx(l_u8, cv2.MORPH_CLOSE, se_text).astype(np.float32)
    bth = np.maximum(l_closed - l_f, 0.0)

    if mode == "relative":
        text_mask = (bth / (l_closed + 1.0)) > bth_rel_thresh
    elif mode == "legacy_abs":
        text_mask = bth > bth_abs_thresh
    else:
        raise ValueError(f"Unknown prior mode '{mode}'. Use 'legacy_abs' or 'relative'.")

    k_med = _odd_kernel(work_ref * (19.0 / 640.0), min_size=5)
    l_med = cv2.medianBlur(l_u8, k_med).astype(np.float32)
    bg_local = np.where(text_mask, l_med, l_f)
    k_med2 = _odd_kernel(work_ref * (11.0 / 640.0), min_size=3)
    bg_local_med = cv2.medianBlur(
        np.clip(bg_local, 0, 255).astype(np.uint8),
        k_med2,
    ).astype(np.float32)
    bg_local = np.where(text_mask, bg_local_med, bg_local)

    sigma_local = max(2.0, work_ref * (5.0 / 640.0))
    bg_local = cv2.GaussianBlur(bg_local, (0, 0), sigmaX=sigma_local, sigmaY=sigma_local)

    k_bright = _odd_kernel(work_ref * (80.0 / 640.0), min_size=15)
    se_bright = cv2.getStructuringElement(cv2.MORPH_RECT, (k_bright, k_bright))
    bg_bright = cv2.dilate(bg_local, se_bright)
    sigma_bright = max(6.0, work_ref * (21.0 / 640.0))
    bg_bright = cv2.GaussianBlur(bg_bright, (0, 0), sigmaX=sigma_bright, sigmaY=sigma_bright)

    prior_work = np.clip(bg_local / np.maximum(bg_bright, 1e-3), 0.0, 1.0).astype(np.float32)

    if (wh, ww) != (orig_h, orig_w):
        prior = cv2.resize(prior_work, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        prior = np.clip(prior, 0.0, 1.0).astype(np.float32)
    else:
        prior = prior_work
    return prior


def prior_to_heatmap_rgb(prior: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] prior map into an RGB heatmap visualization."""
    p_u8 = (
        np.clip(np.asarray(prior, dtype=np.float32) * 255.0, 0.0, 255.0)
        .round()
        .astype(np.uint8)
    )
    bgr = cv2.applyColorMap(p_u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_onnx_session(model_path: Optional[str] = None) -> ort.InferenceSession:
    """Load the 4-Ch ONNX shadow removal model on CPUExecutionProvider."""
    path = model_path or DEFAULT_ONNX_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"ONNX model not found at '{path}'. Download shadow_removal_sd7k_hybrid.onnx "
            "from https://github.com/devreonid/DocShadowCleaner/releases and place it in models/."
        )
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def load_onnx_3ch_session(model_path: Optional[str] = None) -> Optional[ort.InferenceSession]:
    """Load the optional 3-Ch DL-only ONNX model for ablation comparison (returns None if missing)."""
    path = model_path or DEFAULT_ONNX_3CH_PATH
    if not os.path.isfile(path):
        return None
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def run_shadow_removal_detailed(
    img_rgb: np.ndarray,
    session: ort.InferenceSession,
    img_size: int = 512,
    prior_full: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run ONNX (auto-detecting 3-Ch vs 4-Ch) + Bicubic Residual Upsampling with per-stage timings."""
    t0 = time.perf_counter()
    rgb_u8 = _to_uint8_rgb(img_rgb)
    orig_h, orig_w = rgb_u8.shape[:2]
    img_f = rgb_u8.astype(np.float32) / 255.0

    in_shape = session.get_inputs()[0].shape
    in_ch = int(in_shape[1]) if len(in_shape) >= 2 and isinstance(in_shape[1], int) else 4

    img_low = cv2.resize(img_f, (img_size, img_size), interpolation=cv2.INTER_AREA)

    if in_ch == 4:
        t_prior0 = time.perf_counter()
        if prior_full is None:
            prior_full = compute_illumination_prior(rgb_u8, ref_size=640, mode="legacy_abs")
        prior_ms = (time.perf_counter() - t_prior0) * 1000.0
        prior_low = cv2.resize(prior_full, (img_size, img_size), interpolation=cv2.INTER_AREA)
        x_in = np.concatenate([img_low, prior_low[..., None]], axis=-1)
    else:
        prior_ms = 0.0
        x_in = img_low

    x_tensor = np.transpose(x_in, (2, 0, 1))[None, ...].astype(np.float32)

    t_onnx0 = time.perf_counter()
    outputs = session.run(["pred", "delta"], {"input": x_tensor})
    onnx_ms = (time.perf_counter() - t_onnx0) * 1000.0

    t_up0 = time.perf_counter()
    delta_low = np.transpose(outputs[1][0], (1, 2, 0)).astype(np.float32)
    delta_full = cv2.resize(delta_low, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    pred_full = np.clip(img_f + delta_full, 0.0, 1.0)
    pred_full_u8 = np.round(pred_full * 255.0).astype(np.uint8)
    if prior_full is None:
        prior_full = compute_illumination_prior(rgb_u8, ref_size=640, mode="legacy_abs")
    prior_vis_u8 = prior_to_heatmap_rgb(prior_full)
    upsample_ms = (time.perf_counter() - t_up0) * 1000.0

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "in_channels": in_ch,
        "pred_u8": pred_full_u8,
        "prior_full": prior_full,
        "prior_vis_u8": prior_vis_u8,
        "latency_ms": latency_ms,
        "prior_ms": prior_ms,
        "onnx_ms": onnx_ms,
        "upsample_ms": upsample_ms,
    }


def run_shadow_removal(
    img_rgb: np.ndarray,
    session: ort.InferenceSession,
    img_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run Prior PCD + ONNX 4-Ch inference + Bicubic Residual Upsampling.

    Returns ``(pred_full_u8, prior_full, prior_vis_u8, latency_ms)``.
    """
    res = run_shadow_removal_detailed(img_rgb, session, img_size=img_size)
    return (
        res["pred_u8"],
        res["prior_full"],
        res["prior_vis_u8"],
        float(res["latency_ms"]),
    )


def compute_document_metrics(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    prior_map: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute 6 no-reference document quality metrics (uniformity, gap, sharpness, color cast, shift)."""
    b_u8 = _to_uint8_rgb(before_rgb)
    a_u8 = _to_uint8_rgb(after_rgb)
    if b_u8.shape[:2] != a_u8.shape[:2]:
        b_u8 = cv2.resize(b_u8, (a_u8.shape[1], a_u8.shape[0]), interpolation=cv2.INTER_AREA)

    lab_before = cv2.cvtColor(b_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_after = cv2.cvtColor(a_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    l_before = lab_before[..., 0] * (100.0 / 255.0)
    l_after = lab_after[..., 0] * (100.0 / 255.0)

    bg_before = cv2.GaussianBlur(l_before, (0, 0), sigmaX=9.0, sigmaY=9.0)
    bg_after = cv2.GaussianBlur(l_after, (0, 0), sigmaX=9.0, sigmaY=9.0)

    g_before = cv2.cvtColor(b_u8, cv2.COLOR_RGB2GRAY)
    g_after = cv2.cvtColor(a_u8, cv2.COLOR_RGB2GRAY)
    sharp_before = float(cv2.Laplacian(g_before, cv2.CV_64F).var())
    sharp_after = float(cv2.Laplacian(g_after, cv2.CV_64F).var())

    if prior_map is None:
        prior_map = compute_illumination_prior(b_u8, ref_size=640, mode="legacy_abs")
    prior_arr = np.asarray(prior_map, dtype=np.float32)
    if prior_arr.shape[:2] != a_u8.shape[:2]:
        prior_arr = cv2.resize(prior_arr, (a_u8.shape[1], a_u8.shape[0]), interpolation=cv2.INTER_LINEAR)

    shadow_mask = prior_arr < 0.85
    non_shadow_mask = ~shadow_mask
    shadow_area_pct = float(shadow_mask.mean() * 100.0)

    if int(shadow_mask.sum()) >= 16 and int(non_shadow_mask.sum()) >= 16:
        shadow_gap_before = float(abs(bg_before[non_shadow_mask].mean() - bg_before[shadow_mask].mean()))
        shadow_gap_after = float(abs(bg_after[non_shadow_mask].mean() - bg_after[shadow_mask].mean()))
    else:
        shadow_gap_before = 0.0
        shadow_gap_after = 0.0

    # Paper color neutrality (distance from neutral gray/white a=128, b=128 in blurred CIELAB)
    ab_b_blur = cv2.GaussianBlur(lab_before[..., 1:3], (0, 0), sigmaX=7.0, sigmaY=7.0) - 128.0
    ab_a_blur = cv2.GaussianBlur(lab_after[..., 1:3], (0, 0), sigmaX=7.0, sigmaY=7.0) - 128.0
    color_cast_before = float(np.sqrt(np.sum(ab_b_blur ** 2, axis=-1)).mean())
    color_cast_after = float(np.sqrt(np.sum(ab_a_blur ** 2, axis=-1)).mean())

    # Preservation of originally clean (non-shadow) pixels
    if int(non_shadow_mask.sum()) >= 16:
        diff_rgb = np.abs(a_u8.astype(np.float32) - b_u8.astype(np.float32))
        non_shadow_shift = float(diff_rgb[non_shadow_mask].mean())
    else:
        non_shadow_shift = 0.0

    return {
        "shadow_area_pct": shadow_area_pct,
        "bg_std_before": float(bg_before.std()),
        "bg_std_after": float(bg_after.std()),
        "shadow_gap_before": shadow_gap_before,
        "shadow_gap_after": shadow_gap_after,
        "sharpness_before": sharp_before,
        "sharpness_after": sharp_after,
        "color_cast_before": color_cast_before,
        "color_cast_after": color_cast_after,
        "non_shadow_shift": non_shadow_shift,
        "brightness_gain": float(l_after.mean() - l_before.mean()),
    }


def apply_scanner_polish(
    img_rgb: np.ndarray,
    mode: str = "Natural",
    contrast: float = 1.0,
) -> np.ndarray:
    """Apply optional non-destructive scanner post-processing to uint8 RGB output.

    The ``contrast`` slider (0.80..1.50) acts as a mode-specific strength control:
    - ``Natural``       -> global Contrast
    - ``Sharpen Text``  -> Sharpness (CLAHE blend + Unsharp Mask strength)
    - ``Crisp B&W Scan``-> Ink Darkness (threshold pivot + slope)
    """
    rgb_u8 = _to_uint8_rgb(img_rgb)
    strength = float(np.clip(contrast, 0.5, 2.0))
    norm = float(np.clip((strength - 0.80) / 0.70, 0.0, 1.0))

    if mode == "Natural":
        if abs(strength - 1.0) <= 1e-3:
            return rgb_u8
        out = np.clip((rgb_u8.astype(np.float32) - 128.0) * strength + 128.0, 0.0, 255.0)
        return out.round().astype(np.uint8)

    if mode == "Sharpen Text":
        h, w = rgb_u8.shape[:2]
        lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
        l_ch = lab[..., 0]
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l_ch).astype(np.float32)
        clahe_blend = 0.25 + 0.55 * norm
        lab[..., 0] = np.clip(
            clahe_blend * l_clahe + (1.0 - clahe_blend) * l_ch.astype(np.float32),
            0.0,
            255.0,
        ).round().astype(np.uint8)
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        sigma = max(1.5, float(max(h, w)) / 900.0)
        blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=sigma, sigmaY=sigma)
        usm_amount = 0.50 + 1.80 * norm
        return cv2.addWeighted(enhanced, 1.0 + usm_amount, blur, -usm_amount, 0)

    if mode == "Crisp B&W Scan":
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray).astype(np.float32)
        pivot = 100.0 + 45.0 * norm
        gain = 1.20 + 0.75 * norm
        bw = np.clip((enhanced - pivot) * gain + 145.0, 0.0, 255.0).round().astype(np.uint8)
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2RGB)

    return rgb_u8
