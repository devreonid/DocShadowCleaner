"""FastAPI backend for the DocShadow Cleaner Pocket Desktop App."""

from __future__ import annotations

import base64
import csv
import io
import os
import sys
import time
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_STATIC_DIR = os.path.join(_ROOT_DIR, "static")

if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from core.auto_crop import (  # noqa: E402
    detect_document,
    scan_document,
    validate_manual_points,
)
from core.inference import (  # noqa: E402
    apply_scanner_polish,
    compute_document_metrics,
    compute_illumination_prior,
    load_onnx_3ch_session,
    load_onnx_session,
    prior_to_heatmap_rgb,
    run_shadow_removal_detailed,
)
from core.ocr_utils import compute_cer, compute_wer, run_ocr  # noqa: E402

_MAX_SESSIONS = 32
_SESSIONS: Dict[str, Dict[str, Any]] = {}
_ONNX_SESSION = None
_ONNX_SESSION_3CH = None

app = FastAPI(title="DocShadow Cleaner Pocket API")
if os.path.isdir(_STATIC_DIR):
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


class ProcessRequest(BaseModel):
    session_id: str
    auto_crop: bool = True
    manual_pts: Optional[List[List[float]]] = None
    scan_mode: str = "Natural"
    contrast: float = 1.0
    model_variant: str = "4ch"


class PolishRequest(BaseModel):
    session_id: str
    scan_mode: str = "Natural"
    contrast: float = 1.0


class RotateRequest(BaseModel):
    session_id: str
    clockwise: bool = True


class CompareModelsRequest(BaseModel):
    session_id: str
    scan_mode: str = "Natural"
    contrast: float = 1.0


class OcrRequest(BaseModel):
    session_id: str
    ground_truth: str = ""


class BatchExportRequest(BaseModel):
    session_ids: List[str]
    format: str = "zip"


def _get_onnx_session():
    global _ONNX_SESSION
    if _ONNX_SESSION is None:
        _ONNX_SESSION = load_onnx_session()
    return _ONNX_SESSION


def _get_onnx_session_3ch():
    global _ONNX_SESSION_3CH
    if _ONNX_SESSION_3CH is None:
        _ONNX_SESSION_3CH = load_onnx_3ch_session()
    return _ONNX_SESSION_3CH


def _encode_jpeg_url(rgb: np.ndarray, max_dim: int = 1600, quality: int = 92) -> str:
    pil_img = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    w, h = pil_img.size
    scale = min(1.0, float(max_dim) / float(max(w, h)))
    if scale < 1.0:
        pil_img = pil_img.resize(
            (max(16, round(w * scale)), max(16, round(h * scale))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _get_session(session_id: str) -> Dict[str, Any]:
    sess = _SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session expired or not found.")
    return sess


def _normalize_corners(corners: np.ndarray, w: int, h: int) -> List[List[float]]:
    return [
        [
            float(np.clip(corners[i, 0] / max(w - 1, 1), 0.0, 1.0)),
            float(np.clip(corners[i, 1] / max(h - 1, 1), 0.0, 1.0)),
        ]
        for i in range(4)
    ]


def _encode_export_jpeg(sess: Dict[str, Any]) -> bytes:
    """Encode the output at the highest JPEG quality that fits the uploaded file size.

    Quality stays within 60..95 so text remains readable, which means a heavily
    compressed upload can still produce a slightly larger output.
    """
    pil_img = Image.fromarray(sess["display_out_rgb"], mode="RGB")

    def encode(quality: int) -> bytes:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()

    max_bytes = sess["upload_bytes"]
    lo, hi = 60, 95
    best = encode(hi)
    if len(best) <= max_bytes:
        return best
    best = encode(lo)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        data = encode(mid)
        if len(data) <= max_bytes:
            lo, best = mid, data
        else:
            hi = mid
    return best


def _create_session_from_rgb(rgb: np.ndarray, name: str, upload_bytes: int) -> Dict[str, Any]:
    while len(_SESSIONS) >= _MAX_SESSIONS:
        oldest_key = next(iter(_SESSIONS))
        del _SESSIONS[oldest_key]

    h, w = rgb.shape[:2]
    corners, det = detect_document(rgb)
    prior_full = compute_illumination_prior(rgb, ref_size=640, mode="legacy_abs")
    prior_vis = prior_to_heatmap_rgb(prior_full)

    sid = uuid.uuid4().hex[:12]
    _SESSIONS[sid] = {
        "name": name,
        "upload_bytes": upload_bytes,
        "orig_rgb": rgb,
        "warped_rgb": rgb,
        "raw_out_rgb": None,
        "display_out_rgb": None,
        "prior_full": prior_full,
        "prior_vis_rgb": prior_vis,
        "detected_corners": corners,
        "crop_confident": bool(det.get("confident", False)),
        "ocr_in": None,
        "ocr_out": None,
        "scan_mode": "Natural",
        "contrast": 1.0,
    }
    return {
        "session_id": sid,
        "name": name,
        "width": int(w),
        "height": int(h),
        "orig_url": _encode_jpeg_url(rgb),
        "prior_url": _encode_jpeg_url(prior_vis, max_dim=1024, quality=88),
        "corners": _normalize_corners(corners, w, h),
        "confident": bool(det.get("confident", False)),
    }


@app.get("/")
def serve_index():
    return FileResponse(
        os.path.join(_STATIC_DIR, "index.html"),
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/scan")
def serve_scan():
    return FileResponse(
        os.path.join(_STATIC_DIR, "scan.html"),
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/load")
async def load_uploaded_image(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
    rgb = np.asarray(pil_img, dtype=np.uint8)
    return _create_session_from_rgb(rgb, file.filename or "document.png", len(raw))


@app.post("/api/rotate")
def rotate_document(req: RotateRequest):
    """Rotate the photo and any existing results by 90 degrees without re-running the model."""
    sess = _get_session(req.session_id)
    k = -1 if req.clockwise else 1
    rotated: Dict[int, np.ndarray] = {}  # several keys can share one array
    for key in (
        "orig_rgb",
        "warped_rgb",
        "raw_out_rgb",
        "raw_3ch_rgb",
        "raw_4ch_rgb",
        "display_out_rgb",
        "prior_full",
        "prior_vis_rgb",
    ):
        arr = sess.get(key)
        if arr is None:
            continue
        if id(arr) not in rotated:
            rotated[id(arr)] = np.ascontiguousarray(np.rot90(arr, k))
        sess[key] = rotated[id(arr)]

    orig_rgb = sess["orig_rgb"]
    h, w = orig_rgb.shape[:2]
    corners, det = detect_document(orig_rgb)
    sess["detected_corners"] = corners
    sess["crop_confident"] = bool(det.get("confident", False))
    sess["ocr_in"] = None
    sess["ocr_out"] = None

    payload: Dict[str, Any] = {
        "width": int(w),
        "height": int(h),
        "orig_url": _encode_jpeg_url(orig_rgb),
        "prior_url": _encode_jpeg_url(sess["prior_vis_rgb"], max_dim=1024, quality=88),
        "corners": _normalize_corners(corners, w, h),
        "confident": sess["crop_confident"],
    }
    out_rgb = sess["display_out_rgb"]
    if out_rgb is not None:
        oh, ow = out_rgb.shape[:2]
        sess["timings"].update(orig_size=f"{w}x{h}", out_size=f"{ow}x{oh}")
        payload.update(
            before_url=_encode_jpeg_url(sess["warped_rgb"]),
            after_url=_encode_jpeg_url(out_rgb),
            out_width=int(ow),
            out_height=int(oh),
        )
    return payload


@app.post("/api/process")
def process_document(req: ProcessRequest):
    sess = _get_session(req.session_id)
    orig_rgb: np.ndarray = sess["orig_rgb"]
    h, w = orig_rgb.shape[:2]

    manual_px: Optional[np.ndarray] = None
    if req.auto_crop and req.manual_pts is not None:
        norm_arr = np.asarray(req.manual_pts, dtype=np.float32).reshape(4, 2)
        px_arr = np.column_stack(
            [norm_arr[:, 0] * max(w - 1, 1), norm_arr[:, 1] * max(h - 1, 1)]
        ).astype(np.float32)
        try:
            manual_px = validate_manual_points(px_arr, orig_rgb.shape)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    t_crop0 = time.perf_counter()
    try:
        warped_rgb, _, crop_info = scan_document(
            orig_rgb,
            auto_crop=bool(req.auto_crop),
            manual_pts=manual_px,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    crop_ms = (time.perf_counter() - t_crop0) * 1000.0

    variant = (req.model_variant or "4ch").lower().strip()
    if variant not in ("3ch", "4ch"):
        variant = "4ch"

    if variant == "3ch":
        onnx_sess = _get_onnx_session_3ch()
        if onnx_sess is None:
            raise HTTPException(status_code=503, detail="3-Ch ONNX model (shadow_removal_sd7k_3ch.onnx) not available.")
        res = run_shadow_removal_detailed(warped_rgb, onnx_sess, prior_full=sess.get("prior_full"))
    else:
        onnx_sess = _get_onnx_session()
        res = run_shadow_removal_detailed(warped_rgb, onnx_sess)

    raw_out = res["pred_u8"]
    polished = apply_scanner_polish(raw_out, mode=req.scan_mode, contrast=req.contrast)
    metrics = compute_document_metrics(warped_rgb, polished, res["prior_full"])

    total_ms = crop_ms + float(res["latency_ms"])
    oh, ow = polished.shape[:2]

    timings_dict = {
        "crop_ms": round(crop_ms, 1),
        "prior_ms": round(float(res["prior_ms"]), 1),
        "onnx_ms": round(float(res["onnx_ms"]), 1),
        "upsample_ms": round(float(res["upsample_ms"]), 1),
        "total_ms": round(total_ms, 1),
        "crop_mode": crop_info.get("mode", "none"),
        "orig_size": f"{w}x{h}",
        "out_size": f"{ow}x{oh}",
    }
    metrics_dict = {k: round(float(v), 2) for k, v in metrics.items()}

    sess["warped_rgb"] = warped_rgb
    sess["model_variant"] = variant
    sess["raw_out_rgb"] = raw_out
    if variant == "3ch":
        sess["raw_3ch_rgb"] = raw_out
        sess["timings_3ch"] = timings_dict
        sess["raw_4ch_rgb"] = None
        sess["timings_4ch"] = None
    else:
        sess["raw_4ch_rgb"] = raw_out
        sess["timings_4ch"] = timings_dict
        sess["raw_3ch_rgb"] = None
        sess["timings_3ch"] = None
    sess["display_out_rgb"] = polished
    sess["prior_full"] = res["prior_full"]
    sess["prior_vis_rgb"] = res["prior_vis_u8"]
    sess["scan_mode"] = req.scan_mode
    sess["contrast"] = req.contrast
    sess["ocr_in"] = None
    sess["ocr_out"] = None
    sess["timings"] = timings_dict
    sess["metrics"] = metrics_dict

    return {
        "before_url": _encode_jpeg_url(warped_rgb),
        "after_url": _encode_jpeg_url(polished),
        "prior_url": _encode_jpeg_url(res["prior_vis_u8"], max_dim=1024, quality=88),
        "out_width": int(ow),
        "out_height": int(oh),
        "timings": timings_dict,
        "metrics": metrics_dict,
        "model_variant": variant,
        "has_3ch_model": _get_onnx_session_3ch() is not None,
    }


@app.post("/api/polish")
def polish_output(req: PolishRequest):
    sess = _get_session(req.session_id)
    raw_out = sess.get("raw_out_rgb")
    if raw_out is None:
        raise HTTPException(status_code=400, detail="Process document first.")
    polished = apply_scanner_polish(raw_out, mode=req.scan_mode, contrast=req.contrast)
    sess["display_out_rgb"] = polished
    sess["scan_mode"] = req.scan_mode
    sess["contrast"] = req.contrast
    metrics = compute_document_metrics(sess["warped_rgb"], polished, sess["prior_full"])
    metrics_dict = {k: round(float(v), 2) for k, v in metrics.items()}
    sess["metrics"] = metrics_dict

    out_payload: Dict[str, Any] = {
        "after_url": _encode_jpeg_url(polished),
        "metrics": metrics_dict,
    }
    raw_3ch = sess.get("raw_3ch_rgb")
    raw_4ch = sess.get("raw_4ch_rgb")
    if raw_3ch is not None and raw_4ch is not None:
        pol_3ch = apply_scanner_polish(raw_3ch, mode=req.scan_mode, contrast=req.contrast)
        pol_4ch = apply_scanner_polish(raw_4ch, mode=req.scan_mode, contrast=req.contrast)
        m_3ch = compute_document_metrics(sess["warped_rgb"], pol_3ch, sess["prior_full"])
        m_4ch = compute_document_metrics(sess["warped_rgb"], pol_4ch, sess["prior_full"])
        out_payload["after_3ch_url"] = _encode_jpeg_url(pol_3ch)
        out_payload["after_4ch_url"] = _encode_jpeg_url(pol_4ch)
        out_payload["metrics_3ch"] = {k: round(float(v), 2) for k, v in m_3ch.items()}
        out_payload["metrics_4ch"] = {k: round(float(v), 2) for k, v in m_4ch.items()}
    return out_payload


def _pick_winner(v3: float, v4: float, lower_better: bool = True, eps: float = 0.05) -> str:
    if abs(v3 - v4) <= eps:
        return "tie"
    if lower_better:
        return "3ch" if v3 < v4 else "4ch"
    return "3ch" if v3 > v4 else "4ch"


@app.post("/api/compare-models")
def compare_3ch_vs_4ch(req: CompareModelsRequest):
    sess = _get_session(req.session_id)
    if sess.get("raw_out_rgb") is None:
        raise HTTPException(status_code=400, detail="Process document first.")

    sess_3ch = _get_onnx_session_3ch()
    if sess_3ch is None:
        raise HTTPException(status_code=503, detail="3-Ch ONNX model (shadow_removal_sd7k_3ch.onnx) not available.")

    warped_rgb = sess["warped_rgb"]
    if sess.get("raw_4ch_rgb") is None:
        sess_4ch = _get_onnx_session()
        res4 = run_shadow_removal_detailed(warped_rgb, sess_4ch, prior_full=sess["prior_full"])
        sess["raw_4ch_rgb"] = res4["pred_u8"]
        sess["timings_4ch"] = {
            "prior_ms": round(float(res4["prior_ms"]), 1),
            "onnx_ms": round(float(res4["onnx_ms"]), 1),
            "upsample_ms": round(float(res4["upsample_ms"]), 1),
            "total_ms": round(float(res4["latency_ms"]), 1),
        }

    if sess.get("raw_3ch_rgb") is None:
        res3 = run_shadow_removal_detailed(warped_rgb, sess_3ch, prior_full=sess["prior_full"])
        sess["raw_3ch_rgb"] = res3["pred_u8"]
        sess["timings_3ch"] = {
            "prior_ms": round(float(res3["prior_ms"]), 1),
            "onnx_ms": round(float(res3["onnx_ms"]), 1),
            "upsample_ms": round(float(res3["upsample_ms"]), 1),
            "total_ms": round(float(res3["latency_ms"]), 1),
        }

    pol_3ch = apply_scanner_polish(sess["raw_3ch_rgb"], mode=req.scan_mode, contrast=req.contrast)
    pol_4ch = apply_scanner_polish(sess["raw_4ch_rgb"], mode=req.scan_mode, contrast=req.contrast)

    m3 = {k: round(float(v), 2) for k, v in compute_document_metrics(warped_rgb, pol_3ch, sess["prior_full"]).items()}
    m4 = {k: round(float(v), 2) for k, v in compute_document_metrics(warped_rgb, pol_4ch, sess["prior_full"]).items()}
    t3 = sess["timings_3ch"]
    t4 = sess["timings_4ch"]

    winners = {
        "bg_std": _pick_winner(m3["bg_std_after"], m4["bg_std_after"], lower_better=True, eps=0.05),
        "shadow_gap": _pick_winner(m3["shadow_gap_after"], m4["shadow_gap_after"], lower_better=True, eps=0.05),
        "sharpness": _pick_winner(m3["sharpness_after"], m4["sharpness_after"], lower_better=False, eps=1.0),
        "color_cast": _pick_winner(m3["color_cast_after"], m4["color_cast_after"], lower_better=True, eps=0.05),
        "non_shadow_shift": _pick_winner(m3["non_shadow_shift"], m4["non_shadow_shift"], lower_better=True, eps=0.05),
        "latency": _pick_winner(float(t3["total_ms"]), float(t4.get("total_ms", 0.0)), lower_better=True, eps=5.0),
    }

    return {
        "url_3ch": _encode_jpeg_url(pol_3ch),
        "url_4ch": _encode_jpeg_url(pol_4ch),
        "metrics_3ch": m3,
        "metrics_4ch": m4,
        "timings_3ch": t3,
        "timings_4ch": t4,
        "winners": winners,
    }


@app.post("/api/ocr")
def run_ocr_endpoint(req: OcrRequest):
    sess = _get_session(req.session_id)
    out_rgb = sess.get("display_out_rgb")
    in_rgb = sess.get("warped_rgb") if out_rgb is not None else sess["orig_rgb"]

    try:
        if out_rgb is not None:
            res_out = run_ocr(out_rgb)
            res_in = run_ocr(in_rgb)
        else:
            res_out = run_ocr(in_rgb)
            res_in = None
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    sess["ocr_out"] = res_out
    sess["ocr_in"] = res_in

    eval_data = None
    gt = req.ground_truth.strip()
    if gt:
        cer_after = round(compute_cer(gt, res_out["text"]) * 100.0, 1)
        wer_after = round(compute_wer(gt, res_out["text"]) * 100.0, 1)
        eval_data = {"cer_after": cer_after, "wer_after": wer_after}
        if res_in is not None:
            eval_data["cer_before"] = round(compute_cer(gt, res_in["text"]) * 100.0, 1)
            eval_data["wer_before"] = round(compute_wer(gt, res_in["text"]) * 100.0, 1)

    return {
        "input": res_in,
        "cleaned": res_out,
        "eval": eval_data,
    }


@app.get("/api/export/{session_id}/{fmt}")
def export_output(session_id: str, fmt: str):
    sess = _get_session(session_id)
    if fmt == "ocr.txt":
        ocr_out = sess.get("ocr_out")
        if not ocr_out or not ocr_out.get("text"):
            raise HTTPException(status_code=400, detail="Run OCR first.")
        return Response(
            content=ocr_out["text"].encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="docshadow_ocr.txt"'},
        )

    out_rgb = sess.get("display_out_rgb")
    if out_rgb is None:
        raise HTTPException(status_code=400, detail="No processed output available.")

    pil_img = Image.fromarray(out_rgb, mode="RGB")
    buf = io.BytesIO()
    if fmt == "jpg":
        return Response(
            content=_encode_export_jpeg(sess),
            media_type="image/jpeg",
            headers={"Content-Disposition": 'attachment; filename="docshadow_cleaned.jpg"'},
        )
    if fmt == "png":
        pil_img.save(buf, format="PNG")
        return Response(
            content=buf.getvalue(),
            media_type="image/png",
            headers={"Content-Disposition": 'attachment; filename="docshadow_cleaned.png"'},
        )
    if fmt == "pdf":
        pil_img.save(buf, format="PDF", resolution=150.0)
        return Response(
            content=buf.getvalue(),
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="docshadow_cleaned.pdf"'},
        )
    raise HTTPException(status_code=404, detail="Unsupported export format.")


@app.post("/api/export-batch")
def export_batch(req: BatchExportRequest):
    ready: List[Dict[str, Any]] = []
    for sid in req.session_ids:
        sess = _SESSIONS.get(sid)
        if sess is not None and sess.get("display_out_rgb") is not None:
            ready.append(sess)
    if not ready:
        raise HTTPException(status_code=400, detail="No processed images available for batch export.")

    fmt = req.format.lower().strip()
    if fmt == "pdf":
        imgs = [Image.fromarray(s["display_out_rgb"], mode="RGB") for s in ready]
        buf = io.BytesIO()
        imgs[0].save(
            buf,
            format="PDF",
            resolution=150.0,
            save_all=True,
            append_images=imgs[1:],
        )
        return Response(
            content=buf.getvalue(),
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="docshadow_batch.pdf"'},
        )

    if fmt == "zip":
        buf = io.BytesIO()
        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow([
            "index",
            "filename",
            "orig_size",
            "out_size",
            "crop_mode",
            "shadow_area_pct",
            "bg_std_before",
            "bg_std_after",
            "sharpness_before",
            "sharpness_after",
            "brightness_gain",
            "total_ms",
        ])
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, s in enumerate(ready, start=1):
                stem = os.path.splitext(os.path.basename(s.get("name", f"doc_{idx}")))[0]
                safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in stem)
                zf.writestr(f"{idx:02d}_{safe_stem}_cleaned.jpg", _encode_export_jpeg(s))

                t = s.get("timings") or {}
                m = s.get("metrics") or {}
                writer.writerow([
                    idx,
                    s.get("name", ""),
                    t.get("orig_size", ""),
                    t.get("out_size", ""),
                    t.get("crop_mode", ""),
                    m.get("shadow_area_pct", ""),
                    m.get("bg_std_before", ""),
                    m.get("bg_std_after", ""),
                    m.get("sharpness_before", ""),
                    m.get("sharpness_after", ""),
                    m.get("brightness_gain", ""),
                    t.get("total_ms", ""),
                ])
            zf.writestr("batch_report.csv", csv_buf.getvalue().encode("utf-8"))
        return Response(
            content=buf.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="docshadow_batch.zip"'},
        )

    raise HTTPException(status_code=400, detail="Unsupported batch export format. Use 'zip' or 'pdf'.")
