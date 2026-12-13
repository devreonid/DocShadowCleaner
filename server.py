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
    load_onnx_session,
    prior_to_heatmap_rgb,
    run_shadow_removal_detailed,
)
from core.ocr_utils import compute_cer, compute_wer, run_ocr  # noqa: E402

_MAX_SESSIONS = 32
_SESSIONS: Dict[str, Dict[str, Any]] = {}
_ONNX_SESSION = None

app = FastAPI(title="DocShadow Cleaner Pocket API")
if os.path.isdir(_STATIC_DIR):
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


class ProcessRequest(BaseModel):
    session_id: str
    auto_crop: bool = True
    manual_pts: Optional[List[List[float]]] = None
    scan_mode: str = "Natural"
    contrast: float = 1.0


class PolishRequest(BaseModel):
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


def _create_session_from_rgb(rgb: np.ndarray, name: str) -> Dict[str, Any]:
    while len(_SESSIONS) >= _MAX_SESSIONS:
        oldest_key = next(iter(_SESSIONS))
        del _SESSIONS[oldest_key]

    h, w = rgb.shape[:2]
    corners, det = detect_document(rgb)
    prior_full = compute_illumination_prior(rgb, ref_size=640, mode="legacy_abs")
    prior_vis = prior_to_heatmap_rgb(prior_full)

    norm_corners = [
        [
            float(np.clip(corners[i, 0] / max(w - 1, 1), 0.0, 1.0)),
            float(np.clip(corners[i, 1] / max(h - 1, 1), 0.0, 1.0)),
        ]
        for i in range(4)
    ]

    sid = uuid.uuid4().hex[:12]
    _SESSIONS[sid] = {
        "name": name,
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
        "corners": norm_corners,
        "confident": bool(det.get("confident", False)),
    }


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(_STATIC_DIR, "index.html"))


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
    return _create_session_from_rgb(rgb, file.filename or "document.png")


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

    onnx_sess = _get_onnx_session()
    res = run_shadow_removal_detailed(warped_rgb, onnx_sess)
    raw_out = res["pred_u8"]
    polished = apply_scanner_polish(raw_out, mode=req.scan_mode, contrast=req.contrast)
    metrics = compute_document_metrics(warped_rgb, polished, res["prior_full"])

    sess["warped_rgb"] = warped_rgb
    sess["raw_out_rgb"] = raw_out
    sess["display_out_rgb"] = polished
    sess["prior_full"] = res["prior_full"]
    sess["prior_vis_rgb"] = res["prior_vis_u8"]
    sess["scan_mode"] = req.scan_mode
    sess["contrast"] = req.contrast
    sess["ocr_in"] = None
    sess["ocr_out"] = None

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
    return {
        "after_url": _encode_jpeg_url(polished),
        "metrics": metrics_dict,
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
                png_buf = io.BytesIO()
                Image.fromarray(s["display_out_rgb"], mode="RGB").save(png_buf, format="PNG")
                zf.writestr(f"{idx:02d}_{safe_stem}_cleaned.png", png_buf.getvalue())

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
