# DocShadow Cleaner

Offline pocket desktop app for document shadow removal using a 4-Channel Hybrid ONNX model, perspective auto-crop, live Before/After comparison, OCR readability check, and batch PNG/PDF/ZIP export.

> This application is part of the **Final Project** for the **Pengolahan Citra dan Visi Komputer (EF234517)** course, Informatics Department, **Institut Teknologi Sepuluh Nopember (ITS)**.

| Name | NRP |
| :--- | :--- |
| Mitra Partogi | `5025241017` |
| Zulkarnaen Ramdhani | `5025241043` |
| Mochammad Irfan Sandy | `5025241127` |
| Isabella Sienna Sulisthio | `5025241199` |
| Raziq Danish Safaraz | `5025241258` |

## Features

- **Interactive Auto-Crop & Perspective Warp**: Automatic 4-corner document detection with manual 60 FPS corner dragging and a 2.4x precision loupe.
- **4-Ch Hybrid ONNX Inference + Bicubic Residual Upsampling**: Combines RGB input with a classical CIELAB + Black-Top-Hat illumination prior (`Shadow Map`) to remove shadows while preserving full-resolution text sharpness.
- **Live Before/After Comparison & Zoom 1:1**: Smooth swipe slider, continuous cursor-anchored mouse wheel zoom (`50%` to `500%`), Before/After split view, and mini-map navigator.
- **Scanner Tone & Exports**: Non-destructive `Natural`, `Sharpen`, and `Crisp B&W` post-processing with contrast adjustment; export as full-res `PNG`, single/multi-page `PDF`, or batch `ZIP` (`PNG` + `batch_report.csv`).
- **Diagnostics & OCR (CER/WER)**: Reports shadow coverage, background uniformity (`L* Std`), text sharpness retention, per-stage latency, Tesseract OCR extraction, and instant CER/WER calculation.
- **Light Studio & Dark Lab Themes**: Built-in theme switcher (`Ctrl+T`) inside a compact `520x740` desktop window.

## Setup

1. Create and activate a Python virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Download the ONNX model (`shadow_removal_sd7k_hybrid.onnx`, ~106.6 MB) from the [GitHub Releases](https://github.com/devreonid/DocShadowCleaner/releases) page and place it at:
   ```text
   models/shadow_removal_sd7k_hybrid.onnx
   ```
   *(See [models/README.md](models/README.md) for custom path options.)*

3. *(Optional for OCR)* Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) (`UB-Mannheim.TesseractOCR` on Windows).

## Run

Launch the pocket desktop app:

```powershell
python app.py
```

Or run the local web server only:

```powershell
python app.py --server-only --port 8000
```

## Credits & Acknowledgments

- **Dataset & Research Foundation**: The ONNX model weights were trained on the **DocShadow-SD7K** dataset ([CXH-Research/DocShadow-SD7K](https://github.com/CXH-Research/DocShadow-SD7K), [Project Page](https://cxh-research.github.io/DocShadow-SD7K/)) introduced in:
  > Zinuo Li, Xuhang Chen, Chi-Man Pun, and Xiaodong Cun, *"High-Resolution Document Shadow Removal via A Large-Scale Real-World Dataset and A Frequency-Aware Shadow Erasing Net"*, ICCV 2023.

## License

Released under the [MIT License](LICENSE).
