# DocShadow Cleaner

Web & pocket desktop application for **offline document shadow removal** powered by **4-Channel Hybrid (RGB + Classical Prior PCD)** and **3-Channel DL** ONNX models, featuring mobile camera capture, interactive perspective auto-crop, Before/After & 3-Ch vs 4-Ch comparison, inline document quality metrics, and JPG/PDF/ZIP export.

> This application is part of the **Final Project** for the **Pengolahan Citra dan Visi Komputer (EF234517)** course, Informatics Department, **Institut Teknologi Sepuluh Nopember (ITS)**.

| Name | NRP |
| :--- | :--- |
| Mitra Partogi | `5025241017` |
| Zulkarnaen Ramdhani | `5025241043` |
| Mochammad Irfan Sandy | `5025241127` |
| Isabella Sienna Sulisthio | `5025241199` |
| Raziq Danish Safaraz | `5025241258` |

---

## Features

- **Landing Home (`/`) & Dedicated Scanner (`/scan`)**: Clean frosted-glass landing screen leading into a mobile-first, step-based scanner workspace.
- **Mobile Camera & Gallery Upload**: Direct rear-camera capture (`capture="environment"`), drag-and-drop, and multi-photo batch queue.
- **Interactive Auto-Crop & Perspective Warp**: Automatic 4-corner document detection with touch-friendly corner dragging and a 2.4x precision loupe.
- **90° Rotate**: Turn the photo left or right before or after cleaning, without re-running the model.
- **Selectable `4-Ch Hybrid` & `3-Ch DL` Inference**: Choose between **4-Ch Hybrid** (`RGB + Prior_PCD` via CIELAB + Black-Top-Hat) or **3-Ch DL** (`RGB` only) with Bicubic Residual Upsampling to preserve native camera sharpness.
- **Before/After Slider & Inline Quality Metrics**: 60 FPS comparison slider with scrollable quality metrics (`Shadow Area & Gain`, `Bg Evenness`, `Shadow Gap`, `Text Sharpness`, `Color Neutrality`, `Clean-Area Shift`, and per-stage latency).
- **3-Ch vs 4-Ch Comparison Tab**: Side-by-side swipe slider and 6-metric comparison table between `DL 3-Ch` and `Hybrid 4-Ch`.
- **Dynamic Output Adjustments & Exports**: Switch between `Original` (*Contrast*), `Sharpen` (*Sharpness*), and `B&W Scan` (*Ink Darkness*), inspect full-res `Zoom 1:1` and `Shadow Map`, and export full-res `JPG` (compressed to about the uploaded file size), single/multi-page `PDF`, or batch `ZIP`.

---

## Setup

1. **Enter the `DocShadowCleaner` folder, create and activate a virtual environment, and install dependencies:**
   ```powershell
   cd DocShadowCleaner
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   *(If you only want to run the web app via `uvicorn` without the desktop PyWebView window, `pywebview` is optional.)*

2. **Place the ONNX model weights in `models/`:**
   Download from [GitHub Releases](https://github.com/devreonid/DocShadowCleaner/releases) (or copy from your training output) into `DocShadowCleaner/models/`:
   ```text
   models/shadow_removal_sd7k_hybrid.onnx   (Required — 4-Ch Hybrid model, ~106.6 MB)
   models/shadow_removal_sd7k_3ch.onnx      (Optional — enables 3-Ch mode & 3-Ch vs 4-Ch comparison)
   ```
   *(See [models/README.md](models/README.md) for custom `DOCSHADOW_ONNX_PATH` / `DOCSHADOW_ONNX_3CH_PATH` environment variable options.)*

---

## Running the Website (`uvicorn`)

### 1. Run Locally on Laptop (`http://127.0.0.1:8000`)
```powershell
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://127.0.0.1:8000` in your browser.

### 2. Access from Mobile Phone on Same Wi-Fi / Hotspot
Start `uvicorn` bound to all network interfaces:
```powershell
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```
* Find your laptop's IPv4 address using `ipconfig` (e.g., `192.168.1.14`).
* On your phone browser, open `http://<LAPTOP-IP>:8000`.
* *(If blocked by Windows Firewall, allow TCP port `8000` once in an elevated PowerShell:)*
  ```powershell
  New-NetFirewallRule -DisplayName "DocShadowCleaner 8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
  ```

### 3. *(Optional)* Pocket Desktop Window
```powershell
python app.py
```

---

## Project Structure

```text
DocShadowCleaner/
├── server.py               # FastAPI backend & API routes (/ , /scan, /api/*)
├── app.py                  # Optional PyWebView desktop launcher
├── requirements.txt        # Python dependencies
├── core/
│   ├── auto_crop.py        # Canny + 4-corner detection & homography warp
│   ├── inference.py        # Prior_PCD, 3-Ch/4-Ch ONNX inference, polish & metrics
│   └── ocr_utils.py        # Optional Tesseract OCR helpers
├── models/
│   ├── shadow_removal_sd7k_hybrid.onnx
│   └── shadow_removal_sd7k_3ch.onnx
└── static/
    ├── index.html          # Landing page (/)
    ├── scan.html           # Scanner workspace (/scan)
    ├── app.js              # Frontend logic, canvas crop, sliders & API calls
    └── styles.css          # Light/Dark frosted-glass responsive styling
```

---

## Credits & Acknowledgments

- **Dataset & Research Foundation**: The ONNX model weights were trained on the **DocShadow-SD7K** dataset ([CXH-Research/DocShadow-SD7K](https://github.com/CXH-Research/DocShadow-SD7K), [Project Page](https://cxh-research.github.io/DocShadow-SD7K/)) introduced in:
  > Zinuo Li, Xuhang Chen, Chi-Man Pun, and Xiaodong Cun, *"High-Resolution Document Shadow Removal via A Large-Scale Real-World Dataset and A Frequency-Aware Shadow Erasing Net"*, ICCV 2023.

## License

Released under the [MIT License](LICENSE).
