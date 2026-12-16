(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    queue: [],
    activeIdx: -1,
    appendMode: false,
    busy: false,
    polishSeq: 0,
    polishJob: Promise.resolve(),
    activeTab: "empty",
    modelVariant: "4ch",
  };

  function currentItem() {
    if (state.activeIdx < 0 || state.activeIdx >= state.queue.length) return null;
    return state.queue[state.activeIdx];
  }

  function makeItem(data) {
    return {
      sessionId: data.session_id,
      name: data.name,
      origW: data.width,
      origH: data.height,
      outW: 0,
      outH: 0,
      origUrl: data.orig_url,
      beforeUrl: data.orig_url,
      afterUrl: "",
      priorUrl: data.prior_url,
      detectedCorners: data.corners,
      manualCorners: null,
      confident: data.confident,
      processed: false,
      cropDirty: false,
      status: "ready",
      metrics: null,
      timings: null,
      modelVariant: "4ch",
      ablation: null,
    };
  }

  let toastTimer = null;
  function setStatus(msg) {
    $("statusMsg").textContent = msg;
    const toast = $("statusToast");
    if (!toast) return;
    toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.add("hidden"), 2600);
  }

  function showError(msg) {
    $("errorText").textContent = msg;
    $("errorBanner").classList.remove("hidden");
    setStatus(`Error: ${msg}`);
  }

  function clearError() {
    $("errorBanner").classList.add("hidden");
    $("errorText").textContent = "";
  }
  $("btnDismissErr").addEventListener("click", clearError);

  async function fetchJson(url, opts) {
    const res = await fetch(url, opts);
    const txt = await res.text();
    let data = {};
    try {
      data = txt ? JSON.parse(txt) : {};
    } catch (_) {
      data = {};
    }
    if (!res.ok) {
      throw new Error(data.detail || `Server returned HTTP ${res.status}.`);
    }
    return data;
  }

  function renderBatchBar() {
    const isBatch = state.queue.length > 1;
    $("batchBar").classList.toggle("hidden", !isBatch);
    if (!isBatch) return;

    const list = $("batchList");
    list.innerHTML = "";
    state.queue.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `batch-chip${idx === state.activeIdx ? " active" : ""}`;
      btn.disabled = state.busy;
      btn.title = item.name;

      const dot = document.createElement("span");
      dot.className = `b-dot ${item.status}`;
      btn.appendChild(dot);

      const shortName = item.name.length > 12 ? `${item.name.slice(0, 10)}..` : item.name;
      const lbl = document.createElement("span");
      lbl.textContent = `${idx + 1}. ${shortName}`;
      btn.appendChild(lbl);

      btn.addEventListener("click", () => selectBatchItem(idx));
      list.appendChild(btn);
    });
  }

  function closeDrawers() {
    $("drawerAdjust").classList.add("hidden");
    $("drawerSave").classList.add("hidden");
    $("btnToggleAdjust").classList.remove("active");
    $("btnToggleSave").classList.remove("active");
  }

  function syncDockControls() {
    const item = currentItem();
    const hasSess = Boolean(item);
    const isBatch = state.queue.length > 1;
    const processedCount = state.queue.filter((x) => x.processed).length;
    const pendingCount = state.queue.filter((x) => !x.processed || x.cropDirty).length;
    const lock = state.busy;

    $("bottomWrap").classList.toggle("hidden", !hasSess);
    $("btnOpen").disabled = lock;
    $("btnAddMore").disabled = lock;
    $("btnClear").classList.toggle("hidden", !hasSess);
    $("btnClear").disabled = lock;
    $("chkAutoCrop").disabled = !hasSess || lock;
    $("selScanMode").disabled = !hasSess || !item.processed || lock;
    $("rngContrast").disabled = !hasSess || !item.processed || lock;
    $("btnProcess").disabled = !hasSess || lock;
    if ($("btnRotateLeft")) $("btnRotateLeft").disabled = !hasSess || lock;
    if ($("btnRotateRight")) $("btnRotateRight").disabled = !hasSess || lock;
    if ($("btnExportJpg")) $("btnExportJpg").disabled = !hasSess || !item.processed || lock;
    $("btnExportPdf").disabled = processedCount === 0 || lock;
    $("btnExportZip").classList.toggle("hidden", !isBatch);
    $("btnExportZip").disabled = processedCount === 0 || lock;
    $("btnExportPdf").title =
      isBatch && processedCount > 1
        ? "Export all cleaned pages as one multi-page PDF"
        : "Export cleaned page as PDF";
    syncToneChips();

    const showPost = hasSess && item.processed;
    $("dockPre").classList.toggle("hidden", !hasSess || showPost);
    $("dockPost").classList.toggle("hidden", !showPost);
    $("btnToggleAdjust").disabled = !showPost || lock;
    $("btnToggleSave").disabled = !showPost || lock;
    $("btnRerunCrop").classList.toggle("hidden", !showPost || !item.cropDirty);
    $("btnRerunCrop").disabled = lock;
    document.querySelectorAll(".model-chip").forEach((c) => {
      c.disabled = lock;
    });

    if (!showPost) closeDrawers();

    const procBtn = $("btnProcess");
    if (!hasSess) {
      $("btnProcessText").textContent = "Remove Shadow";
      procBtn.classList.add("btn-primary");
      return;
    }

    if (isBatch && pendingCount > 0) {
      $("btnProcessText").textContent = state.busy
        ? "Processing..."
        : `Clean All (${pendingCount})`;
      procBtn.classList.add("btn-primary");
    } else {
      $("btnProcessText").textContent = state.busy
        ? "Processing..."
        : item.cropDirty
        ? "Re-run Crop"
        : "Remove Shadow";
      procBtn.classList.add("btn-primary");
    }
  }

  function setBusy(busy, label = "Processing...") {
    state.busy = busy;
    $("loadingText").textContent = label;
    $("loadingOverlay").classList.toggle("hidden", !busy);
    renderBatchBar();
    syncDockControls();
  }

  // --- Theme Switch ---
  function setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("docshadow_pocket_theme", theme);
    const isLight = theme === "light";
    $("btnThemeLight").classList.toggle("active", isLight);
    $("btnThemeLight").setAttribute("aria-pressed", String(isLight));
    $("btnThemeDark").classList.toggle("active", !isLight);
    $("btnThemeDark").setAttribute("aria-pressed", String(!isLight));
    drawCrop();
    drawZoom();
  }
  $("btnThemeLight").addEventListener("click", () => setTheme("light"));
  $("btnThemeDark").addEventListener("click", () => setTheme("dark"));

  // --- File Loading & Global Drag-and-Drop ---
  $("btnOpen").addEventListener("click", () => {
    state.appendMode = false;
    $("fileInput").click();
  });
  $("btnAddMore").addEventListener("click", () => {
    state.appendMode = true;
    $("fileInput").click();
  });
  $("btnBrowse").addEventListener("click", (e) => {
    e.stopPropagation();
    state.appendMode = false;
    $("fileInput").click();
  });
  $("dropzone").addEventListener("click", () => {
    state.appendMode = false;
    $("fileInput").click();
  });
  $("fileInput").addEventListener("change", (e) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    if (files.length) uploadFiles(files, state.appendMode);
    e.target.value = "";
  });
  $("btnCamera").addEventListener("click", () => {
    state.appendMode = false;
    $("cameraInput").click();
  });
  $("btnTakePhoto").addEventListener("click", (e) => {
    e.stopPropagation();
    state.appendMode = false;
    $("cameraInput").click();
  });
  $("cameraInput").addEventListener("change", (e) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    if (files.length) uploadFiles(files, state.appendMode);
    e.target.value = "";
  });

  const shell = $("pocketShell");
  shell.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (!state.busy && state.activeTab === "empty") $("dropzone").classList.add("dragover");
  });
  shell.addEventListener("dragleave", (e) => {
    if (!shell.contains(e.relatedTarget)) $("dropzone").classList.remove("dragover");
  });
  shell.addEventListener("drop", (e) => {
    e.preventDefault();
    $("dropzone").classList.remove("dragover");
    if (state.busy) return;
    const files = e.dataTransfer && e.dataTransfer.files ? Array.from(e.dataTransfer.files) : [];
    if (files.length) uploadFiles(files, false);
  });

  async function uploadFiles(files, append) {
    if (state.busy || !files.length) return;
    clearError();
    const added = [];
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      setBusy(true, files.length > 1 ? `Loading ${i + 1}/${files.length}: ${f.name}...` : `Loading ${f.name}...`);
      const fd = new FormData();
      fd.append("file", f);
      try {
        const data = await fetchJson("/api/load", { method: "POST", body: fd });
        added.push(makeItem(data));
      } catch (err) {
        showError(`${f.name}: ${err.message}`);
      }
    }
    setBusy(false);
    if (!added.length) return;

    if (append && state.queue.length > 0) {
      const firstNew = state.queue.length;
      state.queue.push(...added);
      selectBatchItem(firstNew);
    } else {
      state.queue = added;
      selectBatchItem(0);
    }
    setStatus(
      state.queue.length > 1
        ? `Loaded ${state.queue.length} photos in batch. Click Clean All (${state.queue.length}).`
        : `Loaded ${added[0].name} (${added[0].origW}x${added[0].origH}). Click Remove Shadow.`
    );
  }

  function resetToEmpty() {
    clearError();
    state.queue = [];
    state.activeIdx = -1;
    $("modeBar").classList.add("hidden");
    $("batchBar").classList.add("hidden");
    $("dimBadge").textContent = "";
    $("timingStrip").classList.add("hidden");
    switchTab("empty");
    syncDockControls();
    setStatus("Ready. Load a photo or batch to begin.");
  }
  $("btnClear").addEventListener("click", resetToEmpty);

  function selectBatchItem(idx) {
    if (idx < 0 || idx >= state.queue.length) return;
    state.activeIdx = idx;
    const item = state.queue[idx];

    $("modeBar").classList.remove("hidden");
    $("dimBadge").textContent = item.processed
      ? `${item.outW}x${item.outH}`
      : `${item.origW}x${item.origH}`;

    ["compare", "ablation", "zoom"].forEach((t) => {
      const tabBtn = document.querySelector(`[data-tab="${t}"]`);
      if (!tabBtn) return;
      tabBtn.disabled = !item.processed;
      tabBtn.classList.toggle("hidden", !item.processed);
    });

    $("priorImg").onerror = () => showError("Failed to display Shadow Map image.");
    $("priorImg").src = item.priorUrl;
    loadCropImage(item.origUrl, item.manualCorners || item.detectedCorners);
    updateCropNote();

    if (item.processed) {
      $("cmpBefore").src = item.beforeUrl;
      $("cmpAfter").src = item.afterUrl;
      const is3ch = item.modelVariant === "3ch";
      $("cmpRightPill").textContent = is3ch ? "After (3-Ch)" : "After (4-Ch)";
      if ($("activeModelBadge")) $("activeModelBadge").textContent = is3ch ? "DL 3-Ch" : "Hybrid 4-Ch";
      loadZoomImages(item.beforeUrl, item.afterUrl);
      updateMetricsUI(item.metrics, item.timings);
      if (item.ablation) renderAblationUI(item.ablation);
    } else {
      $("mShadow").textContent = "-";
      $("mBgStd").textContent = "-";
      $("mShadowGap").textContent = "-";
      $("mSharp").textContent = "-";
      $("mColorCast").textContent = "-";
      $("mNonShadowShift").textContent = "-";
      $("mLatency").textContent = "-";
      $("timingStrip").classList.add("hidden");
    }

    renderBatchBar();
    syncDockControls();

    if (item.processed) {
      if (state.activeTab === "empty") switchTab("compare");
      else switchTab(state.activeTab);
    } else {
      if (["compare", "ablation", "zoom", "empty"].includes(state.activeTab)) {
        switchTab("crop");
      } else {
        switchTab(state.activeTab);
      }
    }
  }

  // --- Tabs ---
  function switchTab(tab) {
    state.activeTab = tab;
    const map = {
      empty: "viewEmpty",
      crop: "viewCrop",
      compare: "viewCompare",
      ablation: "viewAblation",
      zoom: "viewZoom",
      prior: "viewPrior",
    };
    Object.entries(map).forEach(([k, id]) => {
      $(id).classList.toggle("hidden", k !== tab);
    });
    document.querySelectorAll(".seg-btn").forEach((b) => {
      const on = b.dataset.tab === tab;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", String(on));
    });
    if (tab === "crop") requestAnimationFrame(drawCrop);
    if (tab === "compare") requestAnimationFrame(layoutCompare);
    if (tab === "ablation") {
      requestAnimationFrame(layoutAblation);
      ensureAblationLoaded();
    }
    if (tab === "zoom") requestAnimationFrame(drawZoom);
  }

  const tabBtns = Array.from(document.querySelectorAll(".seg-btn"));
  tabBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      if (!btn.disabled) switchTab(btn.dataset.tab);
    });
    btn.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      const dir = e.key === "ArrowRight" ? 1 : -1;
      for (let step = 1; step <= tabBtns.length; step++) {
        const next = tabBtns[(idx + dir * step + tabBtns.length) % tabBtns.length];
        if (!next.disabled) {
          next.focus();
          switchTab(next.dataset.tab);
          break;
        }
      }
      e.preventDefault();
    });
  });

  // --- Crop Canvas (60 FPS 4-Corner Drag + 2.4x Loupe) ---
  const cropCanvas = $("cropCanvas");
  const cctx = cropCanvas.getContext("2d");
  const cropImg = new Image();
  cropImg.onerror = () => showError("Could not decode preview image.");
  const cropSt = { loaded: false, pts: [[0,0],[1,0],[1,1],[0,1]], active: null, hover: null, dw: 300, dh: 300 };

  function updateCropNote() {
    const item = currentItem();
    if (!item) return;
    if (item.cropDirty) {
      $("cropNote").textContent = "Crop changed (click Re-run Crop to update)";
      $("btnResetCrop").classList.toggle("hidden", !item.manualCorners);
    } else if (item.manualCorners) {
      $("cropNote").textContent = "Manual 4 corners active";
      $("btnResetCrop").classList.remove("hidden");
    } else if (item.confident) {
      $("cropNote").textContent = "Auto-detected 4 corners (drag any corner to refine)";
      $("btnResetCrop").classList.add("hidden");
    } else {
      $("cropNote").textContent = "Low confidence (drag corners to refine)";
      $("btnResetCrop").classList.add("hidden");
    }
  }

  $("btnResetCrop").addEventListener("click", () => {
    const item = currentItem();
    if (!item) return;
    item.manualCorners = null;
    if (item.processed) item.cropDirty = true;
    if (item.detectedCorners) {
      cropSt.pts = item.detectedCorners.map((p) => [p[0], p[1]]);
      drawCrop();
    }
    updateCropNote();
    syncDockControls();
  });

  // --- Rotate 90 degrees (photo and any existing result) ---
  async function rotateActive(clockwise) {
    const item = currentItem();
    if (!item || state.busy) return;
    clearError();
    setBusy(true, "Rotating...");
    try {
      // A pending output update would otherwise overwrite the rotated result.
      await state.polishJob;
      const data = await fetchJson("/api/rotate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: item.sessionId, clockwise }),
      });
      item.origW = data.width;
      item.origH = data.height;
      item.origUrl = data.orig_url;
      item.priorUrl = data.prior_url;
      item.detectedCorners = data.corners;
      item.confident = data.confident;
      if (item.manualCorners) {
        // Keep TL, TR, BR, BL order: the corner that lands top-left comes first.
        const [tl, tr, br, bl] = item.manualCorners.map(([x, y]) => (clockwise ? [1 - y, x] : [y, 1 - x]));
        item.manualCorners = clockwise ? [bl, tl, tr, br] : [tr, br, bl, tl];
      }
      if (item.processed) {
        item.beforeUrl = data.before_url;
        item.afterUrl = data.after_url;
        item.outW = data.out_width;
        item.outH = data.out_height;
        item.ablation = null;
      }
      setStatus(`Rotated 90° ${clockwise ? "right" : "left"}.`);
    } catch (err) {
      showError(`Rotate failed: ${err.message}`);
    } finally {
      setBusy(false);
    }
    selectBatchItem(state.activeIdx);
  }
  if ($("btnRotateLeft")) $("btnRotateLeft").addEventListener("click", () => rotateActive(false));
  if ($("btnRotateRight")) $("btnRotateRight").addEventListener("click", () => rotateActive(true));

  function loadCropImage(url, corners) {
    cropSt.loaded = false;
    cropSt.pts = corners.map((p) => [p[0], p[1]]);
    cropImg.onload = () => {
      cropSt.loaded = true;
      drawCrop();
    };
    cropImg.src = url;
  }

  function drawCrop() {
    if (!cropSt.loaded || !cropImg.naturalWidth || state.activeTab !== "crop") return;
    const holder = cropCanvas.parentElement;
    const maxW = Math.max(80, holder.clientWidth - 4);
    const maxH = Math.max(80, holder.clientHeight - 4);
    const sc = Math.min(maxW / cropImg.naturalWidth, maxH / cropImg.naturalHeight, 1);
    const dw = Math.max(80, Math.round(cropImg.naturalWidth * sc));
    const dh = Math.max(80, Math.round(cropImg.naturalHeight * sc));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    cropSt.dw = dw;
    cropSt.dh = dh;
    cropCanvas.style.width = `${dw}px`;
    cropCanvas.style.height = `${dh}px`;
    if (cropCanvas.width !== Math.round(dw * dpr) || cropCanvas.height !== Math.round(dh * dpr)) {
      cropCanvas.width = Math.round(dw * dpr);
      cropCanvas.height = Math.round(dh * dpr);
    }
    cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cctx.clearRect(0, 0, dw, dh);
    cctx.drawImage(cropImg, 0, 0, dw, dh);

    if (!$("chkAutoCrop").checked) return;

    const accent = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#1D4ED8";
    const px = cropSt.pts.map((p) => [p[0] * dw, p[1] * dh]);

    cctx.save();
    cctx.beginPath();
    cctx.rect(0, 0, dw, dh);
    cctx.moveTo(px[0][0], px[0][1]);
    for (let i = 1; i < 4; i++) cctx.lineTo(px[i][0], px[i][1]);
    cctx.closePath();
    cctx.fillStyle = "rgba(0,0,0,0.42)";
    cctx.fill("evenodd");
    cctx.restore();

    cctx.save();
    cctx.beginPath();
    cctx.moveTo(px[0][0], px[0][1]);
    for (let i = 1; i < 4; i++) cctx.lineTo(px[i][0], px[i][1]);
    cctx.closePath();
    cctx.lineWidth = 2.2;
    cctx.strokeStyle = accent;
    cctx.stroke();
    cctx.restore();

    const labels = ["TL", "TR", "BR", "BL"];
    for (let i = 0; i < 4; i++) {
      const [cx, cy] = px[i];
      const act = cropSt.active === i || cropSt.hover === i;
      cctx.beginPath();
      cctx.arc(cx, cy, act ? 9.5 : 7.5, 0, Math.PI * 2);
      cctx.fillStyle = act ? "#FFFFFF" : accent;
      cctx.fill();
      cctx.lineWidth = 2;
      cctx.strokeStyle = act ? accent : "#FFFFFF";
      cctx.stroke();

      cctx.font = "700 10px Segoe UI, sans-serif";
      const lx = Math.max(4, Math.min(dw - 22, cx + (cx < dw * 0.5 ? 11 : -24)));
      const ly = Math.max(12, Math.min(dh - 5, cy + (cy < dh * 0.5 ? 14 : -9)));
      cctx.lineWidth = 2.5;
      cctx.strokeStyle = "rgba(0,0,0,0.75)";
      cctx.strokeText(labels[i], lx, ly);
      cctx.fillStyle = "#FFFFFF";
      cctx.fillText(labels[i], lx, ly);
    }

    if (cropSt.active !== null) {
      const p = cropSt.pts[cropSt.active];
      const ax = p[0] * dw;
      const ay = p[1] * dh;
      const lr = 40;
      const lx = ax < dw * 0.5 ? dw - lr - 10 : lr + 10;
      const ly = lr + 10;
      const sx = p[0] * cropImg.naturalWidth;
      const sy = p[1] * cropImg.naturalHeight;
      const half = (lr / (dw / cropImg.naturalWidth)) / 2.4;

      cctx.save();
      cctx.beginPath();
      cctx.arc(lx, ly, lr, 0, Math.PI * 2);
      cctx.clip();
      cctx.fillStyle = "#111827";
      cctx.fillRect(lx - lr, ly - lr, lr * 2, lr * 2);
      cctx.drawImage(cropImg, sx - half, sy - half, half * 2, half * 2, lx - lr, ly - lr, lr * 2, lr * 2);
      cctx.strokeStyle = accent;
      cctx.lineWidth = 1.5;
      cctx.beginPath();
      cctx.moveTo(lx - 10, ly); cctx.lineTo(lx + 10, ly);
      cctx.moveTo(lx, ly - 10); cctx.lineTo(lx, ly + 10);
      cctx.stroke();
      cctx.restore();

      cctx.beginPath();
      cctx.arc(lx, ly, lr, 0, Math.PI * 2);
      cctx.lineWidth = 2;
      cctx.strokeStyle = "#FFFFFF";
      cctx.stroke();
    }
  }

  cropCanvas.addEventListener("pointerdown", (e) => {
    if (!$("chkAutoCrop").checked) return;
    const r = cropCanvas.getBoundingClientRect();
    const mx = e.clientX - r.left;
    const my = e.clientY - r.top;
    let best = null, bd = e.pointerType === "touch" ? 38 : 24;
    for (let i = 0; i < 4; i++) {
      const d = Math.hypot(mx - cropSt.pts[i][0] * r.width, my - cropSt.pts[i][1] * r.height);
      if (d < bd) { bd = d; best = i; }
    }
    if (best === null) return;
    cropSt.active = best;
    cropCanvas.setPointerCapture(e.pointerId);
    drawCrop();
    e.preventDefault();
  });

  cropCanvas.addEventListener("pointermove", (e) => {
    const r = cropCanvas.getBoundingClientRect();
    if (cropSt.active !== null) {
      cropSt.pts[cropSt.active] = [
        Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(r.width, 1))),
        Math.max(0, Math.min(1, (e.clientY - r.top) / Math.max(r.height, 1))),
      ];
      const item = currentItem();
      if (item) {
        item.manualCorners = cropSt.pts.map((p) => [p[0], p[1]]);
        if (item.processed) item.cropDirty = true;
      }
      updateCropNote();
      syncDockControls();
      drawCrop();
      return;
    }
    let h = null, bd = 24;
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    for (let i = 0; i < 4; i++) {
      const d = Math.hypot(mx - cropSt.pts[i][0] * r.width, my - cropSt.pts[i][1] * r.height);
      if (d < bd) { bd = d; h = i; }
    }
    if (h !== cropSt.hover) {
      cropSt.hover = h;
      cropCanvas.style.cursor = h !== null ? "grab" : "crosshair";
      drawCrop();
    }
  });

  const stopCropDrag = (e) => {
    if (cropSt.active === null) return;
    cropSt.active = null;
    if (cropCanvas.hasPointerCapture(e.pointerId)) cropCanvas.releasePointerCapture(e.pointerId);
    drawCrop();
  };
  cropCanvas.addEventListener("pointerup", stopCropDrag);
  cropCanvas.addEventListener("pointercancel", stopCropDrag);
  $("chkAutoCrop").addEventListener("change", () => {
    const item = currentItem();
    if (item && item.processed) item.cropDirty = true;
    updateCropNote();
    syncDockControls();
    drawCrop();
  });

  // --- Compare Slider ---
  const cmpStage = $("compareStage");
  const cmpSt = { pos: 50, dragging: false };

  function setCmpPos(pct) {
    cmpSt.pos = Math.max(0, Math.min(100, pct));
    cmpStage.style.setProperty("--pos", `${cmpSt.pos.toFixed(2)}%`);
    cmpStage.setAttribute("aria-valuenow", String(Math.round(cmpSt.pos)));
    $("cmpLeftPill").classList.toggle("fade", cmpSt.pos < 14);
    $("cmpRightPill").classList.toggle("fade", cmpSt.pos > 86);
  }

  function layoutCompare() {
    const item = currentItem();
    if (!item || !item.processed || state.activeTab !== "compare") return;
    const wrap = cmpStage.parentElement;
    const maxW = Math.max(120, wrap.clientWidth - 4);
    const maxH = Math.max(180, Math.min(440, Math.round(window.innerHeight * 0.54)));
    const iw = Math.max(1, item.outW || item.origW);
    const ih = Math.max(1, item.outH || item.origH);
    const sc = Math.min(maxW / iw, maxH / ih);
    cmpStage.style.width = `${Math.max(100, Math.round(iw * sc))}px`;
    cmpStage.style.height = `${Math.max(100, Math.round(ih * sc))}px`;
  }

  function updateCmpPointer(clientX) {
    const r = cmpStage.getBoundingClientRect();
    if (r.width > 0) setCmpPos(((clientX - r.left) / r.width) * 100);
  }
  cmpStage.addEventListener("pointerdown", (e) => {
    cmpSt.dragging = true;
    cmpStage.setPointerCapture(e.pointerId);
    updateCmpPointer(e.clientX);
    e.preventDefault();
  });
  cmpStage.addEventListener("pointermove", (e) => {
    if (cmpSt.dragging) updateCmpPointer(e.clientX);
  });
  const stopCmp = (e) => {
    cmpSt.dragging = false;
    if (cmpStage.hasPointerCapture(e.pointerId)) cmpStage.releasePointerCapture(e.pointerId);
  };
  cmpStage.addEventListener("pointerup", stopCmp);
  cmpStage.addEventListener("pointercancel", stopCmp);
  cmpStage.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") { setCmpPos(cmpSt.pos - 3); e.preventDefault(); }
    if (e.key === "ArrowRight") { setCmpPos(cmpSt.pos + 3); e.preventDefault(); }
  });

  // --- 3-Ch vs 4-Ch Ablation Comparison Slider ---
  const ablStage = $("ablationStage");
  const ablSt = { pos: 50, dragging: false };

  function setAblPos(pct) {
    ablSt.pos = Math.max(0, Math.min(100, pct));
    ablStage.style.setProperty("--pos", `${ablSt.pos.toFixed(2)}%`);
    ablStage.setAttribute("aria-valuenow", String(Math.round(ablSt.pos)));
    $("ablLeftPill").classList.toggle("fade", ablSt.pos < 16);
    $("ablRightPill").classList.toggle("fade", ablSt.pos > 84);
  }

  function layoutAblation() {
    const item = currentItem();
    if (!item || !item.processed || state.activeTab !== "ablation") return;
    const wrap = ablStage.parentElement;
    const maxW = Math.max(120, wrap.clientWidth - 4);
    const maxH = Math.max(130, Math.min(280, Math.round(window.innerHeight * 0.34)));
    const iw = Math.max(1, item.outW || item.origW);
    const ih = Math.max(1, item.outH || item.origH);
    const sc = Math.min(maxW / iw, maxH / ih);
    ablStage.style.width = `${Math.max(100, Math.round(iw * sc))}px`;
    ablStage.style.height = `${Math.max(100, Math.round(ih * sc))}px`;
  }

  function updateAblPointer(clientX) {
    const r = ablStage.getBoundingClientRect();
    if (r.width > 0) setAblPos(((clientX - r.left) / r.width) * 100);
  }
  ablStage.addEventListener("pointerdown", (e) => {
    ablSt.dragging = true;
    ablStage.setPointerCapture(e.pointerId);
    updateAblPointer(e.clientX);
    e.preventDefault();
  });
  ablStage.addEventListener("pointermove", (e) => {
    if (ablSt.dragging) updateAblPointer(e.clientX);
  });
  const stopAbl = (e) => {
    ablSt.dragging = false;
    if (ablStage.hasPointerCapture(e.pointerId)) ablStage.releasePointerCapture(e.pointerId);
  };
  ablStage.addEventListener("pointerup", stopAbl);
  ablStage.addEventListener("pointercancel", stopAbl);
  ablStage.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") { setAblPos(ablSt.pos - 3); e.preventDefault(); }
    if (e.key === "ArrowRight") { setAblPos(ablSt.pos + 3); e.preventDefault(); }
  });

  function renderAblationUI(data) {
    $("ablImg3ch").src = data.url_3ch;
    $("ablImg4ch").src = data.url_4ch;
    setAblPos(50);
    layoutAblation();

    const m3 = data.metrics_3ch || {};
    const m4 = data.metrics_4ch || {};
    const t3 = data.timings_3ch || {};
    const t4 = data.timings_4ch || {};
    const w = data.winners || {};

    const rows = [
      ["Bg Evenness (L* Std ↓)", `${m3.bg_std_after}`, `${m4.bg_std_after}`, w.bg_std],
      ["Shadow Gap (ΔL* ↓)", `${m3.shadow_gap_after}`, `${m4.shadow_gap_after}`, w.shadow_gap],
      ["Text Sharpness (↑)", `${Math.round(m3.sharpness_after || 0)}`, `${Math.round(m4.sharpness_after || 0)}`, w.sharpness],
      ["Color Neutrality (ΔC ↓)", `${m3.color_cast_after}`, `${m4.color_cast_after}`, w.color_cast],
      ["Clean-Area Shift (↓)", `${m3.non_shadow_shift}`, `${m4.non_shadow_shift}`, w.non_shadow_shift],
      ["CPU Latency (ms ↓)", `${t3.total_ms} ms`, `${t4.total_ms} ms`, w.latency],
    ];

    const tbody = $("ablTableBody");
    tbody.innerHTML = "";
    rows.forEach(([label, v3, v4, win]) => {
      const tr = document.createElement("tr");
      const tdLbl = document.createElement("td");
      tdLbl.textContent = label;
      const td3 = document.createElement("td");
      td3.textContent = v3;
      if (win === "3ch") td3.className = "win-cell";
      const td4 = document.createElement("td");
      td4.textContent = v4;
      if (win === "4ch") td4.className = "win-cell";
      tr.append(tdLbl, td3, td4);
      tbody.appendChild(tr);
    });
  }

  async function ensureAblationLoaded() {
    const item = currentItem();
    if (!item || !item.processed || item.ablation || state.busy) return;
    setBusy(true, "Running 3-Ch vs 4-Ch comparison...");
    try {
      const data = await fetchJson("/api/compare-models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: item.sessionId,
          scan_mode: $("selScanMode").value,
          contrast: Number($("rngContrast").value),
        }),
      });
      item.ablation = data;
      renderAblationUI(data);
      setStatus("3-Ch vs 4-Ch comparison ready.");
    } catch (err) {
      showError(`3-Ch vs 4-Ch failed: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  // --- Zoom 1:1 Inspector ---
  const zoomCanvas = $("zoomCanvas");
  const zctx = zoomCanvas.getContext("2d");
  const zoomMini = $("zoomMini");
  const zmctx = zoomMini.getContext("2d");
  const zAfterImg = new Image(), zBeforeImg = new Image();
  zAfterImg.onerror = () => showError("Could not load zoomed output image.");
  const zSt = { aLoaded: false, bLoaded: false, zoom: 1, split: false, cx: 0.5, cy: 0.5, dragging: false, miniDragging: false, lx: 0, ly: 0 };

  function loadZoomImages(beforeUrl, afterUrl) {
    zSt.aLoaded = false; zSt.bLoaded = false;
    zAfterImg.onload = () => { zSt.aLoaded = true; drawZoom(); };
    zBeforeImg.onload = () => { zSt.bLoaded = true; drawZoom(); };
    zAfterImg.src = afterUrl;
    zBeforeImg.src = beforeUrl;
  }

  function drawZoom() {
    if (!zSt.aLoaded || !zAfterImg.naturalWidth || state.activeTab !== "zoom") return;
    const r = $("zoomHolder").getBoundingClientRect();
    const vw = Math.max(120, Math.round(r.width));
    const vh = Math.max(120, Math.round(r.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (zoomCanvas.width !== Math.round(vw * dpr) || zoomCanvas.height !== Math.round(vh * dpr)) {
      zoomCanvas.width = Math.round(vw * dpr);
      zoomCanvas.height = Math.round(vh * dpr);
    }
    zctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    zctx.imageSmoothingEnabled = zSt.zoom < 2;

    const iw = zAfterImg.naturalWidth, ih = zAfterImg.naturalHeight;
    const srcW = vw / zSt.zoom, srcH = vh / zSt.zoom;
    zSt.cx = srcW >= iw ? 0.5 : Math.max((srcW * 0.5) / iw, Math.min(1 - (srcW * 0.5) / iw, zSt.cx));
    zSt.cy = srcH >= ih ? 0.5 : Math.max((srcH * 0.5) / ih, Math.min(1 - (srcH * 0.5) / ih, zSt.cy));
    const sx = zSt.cx * iw - srcW * 0.5;
    const sy = zSt.cy * ih - srcH * 0.5;

    zctx.clearRect(0, 0, vw, vh);
    zctx.drawImage(zAfterImg, sx, sy, srcW, srcH, 0, 0, vw, vh);

    if (zSt.split && zSt.bLoaded) {
      const hw = vw * 0.5;
      zctx.save();
      zctx.beginPath(); zctx.rect(0, 0, hw, vh); zctx.clip();
      zctx.drawImage(zBeforeImg, sx, sy, srcW, srcH, 0, 0, vw, vh);
      zctx.restore();
      zctx.strokeStyle = "#FFFFFF";
      zctx.lineWidth = 2;
      zctx.beginPath(); zctx.moveTo(hw, 0); zctx.lineTo(hw, vh); zctx.stroke();
    }

    $("zoomReadout").textContent = `(${Math.max(0, Math.round(sx))},${Math.max(0, Math.round(sy))}) ${Math.round(zSt.zoom * 100)}%`;

    const mw = 84, mh = Math.max(44, Math.round((ih / iw) * mw));
    zoomMini.style.width = `${mw}px`; zoomMini.style.height = `${mh}px`;
    zoomMini.width = Math.round(mw * dpr); zoomMini.height = Math.round(mh * dpr);
    zmctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    zmctx.drawImage(zAfterImg, 0, 0, mw, mh);
    const accent = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#1D4ED8";
    zmctx.strokeStyle = accent; zmctx.lineWidth = 2;
    zmctx.strokeRect(Math.max(0, (sx / iw) * mw), Math.max(0, (sy / ih) * mh), Math.max(4, (srcW / iw) * mw), Math.max(4, (srcH / ih) * mh));
  }

  function syncZoomBtns() {
    document.querySelectorAll(".zi-zoom").forEach((b) => {
      b.classList.toggle("active", Math.abs(Number(b.dataset.zoom) - zSt.zoom) < 0.01);
    });
  }

  document.querySelectorAll(".zi-zoom").forEach((b) => {
    b.addEventListener("click", () => {
      zSt.zoom = Number(b.dataset.zoom || 1);
      syncZoomBtns();
      drawZoom();
    });
  });

  zoomCanvas.addEventListener(
    "wheel",
    (e) => {
      if (!zSt.aLoaded || !zAfterImg.naturalWidth) return;
      e.preventDefault();
      const r = $("zoomHolder").getBoundingClientRect();
      const vw = Math.max(120, Math.round(r.width));
      const vh = Math.max(120, Math.round(r.height));
      const iw = zAfterImg.naturalWidth;
      const ih = zAfterImg.naturalHeight;

      const oldZoom = zSt.zoom;
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      const newZoom = Math.max(0.5, Math.min(5.0, Number((oldZoom * factor).toFixed(3))));
      if (newZoom === oldZoom) return;

      const mx = e.clientX - r.left - vw * 0.5;
      const my = e.clientY - r.top - vh * 0.5;
      zSt.cx += (mx / oldZoom - mx / newZoom) / iw;
      zSt.cy += (my / oldZoom - my / newZoom) / ih;
      zSt.zoom = newZoom;
      syncZoomBtns();
      drawZoom();
    },
    { passive: false }
  );

  $("btnZoomSplit").addEventListener("click", () => {
    zSt.split = !zSt.split;
    $("btnZoomSplit").classList.toggle("btn-primary", zSt.split);
    drawZoom();
  });

  zoomCanvas.addEventListener("pointerdown", (e) => {
    zSt.dragging = true; zSt.lx = e.clientX; zSt.ly = e.clientY;
    zoomCanvas.classList.add("grabbing");
    zoomCanvas.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  zoomCanvas.addEventListener("pointermove", (e) => {
    if (!zSt.dragging || !zSt.aLoaded) return;
    zSt.cx -= (e.clientX - zSt.lx) / (zAfterImg.naturalWidth * zSt.zoom);
    zSt.cy -= (e.clientY - zSt.ly) / (zAfterImg.naturalHeight * zSt.zoom);
    zSt.lx = e.clientX; zSt.ly = e.clientY;
    drawZoom();
  });
  const stopZ = (e) => {
    zSt.dragging = false; zoomCanvas.classList.remove("grabbing");
    if (zoomCanvas.hasPointerCapture(e.pointerId)) zoomCanvas.releasePointerCapture(e.pointerId);
  };
  zoomCanvas.addEventListener("pointerup", stopZ);
  zoomCanvas.addEventListener("pointercancel", stopZ);

  function jumpMini(e) {
    const r = zoomMini.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    zSt.cx = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    zSt.cy = Math.max(0, Math.min(1, (e.clientY - r.top) / r.height));
    drawZoom();
  }
  zoomMini.addEventListener("pointerdown", (e) => {
    zSt.miniDragging = true;
    zoomMini.setPointerCapture(e.pointerId);
    jumpMini(e);
    e.stopPropagation();
    e.preventDefault();
  });
  zoomMini.addEventListener("pointermove", (e) => {
    if (zSt.miniDragging) jumpMini(e);
  });
  const stopMini = (e) => {
    zSt.miniDragging = false;
    if (zoomMini.hasPointerCapture(e.pointerId)) zoomMini.releasePointerCapture(e.pointerId);
  };
  zoomMini.addEventListener("pointerup", stopMini);
  zoomMini.addEventListener("pointercancel", stopMini);

  document.querySelectorAll(".model-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (state.busy) return;
      state.modelVariant = chip.dataset.model || "4ch";
      document.querySelectorAll(".model-chip").forEach((c) => {
        const on = c === chip;
        c.classList.toggle("active", on);
        c.setAttribute("aria-checked", String(on));
      });
    });
  });

  // --- Process & Batch Runner ---
  async function processSingleItem(item) {
    const data = await fetchJson("/api/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: item.sessionId,
        auto_crop: $("chkAutoCrop").checked,
        manual_pts: item.manualCorners,
        scan_mode: $("selScanMode").value,
        contrast: Number($("rngContrast").value),
        model_variant: state.modelVariant,
      }),
    });
    item.beforeUrl = data.before_url;
    item.afterUrl = data.after_url;
    item.priorUrl = data.prior_url;
    item.outW = data.out_width;
    item.outH = data.out_height;
    item.metrics = data.metrics;
    item.timings = data.timings;
    item.modelVariant = data.model_variant || state.modelVariant;
    item.ablation = null;
    item.processed = true;
    item.cropDirty = false;
    item.status = "done";
  }

  async function runProcess() {
    const cur = currentItem();
    if (!cur || state.busy) return;
    clearError();

    const isBatch = state.queue.length > 1;
    const targets = isBatch
      ? state.queue.filter((x) => !x.processed || x.cropDirty)
      : [cur];
    const runList = targets.length > 0 ? targets : [cur];

    const t0 = performance.now();
    for (let i = 0; i < runList.length; i++) {
      const item = runList[i];
      item.status = "busy";
      setBusy(
        true,
        runList.length > 1
          ? `Cleaning ${i + 1}/${runList.length}: ${item.name}...`
          : "Removing shadow (Auto-Crop + ONNX)..."
      );
      try {
        await processSingleItem(item);
      } catch (err) {
        item.status = "err";
        showError(`${item.name}: ${err.message}`);
      }
    }
    setBusy(false);

    const active = currentItem();
    if (active && active.processed) {
      selectBatchItem(state.activeIdx);
      setCmpPos(50);
      switchTab("compare");
    } else {
      renderBatchBar();
      syncDockControls();
    }

    const totalSec = ((performance.now() - t0) / 1000).toFixed(1);
    if (runList.length > 1) {
      const okCount = runList.filter((x) => x.status === "done").length;
      setStatus(`Batch complete: ${okCount}/${runList.length} cleaned in ${totalSec} s.`);
    } else if (active && active.processed) {
      setStatus(`Done in ${active.timings.total_ms.toFixed(0)} ms (${active.outW}x${active.outH}).`);
    }
  }

  $("btnProcess").addEventListener("click", runProcess);
  $("btnRerunCrop").addEventListener("click", runProcess);

  $("btnToggleAdjust").addEventListener("click", () => {
    const open = $("drawerAdjust").classList.toggle("hidden");
    $("btnToggleAdjust").classList.toggle("active", !open);
    $("drawerSave").classList.add("hidden");
    $("btnToggleSave").classList.remove("active");
  });
  $("btnToggleSave").addEventListener("click", () => {
    const open = $("drawerSave").classList.toggle("hidden");
    $("btnToggleSave").classList.toggle("active", !open);
    $("drawerAdjust").classList.add("hidden");
    $("btnToggleAdjust").classList.remove("active");
  });

  async function applyPolish() {
    const item = currentItem();
    if (!item || !item.processed || state.busy) return;
    const seq = ++state.polishSeq;
    try {
      const data = await fetchJson("/api/polish", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: item.sessionId,
          scan_mode: $("selScanMode").value,
          contrast: Number($("rngContrast").value),
        }),
      });
      if (seq !== state.polishSeq) return;
      item.afterUrl = data.after_url;
      item.metrics = data.metrics;
      $("cmpAfter").src = data.after_url;
      loadZoomImages(item.beforeUrl, data.after_url);
      updateMetricsUI(data.metrics, null);
      if (item.ablation && data.after_3ch_url && data.after_4ch_url && data.metrics_3ch && data.metrics_4ch) {
        item.ablation.url_3ch = data.after_3ch_url;
        item.ablation.url_4ch = data.after_4ch_url;
        item.ablation.metrics_3ch = data.metrics_3ch;
        item.ablation.metrics_4ch = data.metrics_4ch;
        renderAblationUI(item.ablation);
      }
      setStatus(`Updated output (${$("selScanMode").value}, ${Number($("rngContrast").value).toFixed(2)}x).`);
    } catch (err) {
      if (seq === state.polishSeq) showError(`Output update failed: ${err.message}`);
    }
  }

  function queuePolish() {
    state.polishJob = Promise.all([state.polishJob, applyPolish()]);
  }
  $("selScanMode").addEventListener("change", queuePolish);

  // --- Output style chips (mirror the hidden #selScanMode select) ---
  function getSliderLabel(mode) {
    if (mode === "Sharpen Text") return "Sharpness";
    if (mode === "Crisp B&W Scan") return "Ink Darkness";
    return "Contrast";
  }

  function syncToneChips() {
    const sel = $("selScanMode");
    const lbl = getSliderLabel(sel.value);
    const val = Number($("rngContrast").value).toFixed(2);
    if ($("lblSliderName")) $("lblSliderName").textContent = lbl;
    $("rngContrast").setAttribute("aria-valuetext", `${lbl} ${val}x`);
    document.querySelectorAll(".tone-chip").forEach((c) => {
      const on = c.dataset.tone === sel.value;
      c.classList.toggle("active", on);
      c.setAttribute("aria-checked", String(on));
      c.disabled = sel.disabled;
    });
  }
  document.querySelectorAll(".tone-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const sel = $("selScanMode");
      if (sel.disabled || sel.value === chip.dataset.tone) return;
      sel.value = chip.dataset.tone;
      $("rngContrast").value = "1.00";
      $("lblContrast").textContent = "1.00x";
      syncToneChips();
      sel.dispatchEvent(new Event("change"));
    });
  });
  $("rngContrast").addEventListener("input", () => {
    const val = Number($("rngContrast").value).toFixed(2);
    const lbl = getSliderLabel($("selScanMode").value);
    $("lblContrast").textContent = `${val}x`;
    $("rngContrast").setAttribute("aria-valuetext", `${lbl} ${val}x`);
  });
  $("rngContrast").addEventListener("change", queuePolish);

  function updateMetricsUI(m, t) {
    if (m) {
      $("mShadow").textContent = `${m.shadow_area_pct}% (+${m.brightness_gain} L*)`;
      const dStd = (m.bg_std_after - m.bg_std_before).toFixed(2);
      $("mBgStd").textContent = `${m.bg_std_after} (${dStd})`;
      $("mShadowGap").textContent = `${m.shadow_gap_before} -> ${m.shadow_gap_after}`;
      const pct = Math.round((m.sharpness_after / Math.max(m.sharpness_before, 1e-6)) * 100);
      $("mSharp").textContent = `${Math.round(m.sharpness_after)} (${pct}%)`;
      $("mColorCast").textContent = `${m.color_cast_before} -> ${m.color_cast_after}`;
      $("mNonShadowShift").textContent = `${m.non_shadow_shift} / 255`;
    }
    if (t) {
      $("mLatency").textContent = `${t.total_ms.toFixed(0)} ms`;
      $("timingStrip").classList.remove("hidden");
      $("timingStrip").textContent =
        `Crop(${t.crop_mode}): ${t.crop_ms}ms | Prior: ${t.prior_ms}ms | ONNX: ${t.onnx_ms}ms | Upsample: ${t.upsample_ms}ms`;
    }
  }

  // --- Explicit Single & Batch Exports ---
  function triggerDownload(fmt, label) {
    const item = currentItem();
    if (!item) return;
    const a = document.createElement("a");
    a.href = `/api/export/${item.sessionId}/${fmt}`;
    a.download = "";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setStatus(`Exported ${label}.`);
  }

  async function triggerBatchDownload(format, filename) {
    const readyIds = state.queue.filter((x) => x.processed).map((x) => x.sessionId);
    if (!readyIds.length) return;
    clearError();
    setStatus(`Preparing ${filename}...`);
    try {
      const res = await fetch("/api/export-batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_ids: readyIds, format }),
      });
      if (!res.ok) throw new Error(`Batch export failed (HTTP ${res.status}).`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      setStatus(`Exported ${filename} (${readyIds.length} pages).`);
    } catch (err) {
      showError(err.message);
    }
  }

  if ($("btnExportJpg")) $("btnExportJpg").addEventListener("click", () => triggerDownload("jpg", "docshadow_cleaned.jpg"));
  $("btnExportPdf").addEventListener("click", () => {
    const readyCount = state.queue.filter((x) => x.processed).length;
    if (state.queue.length > 1 && readyCount > 1) {
      triggerBatchDownload("pdf", "docshadow_batch.pdf");
    } else {
      triggerDownload("pdf", "docshadow_cleaned.pdf");
    }
  });
  $("btnExportZip").addEventListener("click", () => triggerBatchDownload("zip", "docshadow_batch.zip"));

  // --- Keyboard Shortcuts & Resize ---
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!$("errorBanner").classList.contains("hidden")) {
        clearError();
      }
      return;
    }
    if (e.ctrlKey && e.key.toLowerCase() === "t") {
      e.preventDefault();
      const cur = document.documentElement.getAttribute("data-theme");
      setTheme(cur === "light" ? "dark" : "light");
    } else if (e.ctrlKey && e.key.toLowerCase() === "o") {
      e.preventDefault();
      state.appendMode = false;
      $("fileInput").click();
    } else if (e.ctrlKey && e.key === "Enter" && !$("btnProcess").disabled) {
      e.preventDefault();
      runProcess();
    }
  });
  window.addEventListener("resize", () => {
    drawCrop();
    layoutCompare();
    layoutAblation();
    drawZoom();
  });

  // --- Back to Landing / Home ---
  $("btnHome").addEventListener("click", () => {
    if (!state.busy) window.location.href = "/";
  });

  const savedTheme = localStorage.getItem("docshadow_pocket_theme") || "light";
  setTheme(savedTheme);
  syncDockControls();
})();
