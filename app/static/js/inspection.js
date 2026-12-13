(function () {
  "use strict";

  const HMI = (window.HMI = window.HMI || {});

  function readBootstrap() {
    const el = document.getElementById("hmi-bootstrap");
    if (!el) return { profiles: [], support_counts: {} };
    try {
      return JSON.parse(el.textContent || "{}");
    } catch (_err) {
      return { profiles: [], support_counts: {} };
    }
  }

  const bootstrap = readBootstrap();
  HMI.supportCounts = bootstrap.support_counts || {};
  HMI.profiles = bootstrap.profiles || [];

  const state = {
    inFlight: false,
    cameraMode: "idle", // "idle" | "server" | "webcam" | "upload"
    webcamStream: null,
    autoStrideActive: false,
    autoStridePaused: false,
    autoStrideTimer: null,
    currentResult: null,
    winclipFiles: [],
    recentCaptures: [],
    rollFourPointTotal: 0,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  let toastTimer = null;
  HMI.showToast = function (message, level) {
    const toast = $("hmi-toast");
    const msgEl = $("hmi-toast-msg");
    if (!toast || !msgEl) return;
    msgEl.textContent = message;
    toast.classList.remove("hidden", "is-error", "is-warning");
    if (level === "error") toast.classList.add("is-error");
    if (level === "warning") toast.classList.add("is-warning");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.add("hidden"), 5000);
  };

  function setActiveTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.tab === tabName);
    });
    $("view-inspection").classList.toggle("hidden", tabName !== "inspection");
    $("view-dashboard").classList.toggle("hidden", tabName !== "dashboard");
    $("view-admin").classList.toggle("hidden", tabName !== "admin");

    if (tabName === "dashboard" && typeof HMI.refreshDashboard === "function") {
      HMI.refreshDashboard();
    }
    if (tabName === "admin" && typeof HMI.refreshAdmin === "function") {
      HMI.refreshAdmin();
    }
  }

  function computeStrideMs() {
    const fov = parseFloat($("input-fov-cm").value);
    const speed = parseFloat($("input-speed-cms").value);
    const readout = $("stride-ms-readout");
    if (!Number.isFinite(fov) || !Number.isFinite(speed) || fov <= 0 || speed <= 0) {
      readout.textContent = "INVALID";
      readout.classList.add("is-invalid");
      return null;
    }
    const strideMs = Math.round(((fov * 0.85) / speed) * 1000);
    if (!Number.isFinite(strideMs) || strideMs <= 0) {
      readout.textContent = "INVALID";
      readout.classList.add("is-invalid");
      return null;
    }
    readout.textContent = `${strideMs} ms`;
    readout.classList.remove("is-invalid");
    return strideMs;
  }

  function updatePrimaryButtonLabel() {
    const btn = $("btn-capture-inspect");
    if (!btn) return;
    if (state.inFlight) {
      btn.textContent = "INSPECTING...";
      btn.disabled = true;
      return;
    }
    btn.disabled = false;
    if (state.autoStrideActive) {
      btn.textContent = state.autoStridePaused
        ? "RESUME AUTO-STRIDE [SPACE]"
        : "PAUSE AUTO-STRIDE [SPACE]";
    } else {
      btn.textContent = "CAPTURE & INSPECT [SPACE]";
    }
  }

  function stopAutoStrideTimer() {
    if (state.autoStrideTimer !== null) {
      clearInterval(state.autoStrideTimer);
      state.autoStrideTimer = null;
    }
  }

  function scheduleAutoStrideTimer(strideMs) {
    stopAutoStrideTimer();
    state.autoStrideTimer = setInterval(() => {
      if (!state.autoStridePaused && !state.inFlight) {
        runInspectionOnce();
      }
    }, strideMs);
  }

  function startAutoStride() {
    const strideMs = computeStrideMs();
    if (strideMs === null) {
      HMI.showToast("Cannot start Auto-Stride: FOV Height and Roll Speed must be > 0.", "error");
      $("select-inspection-mode").value = "manual";
      state.autoStrideActive = false;
      state.autoStridePaused = false;
      stopAutoStrideTimer();
      updatePrimaryButtonLabel();
      return false;
    }
    state.autoStrideActive = true;
    state.autoStridePaused = false;
    scheduleAutoStrideTimer(strideMs);
    updatePrimaryButtonLabel();
    HMI.showToast(`Auto-Stride started (${strideMs} ms). Press SPACE to pause/resume.`, "info");
    return true;
  }

  function handleStrideParamChange() {
    const strideMs = computeStrideMs();
    if (!state.autoStrideActive) return;
    if (strideMs === null) {
      stopAutoStride();
      $("select-inspection-mode").value = "manual";
      HMI.showToast("Auto-Stride stopped: FOV Height and Roll Speed must be > 0.", "error");
      return;
    }
    scheduleAutoStrideTimer(strideMs);
  }

  function stopAutoStride() {
    stopAutoStrideTimer();
    state.autoStrideActive = false;
    state.autoStridePaused = false;
    updatePrimaryButtonLabel();
  }

  function toggleAutoStridePause() {
    if (!state.autoStrideActive) return;
    state.autoStridePaused = !state.autoStridePaused;
    updatePrimaryButtonLabel();
    HMI.showToast(state.autoStridePaused ? "Auto-Stride paused." : "Auto-Stride resumed.", "info");
  }

  function setPipelineState(status) {
    document.querySelectorAll("#pipeline-strip .pipe-step").forEach((el) => {
      el.classList.remove("is-running", "is-done");
      if (status === "running") el.classList.add("is-running");
      if (status === "done") el.classList.add("is-done");
    });
  }

  function stopWebcamTracks() {
    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach((t) => t.stop());
      state.webcamStream = null;
    }
    const video = $("webcam-feed");
    if (video) video.srcObject = null;
  }

  function showLiveFeedElement(kind) {
    $("mjpeg-feed").classList.toggle("hidden", kind !== "server");
    $("webcam-feed").classList.toggle("hidden", kind !== "webcam");
    $("manual-preview").classList.toggle("hidden", kind !== "upload");
    $("live-placeholder").classList.toggle("hidden", kind !== "idle");
  }

  async function startCamera() {
    const sourceSel = $("select-camera-source").value;
    if (sourceSel === "upload") {
      state.cameraMode = "upload";
      $("cam-mode-indicator").textContent = "MODE: MANUAL UPLOAD";
      $("status-cam").textContent = "UPLOAD";
      return;
    }

    const sourcePayload =
      sourceSel === "droidcam"
        ? ($("input-droidcam-url").value.trim() || "http://127.0.0.1:4747/video")
        : 0;

    try {
      const res = await fetch("/api/camera/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: sourcePayload }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data.available) {
        stopWebcamTracks();
        state.cameraMode = "server";
        $("mjpeg-feed").src = `/api/camera/stream?t=${Date.now()}`;
        showLiveFeedElement("server");
        $("btn-camera-toggle").textContent = "Stop Cam";
        $("status-cam").textContent = "MJPEG LIVE";
        $("cam-mode-indicator").textContent = "MODE: SERVER MJPEG";
        $("viewport-source-status").textContent = "Camera Stream Active";
        return;
      }
      await startWebcamFallback(data.error || "Server camera unavailable");
    } catch (_err) {
      await startWebcamFallback("Server camera unreachable");
    }
  }

  async function startWebcamFallback(reason) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      state.cameraMode = "idle";
      showLiveFeedElement("idle");
      $("status-cam").textContent = "UNAVAILABLE";
      HMI.showToast(`${reason}; browser getUserMedia unavailable.`, "error");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      state.webcamStream = stream;
      state.cameraMode = "webcam";
      const video = $("webcam-feed");
      video.srcObject = stream;
      showLiveFeedElement("webcam");
      $("btn-camera-toggle").textContent = "Stop Cam";
      $("status-cam").textContent = "WEBCAM FALLBACK";
      $("cam-mode-indicator").textContent = "MODE: BROWSER WEBCAM";
      $("viewport-source-status").textContent = "Browser Webcam Fallback";
      HMI.showToast(`${reason}. Switched to browser webcam fallback.`, "warning");
    } catch (err) {
      state.cameraMode = "idle";
      showLiveFeedElement("idle");
      $("status-cam").textContent = "UNAVAILABLE";
      HMI.showToast(`Camera fallback failed: ${err.message || err}`, "error");
    }
  }

  async function stopCamera() {
    try {
      await fetch("/api/camera/stop", { method: "POST" });
    } catch (_err) {
      // ignore
    }
    stopWebcamTracks();
    $("mjpeg-feed").removeAttribute("src");
    if ($("select-camera-source").value === "upload") {
      state.cameraMode = "upload";
      $("status-cam").textContent = "UPLOAD";
    } else {
      state.cameraMode = "idle";
      showLiveFeedElement("idle");
      $("status-cam").textContent = "IDLE";
    }
    $("btn-camera-toggle").textContent = "Start Cam";
    $("viewport-source-status").textContent = "Standby";
  }

  function collectMetadata() {
    const rollId = $("input-roll-id").value.trim();
    const orderId = $("input-order-id").value.trim();
    const profileRaw = $("select-profile").value;
    const patternMode = $("select-pattern-mode").value;
    const fabricOverride = $("select-fabric-override").value;
    const measurementMode = $("select-measurement").value;
    const supportShots = parseInt($("select-winclip-shots").value, 10) || 5;

    const isPreset = profileRaw && profileRaw.startsWith("preset:");
    const meta = {
      roll_id: rollId || null,
      order_id: orderId || null,
      profile_id: !isPreset && profileRaw ? parseInt(profileRaw, 10) : null,
      profile_preset: isPreset ? profileRaw.slice(7) : null,
      pattern_mode: patternMode,
      fabric_override: fabricOverride,
      measurement_mode: measurementMode,
      support_shots: supportShots,
    };

    if (measurementMode === "manual_area") {
      const w = parseFloat($("input-width-cm").value);
      const h = parseFloat($("input-height-cm").value);
      if (Number.isFinite(w) && w > 0 && Number.isFinite(h) && h > 0) {
        meta.fabric_width_cm = w;
        meta.fabric_height_cm = h;
      }
    }
    return meta;
  }

  function appendMetaToFormData(fd, meta) {
    Object.entries(meta).forEach(([k, v]) => {
      if (v !== null && v !== undefined && v !== "") {
        fd.append(k, String(v));
      }
    });
    if (meta.pattern_mode === "unknown") {
      state.winclipFiles.forEach((file) => fd.append("support_images", file));
    }
  }

  function captureVideoFrameBlob(videoEl) {
    return new Promise((resolve, reject) => {
      const w = videoEl.videoWidth || 640;
      const h = videoEl.videoHeight || 480;
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(videoEl, 0, 0, w, h);
      canvas.toBlob(
        (blob) => {
          if (blob) resolve(blob);
          else reject(new Error("Failed to capture webcam frame."));
        },
        "image/jpeg",
        0.92
      );
    });
  }

  async function runInspectionOnce() {
    if (state.inFlight) return;
    const meta = collectMetadata();

    if (meta.pattern_mode === "unknown" && state.winclipFiles.length < meta.support_shots) {
      HMI.showToast(
        `WinCLIP requires ${meta.support_shots} reference images (${state.winclipFiles.length} loaded).`,
        "warning"
      );
      if (state.autoStrideActive) stopAutoStride();
      return;
    }

    state.inFlight = true;
    updatePrimaryButtonLabel();
    setPipelineState("running");

    try {
      let res;
      if (state.cameraMode === "server") {
        if (meta.pattern_mode === "unknown") {
          const fd = new FormData();
          appendMetaToFormData(fd, meta);
          res = await fetch("/api/inspect_latest", {
            method: "POST",
            body: fd,
          });
        } else {
          res = await fetch("/api/inspect_latest", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(meta),
          });
        }
      } else if (state.cameraMode === "webcam") {
        const blob = await captureVideoFrameBlob($("webcam-feed"));
        const fd = new FormData();
        fd.append("image", blob, "webcam_frame.jpg");
        appendMetaToFormData(fd, meta);
        res = await fetch("/api/inspect", { method: "POST", body: fd });
      } else {
        const fileInput = $("input-manual-file");
        const file = fileInput && fileInput.files && fileInput.files[0];
        if (!file) {
          throw new Error("No camera active and no manual image selected.");
        }
        const fd = new FormData();
        fd.append("image", file);
        appendMetaToFormData(fd, meta);
        res = await fetch("/api/inspect", { method: "POST", body: fd });
      }

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.error || `Inspection failed (${res.status})`);
      }

      setPipelineState("done");
      renderInspectionResult(data);
    } catch (err) {
      setPipelineState("idle");
      if (state.autoStrideActive) {
        stopAutoStride();
        $("select-inspection-mode").value = "manual";
      }
      HMI.showToast(err.message || "Inspection error", "error");
    } finally {
      state.inFlight = false;
      updatePrimaryButtonLabel();
    }
  }

  function updateResultViewportImage() {
    const r = state.currentResult;
    const img = $("result-viewport");
    const placeholder = $("result-placeholder");
    if (!r || r.images_purged || !r.urls || Object.keys(r.urls).length === 0) {
      img.classList.add("hidden");
      placeholder.classList.remove("hidden");
      placeholder.textContent = r && r.images_purged
        ? "0-pt PASS: frame purged (no defects stored)."
        : "Awaiting capture. Click result image to probe local anomaly score.";
      return;
    }

    const showBbox = $("toggle-bbox").checked;
    const showClahe = $("toggle-clahe").checked;
    let url = r.urls.blended || r.urls.original;
    if (showBbox && r.urls.bbox) url = r.urls.bbox;
    else if (showClahe && r.urls.preprocessed) url = r.urls.preprocessed;

    img.src = url;
    img.classList.remove("hidden");
    placeholder.classList.add("hidden");
  }

  function renderInspectionResult(data) {
    state.currentResult = data;

    // Decision banner: frame-level defect status + roll-level ASTM D5430 status
    const banner = $("decision-banner");
    const decision = String(data.decision || "PASS").toUpperCase();
    const pts = Number(data.four_point_score || 0);
    const frameDefect = Boolean(data.is_defect) || pts > 0;
    const frameLabel = frameDefect ? "DEFECT DETECTED" : "CLEAN";

    banner.classList.remove("is-pass", "is-hold", "is-reject");
    if (!frameDefect && decision === "PASS") {
      banner.classList.add("is-pass");
    } else if (decision === "REJECT" || (frameDefect && pts >= 4)) {
      banner.classList.add("is-reject");
    } else {
      banner.classList.add("is-hold");
    }

    $("decision-label").textContent = frameLabel;
    $("decision-route").textContent = `Route: ${data.anomaly_route || "--"}`;
    $("decision-points").textContent = `${pts} pts`;

    const rollBadge = $("decision-roll-badge");
    if (rollBadge) {
      rollBadge.textContent = `ROLL: ${decision}`;
      rollBadge.className =
        "badge " + (decision === "PASS" ? "badge-pass" : decision === "HOLD" ? "badge-hold" : "badge-reject");
    }

    state.rollFourPointTotal += pts;
    $("status-4pt").textContent = String(state.rollFourPointTotal);

    // 6 Metrics
    $("metric-score").textContent = Number(data.anomaly_score || 0).toFixed(4);
    $("metric-fabric").textContent = `${data.fabric_type || "--"} (${Math.round((data.fabric_confidence || 0) * 100)}%)`;
    $("metric-pattern").textContent = `${data.pattern_type || "--"}`;
    const detectedClasses = Array.isArray(data.detected_classes) && data.detected_classes.length
      ? data.detected_classes.join(", ")
      : (data.anomaly_class || "normal");
    $("metric-defect").textContent = detectedClasses;
    const conf = Number(data.anomaly_confidence || 0);
    $("metric-confidence").textContent = `${(conf * 100).toFixed(1)}%`;
    const defectCount = Array.isArray(data.defects) ? data.defects.length : 0;
    $("metric-defects").textContent = `${defectCount} (${data.fabric_total_area_cm2 ? Number(data.fabric_total_area_cm2).toFixed(1) + " cm²" : "ratio"})`;

    // Viewport & slider
    const alphaPct = Math.round((data.default_alpha ?? 0.45) * 100);
    $("slider-heatmap-alpha").value = String(alphaPct);
    $("alpha-value-label").textContent = `${alphaPct}%`;
    $("slider-heatmap-alpha").disabled = Boolean(data.images_purged);
    updateResultViewportImage();

    // HITL Verification Bar
    const hitlBar = $("hitl-bar");
    const isLowConf = conf < 0.85;
    const isKnitted = String(data.fabric_type || "").toLowerCase() === "knitted";
    hitlBar.classList.toggle("is-amber-alert", isLowConf || isKnitted);

    const reasons = [];
    if (isLowConf) reasons.push(`conf ${(conf * 100).toFixed(0)}% < 85%`);
    if (isKnitted) reasons.push("Knitted fabric");
    $("hitl-alert-reason").textContent = reasons.length ? `Review: ${reasons.join(" · ")}` : "Verified ready";

    ["btn-hitl-confirm", "btn-hitl-override", "btn-hitl-false-pos", "btn-hitl-save-support"].forEach((id) => {
      $(id).disabled = false;
    });

    if (data.anomaly_class) {
      const sel = $("select-hitl-override-class");
      const hasOption = Array.from(sel.options).some((o) => o.value === data.anomaly_class);
      if (hasOption) sel.value = data.anomaly_class;
    }

    // Recent Roll Captures
    state.recentCaptures.unshift({
      roll: data.roll_id || "--",
      cls: data.anomaly_class || "normal",
      score: Number(data.anomaly_score || 0).toFixed(3),
      pts: pts,
      frameDefect: frameDefect,
      decision: decision,
    });
    if (state.recentCaptures.length > 8) state.recentCaptures.pop();
    renderRecentCaptures();
  }

  function renderRecentCaptures() {
    const tbody = $("recent-captures-body");
    $("recent-captures-count").textContent = String(state.recentCaptures.length);
    if (state.recentCaptures.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" style="text-align:center; color:var(--text-muted);">No captures yet.</td></tr>';
      return;
    }
    tbody.innerHTML = state.recentCaptures
      .map((row) => {
        const badgeCls =
          row.decision === "PASS" ? "badge-pass" : row.decision === "HOLD" ? "badge-hold" : "badge-reject";
        const frameCls = row.frameDefect ? (row.pts >= 4 ? "badge-reject" : "badge-hold") : "badge-pass";
        const frameText = row.frameDefect ? "DEFECT DETECTED" : "CLEAN";
        return `<tr>
          <td class="mono">${escapeHtml(row.roll)}</td>
          <td class="mono">${escapeHtml(row.cls)}</td>
          <td class="mono">${row.score}</td>
          <td class="mono">${row.pts}</td>
          <td><span class="badge ${frameCls}">${frameText}</span></td>
          <td><span class="badge ${badgeCls}">ROLL: ${row.decision}</span></td>
        </tr>`;
      })
      .join("");
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function saveSupportSample(defectClass) {
    const r = state.currentResult;
    if (!r || !r.result_id) return;
    try {
      const res = await fetch("/api/support/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          result_id: r.result_id,
          fabric_type: r.fabric_type || "woven",
          defect_class: defectClass,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || "Failed to save support sample");
      if (data.support_counts) {
        HMI.supportCounts = data.support_counts;
        if (typeof HMI.renderSupportCounts === "function") {
          HMI.renderSupportCounts();
        }
      }
      HMI.showToast(`Saved crop to ${data.fabric_type}/${data.defect_class} support set.`, "info");
    } catch (err) {
      HMI.showToast(err.message || "Support save failed", "error");
    }
  }

  function updateWinclipBadge() {
    const shots = parseInt($("select-winclip-shots").value, 10) || 5;
    $("winclip-count-badge").textContent = `${state.winclipFiles.length} / ${shots}`;
  }

  function initEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
    });

    $("hmi-toast-close").addEventListener("click", () => $("hmi-toast").classList.add("hidden"));

    // Roll ID status cell
    $("input-roll-id").addEventListener("input", (e) => {
      $("status-roll").textContent = e.target.value.trim() || "--";
      state.rollFourPointTotal = 0;
      $("status-4pt").textContent = "0";
    });

    // Pattern mode
    $("select-pattern-mode").addEventListener("change", (e) => {
      const isUnknown = e.target.value === "unknown";
      $("field-fabric-override").style.display = isUnknown ? "flex" : "none";
      $("winclip-stepper").classList.toggle("hidden", !isUnknown);
    });

    // Measurement mode
    $("select-measurement").addEventListener("change", (e) => {
      $("manual-cm-inputs").classList.toggle("hidden", e.target.value !== "manual_area");
    });

    // Camera source
    $("select-camera-source").addEventListener("change", (e) => {
      const val = e.target.value;
      $("input-droidcam-url").classList.toggle("hidden", val !== "droidcam");
      $("btn-choose-file").classList.toggle("hidden", val !== "upload");
      $("btn-camera-toggle").classList.toggle("hidden", val === "upload");
      if (state.cameraMode === "server" || state.cameraMode === "webcam") {
        stopCamera();
      }
      if (val === "upload") {
        state.cameraMode = "upload";
        $("cam-mode-indicator").textContent = "MODE: MANUAL UPLOAD";
        $("status-cam").textContent = "UPLOAD";
      } else {
        state.cameraMode = "idle";
        showLiveFeedElement("idle");
        $("cam-mode-indicator").textContent =
          val === "droidcam" ? "MODE: DROIDCAM MJPEG" : "MODE: SERVER MJPEG";
      }
    });

    $("btn-camera-toggle").addEventListener("click", () => {
      if (state.cameraMode === "server" || state.cameraMode === "webcam") stopCamera();
      else startCamera();
    });

    // Manual file input
    $("btn-choose-file").addEventListener("click", () => $("input-manual-file").click());
    $("input-manual-file").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      $("manual-filename-label").textContent = file.name;
      const preview = $("manual-preview");
      preview.src = URL.createObjectURL(file);
      state.cameraMode = "upload";
      showLiveFeedElement("upload");
    });

    // Auto-Stride controls
    $("input-fov-cm").addEventListener("input", handleStrideParamChange);
    $("input-speed-cms").addEventListener("input", handleStrideParamChange);
    $("select-inspection-mode").addEventListener("change", (e) => {
      if (e.target.value === "autostride") startAutoStride();
      else stopAutoStride();
    });

    // Primary Capture & Inspect / Pause-Resume button
    $("btn-capture-inspect").addEventListener("click", () => {
      if (state.autoStrideActive) toggleAutoStridePause();
      else runInspectionOnce();
    });

    // Keyboard SPACE shortcut
    document.addEventListener("keydown", (e) => {
      if (e.code !== "Space") return;
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || tag === "BUTTON") return;
      if ($("view-inspection").classList.contains("hidden")) return;
      e.preventDefault();
      if (state.autoStrideActive) toggleAutoStridePause();
      else runInspectionOnce();
    });

    // Viewport toggles
    $("toggle-bbox").addEventListener("change", updateResultViewportImage);
    $("toggle-clahe").addEventListener("change", updateResultViewportImage);

    // Heatmap alpha slider
    $("slider-heatmap-alpha").addEventListener("input", (e) => {
      $("alpha-value-label").textContent = `${e.target.value}%`;
    });
    $("slider-heatmap-alpha").addEventListener("change", async (e) => {
      const r = state.currentResult;
      if (!r || r.images_purged) return;
      const alpha = parseInt(e.target.value, 10) / 100;
      try {
        const res = await fetch("/api/blend", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ result_id: r.result_id, alpha }),
        });
        const data = await res.json();
        if (res.ok && data.url) {
          r.urls.blended = data.url;
          if (!$("toggle-bbox").checked && !$("toggle-clahe").checked) {
            $("result-viewport").src = `${data.url}?t=${Date.now()}`;
          }
        }
      } catch (_err) {
        HMI.showToast("Failed to update heatmap blend.", "error");
      }
    });

    // Click-to-Probe
    $("result-viewport").addEventListener("click", async (e) => {
      const r = state.currentResult;
      if (!r || !r.result_id) return;
      const rect = e.target.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      try {
        const res = await fetch("/api/local-score", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            result_id: r.result_id,
            x,
            y,
            viewWidth: rect.width,
            viewHeight: rect.height,
          }),
        });
        const data = await res.json();
        if (res.ok) {
          $("probe-coords").textContent = `XY: (${data.x}, ${data.y})`;
          $("probe-score").textContent = `Score: ${Number(data.local_score || 0).toFixed(4)}`;
          $("probe-defect").textContent = `Class: ${data.suggested_defect || "--"}`;
        }
      } catch (_err) {
        // ignore probe error
      }
    });

    // WinCLIP stepper
    $("select-winclip-shots").addEventListener("change", updateWinclipBadge);
    $("btn-winclip-upload").addEventListener("click", () => $("input-winclip-files").click());
    $("input-winclip-files").addEventListener("change", (e) => {
      const files = Array.from(e.target.files || []);
      state.winclipFiles = state.winclipFiles.concat(files);
      updateWinclipBadge();
    });
    $("btn-winclip-capture").addEventListener("click", async () => {
      try {
        let blob;
        if (state.cameraMode === "server") {
          const res = await fetch("/api/camera/frame");
          if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            throw new Error(errData.error || `Camera frame unavailable (${res.status})`);
          }
          blob = await res.blob();
        } else if (state.cameraMode === "webcam") {
          blob = await captureVideoFrameBlob($("webcam-feed"));
        } else {
          HMI.showToast("Capture From Cam requires active camera stream, or use Add Reference Images.", "warning");
          return;
        }
        const file = new File([blob], `support_${Date.now()}.jpg`, { type: "image/jpeg" });
        state.winclipFiles.push(file);
        updateWinclipBadge();
      } catch (err) {
        HMI.showToast(err.message || "Capture failed", "error");
      }
    });
    $("btn-winclip-clear").addEventListener("click", () => {
      state.winclipFiles = [];
      $("input-winclip-files").value = "";
      updateWinclipBadge();
    });

    // HITL actions
    $("btn-hitl-confirm").addEventListener("click", () => {
      const r = state.currentResult;
      if (!r) return;
      saveSupportSample(r.anomaly_class || "normal");
    });
    $("btn-hitl-override").addEventListener("click", () => {
      const cls = $("select-hitl-override-class").value;
      saveSupportSample(cls);
    });
    $("btn-hitl-false-pos").addEventListener("click", () => {
      saveSupportSample("normal");
    });
    $("btn-hitl-save-support").addEventListener("click", () => {
      const cls = $("select-hitl-override-class").value || (state.currentResult && state.currentResult.anomaly_class) || "normal";
      saveSupportSample(cls);
    });

    computeStrideMs();
    updatePrimaryButtonLabel();
    updateWinclipBadge();
  }

  document.addEventListener("DOMContentLoaded", initEvents);
})();
