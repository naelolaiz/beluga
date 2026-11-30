/**
 * app.js — Interactive Web Audio Player, Vertically Stacked Spectrogram UI & Direct Drawing Studio
 * Pairs with dsp.js (pure JS IFFT + Griffin-Lim + multi-channel color unmixing).
 */

(function () {
  "use strict";

  const DSP = window.Img2AudioDSP;

  const COLOR_OPTIONS = [
    "luma", "blue", "yellow", "red", "alpha",
    "green", "cyan", "magenta", "orange", "purple", "black", "white",
    "inv_alpha", "r", "g", "b", "custom",
  ];

  const MAX_UNDO = 30;

  // Application state
  const state = {
    sourceImg: null,          // Optional imported HTMLImageElement
    sourceLabel: "",
    workCanvas: null,         // Editable RGBA canvas (source for both display & synthesis!)
    canvasBgMode: "white",    // "white" | "black" | "transparent"
    undoStack: [],            // ImageData[]
    redoStack: [],            // ImageData[]
    synthResult: null,        // { channels, labels, activeIndices, sr, duration, scale, fminHz, fmaxHz, specCanvases, rmsDbs }
    synthRunning: false,
    autoSynthTimer: null,

    // Drawing state
    draw: {
      tool: "brush",          // "scrub" | "brush" | "line" | "arc" | "curve" | "eraser"
      color: "#111111",
      activeSwatch: 0,        // 0..3 or -1 for custom
      size: 5,
      opacity: 1.0,
      softness: 0,
      arcCurvature: 0.42,     // 1-drag parabolic arc bend ratio
      guideGrid: true,
      snapPitch: false,
      autoSynth: false,
      // Active stroke state
      isDrawing: false,
      lastPt: null,           // { x, y } in workCanvas pixels
      midPt: null,            // midpoint for smooth quadratic brush
      startPt: null,          // start point for line / arc / curve
      currPt: null,           // current end point for live preview
      altDown: false,
      shiftDown: false,
      // 2-step quadratic Bézier curve state
      curveStage: 0,          // 0 = idle, 1 = dragging start->end, 2 = bending control point
      curveP0: null,
      curveP2: null,
      curveCtrl: null,
    },

    // Playback
    audioCtx: null,
    masterGainNode: null,
    limiterNode: null,
    activeNodes: [],
    isPlaying: false,
    playStartCtxTime: 0,
    playOffsetSec: 0,
    cursorTime: 0,
    loop: false,

    // Mixer (up to 4 channels)
    mixer: [
      { enabled: true,  spec: "luma",   customHex: "#0066ff", gain: 1.0, pan: 0.0,  mute: false, solo: false },
      { enabled: false, spec: "yellow", customHex: "#ffdd00", gain: 1.0, pan: -0.2, mute: false, solo: false },
      { enabled: false, spec: "red",    customHex: "#ee2222", gain: 1.0, pan: 0.2,  mute: false, solo: false },
      { enabled: false, spec: "alpha",  customHex: "#ffffff", gain: 1.0, pan: 0.0,  mute: false, solo: false },
    ],

    // Canvas layout cache for hit-testing
    layout: { plotX: 64, plotW: 600, basePanelH: 235, panels: [] },
    scrubbing: false,

    // Independent View Scaling (Zoom X / Zoom Y + draggable bottom border)
    view: {
      zoomX: 1.0,
      zoomY: 1.0,
      followPlayhead: true,
      hoverBorderIdx: -1,
      resizingY: false,
      resizePanelIdx: -1,
      resizeStartClientY: 0,
      resizeStartZoomY: 1.0,
    },

    // Playback tape speed (coupled speed + pitch)
    tapeSpeed: 1.0,

    // Ambisonics B-Format 3D Spatial Brush (Azimuth/Elevation/Directivity -> RGB; Alpha = W auto)
    ambi: {
      azDeg: 0,      // 0 = Front (+X), +90 = Left (+Y), +-180 = Back (-X), -90 = Right (-Y)
      elDeg: 0,      // -90 = Down (-Z), 0 = Horizon, +90 = Up (+Z)
      radius: 1.0,   // 0 = pure Omni (W only, #808080), 1 = directional rim
      orbit: false,  // true = sweep azimuth 360° along canvas X as you draw!
      dragging: false,
    },
  };

  const $ = (id) => document.getElementById(id);

  // -------------------------------------------------------------------------
  // Channel Swatches & Color Helpers
  // -------------------------------------------------------------------------
  function channelSpecToDrawHex(spec, customHex) {
    const s = (spec === "custom" ? customHex : spec).toLowerCase();
    if (s === "luma" || s === "gray" || s === "grey" || s === "ink") {
      return state.canvasBgMode === "black" ? "#ffffff" : "#111111";
    }
    if (s === "alpha" || s === "inv_alpha") return "#ffffff";
    if (s === "r") return "#ff0000";
    if (s === "g") return "#00ff00";
    if (s === "b") return "#0000ff";
    if (DSP.NAMED_COLORS[s]) {
      const [r, g, b] = DSP.NAMED_COLORS[s];
      return rgbToHex(r, g, b);
    }
    if (DSP.parseHexColor(s)) return s.startsWith("#") ? s : `#${s}`;
    return "#111111";
  }

  function rgbToHex(r, g, b) {
    const h = (v) => Math.round(Math.max(0, Math.min(1, v)) * 255).toString(16).padStart(2, "0");
    return `#${h(r)}${h(g)}${h(b)}`;
  }

  // -------------------------------------------------------------------------
  // Ambisonics B-Format 3D Spatial Brush Helpers (RGB = X/Y/Z, W = Alpha auto)
  // -------------------------------------------------------------------------
  function ambiDirToVecHex(azDeg, elDeg, radius = 1.0) {
    const az = (azDeg * Math.PI) / 180;
    const el = (elDeg * Math.PI) / 180;
    const r = Math.max(0, Math.min(1, radius));
    const cosEl = Math.cos(el);
    const x = r * cosEl * Math.cos(az);
    const y = r * cosEl * Math.sin(az);
    const z = r * Math.sin(el);
    const hex = rgbToHex(0.5 * (x + 1), 0.5 * (y + 1), 0.5 * (z + 1));
    return { x, y, z, hex };
  }

  function isAmbisonicsMode() {
    const el = $("colorMode");
    return el && el.value === "ambisonics";
  }

  function ambiColorAtWorkX(workX) {
    const a = state.ambi;
    if (isAmbisonicsMode() && a.orbit && state.workCanvas && state.workCanvas.width > 1) {
      const az = a.azDeg + (workX / state.workCanvas.width) * 360.0;
      return ambiDirToVecHex(az, a.elDeg, Math.max(0.25, a.radius)).hex;
    }
    return state.draw.color;
  }

  function drawAmbisonicsRadar() {
    const cv = $("ambiRadar");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const w = cv.width, h = cv.height;
    const cx = w * 0.5, cy = h * 0.5;
    const rad = Math.min(cx, cy) - 4;

    ctx.clearRect(0, 0, w, h);

    // Background disk with subtle spatial color ring
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.fillStyle = "#1b212d";
    ctx.fill();
    ctx.strokeStyle = "#48556e";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Colored directional ring ticks (Front=#ff8080, Left=#80ff80, Back=#008080, Right=#800080)
    const steps = 36;
    for (let i = 0; i < steps; i++) {
      const a0 = (i / steps) * 360;
      const a1 = ((i + 1) / steps) * 360;
      const { hex } = ambiDirToVecHex(a0, state.ambi.elDeg, 1.0);
      // Canvas angle: Front (az=0) is TOP (-pi/2), Left (az=+90) is LEFT (-pi)
      const c0 = -Math.PI / 2 - (a0 * Math.PI) / 180;
      const c1 = -Math.PI / 2 - (a1 * Math.PI) / 180;
      ctx.beginPath();
      ctx.arc(cx, cy, rad - 1.5, c1, c0);
      ctx.strokeStyle = hex;
      ctx.lineWidth = 3;
      ctx.stroke();
    }

    // Inner omni ring + crosshairs
    ctx.strokeStyle = "rgba(180, 195, 220, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, rad * 0.5, 0, Math.PI * 2);
    ctx.moveTo(cx - rad + 4, cy); ctx.lineTo(cx + rad - 4, cy);
    ctx.moveTo(cx, cy - rad + 4); ctx.lineTo(cx, cy + rad - 4);
    ctx.stroke();

    // Cardinal F/L/B/R labels
    ctx.font = "bold 8px sans-serif";
    ctx.fillStyle = "#c8d4ea";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("F", cx, cy - rad + 8);
    ctx.fillText("B", cx, cy + rad - 8);
    ctx.fillText("L", cx - rad + 8, cy);
    ctx.fillText("R", cx + rad - 8, cy);

    // Current aim vector dot
    const { x, y, hex } = ambiDirToVecHex(state.ambi.azDeg, state.ambi.elDeg, state.ambi.radius);
    // Screen X = -Y (Left is -screenX, Right is +screenX), Screen Y = -X (Front is -screenY)
    const px = cx - y * (rad - 5);
    const py = cy - x * (rad - 5);

    ctx.strokeStyle = "#50f5ff";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(px, py);
    ctx.stroke();

    ctx.fillStyle = hex;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(px, py, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  function syncAmbisonicsBrushUI(applyToDrawColor = false) {
    const bar = $("ambiToolbar");
    const active = isAmbisonicsMode();
    if (bar) bar.classList.toggle("hidden", !active);

    const { x, y, z, hex } = ambiDirToVecHex(state.ambi.azDeg, state.ambi.elDeg, state.ambi.radius);
    if ($("ambiElev")) $("ambiElev").value = String(Math.round(state.ambi.elDeg));
    if ($("ambiElevVal")) $("ambiElevVal").textContent = `${Math.round(state.ambi.elDeg)}°`;
    if ($("ambiSwatch")) $("ambiSwatch").style.background = hex;
    if ($("ambiReadout")) {
      const f = (v) => (v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2));
      const orbitTag = state.ambi.orbit ? " [360° Orbit]" : "";
      $("ambiReadout").textContent =
        `Az ${Math.round(state.ambi.azDeg)}° El ${Math.round(state.ambi.elDeg)}° | X:${f(x)} Y:${f(y)} Z:${f(z)} | W=auto (α)${orbitTag}`;
    }
    drawAmbisonicsRadar();

    if (applyToDrawColor && active) {
      state.draw.color = hex;
      state.draw.activeSwatch = -1;
      if ($("drawColorPicker")) $("drawColorPicker").value = hex;
      updateSwatchesUI();
      if (state.draw.tool === "scrub" || state.draw.tool === "eraser") setDrawTool("brush");
    }
  }

  function createAmbisonicsCanvas() {
    createBlankCanvas("transparent", 1000, 500);
    $("colorMode").value = "ambisonics";
    $("polarity").value = "auto";
    $("threshold").value = "0.02";
    $("gamma").value = "1.0";
    const foaSpecs = ["alpha", "r", "g", "b"];
    foaSpecs.forEach((p, i) => {
      state.mixer[i].enabled = true;
      state.mixer[i].spec = p;
      state.mixer[i].pan = 0;
    });
    syncMixerUIFromState();
    state.ambi.azDeg = 0;
    state.ambi.elDeg = 0;
    state.ambi.radius = 1.0;
    syncAmbisonicsBrushUI(true);
    setDrawTool("brush");
    setStatus("New Ambisonics B-Format canvas — aim the 3D radar or enable 360° Orbit Stroke; W (Alpha) is auto-calculated!");
  }

  function updateSwatchesUI() {
    const btns = document.querySelectorAll("#swatchGroup .swatch-btn");
    btns.forEach((btn, idx) => {
      const ch = state.mixer[idx];
      const spec = ch.spec === "custom" ? ch.customHex : ch.spec;
      const hex = channelSpecToDrawHex(ch.spec, ch.customHex);
      btn.classList.toggle("alpha-swatch", spec === "alpha" || spec === "inv_alpha");
      btn.style.background = hex;
      btn.style.opacity = ch.enabled ? "1" : "0.45";
      btn.title = `Draw with Ch ${idx + 1} color [${spec}]${ch.enabled ? "" : " (click to enable & draw)"}`;
      btn.classList.toggle("active", state.draw.activeSwatch === idx);
    });
  }

  function selectSwatch(idx) {
    const ch = state.mixer[idx];
    const hex = channelSpecToDrawHex(ch.spec, ch.customHex);
    state.draw.activeSwatch = idx;
    state.draw.color = hex;
    $("drawColorPicker").value = hex;
    if (!ch.enabled) {
      ch.enabled = true;
      $(`chEn${idx}`).checked = true;
    }
    if (state.draw.tool === "scrub" || state.draw.tool === "eraser") {
      setDrawTool("brush");
    }
    updateSwatchesUI();
  }

  // -------------------------------------------------------------------------
  // Build Channel Mixer Rows (4 configurable channels)
  // -------------------------------------------------------------------------
  function buildChannelUI() {
    const container = $("channelContainer");
    container.innerHTML = "";
    state.mixer.forEach((ch, idx) => {
      const box = document.createElement("div");
      box.className = "ch-box";

      const r1 = document.createElement("div");
      r1.className = "row";

      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.checked = ch.enabled;
      chk.id = `chEn${idx}`;
      chk.addEventListener("change", () => {
        ch.enabled = chk.checked;
        updateSwatchesUI();
      });

      const lbl = document.createElement("label");
      lbl.htmlFor = chk.id;
      lbl.textContent = `Ch ${idx + 1}`;
      lbl.style.fontWeight = "700";
      lbl.style.fontSize = "11.5px";
      lbl.style.minWidth = "32px";

      const sel = document.createElement("select");
      sel.id = `chSel${idx}`;
      for (const optName of COLOR_OPTIONS) {
        const o = document.createElement("option");
        o.value = optName;
        o.textContent = optName;
        if (optName === ch.spec) o.selected = true;
        sel.appendChild(o);
      }
      sel.addEventListener("change", () => {
        ch.spec = sel.value;
        updateSwatchesUI();
        if (state.draw.activeSwatch === idx) selectSwatch(idx);
      });

      const colorIn = document.createElement("input");
      colorIn.type = "color";
      colorIn.id = `chHex${idx}`;
      colorIn.value = ch.customHex;
      colorIn.title = "Pick custom hex color";
      colorIn.addEventListener("input", () => {
        ch.customHex = colorIn.value;
        ch.spec = "custom";
        sel.value = "custom";
        ch.enabled = true;
        chk.checked = true;
        updateSwatchesUI();
        if (state.draw.activeSwatch === idx) selectSwatch(idx);
      });

      const btnM = document.createElement("button");
      btnM.className = "mini toggle";
      btnM.textContent = "M";
      btnM.title = "Mute channel (live)";
      btnM.addEventListener("click", () => {
        ch.mute = !ch.mute;
        btnM.classList.toggle("active-mute", ch.mute);
        updateLiveMixerNodes();
      });

      const btnS = document.createElement("button");
      btnS.className = "mini toggle";
      btnS.textContent = "S";
      btnS.title = "Solo channel (live)";
      btnS.addEventListener("click", () => {
        ch.solo = !ch.solo;
        btnS.classList.toggle("active-solo", ch.solo);
        updateLiveMixerNodes();
      });

      r1.append(chk, lbl, sel, colorIn, btnM, btnS);

      const r2 = document.createElement("div");
      r2.className = "ch-sliders";
      const sGain = document.createElement("input");
      sGain.type = "range"; sGain.min = "0"; sGain.max = "150"; sGain.value = String(Math.round(ch.gain * 100));
      sGain.addEventListener("input", () => {
        ch.gain = parseFloat(sGain.value) / 100;
        updateLiveMixerNodes();
      });

      const sPan = document.createElement("input");
      sPan.type = "range"; sPan.min = "-100"; sPan.max = "100"; sPan.value = String(Math.round(ch.pan * 100));
      sPan.id = `chPan${idx}`;
      sPan.addEventListener("input", () => {
        ch.pan = parseFloat(sPan.value) / 100;
        updateLiveMixerNodes();
      });

      const gSpan = document.createElement("span"); gSpan.textContent = "Gain";
      const pSpan = document.createElement("span"); pSpan.textContent = "Pan";
      r2.append(gSpan, sGain, pSpan, sPan);

      box.append(r1, r2);
      container.appendChild(box);
    });
    updateSwatchesUI();
  }

  function syncMixerUIFromState() {
    state.mixer.forEach((ch, idx) => {
      $(`chEn${idx}`).checked = ch.enabled;
      $(`chSel${idx}`).value = ch.spec;
      $(`chHex${idx}`).value = ch.customHex;
      $(`chPan${idx}`).value = String(Math.round(ch.pan * 100));
    });
    updateSwatchesUI();
  }

  function getActiveChannelSpecs() {
    const specs = [];
    const activeIndices = [];
    state.mixer.forEach((ch, idx) => {
      if (!ch.enabled) return;
      const spec = ch.spec === "custom" ? ch.customHex : ch.spec;
      specs.push(spec);
      activeIndices.push(idx);
    });
    return { specs, activeIndices };
  }

  // -------------------------------------------------------------------------
  // Editable Work Canvas, Blank Canvas Presets & Undo/Redo History
  // -------------------------------------------------------------------------
  function ensureWorkCanvas(w = 1000, h = 500) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    state.workCanvas = c;
    $("btnExportDrawPng").disabled = false;
    return c;
  }

  function pushUndoSnapshot() {
    if (!state.workCanvas) return;
    const ctx = state.workCanvas.getContext("2d", { willReadFrequently: true });
    const snap = ctx.getImageData(0, 0, state.workCanvas.width, state.workCanvas.height);
    state.undoStack.push(snap);
    if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
    state.redoStack = [];
    updateUndoRedoButtons();
  }

  function updateUndoRedoButtons() {
    $("btnUndo").disabled = state.undoStack.length <= 1;
    $("btnRedo").disabled = state.redoStack.length === 0;
  }

  function undoDraw() {
    if (state.undoStack.length <= 1 || !state.workCanvas) return;
    const current = state.undoStack.pop();
    state.redoStack.push(current);
    const prev = state.undoStack[state.undoStack.length - 1];
    state.workCanvas.width = prev.width;
    state.workCanvas.height = prev.height;
    state.workCanvas.getContext("2d").putImageData(prev, 0, 0);
    updateUndoRedoButtons();
    renderStackCanvas();
    maybeScheduleAutoSynth();
  }

  function redoDraw() {
    if (state.redoStack.length === 0 || !state.workCanvas) return;
    const next = state.redoStack.pop();
    state.undoStack.push(next);
    state.workCanvas.width = next.width;
    state.workCanvas.height = next.height;
    state.workCanvas.getContext("2d").putImageData(next, 0, 0);
    updateUndoRedoButtons();
    renderStackCanvas();
    maybeScheduleAutoSynth();
  }

  function fillCanvasBackground(ctx, w, h, mode) {
    ctx.save();
    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = 1.0;
    ctx.shadowBlur = 0;
    if (mode === "transparent") {
      ctx.clearRect(0, 0, w, h);
    } else {
      ctx.fillStyle = mode === "black" ? "#000000" : "#ffffff";
      ctx.fillRect(0, 0, w, h);
    }
    ctx.restore();
  }

  function createBlankCanvas(mode) {
    stopPlayback();
    cancelPendingCurve();
    state.sourceImg = null;
    state.canvasBgMode = mode;
    state.sourceLabel = `Drawn Canvas (${mode})`;
    $("fileName").textContent = `${state.sourceLabel} (1000×500)`;
    $("cropX0").value = "0"; $("cropY0").value = "0"; $("cropX1").value = "1"; $("cropY1").value = "1";

    const c = ensureWorkCanvas(1000, 500);
    const ctx = c.getContext("2d", { willReadFrequently: true });
    fillCanvasBackground(ctx, c.width, c.height, mode);

    if (mode === "white") {
      $("polarity").value = "dark";
      $("bgColor").value = "white";
      state.draw.color = "#111111";
      $("drawColorPicker").value = "#111111";
    } else if (mode === "black") {
      $("polarity").value = "light";
      $("bgColor").value = "black";
      state.draw.color = "#ffffff";
      $("drawColorPicker").value = "#ffffff";
    } else {
      // Transparent RGBA canvas: ideal for blue/yellow/red/alpha
      $("polarity").value = "auto";
      $("bgColor").value = "white";
      state.draw.color = channelSpecToDrawHex(state.mixer[0].spec, state.mixer[0].customHex);
      $("drawColorPicker").value = state.draw.color;
    }

    state.undoStack = [];
    state.redoStack = [];
    pushUndoSnapshot();
    updateSwatchesUI();
    if (state.draw.tool === "scrub") setDrawTool("brush");
    renderStackCanvas();
    setStatus(`Created blank ${mode} canvas (1000×500). Draw directly on the top panel, then click ⚡ Synthesize!`);
  }

  function clearWorkCanvas() {
    if (!state.workCanvas) return;
    cancelPendingCurve();
    const ctx = state.workCanvas.getContext("2d", { willReadFrequently: true });
    fillCanvasBackground(ctx, state.workCanvas.width, state.workCanvas.height, state.canvasBgMode);
    pushUndoSnapshot();
    renderStackCanvas();
    maybeScheduleAutoSynth();
    setStatus("Canvas cleared.");
  }

  // -------------------------------------------------------------------------
  // Built-in Procedural SVG Demos
  // -------------------------------------------------------------------------
  function buildCaryevschiSvg() {
    const W = 990, H = 731;
    const nLines = 22, nBeats = 43, pCenter = 21.5;
    let lines = "";
    const xc = W * 0.5, yc = H * 0.5;
    for (let k = 0; k < nLines; k++) {
      const xl = (k / nBeats) * W;
      const xr = ((nBeats - k) / nBeats) * W;
      const yu = H - ((pCenter + k + 0.5) / 43) * H;
      const yd = H - ((pCenter - k - 0.5) / 43) * H;
      lines += `<polyline points="${xl.toFixed(1)},${yc.toFixed(1)} ${xc.toFixed(1)},${yu.toFixed(1)} ${xr.toFixed(1)},${yc.toFixed(1)}" fill="none" stroke="#111" stroke-width="1.35"/>`;
      lines += `<polyline points="${xl.toFixed(1)},${yc.toFixed(1)} ${xc.toFixed(1)},${yd.toFixed(1)} ${xr.toFixed(1)},${yc.toFixed(1)}" fill="none" stroke="#111" stroke-width="1.35"/>`;
    }
    const S = 44 / 43;
    let envs = "";
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        const pts = [];
        for (let i = 0; i <= 80; i++) {
          const a = 1 - (i / 80) * (21 / 21.5);
          const X = (a * a) / S;
          const Y = ((S - a) * (S - a)) / S;
          const x = (0.5 + sx * X * 0.5) * W;
          const y = H - (0.5 + sy * Y * 0.5) * H;
          pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
        }
        envs += `<polyline points="${pts.join(" ")}" fill="none" stroke="#000" stroke-width="2.1"/>`;
      }
    }
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
      <rect width="100%" height="100%" fill="#ffffff"/>
      ${lines}
      ${envs}
    </svg>`;
  }

  function build4ChColorSvg() {
    return `<svg xmlns="http://www.w3.org/2000/svg" width="840" height="420" viewBox="0 0 840 420">
      <line x1="36" y1="355" x2="804" y2="55" stroke="#0000ff" stroke-width="11" stroke-linecap="round"/>
      <line x1="36" y1="55" x2="804" y2="355" stroke="#ffff00" stroke-width="11" stroke-linecap="round"/>
      <path d="M 36 210 Q 228 85, 420 210 T 804 210" fill="none" stroke="#ff0000" stroke-width="11" stroke-linecap="round"/>
      <line x1="110" y1="388" x2="730" y2="388" stroke="#ffffff" stroke-opacity="0.72" stroke-width="13" stroke-linecap="round"/>
    </svg>`;
  }

  function buildAmbisonicsBFormatSvg() {
    return `<svg xmlns="http://www.w3.org/2000/svg" width="840" height="420" viewBox="0 0 840 420">
      <defs>
        <linearGradient id="azOrbit" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%"   stop-color="#ff8080"/>
          <stop offset="25%"  stop-color="#80ff80"/>
          <stop offset="50%"  stop-color="#008080"/>
          <stop offset="75%"  stop-color="#800080"/>
          <stop offset="100%" stop-color="#ff8080"/>
        </linearGradient>
        <linearGradient id="azCounter" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%"   stop-color="#800080"/>
          <stop offset="25%"  stop-color="#ff8080"/>
          <stop offset="50%"  stop-color="#80ff80"/>
          <stop offset="75%"  stop-color="#008080"/>
          <stop offset="100%" stop-color="#800080"/>
        </linearGradient>
        <linearGradient id="elevArc" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%"   stop-color="#808000"/>
          <stop offset="50%"  stop-color="#8080ff"/>
          <stop offset="100%" stop-color="#808000"/>
        </linearGradient>
      </defs>
      <path d="M 30 220 Q 225 110, 420 220 T 810 220" fill="none" stroke="url(#azOrbit)" stroke-width="12" stroke-linecap="round" stroke-opacity="0.95"/>
      <path d="M 30 315 Q 225 365, 420 295 T 810 315" fill="none" stroke="url(#azCounter)" stroke-width="10" stroke-linecap="round" stroke-opacity="0.85"/>
      <path d="M 60 365 Q 420 25, 780 365" fill="none" stroke="url(#elevArc)" stroke-width="11" stroke-linecap="round" stroke-opacity="0.90"/>
      <line x1="80" y1="392" x2="760" y2="392" stroke="#808080" stroke-width="9" stroke-linecap="round" stroke-opacity="0.60"/>
    </svg>`;
  }

  function loadImageFromBlobOrUrl(url, label, revokeAfter = false, bgMode = "white") {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        if (revokeAfter) URL.revokeObjectURL(url);
        state.sourceImg = img;
        state.sourceLabel = label;
        state.canvasBgMode = bgMode;
        $("fileName").textContent = `${label} (${img.naturalWidth || img.width}×${img.naturalHeight || img.height})`;
        copySourceImgToWorkCanvas();
        renderStackCanvas();
        resolve(img);
      };
      img.onerror = () => {
        if (revokeAfter) URL.revokeObjectURL(url);
        reject(new Error(`Could not decode image "${label}"`));
      };
      img.src = url;
    });
  }

  function stripSvgText(svgText) {
    try {
      const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
      if (doc.querySelector("parsererror")) return svgText;
      doc.querySelectorAll("text, tspan, textPath").forEach((el) => el.remove());
      return new XMLSerializer().serializeToString(doc);
    } catch (_) {
      return svgText;
    }
  }

  async function loadSvgText(svgText, label, bgMode = "white") {
    const cleanSvg = ($("chkIgnoreText") && $("chkIgnoreText").checked) ? stripSvgText(svgText) : svgText;
    const blob = new Blob([cleanSvg], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    await loadImageFromBlobOrUrl(url, label, true, bgMode);
  }

  function copySourceImgToWorkCanvas() {
    if (!state.sourceImg) return null;
    const img = state.sourceImg;
    const iw = img.naturalWidth || img.width;
    const ih = img.naturalHeight || img.height;
    const x0 = Math.max(0, Math.min(1, parseFloat($("cropX0").value) || 0));
    const y0 = Math.max(0, Math.min(1, parseFloat($("cropY0").value) || 0));
    const x1 = Math.max(0, Math.min(1, parseFloat($("cropX1").value) || 1));
    const y1 = Math.max(0, Math.min(1, parseFloat($("cropY1").value) || 1));
    const sx = Math.round(x0 * iw);
    const sy = Math.round(y0 * ih);
    const sw = Math.max(2, Math.round((x1 - x0) * iw));
    const sh = Math.max(2, Math.round((y1 - y0) * ih));

    const maxW = 1200;
    const sc = sw > maxW ? maxW / sw : 1.0;
    const cw = Math.max(2, Math.round(sw * sc));
    const ch = Math.max(2, Math.round(sh * sc));

    const c = ensureWorkCanvas(cw, ch);
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.clearRect(0, 0, cw, ch);
    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, cw, ch);

    // Detect whether imported image has transparency for smart eraser behavior
    const px = ctx.getImageData(0, 0, cw, ch).data;
    let transCount = 0;
    const step = Math.max(1, Math.floor((cw * ch) / 4000));
    let total = 0;
    let lumaSum = 0;
    for (let i = 0; i < cw * ch; i += step) {
      total++;
      const a = px[i * 4 + 3];
      if (a < 128) transCount++;
      else lumaSum += 0.2126 * px[i * 4] + 0.7152 * px[i * 4 + 1] + 0.0722 * px[i * 4 + 2];
    }
    if (transCount / Math.max(total, 1) > 0.15) {
      state.canvasBgMode = "transparent";
    } else {
      const avgLuma = lumaSum / Math.max(total - transCount, 1);
      state.canvasBgMode = avgLuma < 128 ? "black" : "white";
    }

    state.undoStack = [];
    state.redoStack = [];
    pushUndoSnapshot();
    updateSwatchesUI();
    return c;
  }

  // -------------------------------------------------------------------------
  // Drawing Engine (Brush, Line, 1-Drag Arc, 2-Step Curve, Eraser)
  // -------------------------------------------------------------------------
  function setDrawTool(tool) {
    cancelPendingCurve();
    state.draw.tool = tool;
    document.querySelectorAll("#toolGroup .tool-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tool === tool);
    });
    $("stackCanvas").style.cursor = tool === "scrub" ? "pointer" : "crosshair";
    renderStackCanvas();
  }

  function cancelPendingCurve() {
    state.draw.curveStage = 0;
    state.draw.curveP0 = null;
    state.draw.curveP2 = null;
    state.draw.curveCtrl = null;
    state.draw.isDrawing = false;
    state.draw.startPt = null;
    state.draw.currPt = null;
  }

  function configureStrokeStyle(ctx, isEraser = false, overrideColor = null) {
    const d = state.draw;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = d.size;

    if (isEraser) {
      ctx.shadowBlur = 0;
      if (state.canvasBgMode === "transparent") {
        ctx.globalCompositeOperation = "destination-out";
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = "rgba(0,0,0,1)";
      } else {
        ctx.globalCompositeOperation = "source-over";
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = state.canvasBgMode === "black" ? "#000000" : "#ffffff";
      }
    } else {
      const col = overrideColor || d.color;
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = d.opacity;
      ctx.strokeStyle = col;
      if (d.softness > 0) {
        ctx.shadowColor = col;
        ctx.shadowBlur = d.softness * 1.6;
      } else {
        ctx.shadowBlur = 0;
      }
    }
  }

  function strokeLineWork(ctx, p0, p1) {
    if (isAmbisonicsMode() && state.ambi.orbit) {
      const steps = 48;
      for (let i = 0; i < steps; i++) {
        const t0 = i / steps;
        const t1 = (i + 1) / steps;
        const x0 = p0.x + t0 * (p1.x - p0.x);
        const y0 = p0.y + t0 * (p1.y - p0.y);
        const x1 = p0.x + t1 * (p1.x - p0.x);
        const y1 = p0.y + t1 * (p1.y - p0.y);
        configureStrokeStyle(ctx, false, ambiColorAtWorkX(0.5 * (x0 + x1)));
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }
    } else {
      configureStrokeStyle(ctx, false);
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();
    }
  }

  function strokeQuadWork(ctx, p0, ctrl, p2) {
    if (isAmbisonicsMode() && state.ambi.orbit) {
      const steps = 64;
      let prevX = p0.x, prevY = p0.y;
      for (let i = 1; i <= steps; i++) {
        const t = i / steps;
        const mt = 1 - t;
        const nx = mt * mt * p0.x + 2 * mt * t * ctrl.x + t * t * p2.x;
        const ny = mt * mt * p0.y + 2 * mt * t * ctrl.y + t * t * p2.y;
        configureStrokeStyle(ctx, false, ambiColorAtWorkX(0.5 * (prevX + nx)));
        ctx.beginPath();
        ctx.moveTo(prevX, prevY);
        ctx.lineTo(nx, ny);
        ctx.stroke();
        prevX = nx; prevY = ny;
      }
    } else {
      configureStrokeStyle(ctx, false);
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.quadraticCurveTo(ctrl.x, ctrl.y, p2.x, p2.y);
      ctx.stroke();
    }
  }

  function computeArcControlPoint(p0, p1, curvature, flip) {
    const dx = p1.x - p0.x;
    const dy = p1.y - p0.y;
    const mx = 0.5 * (p0.x + p1.x);
    const my = 0.5 * (p0.y + p1.y);
    const sign = flip ? -1 : 1;
    // Perpendicular offset proportional to chord length -> smooth quadratic parabolic arc!
    const nx = -dy * curvature * sign;
    const ny = dx * curvature * sign;
    return { x: mx + nx, y: my + ny };
  }

  function applyLineShiftSnap(p0, p1, shiftDown) {
    if (!shiftDown) return p1;
    const dx = Math.abs(p1.x - p0.x);
    const dy = Math.abs(p1.y - p0.y);
    if (dx >= dy) return { x: p1.x, y: p0.y }; // Horizontal sustained pitch
    return { x: p0.x, y: p1.y };              // Vertical percussive broadband click
  }

  function screenToWorkPt(sx, sy) {
    const p0 = state.layout.panels && state.layout.panels[0];
    if (!p0 || !state.workCanvas) return null;
    const nx = Math.max(0, Math.min(1, (sx - p0.x) / Math.max(p0.w, 1)));
    let ny = Math.max(0, Math.min(1, (sy - p0.y) / Math.max(p0.h, 1)));

    // Optional semitone pitch snapping in 'notes' mode
    if (state.draw.snapPitch && state.layout.scale === "notes") {
      const fLo = Math.max(1, state.layout.fminHz);
      const fHi = Math.max(fLo + 1, state.layout.fmaxHz);
      const logLo = Math.log(fLo), logHi = Math.log(fHi);
      const f = Math.exp(logLo + (1 - ny) * (logHi - logLo));
      const mSnap = Math.round(DSP.freqToMidi(f));
      const fSnap = 440 * Math.pow(2, (mSnap - 69) / 12);
      ny = Math.max(0, Math.min(1, 1 - (Math.log(fSnap) - logLo) / (logHi - logLo)));
    }

    return {
      x: nx * state.workCanvas.width,
      y: ny * state.workCanvas.height,
    };
  }

  function workToScreenPt(wx, wy) {
    const p0 = state.layout.panels && state.layout.panels[0];
    if (!p0 || !state.workCanvas) return { x: 0, y: 0 };
    return {
      x: p0.x + (wx / state.workCanvas.width) * p0.w,
      y: p0.y + (wy / state.workCanvas.height) * p0.h,
    };
  }

  function commitGeometryToWorkCanvas(fn) {
    if (!state.workCanvas) return;
    const ctx = state.workCanvas.getContext("2d", { willReadFrequently: true });
    ctx.save();
    fn(ctx);
    ctx.restore();
    pushUndoSnapshot();
    renderStackCanvas();
    maybeScheduleAutoSynth();
  }

  function maybeScheduleAutoSynth() {
    if (!state.draw.autoSynth) return;
    if (state.autoSynthTimer) clearTimeout(state.autoSynthTimer);
    state.autoSynthTimer = setTimeout(() => {
      if (!state.synthRunning && state.workCanvas) {
        runSynthesis();
      }
    }, 220);
  }

  // -------------------------------------------------------------------------
  // Synthesis Pipeline (reads directly from editable workCanvas!)
  // -------------------------------------------------------------------------
  function yieldUI() {
    return new Promise((resolve) => setTimeout(resolve, 16));
  }

  async function runSynthesis() {
    if (!state.workCanvas) {
      setStatus("Create a blank canvas, load an image/SVG, or click a Demo first.");
      return;
    }
    if (state.synthRunning) return;
    const colorMode = $("colorMode").value;
    const isAmbisonics = colorMode === "ambisonics";
    const { specs, activeIndices } = getActiveChannelSpecs();
    if (!isAmbisonics && specs.length === 0) {
      setStatus("Enable at least one output channel.");
      return;
    }

    state.synthRunning = true;
    stopPlayback();
    $("btnSynthesize").disabled = true;
    $("btnPlay").disabled = true;
    $("btnStop").disabled = true;

    try {
      const c = state.workCanvas;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      const imgData = ctx.getImageData(0, 0, c.width, c.height);

      const scale = $("scaleMode").value;
      const baseDuration = Math.max(0.5, parseFloat($("duration").value) || 10);
      const timeScale = Math.max(0.1, parseFloat($("timeScale").value) || 1.0);
      const duration = Math.max(0.1, baseDuration * timeScale);
      const pitchScale = Math.max(0.1, parseFloat($("pitchScale").value) || 1.0);
      const pitchAnchor = $("pitchAnchor").value;
      const freqShiftHz = parseFloat($("freqShiftHz").value) || 0;
      const timeShift = (parseFloat($("timeShift").value) || 0) / 100.0;
      const shear = parseFloat($("shear").value) || 0;
      const reverseTime = $("chkReverseTime").checked;
      const invertPitch = $("chkInvertPitch").checked;

      const octaveShift = parseFloat($("octaveShift").value) || 0;
      const shiftMult = Math.pow(2, octaveShift);
      const sr = 44100;
      const fminHz = DSP.parseFreqOrNote($("fmin").value, scale) * shiftMult;
      const fmaxHz = Math.min(sr * 0.5, DSP.parseFreqOrNote($("fmax").value, scale) * shiftMult);
      const nFft = parseInt($("nFft").value, 10);
      const hopDiv = parseInt($("hopDiv").value, 10) || 8;
      const hop = Math.max(64, Math.floor(nFft / hopDiv));
      const timbre = $("timbre").value;
      const phase = timbre === "noise" ? "random" : $("phaseMode").value;
      const glIters = timbre === "noise" ? 0 : (parseInt($("glIters").value, 10) || 0);
      const spectralTilt = parseFloat($("spectralTilt").value) || 0;
      const threshold = parseFloat($("threshold").value) || 0;
      const gamma = parseFloat($("gamma").value) || 1.0;
      const blurPx = parseFloat($("blurPx").value) || 0;
      const equalLoudness = $("equalLoudness").checked;
      const normMode = $("normMode").value;

      let channels = [];
      let labels = [];
      let usedActiveIndices = activeIndices;

      if (isAmbisonics) {
        setStatus(`Synthesizing phase-coherent Ambisonics B-Format [W=Alpha, X=R, Y=G, Z=B] (Griffin-Lim ${glIters} iters)…`);
        await yieldUI();
        const foa = DSP.synthesizeAmbisonicsBFormat(imgData.data, c.width, c.height, {
          sr, nFft, hop, duration: baseDuration, timeScale, scale, fminHz, fmaxHz,
          threshold, gamma, blurPx, equalLoudness, timbre, spectralTilt, phase, iters: glIters,
          pitchScale, pitchAnchor, freqShiftHz, reverseTime, invertPitch, timeShift, shear,
        });
        channels = foa.channels;
        labels = foa.labels;
        usedActiveIndices = [0, 1, 2, 3];
      } else {
        setStatus(`Extracting ${specs.length} channel(s): ${specs.join(", ")}…`);
        await yieldUI();

        const extracted = DSP.extractChannelMaps(
          imgData.data, c.width, c.height, specs,
          {
            polarity: $("polarity").value,
            bg: $("bgColor").value,
            colorMode,
          }
        );
        labels = extracted.labels;

        for (let i = 0; i < extracted.maps.length; i++) {
          setStatus(`Synthesizing Ch ${i + 1}/${extracted.maps.length} [${labels[i]}] via IFFT (Griffin-Lim ${glIters} iters)…`);
          await yieldUI();
          const stft = DSP.mapImageToStftMag(extracted.maps[i], c.width, c.height, {
            sr, nFft, hop, duration: baseDuration, scale, fminHz, fmaxHz,
            threshold, gamma, blurPx, equalLoudness, timbre, spectralTilt,
            timeScale, pitchScale, pitchAnchor, freqShiftHz, reverseTime, invertPitch, timeShift, shear,
          });
          const sig = DSP.griffinLimSynthesize(stft.mag, stft.nFrames, nFft, hop, stft.nSamples, {
            phase, iters: glIters, seed: 100 + i,
          });
          channels.push(sig);
        }
      }

      // Always global-normalize Ambisonics so exact W:X:Y:Z spatial ratios are preserved!
      const effNorm = isAmbisonics ? "global" : normMode;
      const targetPeak = Math.pow(10, -1 / 20);
      if (effNorm === "per-channel") {
        for (const sig of channels) {
          let pk = 0;
          for (let i = 0; i < sig.length; i++) pk = Math.max(pk, Math.abs(sig[i]));
          if (pk > 1e-12) {
            const g = targetPeak / pk;
            for (let i = 0; i < sig.length; i++) sig[i] *= g;
          }
        }
      } else {
        let pk = 0;
        for (const sig of channels) {
          for (let i = 0; i < sig.length; i++) pk = Math.max(pk, Math.abs(sig[i]));
        }
        if (pk > 1e-12) {
          const g = targetPeak / pk;
          for (const sig of channels) {
            for (let i = 0; i < sig.length; i++) sig[i] *= g;
          }
        }
      }

      const specCanvases = [];
      const rmsDbs = [];
      for (let i = 0; i < channels.length; i++) {
        setStatus(`Rendering spectrogram for Ch ${i + 1}/${channels.length} [${labels[i]}] (N=${nFft})…`);
        await yieldUI();
        const sp = DSP.computeSpectrogramImage(channels[i], sr, nFft, hop, scale, fminHz, fmaxHz, 512, 60);
        const sc = document.createElement("canvas");
        sc.width = sp.width;
        sc.height = sp.height;
        sc.getContext("2d").putImageData(new ImageData(sp.rgba, sp.width, sp.height), 0, 0);
        specCanvases.push(sc);
        rmsDbs.push(sp.rmsDb);
      }

      state.synthResult = {
        channels, labels, activeIndices: usedActiveIndices, isAmbisonics,
        sr, nFft, hop, duration, scale, fminHz, fmaxHz, specCanvases, rmsDbs,
      };
      state.playOffsetSec = 0;
      state.cursorTime = 0;

      $("btnPlay").disabled = false;
      $("btnStop").disabled = false;
      $("btnExportWav").disabled = false;
      $("btnExportPng").disabled = false;
      $("btnExportVideo").disabled = false;
      updateTimecode(0, duration);
      renderStackCanvas();
      const dfHz = (sr / nFft).toFixed(2);
      const winMs = ((nFft / sr) * 1000).toFixed(0);
      const extra = isAmbisonics ? " [B-Format stereo monitor; Export WAV saves raw FuMa W,X,Y,Z]" : "";
      setStatus(`Synthesized ${channels.length} ch (${duration.toFixed(1)}s @ ${sr} Hz, N=${nFft}, Δf=${dfHz} Hz, win=${winMs} ms).${extra}`);
    } catch (err) {
      console.error(err);
      setStatus(`Error: ${err.message}`);
    } finally {
      state.synthRunning = false;
      $("btnSynthesize").disabled = false;
    }
  }

  // -------------------------------------------------------------------------
  // Web Audio API Multi-Channel Live Player
  // -------------------------------------------------------------------------
  function ensureAudioContext() {
    if (!state.audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AC();
      state.masterGainNode = state.audioCtx.createGain();
      state.limiterNode = state.audioCtx.createDynamicsCompressor();
      state.limiterNode.threshold.value = -2;
      state.limiterNode.knee.value = 6;
      state.limiterNode.ratio.value = 12;
      state.limiterNode.attack.value = 0.003;
      state.limiterNode.release.value = 0.08;
      state.masterGainNode.connect(state.limiterNode);
      state.limiterNode.connect(state.audioCtx.destination);
      state.masterGainNode.gain.value = parseFloat($("masterVol").value) / 100;
    }
    if (state.audioCtx.state === "suspended") state.audioCtx.resume();
  }

  function updateLiveMixerNodes() {
    if (!state.synthResult || !state.activeNodes.length) return;
    const { activeIndices } = state.synthResult;
    const anySolo = activeIndices.some((idx) => state.mixer[idx].solo);
    const now = state.audioCtx ? state.audioCtx.currentTime : 0;

    state.activeNodes.forEach((node, c) => {
      const ch = state.mixer[activeIndices[c]];
      const on = anySolo ? ch.solo : !ch.mute;
      node.gain.gain.setTargetAtTime(on ? ch.gain : 0.0, now, 0.015);
      if (node.panner) node.panner.pan.setTargetAtTime(ch.pan, now, 0.015);
    });
  }

  function clearActiveNodes() {
    for (const node of state.activeNodes) {
      try { node.src.onended = null; node.src.stop(); node.src.disconnect(); } catch (_) {}
      try { node.gain.disconnect(); } catch (_) {}
      try { if (node.panner) node.panner.disconnect(); } catch (_) {}
    }
    state.activeNodes = [];
  }

  // FuMa B-Format [W, X, Y, Z] -> stereo cardioid monitor matrix [gainL, gainR]
  const BFORMAT_STEREO_MATRIX = [
    [0.7071,  0.7071], // W (Omni)
    [0.25,    0.25],   // X (Front/Back cardioid bias)
    [0.65,   -0.65],   // Y (Left + / Right -)
    [0.12,    0.12],   // Z (subtle elevation cue on stereo monitor)
  ];

  function startPlayback(offsetSec = state.playOffsetSec) {
    if (!state.synthResult) return;
    ensureAudioContext();
    clearActiveNodes();

    const { channels, sr, duration, activeIndices, isAmbisonics } = state.synthResult;
    const startAt = offsetSec >= duration - 0.02 ? 0 : Math.max(0, offsetSec);
    const anySolo = activeIndices.some((idx) => state.mixer[idx].solo);
    const t0 = state.audioCtx.currentTime + 0.015;

    let merger = null;
    if (isAmbisonics) {
      merger = state.audioCtx.createChannelMerger(2);
      merger.connect(state.masterGainNode);
    }

    state.activeNodes = channels.map((sig, c) => {
      const buf = state.audioCtx.createBuffer(1, sig.length, sr);
      buf.copyToChannel(sig, 0);
      const src = state.audioCtx.createBufferSource();
      src.buffer = buf;
      src.loop = state.loop;
      src.playbackRate.value = state.tapeSpeed;

      const gain = state.audioCtx.createGain();
      const ch = state.mixer[activeIndices[c]];
      const on = anySolo ? ch.solo : !ch.mute;
      gain.gain.value = on ? ch.gain : 0.0;

      let panner = null;
      if (isAmbisonics && merger && c < 4) {
        // Real phase-accurate B-Format stereo cardioid decode (negative gain on R for Y!)
        const [mL, mR] = BFORMAT_STEREO_MATRIX[c];
        const gL = state.audioCtx.createGain(); gL.gain.value = mL;
        const gR = state.audioCtx.createGain(); gR.gain.value = mR;
        src.connect(gain);
        gain.connect(gL); gL.connect(merger, 0, 0);
        gain.connect(gR); gR.connect(merger, 0, 1);
      } else if (state.audioCtx.createStereoPanner) {
        panner = state.audioCtx.createStereoPanner();
        panner.pan.value = ch.pan;
        src.connect(gain);
        gain.connect(panner);
        panner.connect(state.masterGainNode);
      } else {
        src.connect(gain);
        gain.connect(state.masterGainNode);
      }

      src.start(t0, startAt);
      return { src, gain, panner };
    });

    if (state.activeNodes[0]) {
      state.activeNodes[0].src.onended = () => {
        if (!state.loop && state.isPlaying) {
          state.isPlaying = false;
          state.playOffsetSec = duration;
          state.cursorTime = duration;
          $("btnPlay").textContent = "▶ Play";
          updateTimecode(duration, duration);
          renderStackCanvas();
        }
      };
    }

    state.playStartCtxTime = t0;
    state.playOffsetSec = startAt;
    state.isPlaying = true;
    $("btnPlay").textContent = "⏸ Pause";
  }

  function pausePlayback() {
    if (!state.isPlaying) return;
    state.playOffsetSec = getCurrentPlayTime();
    state.cursorTime = state.playOffsetSec;
    state.isPlaying = false;
    clearActiveNodes();
    $("btnPlay").textContent = "▶ Play";
    renderStackCanvas();
  }

  function stopPlayback() {
    state.isPlaying = false;
    state.playOffsetSec = 0;
    state.cursorTime = 0;
    clearActiveNodes();
    $("btnPlay").textContent = "▶ Play";
    updateTimecode(0, state.synthResult ? state.synthResult.duration : 0);
    renderStackCanvas();
  }

  function seekTo(sec) {
    if (!state.synthResult) return;
    const t = Math.max(0, Math.min(state.synthResult.duration, sec));
    state.playOffsetSec = t;
    state.cursorTime = t;
    if (state.isPlaying) startPlayback(t);
    else {
      updateTimecode(t, state.synthResult.duration);
      renderStackCanvas();
    }
  }

  function getCurrentPlayTime() {
    if (!state.synthResult) return 0;
    const dur = state.synthResult.duration;
    if (!state.isPlaying || !state.audioCtx) return state.playOffsetSec;
    const elapsed = Math.max(0, state.audioCtx.currentTime - state.playStartCtxTime) * state.tapeSpeed;
    const t = state.playOffsetSec + elapsed;
    return state.loop && dur > 0 ? t % dur : Math.min(t, dur);
  }

  function setTapeSpeed(newSpeed) {
    const sp = Math.max(0.25, Math.min(2.0, newSpeed));
    if (state.isPlaying && state.audioCtx) {
      // Re-anchor playhead clock cleanly before changing rate so cursor never jumps!
      state.playOffsetSec = getCurrentPlayTime();
      state.playStartCtxTime = state.audioCtx.currentTime;
      for (const n of state.activeNodes) {
        n.src.playbackRate.setValueAtTime(sp, state.audioCtx.currentTime);
      }
    }
    state.tapeSpeed = sp;
    $("tapeSpeedVal").textContent = `${sp.toFixed(2)}×`;
  }

  function resetAudioTransforms() {
    $("timeScale").value = "1"; $("timeScaleVal").textContent = "1.00";
    $("pitchScale").value = "1"; $("pitchScaleVal").textContent = "1.00";
    $("pitchAnchor").value = "center";
    $("freqShiftHz").value = "0"; $("freqShiftVal").textContent = "0";
    $("timeShift").value = "0"; $("timeShiftVal").textContent = "0";
    $("shear").value = "0"; $("shearVal").textContent = "0.00";
    $("chkReverseTime").checked = false;
    $("chkInvertPitch").checked = false;
  }

  function bakeTransformToCanvas() {
    if (!state.workCanvas) return;
    const pitchScale = Math.max(0.1, parseFloat($("pitchScale").value) || 1.0);
    const pitchAnchor = $("pitchAnchor").value;
    const reverseTime = $("chkReverseTime").checked;
    const invertPitch = $("chkInvertPitch").checked;
    const timeShift = (parseFloat($("timeShift").value) || 0) / 100.0;
    const shear = parseFloat($("shear").value) || 0;
    const fillRgba =
      state.canvasBgMode === "transparent" ? [0, 0, 0, 0] :
      (state.canvasBgMode === "black" ? [0, 0, 0, 255] : [255, 255, 255, 255]);

    const c = state.workCanvas;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    const src = ctx.getImageData(0, 0, c.width, c.height);
    const dst = DSP.transformRgbaImage(src.data, c.width, c.height, {
      pitchScale, pitchAnchor, reverseTime, invertPitch, timeShift, shear, fillRgba,
    });
    ctx.putImageData(new ImageData(dst, c.width, c.height), 0, 0);
    pushUndoSnapshot();

    // Reset geometric transforms to identity so they aren't applied twice!
    $("pitchScale").value = "1"; $("pitchScaleVal").textContent = "1.00";
    $("timeShift").value = "0"; $("timeShiftVal").textContent = "0";
    $("shear").value = "0"; $("shearVal").textContent = "0.00";
    $("chkReverseTime").checked = false;
    $("chkInvertPitch").checked = false;

    renderStackCanvas();
    maybeScheduleAutoSynth();
    setStatus("Baked 2D transform onto canvas (Undo available with Ctrl+Z).");
  }

  // -------------------------------------------------------------------------
  // Vertically Stacked Synchronized Canvas Renderer
  // -------------------------------------------------------------------------
  function computeFreqTicks(scale, fminHz, fmaxHz, panelH = 220) {
    const fLo = Math.max(scale === "linear" ? 0 : 1, fminHz);
    const fHi = Math.max(fLo + 1, fmaxHz);
    const logLo = Math.log(Math.max(fLo, 1e-6));
    const logHi = Math.log(Math.max(fHi, 1e-6));
    const toY = (f) => 1 - (scale === "linear" ? (f - fLo) / (fHi - fLo) : (Math.log(Math.max(f, 1e-6)) - logLo) / (logHi - logLo));
    const ticks = [];

    if (scale === "notes") {
      const mLo = Math.ceil(DSP.freqToMidi(fLo));
      const mHi = Math.floor(DSP.freqToMidi(fHi));
      const span = Math.max(1, mHi - mLo);
      const pxPerSemitone = panelH / span;
      for (let m = mLo; m <= mHi; m++) {
        const pc = ((m % 12) + 12) % 12;
        const show =
          pxPerSemitone >= 13.5 ? true :
          pxPerSemitone >= 6.5 ? [0, 2, 4, 5, 7, 9, 11].includes(pc) :
          pxPerSemitone >= 4.0 ? [0, 5, 7].includes(pc) :
          [0, 7].includes(pc);
        if (show) {
          const f = 440 * Math.pow(2, (m - 69) / 12);
          ticks.push([toY(f), DSP.midiToNoteName(m)]);
        }
      }
    } else if (scale === "log") {
      const cands = [20, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 750, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 16000, 20000];
      let lastY = -999;
      for (const f of cands) {
        if (f >= fLo && f <= fHi) {
          const yf = toY(f);
          const py = yf * panelH;
          if (Math.abs(py - lastY) < 16) continue;
          lastY = py;
          const lbl = f >= 1000 ? (f % 1000 === 0 ? `${f / 1000}k` : `${(f / 1000).toFixed(1)}k`) : `${f}`;
          ticks.push([yf, lbl]);
        }
      }
    } else {
      const nT = Math.max(5, Math.min(20, Math.floor(panelH / 28)));
      for (let i = 0; i <= nT; i++) {
        const f = fLo + (i / nT) * (fHi - fLo);
        const lbl = f >= 1000 ? `${(f / 1000).toFixed(1)}k` : `${Math.round(f)}`;
        ticks.push([toY(f), lbl]);
      }
    }
    return ticks;
  }

  function badgeColorCss(label) {
    const l = label.toLowerCase();
    if (l.startsWith("w (")) return "#e6ebf5";
    if (l.startsWith("x (")) return "#ff7070";
    if (l.startsWith("y (")) return "#6be088";
    if (l.startsWith("z (")) return "#6ba8ff";
    const rgb = DSP.NAMED_COLORS[l] || DSP.parseHexColor(l);
    if (!rgb) return "#d4dce8";
    const r = Math.round(Math.min(1, 0.35 + 0.65 * rgb[0]) * 255);
    const g = Math.round(Math.min(1, 0.35 + 0.65 * rgb[1]) * 255);
    const b = Math.round(Math.min(1, 0.35 + 0.65 * rgb[2]) * 255);
    return `rgb(${r},${g},${b})`;
  }

  function drawCheckerboard(ctx, x, y, w, h) {
    ctx.fillStyle = "#d8dde6";
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#c4cbd6";
    const sz = 10;
    for (let yy = 0; yy < h; yy += sz) {
      for (let xx = 0; xx < w; xx += sz) {
        if (((xx / sz + yy / sz) & 1) === 1) {
          ctx.fillRect(x + xx, y + yy, Math.min(sz, w - xx), Math.min(sz, h - yy));
        }
      }
    }
  }

  function drawNonDestructiveGuideGrid(ctx, p0, ticks, duration) {
    if (!state.draw.guideGrid) return;
    const isLightBg = state.canvasBgMode !== "black";
    ctx.save();
    ctx.beginPath();
    ctx.rect(p0.x, p0.y, p0.w, p0.h);
    ctx.clip();

    // Horizontal pitch/frequency guide lines
    ctx.strokeStyle = isLightBg ? "rgba(0, 120, 175, 0.20)" : "rgba(80, 220, 255, 0.22)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    for (const [yf] of ticks) {
      if (yf <= 0.01 || yf >= 0.99) continue;
      const ty = p0.y + yf * p0.h;
      ctx.beginPath();
      ctx.moveTo(p0.x, ty);
      ctx.lineTo(p0.x + p0.w, ty);
      ctx.stroke();
    }

    // Vertical time divisions
    const nV = duration >= 10 ? 10 : Math.max(4, Math.round(duration));
    ctx.strokeStyle = isLightBg ? "rgba(0, 0, 0, 0.10)" : "rgba(255, 255, 255, 0.12)";
    for (let i = 1; i < nV; i++) {
      const tx = p0.x + (i / nV) * p0.w;
      ctx.beginPath();
      ctx.moveTo(tx, p0.y);
      ctx.lineTo(tx, p0.y + p0.h);
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawLivePreviewOverlay(ctx, p0) {
    const d = state.draw;
    if (!state.workCanvas) return;
    const scaleX = p0.w / state.workCanvas.width;
    const scaleY = p0.h / state.workCanvas.height;
    const penW = Math.max(1, d.size * 0.5 * (scaleX + scaleY));

    ctx.save();
    ctx.beginPath();
    ctx.rect(p0.x, p0.y, p0.w, p0.h);
    ctx.clip();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = penW;
    ctx.globalAlpha = d.opacity;
    ctx.strokeStyle = d.color;
    if (d.softness > 0) {
      ctx.shadowColor = d.color;
      ctx.shadowBlur = d.softness * 1.4;
    }

    if (d.tool === "line" && d.isDrawing && d.startPt && d.currPt) {
      const endPt = applyLineShiftSnap(d.startPt, d.currPt, d.shiftDown);
      const a = workToScreenPt(d.startPt.x, d.startPt.y);
      const b = workToScreenPt(endPt.x, endPt.y);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    } else if (d.tool === "arc" && d.isDrawing && d.startPt && d.currPt) {
      const ctrl = computeArcControlPoint(d.startPt, d.currPt, d.arcCurvature, d.altDown);
      const a = workToScreenPt(d.startPt.x, d.startPt.y);
      const b = workToScreenPt(d.currPt.x, d.currPt.y);
      const c = workToScreenPt(ctrl.x, ctrl.y);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.quadraticCurveTo(c.x, c.y, b.x, b.y);
      ctx.stroke();

      // Subtle chord + apex guide
      ctx.shadowBlur = 0;
      ctx.globalAlpha = 0.65;
      ctx.strokeStyle = "#50f5ff";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(c.x, c.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    } else if (d.tool === "curve" && d.curveStage > 0 && d.curveP0) {
      const p2 = d.curveStage === 1 ? d.currPt : d.curveP2;
      if (p2) {
        const a = workToScreenPt(d.curveP0.x, d.curveP0.y);
        const b = workToScreenPt(p2.x, p2.y);
        if (d.curveStage === 1) {
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        } else if (d.curveStage === 2 && d.curveCtrl) {
          const c = workToScreenPt(d.curveCtrl.x, d.curveCtrl.y);
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.quadraticCurveTo(c.x, c.y, b.x, b.y);
          ctx.stroke();

          // Control handle guides
          ctx.shadowBlur = 0;
          ctx.globalAlpha = 0.85;
          ctx.strokeStyle = "#50f5ff";
          ctx.lineWidth = 1.1;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(c.x, c.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = "#50f5ff";
          ctx.beginPath();
          ctx.arc(c.x, c.y, 4.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    ctx.restore();
  }

  function setViewZoom(zx, zy, anchorClientX = null) {
    const scroll = $("stackScroll");
    const oldZx = state.view.zoomX;
    const newZx = Math.max(1.0, Math.min(12.0, zx));
    const newZy = Math.max(0.5, Math.min(5.0, zy));

    // Anchor horizontal scroll smoothly around pointer when zooming X
    let anchorFrac = null;
    let relX = 0;
    if (anchorClientX != null && Math.abs(newZx - oldZx) > 1e-4 && state.layout.plotW > 0) {
      const rect = $("stackCanvas").getBoundingClientRect();
      const canvasX = anchorClientX - rect.left;
      anchorFrac = Math.max(0, Math.min(1, (canvasX - state.layout.plotX) / state.layout.plotW));
      relX = anchorClientX - scroll.getBoundingClientRect().left;
    }

    state.view.zoomX = newZx;
    state.view.zoomY = newZy;
    $("zoomX").value = String(newZx);
    $("zoomXVal").textContent = `${newZx.toFixed(1)}×`;
    $("zoomY").value = String(newZy);
    $("zoomYVal").textContent = `${newZy.toFixed(2)}×`;

    renderStackCanvas();

    if (anchorFrac != null && state.layout.plotW > 0) {
      const newCanvasX = state.layout.plotX + anchorFrac * state.layout.plotW;
      scroll.scrollLeft = Math.max(0, newCanvasX - relX);
      renderStackCanvas();
    }
  }

  function renderStackCanvas(targetCanvas = $("stackCanvas"), forceWidth = null, overrideCursorTime = null, plotMode = "both") {
    const scroll = $("stackScroll");
    const viewW = Math.max(460, scroll.clientWidth - 28);
    const leftM = 62;
    const rightM = 18;
    const headerH = 22;
    const gap = 14;
    const bottomAxis = 28;

    const zoomX = forceWidth ? 1.0 : state.view.zoomX;
    const zoomY = forceWidth ? 1.0 : state.view.zoomY;
    const basePlotW = Math.max(40, (forceWidth || viewW) - leftM - rightM);
    const plotW = Math.round(basePlotW * zoomX);
    const cssW = (leftM + plotW + rightM) & ~1;
    const dpr = forceWidth ? 1 : (window.devicePixelRatio || 1);

    const mode = (plotMode === "image" || plotMode === "spectrogram") ? plotMode : "both";
    const includeOrig = !!state.workCanvas && (mode === "both" || mode === "image");
    const res = state.synthResult;
    const includeSpec = mode === "both" || mode === "spectrogram";
    const nSpec = (includeSpec && res) ? res.specCanvases.length : 0;
    const panelSpecs = [];
    if (includeOrig) panelSpecs.push({ kind: "image" });
    if (includeSpec && res) {
      for (let c = 0; c < nSpec; c++) panelSpecs.push({ kind: "spec", ch: c });
    }
    const nPanels = panelSpecs.length;

    const basePanelH = (forceWidth && overrideCursorTime != null && nPanels === 1)
      ? 560
      : (nPanels <= 1 ? 300 : (nPanels === 2 ? 235 : (nPanels === 3 ? 195 : 170)));
    const panelH = Math.max(68, Math.round(basePanelH * zoomY));
    const rawCssH = nPanels === 0 ? 360 : (10 + nPanels * (headerH + panelH) + (nPanels - 1) * gap + bottomAxis);
    const cssH = rawCssH + (rawCssH & 1);

    targetCanvas.width = Math.round(cssW * dpr);
    targetCanvas.height = Math.round(cssH * dpr);
    if (!forceWidth) {
      targetCanvas.style.width = `${cssW}px`;
      targetCanvas.style.height = `${cssH}px`;
    }

    const ctx = targetCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#161920";
    ctx.fillRect(0, 0, cssW, cssH);

    const plotX = leftM;

    if (nPanels === 0) {
      ctx.fillStyle = "#8a94a8";
      ctx.font = "14px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Click 'New White / Black / Transp.' to draw, or drop an image / SVG", cssW / 2, cssH / 2);
      state.layout = { plotX, plotW, basePanelH, panels: [] };
      return;
    }

    const scale = res ? res.scale : $("scaleMode").value;
    const baseDur = parseFloat($("duration").value) || 10;
    const tScale = parseFloat($("timeScale").value) || 1.0;
    const duration = res ? res.duration : Math.max(0.1, baseDur * tScale);
    let fminHz = res ? res.fminHz : 130.81;
    let fmaxHz = res ? res.fmaxHz : 1567.98;
    if (!res) {
      try {
        const mult = Math.pow(2, parseFloat($("octaveShift").value) || 0);
        fminHz = DSP.parseFreqOrNote($("fmin").value, scale) * mult;
        fmaxHz = DSP.parseFreqOrNote($("fmax").value, scale) * mult;
      } catch (_) {}
    }
    const ticks = computeFreqTicks(scale, fminHz, fmaxHz, panelH);

    const scrollX = forceWidth ? 0 : scroll.scrollLeft;
    const panels = [];
    let curY = 8;

    for (let idx = 0; idx < nPanels; idx++) {
      const spec = panelSpecs[idx];
      const py = curY + headerH;
      const pRect = { x: plotX, y: py, w: plotW, h: panelH };
      panels.push(pRect);

      // Panel header (pinned nicely to scrollX so title stays readable when zoomed horizontally!)
      ctx.font = "bold 12px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      const titleX = plotX + Math.max(0, scrollX - 10);
      if (spec.kind === "image") {
        const modeTag = state.draw.tool === "scrub" ? "Scrub" : `Draw: ${state.draw.tool}`;
        const suffix = overrideCursorTime != null ? "" : `   [${modeTag}]`;
        ctx.fillStyle = "#dce3f0";
        ctx.fillText(
          `Canvas (${state.sourceLabel})  —  ${scale}: ${fminHz.toFixed(1)}–${fmaxHz.toFixed(1)} Hz${suffix}`,
          titleX, py - 6
        );
        drawCheckerboard(ctx, plotX, py, plotW, panelH);
        ctx.drawImage(state.workCanvas, plotX, py, plotW, panelH);
        if (!forceWidth || overrideCursorTime != null) {
          drawNonDestructiveGuideGrid(ctx, pRect, ticks, duration);
        }
      } else {
        const c = spec.ch;
        const lbl = res.labels[c];
        ctx.fillStyle = badgeColorCss(lbl);
        const fftTag = res.nFft ? `  [N=${res.nFft}, Δf=${(res.sr / res.nFft).toFixed(2)} Hz]` : "";
        ctx.fillText(`Channel ${c + 1} [${lbl}]  —  Spectrogram (RMS ${res.rmsDbs[c].toFixed(1)} dBFS)${fftTag}`, titleX, py - 6);
        ctx.drawImage(res.specCanvases[c], plotX, py, plotW, panelH);
      }

      // Panel border
      const isActiveDrawPanel = !forceWidth && spec.kind === "image" && state.draw.tool !== "scrub";
      ctx.strokeStyle = isActiveDrawPanel ? "#0098c8" : "#3f4759";
      ctx.lineWidth = isActiveDrawPanel ? 1.5 : 1;
      ctx.strokeRect(plotX + 0.5, py + 0.5, plotW - 1, panelH - 1);

      // Draggable bottom border visual indicator (subtle grip pill, glows cyan on hover/drag!)
      if (!forceWidth) {
        const isHot = state.view.hoverBorderIdx === idx || (state.view.resizingY && state.view.resizePanelIdx === idx);
        const by = py + panelH;
        const gripCx = Math.min(plotX + plotW - 30, Math.max(plotX + 30, scrollX + viewW * 0.5));
        if (isHot) {
          ctx.strokeStyle = "#50f5ff";
          ctx.lineWidth = 2.6;
          ctx.beginPath();
          ctx.moveTo(plotX, by);
          ctx.lineTo(plotX + plotW, by);
          ctx.stroke();
        }
        ctx.fillStyle = isHot ? "#50f5ff" : "rgba(130, 145, 170, 0.45)";
        ctx.fillRect(gripCx - 20, by - 1.5, 40, 3);
      }

      curY = py + panelH + gap;
    }

    if (!forceWidth) {
      state.layout = { plotX, plotW, basePanelH, panels, scale, duration, fminHz, fmaxHz };
      if (panels.length > 0 && panelSpecs[0].kind === "image") {
        drawLivePreviewOverlay(ctx, panels[0]);
      }
    }

    // Shared bottom time axis (adaptive density for horizontal zoom!)
    const lastP = panels[panels.length - 1];
    const axisY = lastP.y + lastP.h;
    ctx.font = "10.5px ui-monospace, Menlo, Consolas, monospace";
    ctx.fillStyle = "#a6b0c4";
    ctx.strokeStyle = "#68738a";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const targetTicks = Math.max(5, Math.min(120, Math.floor(plotW / 75)));
    const rawStep = duration / targetTicks;
    const niceSteps = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30];
    let tStep = niceSteps[niceSteps.length - 1];
    for (const s of niceSteps) { if (s >= rawStep) { tStep = s; break; } }
    const decimals = tStep < 0.1 ? 2 : (tStep < 1 ? 1 : 1);
    for (let t = 0; t <= duration + 1e-6; t += tStep) {
      const frac = Math.min(1, t / Math.max(duration, 1e-6));
      const tx = plotX + frac * plotW;
      ctx.beginPath();
      ctx.moveTo(tx, axisY);
      ctx.lineTo(tx, axisY + 5);
      ctx.stroke();
      ctx.fillText(`${t.toFixed(decimals)}s`, tx, axisY + 7);
    }

    // Synchronized Moving Cursor Bar across ALL stacked panels
    const showCursor = (!forceWidth || overrideCursorTime != null) && res && duration > 0;
    if (showCursor) {
      const curT = overrideCursorTime != null ? overrideCursorTime : state.cursorTime;
      const frac = Math.max(0, Math.min(1, curT / duration));
      const cx = plotX + frac * plotW;
      const topY = panels[0].y;
      const botY = axisY;

      ctx.strokeStyle = "rgba(0, 230, 255, 0.28)";
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.moveTo(cx, topY);
      ctx.lineTo(cx, botY);
      ctx.stroke();

      ctx.strokeStyle = "rgba(80, 245, 255, 0.95)";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(cx, topY);
      ctx.lineTo(cx, botY);
      ctx.stroke();

      ctx.fillStyle = "#50f5ff";
      ctx.beginPath();
      ctx.moveTo(cx - 5, topY - 7);
      ctx.lineTo(cx + 5, topY - 7);
      ctx.lineTo(cx, topY);
      ctx.closePath();
      ctx.fill();

      // Live timecode badge in top-right when rendering video export frames
      if (overrideCursorTime != null) {
        const tcText = `${formatTime(curT)} / ${formatTime(duration)}`;
        ctx.font = "bold 12px ui-monospace, Menlo, Consolas, monospace";
        const tw = ctx.measureText(tcText).width + 16;
        const bx = plotX + plotW - tw;
        const by = 4;
        ctx.fillStyle = "rgba(18, 21, 28, 0.92)";
        ctx.strokeStyle = "#3c485e";
        ctx.lineWidth = 1;
        ctx.fillRect(bx, by, tw, 20);
        ctx.strokeRect(bx + 0.5, by + 0.5, tw - 1, 19);
        ctx.fillStyle = "#50f5ff";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(tcText, bx + tw * 0.5, by + 10);
      }
    }

    // Sticky Left Frequency-Axis Gutter (stays visible when horizontally scrolled!)
    const gutterX = Math.max(0, scrollX - 14);
    ctx.save();
    ctx.fillStyle = scrollX > 14 ? "rgba(22, 25, 32, 0.92)" : "#161920";
    ctx.fillRect(gutterX, 0, leftM, cssH);
    if (scrollX > 14) {
      ctx.strokeStyle = "#343c4d";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(gutterX + leftM - 0.5, 0);
      ctx.lineTo(gutterX + leftM - 0.5, axisY);
      ctx.stroke();
    }
    ctx.font = "10.5px ui-monospace, Menlo, Consolas, monospace";
    ctx.fillStyle = "#a6b0c4";
    ctx.strokeStyle = "#68738a";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const pRect of panels) {
      for (const [yf, tlbl] of ticks) {
        if (yf < -0.02 || yf > 1.02) continue;
        const ty = pRect.y + yf * pRect.h;
        ctx.beginPath();
        ctx.moveTo(gutterX + leftM - 5, ty);
        ctx.lineTo(gutterX + leftM, ty);
        ctx.stroke();
        ctx.fillText(tlbl, gutterX + leftM - 8, ty);
      }
    }
    ctx.restore();
  }

  // -------------------------------------------------------------------------
  // Animation Loop (60 FPS Cursor Sync + Playhead Auto-Follow)
  // -------------------------------------------------------------------------
  function tickLoop() {
    if (state.isPlaying && state.synthResult) {
      const t = getCurrentPlayTime();
      state.cursorTime = t;
      updateTimecode(t, state.synthResult.duration);
      // Auto-follow playhead horizontally when zoomed in
      if (state.view.followPlayhead && state.view.zoomX > 1.02 && state.layout.plotW > 0) {
        const scroll = $("stackScroll");
        const frac = Math.max(0, Math.min(1, t / Math.max(state.synthResult.duration, 1e-6)));
        const cx = state.layout.plotX + frac * state.layout.plotW;
        const targetScroll = Math.max(0, cx - scroll.clientWidth * 0.45);
        if (Math.abs(scroll.scrollLeft - targetScroll) > 1.5) {
          scroll.scrollLeft = targetScroll;
        }
      }
      renderStackCanvas();
    }
    requestAnimationFrame(tickLoop);
  }

  function formatTime(sec) {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
  }

  function updateTimecode(cur, dur) {
    $("timecode").textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
  }

  function setStatus(msg) {
    $("statusText").textContent = msg;
  }

  // -------------------------------------------------------------------------
  // Pointer Interaction: Draw on Panel 0, Always Scrub on Panels 1..N!
  // -------------------------------------------------------------------------
  function canvasEventToCoords(ev) {
    const rect = $("stackCanvas").getBoundingClientRect();
    return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
  }

  function xToTime(x) {
    const { plotX, plotW, duration } = state.layout;
    if (!duration || !plotW) return null;
    const frac = Math.max(0, Math.min(1, (x - plotX) / plotW));
    return frac * duration;
  }

  function hitPanelIndex(x, y) {
    const panels = state.layout.panels || [];
    for (let i = 0; i < panels.length; i++) {
      const p = panels[i];
      if (x >= p.x && x <= p.x + p.w && y >= p.y && y <= p.y + p.h) return i;
    }
    return -1;
  }

  function hitBottomBorder(x, y) {
    const panels = state.layout.panels || [];
    for (let i = 0; i < panels.length; i++) {
      const p = panels[i];
      if (x >= p.x && x <= p.x + p.w && Math.abs(y - (p.y + p.h)) <= 6) return i;
    }
    return -1;
  }

  function bindCanvasEvents() {
    const cv = $("stackCanvas");

    // Re-render sticky left frequency axis cleanly on horizontal scroll
    $("stackScroll").addEventListener("scroll", () => {
      if (state.view.zoomX > 1.01) renderStackCanvas();
    });

    cv.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      const { x, y } = canvasEventToCoords(ev);

      // 1. Check draggable bottom border on ANY stacked panel to scale vertical visualization!
      const bIdx = hitBottomBorder(x, y);
      if (bIdx >= 0) {
        state.view.resizingY = true;
        state.view.resizePanelIdx = bIdx;
        state.view.resizeStartClientY = ev.clientY;
        state.view.resizeStartZoomY = state.view.zoomY;
        cv.setPointerCapture(ev.pointerId);
        cv.style.cursor = "ns-resize";
        renderStackCanvas();
        return;
      }

      const pIdx = hitPanelIndex(x, y);
      if (pIdx < 0) return;

      const d = state.draw;
      // Lower spectrogram panels (pIdx >= 1) OR Scrub mode ALWAYS scrub playhead!
      if (pIdx >= 1 || d.tool === "scrub") {
        if (!state.synthResult) return;
        const t = xToTime(x);
        if (t != null) {
          state.scrubbing = true;
          cv.setPointerCapture(ev.pointerId);
          seekTo(t);
        }
        return;
      }

      // Drawing on Panel 0!
      if (!state.workCanvas) return;
      const pt = screenToWorkPt(x, y);
      if (!pt) return;
      d.shiftDown = ev.shiftKey;
      d.altDown = ev.altKey;

      if (d.tool === "brush" || d.tool === "eraser") {
        d.isDrawing = true;
        d.lastPt = pt;
        d.midPt = pt;
        cv.setPointerCapture(ev.pointerId);
        // Stamp initial dot so a single click draws a clean note/dot
        const ctx = state.workCanvas.getContext("2d");
        ctx.save();
        configureStrokeStyle(ctx, d.tool === "eraser", d.tool === "brush" ? ambiColorAtWorkX(pt.x) : null);
        ctx.beginPath();
        ctx.moveTo(pt.x, pt.y);
        ctx.lineTo(pt.x + 0.01, pt.y + 0.01);
        ctx.stroke();
        ctx.restore();
        renderStackCanvas();
      } else if (d.tool === "line" || d.tool === "arc") {
        d.isDrawing = true;
        d.startPt = pt;
        d.currPt = pt;
        cv.setPointerCapture(ev.pointerId);
        renderStackCanvas();
      } else if (d.tool === "curve") {
        if (d.curveStage === 0) {
          // Step 1: drag start -> end
          d.curveStage = 1;
          d.curveP0 = pt;
          d.currPt = pt;
          cv.setPointerCapture(ev.pointerId);
          renderStackCanvas();
        } else if (d.curveStage === 2) {
          // Step 2: click to commit control point!
          const p0 = d.curveP0, p2 = d.curveP2, ctrl = pt;
          cancelPendingCurve();
          commitGeometryToWorkCanvas((ctx) => {
            strokeQuadWork(ctx, p0, ctrl, p2);
          });
          setStatus("Parabolic curve committed.");
        }
      }
    });

    cv.addEventListener("pointermove", (ev) => {
      const { x, y } = canvasEventToCoords(ev);
      const d = state.draw;
      d.shiftDown = ev.shiftKey;
      d.altDown = ev.altKey;

      // Active vertical border drag -> smoothly scale Zoom Y keeping grabbed border glued to cursor!
      if (state.view.resizingY) {
        const dy = ev.clientY - state.view.resizeStartClientY;
        const baseH = state.layout.basePanelH || 220;
        const panelsAbove = state.view.resizePanelIdx + 1;
        const startH = baseH * state.view.resizeStartZoomY;
        const nextH = startH + dy / panelsAbove;
        setViewZoom(state.view.zoomX, nextH / baseH);
        return;
      }

      // Hover highlight on draggable bottom borders (when not actively drawing/scrubbing)
      if (!d.isDrawing && !state.scrubbing && d.curveStage === 0) {
        const bIdx = hitBottomBorder(x, y);
        if (bIdx !== state.view.hoverBorderIdx) {
          state.view.hoverBorderIdx = bIdx;
          cv.style.cursor = bIdx >= 0 ? "ns-resize" : (d.tool === "scrub" ? "pointer" : "crosshair");
          renderStackCanvas();
        }
      }

      // Update hover pitch/time readout
      const t = xToTime(x);
      const pIdx = hitPanelIndex(x, y);
      if (t != null && pIdx >= 0) {
        const p = state.layout.panels[pIdx];
        const { scale, fminHz, fmaxHz } = state.layout;
        const u = 1 - (y - p.y) / p.h;
        const fLo = Math.max(scale === "linear" ? 0 : 1, fminHz);
        const f = scale === "linear"
          ? fLo + u * (fmaxHz - fLo)
          : Math.exp(Math.log(fLo) + u * (Math.log(fmaxHz) - Math.log(fLo)));
        const midi = DSP.freqToMidi(f);
        const mR = Math.round(midi);
        const cents = Math.round((midi - mR) * 100);
        const sign = cents >= 0 ? "+" : "";
        $("hoverReadout").textContent =
          `t = ${t.toFixed(2)} s   |   f = ${f.toFixed(1)} Hz  (${DSP.midiToNoteName(mR)} ${sign}${cents}¢)`;
      }

      if (state.scrubbing && t != null) {
        seekTo(t);
        return;
      }

      const pt = screenToWorkPt(x, y);
      if (!pt) return;

      if ((d.tool === "brush" || d.tool === "eraser") && d.isDrawing && d.lastPt) {
        const mid = { x: 0.5 * (d.lastPt.x + pt.x), y: 0.5 * (d.lastPt.y + pt.y) };
        const ctx = state.workCanvas.getContext("2d");
        ctx.save();
        configureStrokeStyle(ctx, d.tool === "eraser", d.tool === "brush" ? ambiColorAtWorkX(mid.x) : null);
        ctx.beginPath();
        ctx.moveTo(d.midPt.x, d.midPt.y);
        ctx.quadraticCurveTo(d.lastPt.x, d.lastPt.y, mid.x, mid.y);
        ctx.stroke();
        ctx.restore();
        d.lastPt = pt;
        d.midPt = mid;
        renderStackCanvas();
      } else if ((d.tool === "line" || d.tool === "arc") && d.isDrawing) {
        d.currPt = pt;
        renderStackCanvas();
      } else if (d.tool === "curve" && d.curveStage === 1) {
        d.currPt = pt;
        renderStackCanvas();
      } else if (d.tool === "curve" && d.curveStage === 2) {
        d.curveCtrl = pt;
        renderStackCanvas();
      }
    });

    cv.addEventListener("pointerup", (ev) => {
      if (state.view.resizingY) {
        state.view.resizingY = false;
        state.view.resizePanelIdx = -1;
        cv.style.cursor = state.draw.tool === "scrub" ? "pointer" : "crosshair";
        renderStackCanvas();
        return;
      }
      if (state.scrubbing) {
        state.scrubbing = false;
        return;
      }
      const d = state.draw;
      const { x, y } = canvasEventToCoords(ev);
      const pt = screenToWorkPt(x, y);

      if ((d.tool === "brush" || d.tool === "eraser") && d.isDrawing) {
        d.isDrawing = false;
        d.lastPt = null;
        d.midPt = null;
        pushUndoSnapshot();
        maybeScheduleAutoSynth();
      } else if (d.tool === "line" && d.isDrawing && d.startPt) {
        const p0 = d.startPt;
        const p1 = applyLineShiftSnap(p0, pt || d.currPt, ev.shiftKey);
        d.isDrawing = false;
        d.startPt = null;
        d.currPt = null;
        commitGeometryToWorkCanvas((ctx) => {
          strokeLineWork(ctx, p0, p1);
        });
      } else if (d.tool === "arc" && d.isDrawing && d.startPt) {
        const p0 = d.startPt;
        const p1 = pt || d.currPt;
        const ctrl = computeArcControlPoint(p0, p1, d.arcCurvature, ev.altKey);
        d.isDrawing = false;
        d.startPt = null;
        d.currPt = null;
        commitGeometryToWorkCanvas((ctx) => {
          strokeQuadWork(ctx, p0, ctrl, p1);
        });
      } else if (d.tool === "curve" && d.curveStage === 1 && d.curveP0) {
        d.curveP2 = pt || d.currPt;
        d.curveCtrl = {
          x: 0.5 * (d.curveP0.x + d.curveP2.x),
          y: 0.5 * (d.curveP0.y + d.curveP2.y),
        };
        d.curveStage = 2;
        renderStackCanvas();
        setStatus("Curve step 2/2: move mouse to bend parabola, click to commit (Esc to cancel).");
      }
    });

    cv.addEventListener("pointercancel", () => {
      state.scrubbing = false;
      cancelPendingCurve();
      renderStackCanvas();
    });

    // Wheel: Arc curvature while dragging Arc, Ctrl+Wheel = Zoom X, Shift+Wheel = Zoom Y
    cv.addEventListener("wheel", (ev) => {
      if (state.draw.tool === "arc" && state.draw.isDrawing) {
        ev.preventDefault();
        const delta = ev.deltaY > 0 ? -0.08 : 0.08;
        state.draw.arcCurvature = Math.max(-1.4, Math.min(1.4, state.draw.arcCurvature + delta));
        setStatus(`Arc curvature: ${state.draw.arcCurvature.toFixed(2)}`);
        renderStackCanvas();
      } else if (ev.ctrlKey || ev.metaKey) {
        ev.preventDefault();
        const factor = ev.deltaY > 0 ? 1 / 1.2 : 1.2;
        setViewZoom(state.view.zoomX * factor, state.view.zoomY, ev.clientX);
      } else if (ev.shiftKey) {
        ev.preventDefault();
        const factor = ev.deltaY > 0 ? 1 / 1.15 : 1.15;
        setViewZoom(state.view.zoomX, state.view.zoomY * factor);
      }
    }, { passive: false });
  }

  // -------------------------------------------------------------------------
  // File Loading, Demos, Exports & Event Wiring
  // -------------------------------------------------------------------------
  function handleFile(file) {
    if (!file) return;
    const isSvg = file.type === "image/svg+xml" || /\.svg$/i.test(file.name);
    const done = () => {
      state.synthResult = null;
      stopPlayback();
      $("btnPlay").disabled = true;
      $("btnStop").disabled = true;
      setStatus(`Loaded "${file.name}". Draw on top if desired, then click ⚡ Synthesize Audio.`);
    };
    if (isSvg) {
      file.text()
        .then((txt) => loadSvgText(txt, file.name, "transparent"))
        .then(done)
        .catch((err) => setStatus(err.message));
      return;
    }
    const url = URL.createObjectURL(file);
    loadImageFromBlobOrUrl(url, file.name, true)
      .then(done)
      .catch((err) => setStatus(err.message));
  }

  function downloadBlob(blob, filename) {
    const a = document.createElement("a");
    const url = URL.createObjectURL(blob);
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function wireUI() {
    buildChannelUI();
    bindCanvasEvents();

    // Drag & drop + browse
    const dz = $("dropzone");
    const fi = $("fileInput");
    dz.addEventListener("click", () => fi.click());
    fi.addEventListener("change", () => handleFile(fi.files[0]));
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
    });

    // Blank canvas & history controls
    $("btnNewWhite").addEventListener("click", () => createBlankCanvas("white"));
    $("btnNewBlack").addEventListener("click", () => createBlankCanvas("black"));
    $("btnNewTrans").addEventListener("click", () => createBlankCanvas("transparent"));
    $("btnNewFoa").addEventListener("click", () => createAmbisonicsCanvas());
    $("btnClearDraw").addEventListener("click", clearWorkCanvas);
    $("btnUndo").addEventListener("click", undoDraw);
    $("btnRedo").addEventListener("click", redoDraw);

    // Ambisonics 3D Spatial Brush controls (RGB = X/Y/Z direction, W = Alpha auto-calculated)
    $("colorMode").addEventListener("change", () => {
      syncAmbisonicsBrushUI(isAmbisonicsMode());
    });
    const updateRadarFromEvent = (ev) => {
      const cv = $("ambiRadar");
      const rect = cv.getBoundingClientRect();
      const cx = rect.width * 0.5;
      const cy = rect.height * 0.5;
      const rad = Math.max(1, Math.min(cx, cy) - 5);
      const sx = (ev.clientX - rect.left - cx) / rad; // right = +sx, left = -sx
      const sy = (ev.clientY - rect.top - cy) / rad;  // down = +sy, up = -sy
      const x = -sy; // Front (+X) is UP (-sy)
      const y = -sx; // Left (+Y) is LEFT (-sx)
      const r = Math.min(1.0, Math.hypot(x, y));
      state.ambi.radius = r < 0.12 ? 0.0 : r;
      if (r >= 0.05) state.ambi.azDeg = (Math.atan2(y, x) * 180) / Math.PI;
      syncAmbisonicsBrushUI(true);
    };
    const radar = $("ambiRadar");
    radar.addEventListener("pointerdown", (ev) => {
      state.ambi.dragging = true;
      radar.setPointerCapture(ev.pointerId);
      updateRadarFromEvent(ev);
    });
    radar.addEventListener("pointermove", (ev) => {
      if (state.ambi.dragging) updateRadarFromEvent(ev);
    });
    radar.addEventListener("pointerup", () => { state.ambi.dragging = false; });
    radar.addEventListener("pointercancel", () => { state.ambi.dragging = false; });

    $("ambiElev").addEventListener("input", () => {
      state.ambi.elDeg = parseFloat($("ambiElev").value) || 0;
      if (state.ambi.radius < 0.05) state.ambi.radius = 1.0;
      syncAmbisonicsBrushUI(true);
    });
    $("chkAmbiOrbit").addEventListener("change", () => {
      state.ambi.orbit = $("chkAmbiOrbit").checked;
      syncAmbisonicsBrushUI(false);
    });
    document.querySelectorAll("#ambiPresetGroup .ambi-dir-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const dir = btn.dataset.dir;
        if (dir === "front") { state.ambi.azDeg = 0; state.ambi.elDeg = 0; state.ambi.radius = 1.0; }
        else if (dir === "left") { state.ambi.azDeg = 90; state.ambi.elDeg = 0; state.ambi.radius = 1.0; }
        else if (dir === "back") { state.ambi.azDeg = 180; state.ambi.elDeg = 0; state.ambi.radius = 1.0; }
        else if (dir === "right") { state.ambi.azDeg = -90; state.ambi.elDeg = 0; state.ambi.radius = 1.0; }
        else if (dir === "up") { state.ambi.azDeg = 0; state.ambi.elDeg = 90; state.ambi.radius = 1.0; }
        else if (dir === "down") { state.ambi.azDeg = 0; state.ambi.elDeg = -90; state.ambi.radius = 1.0; }
        else if (dir === "omni") { state.ambi.azDeg = 0; state.ambi.elDeg = 0; state.ambi.radius = 0.0; }
        syncAmbisonicsBrushUI(true);
      });
    });
    syncAmbisonicsBrushUI(false);

    // Drawing tool buttons
    document.querySelectorAll("#toolGroup .tool-btn").forEach((btn) => {
      btn.addEventListener("click", () => setDrawTool(btn.dataset.tool));
    });

    // Swatch buttons
    document.querySelectorAll("#swatchGroup .swatch-btn").forEach((btn) => {
      btn.addEventListener("click", () => selectSwatch(parseInt(btn.dataset.swatch, 10)));
    });
    $("drawColorPicker").addEventListener("input", () => {
      state.draw.color = $("drawColorPicker").value;
      state.draw.activeSwatch = -1;
      updateSwatchesUI();
      if (state.draw.tool === "scrub" || state.draw.tool === "eraser") setDrawTool("brush");
    });

    // Brush sliders & helpers
    $("brushSize").addEventListener("input", () => {
      state.draw.size = parseInt($("brushSize").value, 10);
      $("brushSizeVal").textContent = String(state.draw.size);
    });
    $("brushOpacity").addEventListener("input", () => {
      state.draw.opacity = parseFloat($("brushOpacity").value);
      $("brushOpacityVal").textContent = state.draw.opacity.toFixed(2);
    });
    $("brushSoft").addEventListener("input", () => {
      state.draw.softness = parseInt($("brushSoft").value, 10);
      $("brushSoftVal").textContent = String(state.draw.softness);
    });
    $("chkGuideGrid").addEventListener("change", () => {
      state.draw.guideGrid = $("chkGuideGrid").checked;
      renderStackCanvas();
    });
    $("chkSnapPitch").addEventListener("change", () => {
      state.draw.snapPitch = $("chkSnapPitch").checked;
    });
    $("chkAutoSynth").addEventListener("change", () => {
      state.draw.autoSynth = $("chkAutoSynth").checked;
    });

    // Demos
    $("btnDemoCaryevschi").addEventListener("click", async () => {
      $("cropX0").value = "0"; $("cropY0").value = "0"; $("cropX1").value = "1"; $("cropY1").value = "1";
      $("polarity").value = "dark";
      $("bgColor").value = "white";
      $("threshold").value = "0.15";
      $("gamma").value = "1.4";
      $("scaleMode").value = "notes";
      $("fmin").value = "C3";
      $("fmax").value = "G6";
      $("duration").value = "15";
      $("octaveShift").value = "0"; $("octaveVal").textContent = "0.00";
      $("colorMode").value = "unmix";
      syncAmbisonicsBrushUI(false);
      state.mixer[0].enabled = true; state.mixer[0].spec = "luma"; state.mixer[0].pan = 0;
      for (let i = 1; i < 4; i++) state.mixer[i].enabled = false;
      syncMixerUIFromState();
      await loadSvgText(buildCaryevschiSvg(), "Caryevschi_Paraboloides_1.svg", "white");
      await runSynthesis();
    });

    $("btnDemo4Ch").addEventListener("click", async () => {
      $("cropX0").value = "0"; $("cropY0").value = "0"; $("cropX1").value = "1"; $("cropY1").value = "1";
      $("polarity").value = "auto";
      $("bgColor").value = "white";
      $("threshold").value = "0.05";
      $("gamma").value = "1.0";
      $("scaleMode").value = "log";
      $("fmin").value = "150";
      $("fmax").value = "3000";
      $("duration").value = "6";
      $("octaveShift").value = "0"; $("octaveVal").textContent = "0.00";
      const presets = ["blue", "yellow", "red", "alpha"];
      const pans = [-0.6, -0.2, 0.2, 0.6];
      presets.forEach((p, i) => {
        state.mixer[i].enabled = true;
        state.mixer[i].spec = p;
        state.mixer[i].pan = pans[i];
      });
      syncMixerUIFromState();
      selectSwatch(0);
      $("colorMode").value = "unmix";
      syncAmbisonicsBrushUI(false);
      await loadSvgText(build4ChColorSvg(), "4ch_blue_yellow_red_alpha.svg", "transparent");
      await runSynthesis();
    });

    $("btnDemoAmbisonics").addEventListener("click", async () => {
      $("cropX0").value = "0"; $("cropY0").value = "0"; $("cropX1").value = "1"; $("cropY1").value = "1";
      $("polarity").value = "auto";
      $("bgColor").value = "white";
      $("threshold").value = "0.02";
      $("gamma").value = "1.0";
      $("scaleMode").value = "notes";
      $("fmin").value = "C3";
      $("fmax").value = "C6";
      $("duration").value = "8";
      $("octaveShift").value = "0"; $("octaveVal").textContent = "0.00";
      $("colorMode").value = "ambisonics";
      const foaSpecs = ["alpha", "r", "g", "b"];
      foaSpecs.forEach((p, i) => {
        state.mixer[i].enabled = true;
        state.mixer[i].spec = p;
        state.mixer[i].pan = 0;
      });
      syncMixerUIFromState();
      syncAmbisonicsBrushUI(true);
      await loadSvgText(buildAmbisonicsBFormatSvg(), "ambisonics_bformat_orbit.svg", "transparent");
      await runSynthesis();
    });

    $("btnPresetBYRA").addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      $("colorMode").value = "unmix";
      syncAmbisonicsBrushUI(false);
      const presets = ["blue", "yellow", "red", "alpha"];
      const pans = [-0.6, -0.2, 0.2, 0.6];
      presets.forEach((p, i) => {
        state.mixer[i].enabled = true;
        state.mixer[i].spec = p;
        state.mixer[i].pan = pans[i];
      });
      syncMixerUIFromState();
      selectSwatch(0);
    });

    $("scaleMode").addEventListener("change", () => {
      const sc = $("scaleMode").value;
      if (sc === "notes") { $("fmin").value = "C3"; $("fmax").value = "G6"; }
      else if (sc === "log") { $("fmin").value = "100"; $("fmax").value = "4000"; }
      else { $("fmin").value = "100"; $("fmax").value = "8000"; }
      renderStackCanvas();
    });

    $("octaveShift").addEventListener("input", () => {
      $("octaveVal").textContent = parseFloat($("octaveShift").value).toFixed(2);
      renderStackCanvas();
    });
    $("spectralTilt").addEventListener("input", () => {
      $("tiltVal").textContent = parseFloat($("spectralTilt").value).toFixed(1);
    });

    // View Zoom X / Y & Follow Playhead
    $("zoomX").addEventListener("input", () => {
      setViewZoom(parseFloat($("zoomX").value), state.view.zoomY);
    });
    $("zoomY").addEventListener("input", () => {
      setViewZoom(state.view.zoomX, parseFloat($("zoomY").value));
    });
    $("btnZoomFit").addEventListener("click", () => {
      setViewZoom(1.0, 1.0);
      $("stackScroll").scrollLeft = 0;
    });
    $("chkFollowPlayhead").addEventListener("change", () => {
      state.view.followPlayhead = $("chkFollowPlayhead").checked;
    });

    // Audio Transformation Controls
    $("timeScale").addEventListener("input", () => {
      $("timeScaleVal").textContent = parseFloat($("timeScale").value).toFixed(2);
      renderStackCanvas();
    });
    $("pitchScale").addEventListener("input", () => {
      $("pitchScaleVal").textContent = parseFloat($("pitchScale").value).toFixed(2);
    });
    $("freqShiftHz").addEventListener("input", () => {
      $("freqShiftVal").textContent = String(parseInt($("freqShiftHz").value, 10));
    });
    $("timeShift").addEventListener("input", () => {
      $("timeShiftVal").textContent = String(parseInt($("timeShift").value, 10));
    });
    $("shear").addEventListener("input", () => {
      $("shearVal").textContent = parseFloat($("shear").value).toFixed(2);
    });
    $("btnResetTx").addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      resetAudioTransforms();
      renderStackCanvas();
    });
    $("btnBakeTx").addEventListener("click", bakeTransformToCanvas);

    // Live Tape Speed
    $("tapeSpeed").addEventListener("input", () => {
      setTapeSpeed(parseFloat($("tapeSpeed").value));
    });

    for (const id of ["cropX0", "cropY0", "cropX1", "cropY1"]) {
      $(id).addEventListener("change", () => {
        if (state.sourceImg) { copySourceImgToWorkCanvas(); renderStackCanvas(); }
      });
    }

    $("btnSynthesize").addEventListener("click", runSynthesis);

    $("btnPlay").addEventListener("click", () => {
      if (state.isPlaying) pausePlayback();
      else startPlayback();
    });
    $("btnStop").addEventListener("click", stopPlayback);
    $("chkLoop").addEventListener("change", () => {
      state.loop = $("chkLoop").checked;
      for (const n of state.activeNodes) n.src.loop = state.loop;
    });
    $("masterVol").addEventListener("input", () => {
      if (state.masterGainNode) {
        state.masterGainNode.gain.setTargetAtTime(parseFloat($("masterVol").value) / 100, state.audioCtx.currentTime, 0.015);
      }
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      const inInput = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName);
      if (inInput) return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) redoDraw();
        else undoDraw();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        redoDraw();
        return;
      }
      if (e.code === "Escape") {
        cancelPendingCurve();
        renderStackCanvas();
        return;
      }
      if (e.code === "Space") {
        e.preventDefault();
        if (!state.synthResult) return;
        if (state.isPlaying) pausePlayback();
        else startPlayback();
        return;
      }
      if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        const k = e.key.toLowerCase();
        if (k === "s") setDrawTool("scrub");
        else if (k === "b") setDrawTool("brush");
        else if (k === "l") setDrawTool("line");
        else if (k === "a") setDrawTool("arc");
        else if (k === "q") setDrawTool("curve");
        else if (k === "e") setDrawTool("eraser");
        else if (k === "0") {
          setViewZoom(1.0, 1.0);
          $("stackScroll").scrollLeft = 0;
        }
      }
    });

    // Exports
    $("btnExportWav").addEventListener("click", () => {
      if (!state.synthResult) return;
      const wavBuf = DSP.encodeWav(state.synthResult.channels, state.synthResult.sr);
      const base = (state.sourceLabel || "output").replace(/\.[^.]+$/, "");
      downloadBlob(new Blob([wavBuf], { type: "audio/wav" }), `${base}_ifft_${state.synthResult.channels.length}ch.wav`);
    });

    $("btnExportPng").addEventListener("click", () => {
      if (!state.synthResult) return;
      const expCanvas = document.createElement("canvas");
      renderStackCanvas(expCanvas, 1400);
      expCanvas.toBlob((blob) => {
        const base = (state.sourceLabel || "output").replace(/\.[^.]+$/, "");
        downloadBlob(blob, `${base}_spectrogram.png`);
      }, "image/png");
    });

    $("btnExportDrawPng").addEventListener("click", () => {
      if (!state.workCanvas) return;
      state.workCanvas.toBlob((blob) => {
        const base = (state.sourceLabel || "drawing").replace(/\.[^.]+$/, "");
        downloadBlob(blob, `${base}_canvas.png`);
      }, "image/png");
    });

    // Helper: mix rendered multi-channel audio -> stereo Float32Arrays [L, R] at targetSr
    function mixRenderedStereo(res, targetSr, tapeRate) {
      const { channels, sr, activeIndices, isAmbisonics } = res;
      const anySolo = activeIndices.some((idx) => state.mixer[idx].solo);
      const masterG = parseFloat($("masterVol").value) / 100;
      const nSrc = channels[0].length;
      const step = (sr / targetSr) * tapeRate;
      const nOut = Math.max(1, Math.round(nSrc / step));
      const outL = new Float32Array(nOut);
      const outR = new Float32Array(nOut);

      const weights = channels.map((_, c) => {
        const ch = state.mixer[activeIndices[c]];
        const on = anySolo ? ch.solo : !ch.mute;
        const g = (on ? ch.gain : 0.0) * masterG;
        if (isAmbisonics && channels.length === 4 && c < 4) {
          const [mL, mR] = BFORMAT_STEREO_MATRIX[c];
          return [g * mL, g * mR];
        }
        const pan = Math.max(-1, Math.min(1, ch.pan));
        const ang = (pan + 1) * (Math.PI / 4);
        return [g * Math.cos(ang), g * Math.sin(ang)];
      });

      for (let i = 0; i < nOut; i++) {
        const pos = i * step;
        const i0 = Math.min(nSrc - 1, Math.floor(pos));
        const i1 = Math.min(nSrc - 1, i0 + 1);
        const fr = pos - i0;
        let l = 0, r = 0;
        for (let c = 0; c < channels.length; c++) {
          const [wL, wR] = weights[c];
          if (wL === 0 && wR === 0) continue;
          const sig = channels[c];
          const s = (1 - fr) * sig[i0] + fr * sig[i1];
          l += s * wL;
          r += s * wR;
        }
        outL[i] = Math.tanh(l * 0.95) / 0.95;
        outR[i] = Math.tanh(r * 0.95) / 0.95;
      }
      return { outL, outR, nOut };
    }

    // Tier 1: Fast offline MP4 export via WebCodecs + pure-JS BelugaMP4Muxer (zero external deps!)
    async function tryExportMp4WebCodecs(res, cancelToken, plotMode = "both") {
      if (
        typeof VideoEncoder === "undefined" ||
        typeof AudioEncoder === "undefined" ||
        typeof VideoFrame === "undefined" ||
        typeof AudioData === "undefined" ||
        !window.BelugaMP4Muxer
      ) {
        return false;
      }

      const fps = 30;
      const expCanvas = document.createElement("canvas");
      renderStackCanvas(expCanvas, 1280, 0, plotMode);
      const W = expCanvas.width;
      const H = expCanvas.height;

      // Probe best supported VideoEncoder codec for MP4 (prefer H.264, then VP9-in-MP4)
      const videoCandidates = [
        { mux: "avc1", cfg: { codec: "avc1.640028", width: W, height: H, bitrate: 5_000_000, framerate: fps, avc: { format: "avc" } } },
        { mux: "avc1", cfg: { codec: "avc1.4d0028", width: W, height: H, bitrate: 5_000_000, framerate: fps, avc: { format: "avc" } } },
        { mux: "avc1", cfg: { codec: "avc1.420028", width: W, height: H, bitrate: 5_000_000, framerate: fps, avc: { format: "avc" } } },
        { mux: "avc1", cfg: { codec: "avc1.42001f", width: W, height: H, bitrate: 5_000_000, framerate: fps } },
        { mux: "vp09", cfg: { codec: "vp09.00.31.08", width: W, height: H, bitrate: 5_000_000, framerate: fps } },
      ];
      let chosenV = null;
      for (const vc of videoCandidates) {
        try {
          const sup = await VideoEncoder.isConfigSupported(vc.cfg);
          if (sup && sup.supported) { chosenV = vc; break; }
        } catch (_) {}
      }
      if (!chosenV) return false;

      // Probe best supported AudioEncoder codec for MP4 (prefer AAC-LC, then Opus-in-MP4)
      const audioCandidates = [
        { mux: "mp4a", sr: res.sr, frameSz: 1024, cfg: { codec: "mp4a.40.2", sampleRate: res.sr, numberOfChannels: 2, bitrate: 192_000 } },
        { mux: "mp4a", sr: 48000,  frameSz: 1024, cfg: { codec: "mp4a.40.2", sampleRate: 48000,  numberOfChannels: 2, bitrate: 192_000 } },
        { mux: "Opus", sr: 48000,  frameSz: 960,  cfg: { codec: "opus",      sampleRate: 48000,  numberOfChannels: 2, bitrate: 160_000 } },
      ];
      let chosenA = null;
      for (const ac of audioCandidates) {
        try {
          const sup = await AudioEncoder.isConfigSupported(ac.cfg);
          if (sup && sup.supported) { chosenA = ac; break; }
        } catch (_) {}
      }
      if (!chosenA) return false;

      const recRate = state.tapeSpeed || 1.0;
      const vidDur = res.duration / recRate;
      const totalFrames = Math.max(1, Math.ceil(vidDur * fps));

      const muxer = new window.BelugaMP4Muxer.MP4Muxer({
        width: W, height: H, fps,
        videoCodec: chosenV.mux,
        audioCodec: chosenA.mux,
        audioSampleRate: chosenA.sr,
        audioChannels: 2,
      });

      let encError = null;
      const vEnc = new VideoEncoder({
        output: (chunk, meta) => {
          const buf = new Uint8Array(chunk.byteLength);
          chunk.copyTo(buf);
          const desc = meta && meta.decoderConfig && meta.decoderConfig.description ? meta.decoderConfig.description : null;
          muxer.addVideoChunk(buf, chunk.timestamp, chunk.duration || Math.round(1e6 / fps), chunk.type === "key", desc);
        },
        error: (e) => { encError = e; },
      });
      vEnc.configure(chosenV.cfg);

      const aEnc = new AudioEncoder({
        output: (chunk, meta) => {
          const buf = new Uint8Array(chunk.byteLength);
          chunk.copyTo(buf);
          const desc = meta && meta.decoderConfig && meta.decoderConfig.description ? meta.decoderConfig.description : null;
          muxer.addAudioChunk(buf, chunk.timestamp, chunk.duration || 0, desc);
        },
        error: (e) => { encError = e; },
      });
      aEnc.configure(chosenA.cfg);

      // 1. Encode stereo-mixed rendered audio offline
      setStatus(`Encoding MP4 audio (${chosenA.mux})…`);
      await yieldUI();
      const { outL, outR, nOut } = mixRenderedStereo(res, chosenA.sr, recRate);
      const block = chosenA.frameSz;
      for (let off = 0; off < nOut; off += block) {
        if (cancelToken.cancelled || encError) break;
        const n = Math.min(block, nOut - off);
        const planar = new Float32Array(n * 2);
        planar.set(outL.subarray(off, off + n), 0);
        planar.set(outR.subarray(off, off + n), n);
        const tsUs = Math.round((off / chosenA.sr) * 1e6);
        const ad = new AudioData({
          format: "f32-planar",
          sampleRate: chosenA.sr,
          numberOfFrames: n,
          numberOfChannels: 2,
          timestamp: tsUs,
          data: planar,
        });
        aEnc.encode(ad);
        ad.close();
        if (aEnc.encodeQueueSize > 32) await yieldUI();
      }
      if (!cancelToken.cancelled && !encError) await aEnc.flush();
      try { aEnc.close(); } catch (_) {}

      // 2. Render & encode video frames faster-than-real-time with moving playhead
      const frameDurUs = Math.round(1e6 / fps);
      for (let f = 0; f < totalFrames; f++) {
        if (cancelToken.cancelled || encError) break;
        const tVid = f / fps;
        const scoreT = Math.min(res.duration, tVid * recRate);
        renderStackCanvas(expCanvas, 1280, scoreT, plotMode);
        const vf = new VideoFrame(expCanvas, {
          timestamp: Math.round(tVid * 1e6),
          duration: frameDurUs,
        });
        vEnc.encode(vf, { keyFrame: f % (fps * 2) === 0 });
        vf.close();

        if (f % 5 === 0 || f === totalFrames - 1) {
          const pct = Math.round(((f + 1) / totalFrames) * 100);
          state.cursorTime = scoreT;
          updateTimecode(scoreT, res.duration);
          renderStackCanvas();
          setStatus(`Encoding MP4 (${chosenV.mux}/${chosenA.mux})… ${pct}% (${f + 1}/${totalFrames} frames)`);
          while (vEnc.encodeQueueSize > 8 && !cancelToken.cancelled && !encError) await yieldUI();
          await yieldUI();
        }
      }

      if (cancelToken.cancelled) {
        try { vEnc.close(); } catch (_) {}
        setStatus("MP4 export cancelled.");
        return true;
      }
      if (encError) {
        try { vEnc.close(); } catch (_) {}
        console.warn("WebCodecs MP4 failed, falling back to MediaRecorder:", encError);
        return false;
      }

      await vEnc.flush();
      try { vEnc.close(); } catch (_) {}

      const mp4Bytes = muxer.finalize();
      const base = (state.sourceLabel || "beluga").replace(/\.[^.]+$/, "");
      downloadBlob(new Blob([mp4Bytes], { type: "video/mp4" }), `${base}_beluga.mp4`);
      setStatus(`Exported MP4 (${base}_beluga.mp4 — ${(mp4Bytes.byteLength / 1048576).toFixed(2)} MB, ${chosenV.mux}/${chosenA.mux}).`);
      return true;
    }

    // Export MP4 button: tries fast offline WebCodecs MP4 first, falls back to MediaRecorder!
    let activeVideoRec = null;
    $("btnExportVideo").addEventListener("click", async () => {
      if (activeVideoRec) {
        activeVideoRec.cancel();
        return;
      }
      if (!state.synthResult) return;

      stopPlayback();
      const res = state.synthResult;
      const plotMode = $("videoPlots") ? $("videoPlots").value : "both";
      const cancelToken = { cancelled: false };
      activeVideoRec = { cancel: () => { cancelToken.cancelled = true; } };
      $("btnExportVideo").textContent = "Cancel Export";
      $("btnSynthesize").disabled = true;
      if ($("videoPlots")) $("videoPlots").disabled = true;

      try {
        const handled = await tryExportMp4WebCodecs(res, cancelToken, plotMode);
        if (handled) {
          activeVideoRec = null;
          $("btnExportVideo").textContent = "Export MP4";
          $("btnSynthesize").disabled = false;
          if ($("videoPlots")) $("videoPlots").disabled = false;
          return;
        }
      } catch (err) {
        console.warn("WebCodecs MP4 path error, falling back to MediaRecorder:", err);
      }

      // Tier 2 Fallback: real-time MediaRecorder (MP4 if supported, else WebM)
      if (typeof MediaRecorder === "undefined" || !HTMLCanvasElement.prototype.captureStream) {
        activeVideoRec = null;
        $("btnExportVideo").textContent = "Export MP4";
        $("btnSynthesize").disabled = false;
        if ($("videoPlots")) $("videoPlots").disabled = false;
        setStatus("Video export requires WebCodecs or MediaRecorder (try Chrome/Firefox/Edge or beluga.py --video).");
        return;
      }

      ensureAudioContext();
      const { channels, sr, duration, activeIndices, isAmbisonics } = res;
      const anySolo = activeIndices.some((idx) => state.mixer[idx].solo);

      const expCanvas = document.createElement("canvas");
      renderStackCanvas(expCanvas, 1280, 0, plotMode);

      const mimeCandidates = [
        "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
        "video/mp4",
        "video/webm;codecs=vp9,opus",
        "video/webm;codecs=vp8,opus",
        "video/webm",
      ];
      let mimeType = "";
      for (const m of mimeCandidates) {
        if (MediaRecorder.isTypeSupported(m)) { mimeType = m; break; }
      }
      const ext = mimeType.startsWith("video/mp4") ? "mp4" : "webm";

      const videoStream = expCanvas.captureStream(30);
      const audioDest = state.audioCtx.createMediaStreamDestination();
      const recMaster = state.audioCtx.createGain();
      recMaster.gain.value = parseFloat($("masterVol").value) / 100;
      const recLimiter = state.audioCtx.createDynamicsCompressor();
      recLimiter.threshold.value = -2;
      recLimiter.knee.value = 6;
      recLimiter.ratio.value = 12;
      recMaster.connect(recLimiter);
      recLimiter.connect(audioDest);

      let merger = null;
      if (isAmbisonics) {
        merger = state.audioCtx.createChannelMerger(2);
        merger.connect(recMaster);
      }

      const recRate = state.tapeSpeed || 1.0;
      const recWallDur = duration / recRate;
      const recSources = channels.map((sig, c) => {
        const buf = state.audioCtx.createBuffer(1, sig.length, sr);
        buf.copyToChannel(sig, 0);
        const src = state.audioCtx.createBufferSource();
        src.buffer = buf;
        src.playbackRate.value = recRate;
        const g = state.audioCtx.createGain();
        const ch = state.mixer[activeIndices[c]];
        const on = anySolo ? ch.solo : !ch.mute;
        g.gain.value = on ? ch.gain : 0.0;
        if (isAmbisonics && merger && c < 4) {
          const [mL, mR] = BFORMAT_STEREO_MATRIX[c];
          const gL = state.audioCtx.createGain(); gL.gain.value = mL;
          const gR = state.audioCtx.createGain(); gR.gain.value = mR;
          src.connect(g);
          g.connect(gL); gL.connect(merger, 0, 0);
          g.connect(gR); gR.connect(merger, 0, 1);
        } else if (state.audioCtx.createStereoPanner) {
          const panner = state.audioCtx.createStereoPanner();
          panner.pan.value = ch.pan;
          src.connect(g); g.connect(panner); panner.connect(recMaster);
        } else {
          src.connect(g); g.connect(recMaster);
        }
        return src;
      });

      const combined = new MediaStream([
        ...videoStream.getVideoTracks(),
        ...audioDest.stream.getAudioTracks(),
      ]);
      const recorder = mimeType
        ? new MediaRecorder(combined, { mimeType, videoBitsPerSecond: 5_000_000 })
        : new MediaRecorder(combined, { videoBitsPerSecond: 5_000_000 });
      const chunks = [];
      let cancelled = false;
      let rafId = 0;

      const cleanup = () => {
        if (rafId) cancelAnimationFrame(rafId);
        for (const s of recSources) { try { s.stop(); s.disconnect(); } catch (_) {} }
        try { recMaster.disconnect(); recLimiter.disconnect(); } catch (_) {}
        combined.getTracks().forEach((tr) => tr.stop());
        activeVideoRec = null;
        $("btnExportVideo").textContent = "Export MP4";
        $("btnSynthesize").disabled = false;
        if ($("videoPlots")) $("videoPlots").disabled = false;
      };

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = () => {
        cleanup();
        if (!cancelled && chunks.length > 0) {
          const blob = new Blob(chunks, { type: mimeType || `video/${ext}` });
          const base = (state.sourceLabel || "beluga").replace(/\.[^.]+$/, "");
          downloadBlob(blob, `${base}_beluga.${ext}`);
          setStatus(`Exported synchronized video (${base}_beluga.${ext}).`);
        } else if (cancelled) {
          setStatus("Video export cancelled.");
        }
      };

      activeVideoRec = {
        cancel: () => {
          cancelled = true;
          if (recorder.state !== "inactive") recorder.stop();
        },
      };

      const t0 = state.audioCtx.currentTime + 0.05;
      recorder.start(250);
      for (const s of recSources) s.start(t0, 0);

      const stepFrame = () => {
        if (cancelled) return;
        const wallElapsed = Math.max(0, state.audioCtx.currentTime - t0);
        const scoreT = Math.min(duration, wallElapsed * recRate);
        renderStackCanvas(expCanvas, 1280, scoreT, plotMode);
        state.cursorTime = scoreT;
        updateTimecode(scoreT, duration);
        renderStackCanvas();
        const pct = Math.min(100, Math.round((wallElapsed / Math.max(recWallDur, 1e-6)) * 100));
        setStatus(`Recording video (${ext.toUpperCase()})… ${wallElapsed.toFixed(1)}s / ${recWallDur.toFixed(1)}s (${pct}%)`);
        if (wallElapsed >= recWallDur + 0.05) {
          if (recorder.state !== "inactive") recorder.stop();
          return;
        }
        rafId = requestAnimationFrame(stepFrame);
      };
      rafId = requestAnimationFrame(stepFrame);
    });

    window.addEventListener("resize", () => renderStackCanvas());

    // Start with Caryevschi score loaded into the editable canvas!
    loadSvgText(buildCaryevschiSvg(), "Caryevschi_Paraboloides_1.svg", "white").then(() => {
      setStatus("Ready — draw directly on the top canvas, click 'New White/Black/Transp.', or press ⚡ Synthesize!");
    });

    requestAnimationFrame(tickLoop);
  }

  document.addEventListener("DOMContentLoaded", wireUI);
})();
