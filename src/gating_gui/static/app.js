(() => {
  "use strict";

  const CANVAS_W = 700;
  const CANVAS_H = 580;
  const PLOT = { left: 74, top: 24, width: 598, height: 492 };
  const FL_PLOT = { left: 46, top: 16, width: 278, height: 166 };
  const COFACTOR = 150.0;
  const MILLION = 1_000_000.0;
  const MIN_SPAN = 10_000.0;

  const csrfMeta = document.querySelector('meta[name="csrf-token"]');
  const CSRF_TOKEN = csrfMeta ? csrfMeta.getAttribute("content") || "" : "";

  const state = {
    datasets: [],
    currentDatasetId: "",
    currentSample: "__POOLED__",
    sampleData: null,
    xAxisMax: 2_000_000,
    yAxisMax: 2_000_000,
    dimOutside: true,
    drawMode: false,
    gate: {
      version: 1,
      gate_type: "ellipse",
      x_col: "FSC - Area",
      y_col: "SSC - Area",
      cx: 650_000,
      cy: 450_000,
      rx: 420_000,
      ry: 280_000,
      angle_deg: 20.0,
    },
    drag: null,
    hoverHandle: null,
  };

  // DOM 要素参照
  const el = {
    datasetSelect: document.getElementById("datasetSelect"),
    sampleSelect: document.getElementById("sampleSelect"),
    reloadBtn: document.getElementById("reloadBtn"),
    shapeRectBtn: document.getElementById("shapeRectBtn"),
    shapeEllipseBtn: document.getElementById("shapeEllipseBtn"),
    drawNewBtn: document.getElementById("drawNewBtn"),
    resetGateBtn: document.getElementById("resetGateBtn"),
    loadExistingBtn: document.getElementById("loadExistingBtn"),
    dimOutsideChk: document.getElementById("dimOutsideChk"),
    xMaxInput: document.getElementById("xMaxInput"),
    yMaxInput: document.getElementById("yMaxInput"),
    autoAxisBtn: document.getElementById("autoAxisBtn"),
    bgCanvas: document.getElementById("bgCanvas"),
    fgCanvas: document.getElementById("fgCanvas"),
    flCanvas: document.getElementById("flCanvas"),
    flNote: document.getElementById("flNote"),
    statGated: document.getElementById("statGated"),
    statPct: document.getElementById("statPct"),
    statFscMed: document.getElementById("statFscMed"),
    statSscMed: document.getElementById("statSscMed"),
    sampleMetaNote: document.getElementById("sampleMetaNote"),
    rectControls: document.getElementById("rectControls"),
    ellipseControls: document.getElementById("ellipseControls"),
    rectXMin: document.getElementById("rectXMin"),
    rectXMax: document.getElementById("rectXMax"),
    rectYMin: document.getElementById("rectYMin"),
    rectYMax: document.getElementById("rectYMax"),
    ellCx: document.getElementById("ellCx"),
    ellCy: document.getElementById("ellCy"),
    ellRx: document.getElementById("ellRx"),
    ellRy: document.getElementById("ellRy"),
    ellAngle: document.getElementById("ellAngle"),
    ellAngleRange: document.getElementById("ellAngleRange"),
    ellAngleReadout: document.getElementById("ellAngleReadout"),
    datasetNameInput: document.getElementById("datasetNameInput"),
    gateNameInput: document.getElementById("gateNameInput"),
    outputDestNote: document.getElementById("outputDestNote"),
    saveToDataDirChk: document.getElementById("saveToDataDirChk"),
    includeUngatedChk: document.getElementById("includeUngatedChk"),
    previewAllBtn: document.getElementById("previewAllBtn"),
    runFullAnalysisBtn: document.getElementById("runFullAnalysisBtn"),
    saveGateBtn: document.getElementById("saveGateBtn"),
    exportCsvBtn: document.getElementById("exportCsvBtn"),
    statusBanner: document.getElementById("statusBanner"),
    previewTableWrap: document.getElementById("previewTableWrap"),
    previewTableBody: document.getElementById("previewTableBody"),
  };

  function showStatus(msg, kind = "info") {
    el.statusBanner.textContent = msg;
    el.statusBanner.className = "status-banner " + kind;
  }

  function hideStatus() {
    el.statusBanner.textContent = "";
    el.statusBanner.className = "status-banner hidden";
  }

  async function apiGet(url) {
    const res = await fetch(url, { credentials: "same-origin" });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "API エラー (" + res.status + ")");
    }
    return data;
  }

  async function apiPost(url, bodyObj) {
    const res = await fetch(url, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": CSRF_TOKEN,
      },
      body: JSON.stringify(bodyObj),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "API エラー (" + res.status + ")");
    }
    return data;
  }

  // データ座標 <-> スクリーン座標変換
  function dataToScreen(x, y) {
    const sx = PLOT.left + (x / state.xAxisMax) * PLOT.width;
    const sy = PLOT.top + PLOT.height - (y / state.yAxisMax) * PLOT.height;
    return [sx, sy];
  }

  function screenToData(sx, sy) {
    const x = ((sx - PLOT.left) / PLOT.width) * state.xAxisMax;
    const y = ((PLOT.top + PLOT.height - sy) / PLOT.height) * state.yAxisMax;
    return [x, y];
  }

  function getCanvasPos(evt) {
    const rect = el.fgCanvas.getBoundingClientRect();
    const scaleX = CANVAS_W / rect.width;
    const scaleY = CANVAS_H / rect.height;
    return [
      (evt.clientX - rect.left) * scaleX,
      (evt.clientY - rect.top) * scaleY,
    ];
  }

  // Jet 風 密度ヒートマップカラー
  function jetColor(t) {
    const c = Math.max(0, Math.min(1, t));
    const r = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * c - 3))));
    const g = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * c - 2))));
    const b = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * c - 1))));
    return "rgb(" + r + "," + g + "," + b + ")";
  }

  function defaultGateForData(data) {
    if (data && data.fsc && data.fsc.length > 0) {
      const fscSorted = Float64Array.from(data.fsc).sort();
      const sscSorted = Float64Array.from(data.ssc).sort();
      const q = (arr, p) => arr[Math.min(arr.length - 1, Math.max(0, Math.floor((arr.length - 1) * p)))];
      const fx1 = Math.max(100_000, q(fscSorted, 0.10));
      const fx2 = Math.max(fx1 + 200_000, q(fscSorted, 0.96));
      const sy1 = Math.max(100_000, q(sscSorted, 0.08));
      const sy2 = Math.max(sy1 + 150_000, q(sscSorted, 0.94));
      if (state.gate.gate_type === "rectangle") {
        return {
          version: 1,
          gate_type: "rectangle",
          x_col: "FSC - Area",
          y_col: "SSC - Area",
          x_min: fx1,
          x_max: fx2,
          y_min: sy1,
          y_max: sy2,
        };
      }
      return {
        version: 1,
        gate_type: "ellipse",
        x_col: "FSC - Area",
        y_col: "SSC - Area",
        cx: 0.5 * (fx1 + fx2),
        cy: 0.5 * (sy1 + sy2),
        rx: 0.5 * (fx2 - fx1),
        ry: 0.5 * (sy2 - sy1),
        angle_deg: 18.0,
      };
    }
    return {
      version: 1,
      gate_type: state.gate.gate_type,
      x_col: "FSC - Area",
      y_col: "SSC - Area",
      cx: 650_000,
      cy: 450_000,
      rx: 420_000,
      ry: 280_000,
      angle_deg: 18.0,
      x_min: 100_000,
      x_max: 1_200_000,
      y_min: 100_000,
      y_max: 900_000,
    };
  }

  function convertGateShape(targetType) {
    const g = state.gate;
    if (g.gate_type === targetType) {
      return;
    }
    if (targetType === "ellipse") {
      state.gate = {
        version: 1,
        gate_type: "ellipse",
        x_col: "FSC - Area",
        y_col: "SSC - Area",
        cx: 0.5 * (g.x_min + g.x_max),
        cy: 0.5 * (g.y_min + g.y_max),
        rx: Math.max(MIN_SPAN, 0.5 * (g.x_max - g.x_min)),
        ry: Math.max(MIN_SPAN, 0.5 * (g.y_max - g.y_min)),
        angle_deg: 0.0,
      };
    } else {
      state.gate = {
        version: 1,
        gate_type: "rectangle",
        x_col: "FSC - Area",
        y_col: "SSC - Area",
        x_min: g.cx - g.rx,
        x_max: g.cx + g.rx,
        y_min: g.cy - g.ry,
        y_max: g.cy + g.ry,
      };
    }
    syncUIAll();
  }

  function evaluateCurrentGate() {
    const data = state.sampleData;
    if (!data) {
      return { indices: [], count: 0, total: 0, pct: 0, fscMed: null, sscMed: null };
    }
    const fsc = data.fsc;
    const ssc = data.ssc;
    const n = fsc.length;
    const g = state.gate;
    const indices = [];

    if (g.gate_type === "rectangle") {
      for (let i = 0; i < n; i++) {
        const x = fsc[i];
        const y = ssc[i];
        if (x >= g.x_min && x <= g.x_max && y >= g.y_min && y <= g.y_max) {
          indices.push(i);
        }
      }
    } else {
      const rad = (g.angle_deg * Math.PI) / 180.0;
      const cosT = Math.cos(rad);
      const sinT = Math.sin(rad);
      const invRx = 1.0 / g.rx;
      const invRy = 1.0 / g.ry;
      for (let i = 0; i < n; i++) {
        const dx = fsc[i] - g.cx;
        const dy = ssc[i] - g.cy;
        const u = (dx * cosT + dy * sinT) * invRx;
        const v = (-dx * sinT + dy * cosT) * invRy;
        if (u * u + v * v <= 1.0) {
          indices.push(i);
        }
      }
    }

    let fscMed = null;
    let sscMed = null;
    if (indices.length > 0) {
      const gf = new Float64Array(indices.length);
      const gs = new Float64Array(indices.length);
      for (let k = 0; k < indices.length; k++) {
        gf[k] = fsc[indices[k]];
        gs[k] = ssc[indices[k]];
      }
      gf.sort();
      gs.sort();
      const mid = Math.floor(indices.length / 2);
      fscMed = gf[mid];
      sscMed = gs[mid];
    }

    return {
      indices,
      count: indices.length,
      total: n,
      pct: n > 0 ? (100.0 * indices.length) / n : 0.0,
      fscMed,
      sscMed,
    };
  }

  // ------------------------------------------------------------------
  // 密度散布図 (bgCanvas) 描画
  // ------------------------------------------------------------------
  function drawBackgroundPlot() {
    const ctx = el.bgCanvas.getContext("2d");
    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

    // プロット枠とグリッド
    ctx.save();
    ctx.strokeStyle = "#edf0f5";
    ctx.lineWidth = 1;
    const ticks = 5;
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const x = PLOT.left + frac * PLOT.width;
      const y = PLOT.top + PLOT.height - frac * PLOT.height;
      ctx.beginPath();
      ctx.moveTo(x, PLOT.top);
      ctx.lineTo(x, PLOT.top + PLOT.height);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(PLOT.left, y);
      ctx.lineTo(PLOT.left + PLOT.width, y);
      ctx.stroke();
    }

    // 散布図点描画（2D 密度順）
    if (state.sampleData && state.sampleData.fsc.length > 0) {
      const fsc = state.sampleData.fsc;
      const ssc = state.sampleData.ssc;
      const n = fsc.length;
      const BINS = 150;
      const counts = new Uint32Array(BINS * BINS);
      const binIdx = new Int32Array(n);

      for (let i = 0; i < n; i++) {
        const ix = Math.floor((fsc[i] / state.xAxisMax) * BINS);
        const iy = Math.floor((ssc[i] / state.yAxisMax) * BINS);
        if (ix >= 0 && ix < BINS && iy >= 0 && iy < BINS) {
          const idx = iy * BINS + ix;
          counts[idx] += 1;
          binIdx[i] = idx;
        } else {
          binIdx[i] = -1;
        }
      }

      let maxCount = 1;
      for (let b = 0; b < counts.length; b++) {
        if (counts[b] > maxCount) maxCount = counts[b];
      }
      const logMax = Math.log1p(maxCount);

      // クリップ領域内で密度昇順に描画
      const order = new Int32Array(n);
      for (let i = 0; i < n; i++) order[i] = i;
      order.sort((a, b) => {
        const ca = binIdx[a] >= 0 ? counts[binIdx[a]] : 0;
        const cb = binIdx[b] >= 0 ? counts[binIdx[b]] : 0;
        return ca - cb;
      });

      ctx.beginPath();
      ctx.rect(PLOT.left, PLOT.top, PLOT.width, PLOT.height);
      ctx.clip();

      for (let k = 0; k < n; k++) {
        const i = order[k];
        const b = binIdx[i];
        if (b < 0) continue;
        const [sx, sy] = dataToScreen(fsc[i], ssc[i]);
        const t = logMax > 0 ? Math.log1p(counts[b]) / logMax : 0;
        ctx.fillStyle = jetColor(t);
        ctx.fillRect(sx - 1.1, sy - 1.1, 2.2, 2.2);
      }
    }
    ctx.restore();

    // 軸枠・目盛り・軸ラベル
    ctx.strokeStyle = "#1c2430";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(PLOT.left, PLOT.top);
    ctx.lineTo(PLOT.left, PLOT.top + PLOT.height);
    ctx.lineTo(PLOT.left + PLOT.width, PLOT.top + PLOT.height);
    ctx.stroke();

    ctx.fillStyle = "#1c2430";
    ctx.font = "11.5px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 5; i++) {
      const val = (state.xAxisMax * i) / 5;
      const sx = PLOT.left + (PLOT.width * i) / 5;
      ctx.beginPath();
      ctx.moveTo(sx, PLOT.top + PLOT.height);
      ctx.lineTo(sx, PLOT.top + PLOT.height + 5);
      ctx.stroke();
      ctx.fillText((val / MILLION).toFixed(2), sx, PLOT.top + PLOT.height + 8);
    }

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 5; i++) {
      const val = (state.yAxisMax * i) / 5;
      const sy = PLOT.top + PLOT.height - (PLOT.height * i) / 5;
      ctx.beginPath();
      ctx.moveTo(PLOT.left - 5, sy);
      ctx.lineTo(PLOT.left, sy);
      ctx.stroke();
      ctx.fillText((val / MILLION).toFixed(2), PLOT.left - 8, sy);
    }

    ctx.font = "bold 13px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText("FSC - Area (×10⁶)", PLOT.left + PLOT.width * 0.5, CANVAS_H - 8);

    ctx.save();
    ctx.translate(18, PLOT.top + PLOT.height * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "top";
    ctx.fillText("SSC - Area (×10⁶)", 0, 0);
    ctx.restore();
  }

  // ------------------------------------------------------------------
  // 楕円・長方形ハンドル計算とオーバーレイ (fgCanvas) 描画
  // ------------------------------------------------------------------
  function getEllipseScreenHandles() {
    const g = state.gate;
    const rad = (g.angle_deg * Math.PI) / 180.0;
    const cosT = Math.cos(rad);
    const sinT = Math.sin(rad);
    const localToScreen = (u, v) => {
      const x = g.cx + u * cosT - v * sinT;
      const y = g.cy + u * sinT + v * cosT;
      return dataToScreen(x, y);
    };

    const center = dataToScreen(g.cx, g.cy);
    const topV = localToScreen(0, g.ry);
    const vx = topV[0] - center[0];
    const vy = topV[1] - center[1];
    const vLen = Math.hypot(vx, vy) || 1;
    const rotKnob = [topV[0] + (vx / vLen) * 28, topV[1] + (vy / vLen) * 28];

    return {
      center,
      handles: [
        { id: "u_pos", pos: localToScreen(g.rx, 0), kind: "axis" },
        { id: "u_neg", pos: localToScreen(-g.rx, 0), kind: "axis" },
        { id: "v_pos", pos: topV, kind: "axis" },
        { id: "v_neg", pos: localToScreen(0, -g.ry), kind: "axis" },
        { id: "c_pp", pos: localToScreen(g.rx, g.ry), kind: "corner" },
        { id: "c_pn", pos: localToScreen(g.rx, -g.ry), kind: "corner" },
        { id: "c_np", pos: localToScreen(-g.rx, g.ry), kind: "corner" },
        { id: "c_nn", pos: localToScreen(-g.rx, -g.ry), kind: "corner" },
      ],
      rotKnob,
      topV,
      bboxCorners: [
        localToScreen(-g.rx, -g.ry),
        localToScreen(g.rx, -g.ry),
        localToScreen(g.rx, g.ry),
        localToScreen(-g.rx, g.ry),
      ],
    };
  }

  function getRectScreenHandles() {
    const g = state.gate;
    const xm = 0.5 * (g.x_min + g.x_max);
    const ym = 0.5 * (g.y_min + g.y_max);
    return {
      tl: dataToScreen(g.x_min, g.y_max),
      tr: dataToScreen(g.x_max, g.y_max),
      br: dataToScreen(g.x_max, g.y_min),
      bl: dataToScreen(g.x_min, g.y_min),
      handles: [
        { id: "nw", pos: dataToScreen(g.x_min, g.y_max), kind: "corner" },
        { id: "n", pos: dataToScreen(xm, g.y_max), kind: "edge" },
        { id: "ne", pos: dataToScreen(g.x_max, g.y_max), kind: "corner" },
        { id: "e", pos: dataToScreen(g.x_max, ym), kind: "edge" },
        { id: "se", pos: dataToScreen(g.x_max, g.y_min), kind: "corner" },
        { id: "s", pos: dataToScreen(xm, g.y_min), kind: "edge" },
        { id: "sw", pos: dataToScreen(g.x_min, g.y_min), kind: "corner" },
        { id: "w", pos: dataToScreen(g.x_min, ym), kind: "edge" },
      ],
    };
  }

  function traceGatePath(ctx) {
    const g = state.gate;
    if (g.gate_type === "rectangle") {
      const [x1, y1] = dataToScreen(g.x_min, g.y_max);
      const [x2, y2] = dataToScreen(g.x_max, g.y_min);
      ctx.rect(x1, y1, x2 - x1, y2 - y1);
      return;
    }

    const rad = (g.angle_deg * Math.PI) / 180.0;
    const cosT = Math.cos(rad);
    const sinT = Math.sin(rad);
    const steps = 128;
    for (let i = 0; i <= steps; i++) {
      const phi = (2 * Math.PI * i) / steps;
      const u = g.rx * Math.cos(phi);
      const v = g.ry * Math.sin(phi);
      const x = g.cx + u * cosT - v * sinT;
      const y = g.cy + u * sinT + v * cosT;
      const [sx, sy] = dataToScreen(x, y);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.closePath();
  }

  function drawForegroundOverlay(evalResult) {
    const ctx = el.fgCanvas.getContext("2d");
    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

    // プロット内クリップ：ゲート外グレーマスク & ゲート本体
    ctx.save();
    ctx.beginPath();
    ctx.rect(PLOT.left, PLOT.top, PLOT.width, PLOT.height);
    ctx.clip();

    if (state.dimOutside) {
      ctx.beginPath();
      ctx.rect(PLOT.left, PLOT.top, PLOT.width, PLOT.height);
      traceGatePath(ctx);
      ctx.fillStyle = "rgba(244, 246, 250, 0.62)";
      ctx.fill("evenodd");
    }

    // ゲート領域（塗り + 枠線）
    ctx.beginPath();
    traceGatePath(ctx);
    ctx.fillStyle = "rgba(31, 111, 235, 0.08)";
    ctx.fill();
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = "#0b57d0";
    ctx.stroke();

    // 楕円外接破線枠
    if (state.gate.gate_type === "ellipse") {
      const info = getEllipseScreenHandles();
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(11, 87, 208, 0.38)";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      info.bboxCorners.forEach((p, idx) => {
        if (idx === 0) ctx.moveTo(p[0], p[1]);
        else ctx.lineTo(p[0], p[1]);
      });
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore(); // プロットクリップ解除（ハンドルが境界付近でも掴めるようにする）

    // ハンドル描画
    if (state.gate.gate_type === "rectangle") {
      const rInfo = getRectScreenHandles();
      for (const h of rInfo.handles) {
        const isHover = state.hoverHandle === h.id;
        const size = isHover ? 9 : 7.5;
        ctx.fillStyle = isHover ? "#ffd166" : "#ffffff";
        ctx.strokeStyle = "#0b57d0";
        ctx.lineWidth = 1.8;
        ctx.fillRect(h.pos[0] - size / 2, h.pos[1] - size / 2, size, size);
        ctx.strokeRect(h.pos[0] - size / 2, h.pos[1] - size / 2, size, size);
      }
    } else {
      const eInfo = getEllipseScreenHandles();
      // 回転ステム + ハンドル
      ctx.beginPath();
      ctx.moveTo(eInfo.topV[0], eInfo.topV[1]);
      ctx.lineTo(eInfo.rotKnob[0], eInfo.rotKnob[1]);
      ctx.strokeStyle = "#0f8b6d";
      ctx.lineWidth = 2.0;
      ctx.stroke();

      const rotHover = state.hoverHandle === "rotate";
      ctx.beginPath();
      ctx.arc(eInfo.rotKnob[0], eInfo.rotKnob[1], rotHover ? 7 : 5.8, 0, 2 * Math.PI);
      ctx.fillStyle = rotHover ? "#ff9f1c" : "#0f8b6d";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // 中心十字マーク
      ctx.strokeStyle = "rgba(11, 87, 208, 0.7)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(eInfo.center[0] - 5, eInfo.center[1]);
      ctx.lineTo(eInfo.center[0] + 5, eInfo.center[1]);
      ctx.moveTo(eInfo.center[0], eInfo.center[1] - 5);
      ctx.lineTo(eInfo.center[0], eInfo.center[1] + 5);
      ctx.stroke();

      // 変形ハンドル
      for (const h of eInfo.handles) {
        const isHover = state.hoverHandle === h.id;
        if (h.kind === "axis") {
          ctx.beginPath();
          ctx.arc(h.pos[0], h.pos[1], isHover ? 6 : 4.8, 0, 2 * Math.PI);
          ctx.fillStyle = isHover ? "#ffd166" : "#ffffff";
          ctx.fill();
          ctx.strokeStyle = "#0b57d0";
          ctx.lineWidth = 1.8;
          ctx.stroke();
        } else {
          const s = isHover ? 8 : 6.5;
          ctx.fillStyle = isHover ? "#ffd166" : "#ffffff";
          ctx.strokeStyle = "#4d7fd6";
          ctx.lineWidth = 1.4;
          ctx.fillRect(h.pos[0] - s / 2, h.pos[1] - s / 2, s, s);
          ctx.strokeRect(h.pos[0] - s / 2, h.pos[1] - s / 2, s, s);
        }
      }
    }

    // FlowJo 風通過率バッジ
    if (evalResult && evalResult.total > 0) {
      const label = "Cells: " + evalResult.count.toLocaleString() + " / " + evalResult.total.toLocaleString() + " (" + evalResult.pct.toFixed(1) + "%)";
      ctx.font = "bold 12px sans-serif";
      const tw = ctx.measureText(label).width;
      const boxW = tw + 16;
      const boxH = 24;
      let bx = PLOT.left + 10;
      let by = PLOT.top + 10;
      ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
      ctx.strokeStyle = "#0b57d0";
      ctx.lineWidth = 1.2;
      ctx.fillRect(bx, by, boxW, boxH);
      ctx.strokeRect(bx, by, boxW, boxH);
      ctx.fillStyle = "#0b57d0";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, bx + 8, by + boxH / 2);
    }
  }

  // ------------------------------------------------------------------
  // 下流蛍光ミニ散布図 (CD86 vs CD206) ライブ描画
  // ------------------------------------------------------------------
  function drawFluorescencePreview(evalResult) {
    const ctx = el.flCanvas.getContext("2d");
    const W = el.flCanvas.width;
    const H = el.flCanvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, H);

    const data = state.sampleData;
    if (!data || !data.has_fluorescence || !data.cd86.length) {
      el.flNote.textContent = "このサンプルの .fcs には PE-Cy7 / AF488 カラムが含まれていません。";
      ctx.fillStyle = "#6c788a";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("蛍光チャネル情報なし", W / 2, H / 2);
      return;
    }

    el.flNote.textContent = "ゲート内細胞 (n=" + evalResult.count.toLocaleString() + ") の CD86 vs CD206 (ArcSinh, cofactor=150)";

    // ArcSinh 範囲: x [-1, 8], y [-2.5, 6.5]
    const xLo = -1.0, xHi = 8.0;
    const yLo = -2.5, yHi = 6.5;

    ctx.strokeStyle = "#eef1f5";
    ctx.lineWidth = 1;
    ctx.strokeRect(FL_PLOT.left, FL_PLOT.top, FL_PLOT.width, FL_PLOT.height);

    const idxs = evalResult.indices;
    const stride = idxs.length > 6000 ? Math.ceil(idxs.length / 6000) : 1;
    ctx.fillStyle = "rgba(15, 139, 109, 0.35)";
    ctx.save();
    ctx.beginPath();
    ctx.rect(FL_PLOT.left, FL_PLOT.top, FL_PLOT.width, FL_PLOT.height);
    ctx.clip();

    for (let k = 0; k < idxs.length; k += stride) {
      const idx = idxs[k];
      const axVal = Math.asinh(data.cd86[idx] / COFACTOR);
      const ayVal = Math.asinh(data.cd206[idx] / COFACTOR);
      const sx = FL_PLOT.left + ((axVal - xLo) / (xHi - xLo)) * FL_PLOT.width;
      const sy = FL_PLOT.top + FL_PLOT.height - ((ayVal - yLo) / (yHi - yLo)) * FL_PLOT.height;
      ctx.fillRect(sx - 1, sy - 1, 2, 2);
    }
    ctx.restore();

    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(FL_PLOT.left, FL_PLOT.top);
    ctx.lineTo(FL_PLOT.left, FL_PLOT.top + FL_PLOT.height);
    ctx.lineTo(FL_PLOT.left + FL_PLOT.width, FL_PLOT.top + FL_PLOT.height);
    ctx.stroke();

    ctx.fillStyle = "#334155";
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("CD86: PE-Cy7 (ArcSinh)", FL_PLOT.left + FL_PLOT.width / 2, H - 6);
    ctx.save();
    ctx.translate(12, FL_PLOT.top + FL_PLOT.height / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("CD206: AF488", 0, 0);
    ctx.restore();
  }

  // ------------------------------------------------------------------
  // UI 双方向同期
  // ------------------------------------------------------------------
  function syncStatCards(evalResult) {
    el.statGated.textContent = evalResult.count.toLocaleString();
    el.statPct.textContent = evalResult.pct.toFixed(1) + "%";
    el.statFscMed.textContent = evalResult.fscMed !== null ? (evalResult.fscMed / MILLION).toFixed(3) + "M" : "-";
    el.statSscMed.textContent = evalResult.sscMed !== null ? (evalResult.sscMed / MILLION).toFixed(3) + "M" : "-";
  }

  function syncNumericInputs() {
    const g = state.gate;
    const isRect = g.gate_type === "rectangle";
    el.shapeRectBtn.classList.toggle("active", isRect);
    el.shapeEllipseBtn.classList.toggle("active", !isRect);
    el.rectControls.classList.toggle("hidden", !isRect);
    el.ellipseControls.classList.toggle("hidden", isRect);

    if (isRect) {
      el.rectXMin.value = (g.x_min / MILLION).toFixed(3);
      el.rectXMax.value = (g.x_max / MILLION).toFixed(3);
      el.rectYMin.value = (g.y_min / MILLION).toFixed(3);
      el.rectYMax.value = (g.y_max / MILLION).toFixed(3);
    } else {
      el.ellCx.value = (g.cx / MILLION).toFixed(3);
      el.ellCy.value = (g.cy / MILLION).toFixed(3);
      el.ellRx.value = (g.rx / MILLION).toFixed(3);
      el.ellRy.value = (g.ry / MILLION).toFixed(3);
      el.ellAngle.value = g.angle_deg.toFixed(1);
      const clampedAngle = Math.max(-180, Math.min(180, g.angle_deg));
      el.ellAngleRange.value = String(clampedAngle);
      el.ellAngleReadout.textContent = g.angle_deg.toFixed(1) + "°";
    }
    el.xMaxInput.value = (state.xAxisMax / MILLION).toFixed(2);
    el.yMaxInput.value = (state.yAxisMax / MILLION).toFixed(2);
    el.drawNewBtn.classList.toggle("active-mode", state.drawMode);
  }

  function syncUIAll(redrawFl = true) {
    syncNumericInputs();
    const evalResult = evaluateCurrentGate();
    syncStatCards(evalResult);
    drawForegroundOverlay(evalResult);
    if (redrawFl) {
      drawFluorescencePreview(evalResult);
    }
  }

  // ------------------------------------------------------------------
  // マウスインタラクション（移動・リサイズ・回転・新規描画）
  // ------------------------------------------------------------------
  function hitTest(sx, sy) {
    if (state.drawMode) return "draw_new";

    if (state.gate.gate_type === "rectangle") {
      const rInfo = getRectScreenHandles();
      for (const h of rInfo.handles) {
        if (Math.hypot(sx - h.pos[0], sy - h.pos[1]) <= 9) {
          return h.id;
        }
      }
      const [dx, dy] = screenToData(sx, sy);
      const g = state.gate;
      if (dx >= g.x_min && dx <= g.x_max && dy >= g.y_min && dy <= g.y_max) {
        return "move";
      }
      return "outside";
    }

    const eInfo = getEllipseScreenHandles();
    if (Math.hypot(sx - eInfo.rotKnob[0], sy - eInfo.rotKnob[1]) <= 10) {
      return "rotate";
    }
    for (const h of eInfo.handles) {
      if (Math.hypot(sx - h.pos[0], sy - h.pos[1]) <= 9) {
        return h.id;
      }
    }
    const [dx, dy] = screenToData(sx, sy);
    const g = state.gate;
    const rad = (g.angle_deg * Math.PI) / 180.0;
    const cosT = Math.cos(rad);
    const sinT = Math.sin(rad);
    const u = ((dx - g.cx) * cosT + (dy - g.cy) * sinT) / g.rx;
    const v = (-(dx - g.cx) * sinT + (dy - g.cy) * cosT) / g.ry;
    if (u * u + v * v <= 1.0) {
      return "move";
    }
    return "outside";
  }

  function cursorForHit(hit) {
    if (hit === "move") return "move";
    if (hit === "rotate") return "grab";
    if (hit === "draw_new" || hit === "outside") return "crosshair";
    if (hit === "n" || hit === "s") return "ns-resize";
    if (hit === "e" || hit === "w") return "ew-resize";
    return "pointer";
  }

  el.fgCanvas.addEventListener("pointerdown", (evt) => {
    const [sx, sy] = getCanvasPos(evt);
    const hit = hitTest(sx, sy);
    const [dx, dy] = screenToData(sx, sy);
    const snapshot = JSON.parse(JSON.stringify(state.gate));

    if (hit === "outside" || hit === "draw_new") {
      state.drag = {
        mode: "draw_new",
        startData: [dx, dy],
        snapshot,
      };
    } else {
      state.drag = {
        mode: hit,
        startData: [dx, dy],
        snapshot,
      };
    }
    el.fgCanvas.setPointerCapture(evt.pointerId);
  });

  el.fgCanvas.addEventListener("pointermove", (evt) => {
    const [sx, sy] = getCanvasPos(evt);
    if (!state.drag) {
      const hit = hitTest(sx, sy);
      const nextHover = hit !== "outside" && hit !== "move" && hit !== "draw_new" ? hit : null;
      if (nextHover !== state.hoverHandle) {
        state.hoverHandle = nextHover;
        const evalRes = evaluateCurrentGate();
        drawForegroundOverlay(evalRes);
      }
      el.fgCanvas.style.cursor = cursorForHit(hit);
      return;
    }

    const [mx, my] = screenToData(sx, sy);
    const [sx0, sy0] = state.drag.startData;
    const ddx = mx - sx0;
    const ddy = my - sy0;
    const snap = state.drag.snapshot;
    const mode = state.drag.mode;

    if (mode === "draw_new") {
      const x1 = Math.min(sx0, mx);
      const x2 = Math.max(sx0, mx);
      const y1 = Math.min(sy0, my);
      const y2 = Math.max(sy0, my);
      if (x2 - x1 >= MIN_SPAN && y2 - y1 >= MIN_SPAN) {
        if (state.gate.gate_type === "rectangle") {
          state.gate.x_min = x1;
          state.gate.x_max = x2;
          state.gate.y_min = y1;
          state.gate.y_max = y2;
        } else {
          state.gate.cx = 0.5 * (x1 + x2);
          state.gate.cy = 0.5 * (y1 + y2);
          state.gate.rx = 0.5 * (x2 - x1);
          state.gate.ry = 0.5 * (y2 - y1);
          state.gate.angle_deg = 0.0;
        }
      }
      syncUIAll(false);
      return;
    }

    if (snap.gate_type === "rectangle") {
      const g = state.gate;
      if (mode === "move") {
        g.x_min = snap.x_min + ddx;
        g.x_max = snap.x_max + ddx;
        g.y_min = snap.y_min + ddy;
        g.y_max = snap.y_max + ddy;
      } else {
        let xMin = snap.x_min;
        let xMax = snap.x_max;
        let yMin = snap.y_min;
        let yMax = snap.y_max;
        if (mode.includes("w")) xMin = Math.min(xMax - MIN_SPAN, snap.x_min + ddx);
        if (mode.includes("e")) xMax = Math.max(xMin + MIN_SPAN, snap.x_max + ddx);
        if (mode.includes("s")) yMin = Math.min(yMax - MIN_SPAN, snap.y_min + ddy);
        if (mode.includes("n")) yMax = Math.max(yMin + MIN_SPAN, snap.y_max + ddy);
        g.x_min = xMin;
        g.x_max = xMax;
        g.y_min = yMin;
        g.y_max = yMax;
      }
    } else {
      const g = state.gate;
      if (mode === "move") {
        g.cx = snap.cx + ddx;
        g.cy = snap.cy + ddy;
      } else if (mode === "rotate") {
        const angRad = Math.atan2(-(mx - snap.cx), my - snap.cy);
        let deg = (angRad * 180.0) / Math.PI;
        if (deg > 180) deg -= 360;
        if (deg < -180) deg += 360;
        g.angle_deg = deg;
      } else {
        const rad = (snap.angle_deg * Math.PI) / 180.0;
        const cosT = Math.cos(rad);
        const sinT = Math.sin(rad);
        const projU = (mx - snap.cx) * cosT + (my - snap.cy) * sinT;
        const projV = -(mx - snap.cx) * sinT + (my - snap.cy) * cosT;
        if (mode === "u_pos" || mode === "u_neg") {
          g.rx = Math.max(MIN_SPAN, Math.abs(projU));
        } else if (mode === "v_pos" || mode === "v_neg") {
          g.ry = Math.max(MIN_SPAN, Math.abs(projV));
        } else if (mode.startsWith("c_")) {
          g.rx = Math.max(MIN_SPAN, Math.abs(projU));
          g.ry = Math.max(MIN_SPAN, Math.abs(projV));
        }
      }
    }

    syncUIAll(false);
  });

  function endDrag(evt) {
    if (!state.drag) return;
    const wasDraw = state.drag.mode === "draw_new";
    state.drag = null;
    if (wasDraw && state.drawMode) {
      state.drawMode = false;
    }
    try {
      el.fgCanvas.releasePointerCapture(evt.pointerId);
    } catch (_) {
      // ignore if not captured
    }
    syncUIAll(true);
  }

  el.fgCanvas.addEventListener("pointerup", endDrag);
  el.fgCanvas.addEventListener("pointercancel", endDrag);

  // ------------------------------------------------------------------
  // 数値入力イベントバインド
  // ------------------------------------------------------------------
  function bindNumericUpdates() {
    const readRect = () => {
      const x1 = parseFloat(el.rectXMin.value) * MILLION;
      const x2 = parseFloat(el.rectXMax.value) * MILLION;
      const y1 = parseFloat(el.rectYMin.value) * MILLION;
      const y2 = parseFloat(el.rectYMax.value) * MILLION;
      if ([x1, x2, y1, y2].every(Number.isFinite) && x1 < x2 && y1 < y2) {
        state.gate.x_min = x1;
        state.gate.x_max = x2;
        state.gate.y_min = y1;
        state.gate.y_max = y2;
        syncUIAll(true);
      }
    };
    [el.rectXMin, el.rectXMax, el.rectYMin, el.rectYMax].forEach((inp) => inp.addEventListener("change", readRect));

    const readEll = (fromRange = false) => {
      const cx = parseFloat(el.ellCx.value) * MILLION;
      const cy = parseFloat(el.ellCy.value) * MILLION;
      const rx = parseFloat(el.ellRx.value) * MILLION;
      const ry = parseFloat(el.ellRy.value) * MILLION;
      const ang = parseFloat(fromRange ? el.ellAngleRange.value : el.ellAngle.value);
      if ([cx, cy, rx, ry, ang].every(Number.isFinite) && rx > 0 && ry > 0) {
        state.gate.cx = cx;
        state.gate.cy = cy;
        state.gate.rx = rx;
        state.gate.ry = ry;
        state.gate.angle_deg = ang;
        syncUIAll(!fromRange);
      }
    };
    [el.ellCx, el.ellCy, el.ellRx, el.ellRy, el.ellAngle].forEach((inp) => inp.addEventListener("change", () => readEll(false)));
    el.ellAngleRange.addEventListener("input", () => readEll(true));
    el.ellAngleRange.addEventListener("change", () => readEll(true));

    const updateAxes = () => {
      const xm = parseFloat(el.xMaxInput.value) * MILLION;
      const ym = parseFloat(el.yMaxInput.value) * MILLION;
      if (Number.isFinite(xm) && xm >= 200_000 && Number.isFinite(ym) && ym >= 200_000) {
        state.xAxisMax = xm;
        state.yAxisMax = ym;
        drawBackgroundPlot();
        syncUIAll(false);
      }
    };
    el.xMaxInput.addEventListener("change", updateAxes);
    el.yMaxInput.addEventListener("change", updateAxes);
  }

  // ------------------------------------------------------------------
  // データ読み込み & ボタンアクション
  // ------------------------------------------------------------------
  async function loadSample(keepCurrentGate = false) {
    if (!state.currentDatasetId) return;
    hideStatus();
    el.sampleMetaNote.textContent = "FCS 読み込み中...";
    const url = "/api/sample?dataset_id=" + encodeURIComponent(state.currentDatasetId) + "&sample=" + encodeURIComponent(state.currentSample);
    const data = await apiGet(url);
    state.sampleData = data;
    state.xAxisMax = data.suggested_x_max || 2_000_000;
    state.yAxisMax = data.suggested_y_max || 2_000_000;

    el.loadExistingBtn.disabled = !data.existing_gate;
    if (!keepCurrentGate) {
      if (data.existing_gate) {
        state.gate = JSON.parse(JSON.stringify(data.existing_gate));
      } else {
        state.gate = defaultGateForData(data);
      }
    }

    const pooledTag = data.is_pooled
      ? "全ウェル均等サンプリング (" + data.n_events.toLocaleString() + " / 総 " + data.total_raw_events.toLocaleString() + " events)"
      : data.sample + " (" + data.n_events.toLocaleString() + " events)";
    el.sampleMetaNote.textContent = "表示中: " + pooledTag;

    drawBackgroundPlot();
    syncUIAll(true);
  }

  function populateSampleSelect(ds) {
    el.sampleSelect.replaceChildren();
    const optPooled = document.createElement("option");
    optPooled.value = "__POOLED__";
    optPooled.textContent = "全ウェル統合表示 (__POOLED__, " + ds.n_wells + " wells)";
    el.sampleSelect.appendChild(optPooled);

    for (const fn of ds.fcs_files) {
      const opt = document.createElement("option");
      opt.value = fn;
      opt.textContent = fn;
      el.sampleSelect.appendChild(opt);
    }
    state.currentSample = "__POOLED__";
    el.sampleSelect.value = "__POOLED__";
  }

  function updateOutputDestNote() {
    const ds = (el.datasetNameInput.value || "").trim() || "<dataset>";
    const gn = (el.gateNameInput.value || "").trim() || "<gate_name>";
    el.outputDestNote.textContent = "保存先: analysis/results/" + ds + "/gated/" + gn + "/";
  }

  async function initDatasets(selectDatasetId = null) {
    const res = await apiGet("/api/datasets");
    state.datasets = res.datasets || [];
    el.datasetSelect.replaceChildren();

    if (state.datasets.length === 0) {
      showStatus("data/ 配下に .fcs ファイルを含むデータセットが見つかりませんでした。", "error");
      return;
    }

    for (const ds of state.datasets) {
      const opt = document.createElement("option");
      opt.value = ds.id;
      opt.textContent = ds.label + " (" + ds.n_wells + " wells)";
      el.datasetSelect.appendChild(opt);
    }

    const chosen = (selectDatasetId && state.datasets.find((d) => d.id === selectDatasetId)) || state.datasets[0];
    state.currentDatasetId = chosen.id;
    el.datasetSelect.value = chosen.id;
    el.datasetNameInput.value = chosen.suggested_output_name;
    el.gateNameInput.value = "custom_gate";
    updateOutputDestNote();
    populateSampleSelect(chosen);
    await loadSample(false);
  }

  function renderPreviewTable(summary) {
    el.previewTableBody.replaceChildren();
    for (const row of summary.wells) {
      const tr = document.createElement("tr");
      const tdName = document.createElement("td");
      tdName.textContent = row.sample;
      const tdCnt = document.createElement("td");
      tdCnt.textContent = row.gated_events.toLocaleString() + " / " + row.total_events.toLocaleString();
      const tdPct = document.createElement("td");
      tdPct.textContent = row.pct_gated.toFixed(1) + "%";
      tr.appendChild(tdName);
      tr.appendChild(tdCnt);
      tr.appendChild(tdPct);
      el.previewTableBody.appendChild(tr);
    }

    const trTot = document.createElement("tr");
    trTot.className = "total-row";
    const td1 = document.createElement("td");
    td1.textContent = "合計 (全ウェル)";
    const td2 = document.createElement("td");
    td2.textContent = summary.gated_events.toLocaleString() + " / " + summary.total_events.toLocaleString();
    const td3 = document.createElement("td");
    td3.textContent = summary.pct_gated.toFixed(1) + "%";
    trTot.appendChild(td1);
    trTot.appendChild(td2);
    trTot.appendChild(td3);
    el.previewTableBody.appendChild(trTot);
    el.previewTableWrap.classList.remove("hidden");
  }

  el.datasetSelect.addEventListener("change", async () => {
    const ds = state.datasets.find((d) => d.id === el.datasetSelect.value);
    if (!ds) return;
    state.currentDatasetId = ds.id;
    el.datasetNameInput.value = ds.suggested_output_name;
    updateOutputDestNote();
    el.previewTableWrap.classList.add("hidden");
    populateSampleSelect(ds);
    try {
      await loadSample(false);
    } catch (err) {
      showStatus(err.message, "error");
    }
  });

  el.datasetNameInput.addEventListener("input", updateOutputDestNote);
  el.gateNameInput.addEventListener("input", updateOutputDestNote);

  el.sampleSelect.addEventListener("change", async () => {
    state.currentSample = el.sampleSelect.value;
    try {
      await loadSample(true);
    } catch (err) {
      showStatus(err.message, "error");
    }
  });

  el.reloadBtn.addEventListener("click", async () => {
    try {
      await initDatasets(state.currentDatasetId);
    } catch (err) {
      showStatus(err.message, "error");
    }
  });

  el.shapeRectBtn.addEventListener("click", () => convertGateShape("rectangle"));
  el.shapeEllipseBtn.addEventListener("click", () => convertGateShape("ellipse"));

  el.drawNewBtn.addEventListener("click", () => {
    state.drawMode = !state.drawMode;
    syncNumericInputs();
  });

  el.resetGateBtn.addEventListener("click", () => {
    state.gate = defaultGateForData(state.sampleData);
    syncUIAll(true);
  });

  el.loadExistingBtn.addEventListener("click", () => {
    if (state.sampleData && state.sampleData.existing_gate) {
      state.gate = JSON.parse(JSON.stringify(state.sampleData.existing_gate));
      syncUIAll(true);
      showStatus("保存済みの fsc_ssc_gate.json を読み込みました。", "info");
    }
  });

  el.dimOutsideChk.addEventListener("change", () => {
    state.dimOutside = el.dimOutsideChk.checked;
    drawForegroundOverlay(evaluateCurrentGate());
  });

  el.autoAxisBtn.addEventListener("click", () => {
    if (state.sampleData) {
      state.xAxisMax = state.sampleData.suggested_x_max || 2_000_000;
      state.yAxisMax = state.sampleData.suggested_y_max || 2_000_000;
      drawBackgroundPlot();
      syncUIAll(false);
    }
  });

  el.previewAllBtn.addEventListener("click", async () => {
    try {
      showStatus("全ウェルの通過率を計算中...", "info");
      const summary = await apiPost("/api/preview-all-wells", {
        dataset_id: state.currentDatasetId,
        gate: state.gate,
      });
      renderPreviewTable(summary);
      showStatus(
        "全ウェル合計: " + summary.gated_events.toLocaleString() + " / " + summary.total_events.toLocaleString() + " (" + summary.pct_gated.toFixed(1) + "%)",
        "success"
      );
    } catch (err) {
      showStatus(err.message, "error");
    }
  });

  el.saveGateBtn.addEventListener("click", async () => {
    try {
      showStatus("ゲート JSON を保存中...", "info");
      const res = await apiPost("/api/save-gate", {
        dataset_id: state.currentDatasetId,
        dataset_name: el.datasetNameInput.value,
        gate_name: el.gateNameInput.value,
        save_to_data_dir: el.saveToDataDirChk.checked,
        gate: state.gate,
      });
      showStatus("ゲート JSON を保存しました:\n" + res.saved_paths.join("\n"), "success");
    } catch (err) {
      showStatus(err.message, "error");
    }
  });

  el.exportCsvBtn.addEventListener("click", async () => {
    try {
      el.exportCsvBtn.disabled = true;
      showStatus("全ウェルの .sraw / .fcs をゲート変換して CSV 出力中です（数秒〜十数秒かかります）...", "info");
      const res = await apiPost("/api/export-gated-csv", {
        dataset_id: state.currentDatasetId,
        dataset_name: el.datasetNameInput.value,
        gate_name: el.gateNameInput.value,
        save_to_data_dir: el.saveToDataDirChk.checked,
        gate: state.gate,
      });
      renderPreviewTable(res.summary);
      showStatus(
        "CSV 一括出力が完了しました！\n結合 CSV: " + res.combined_csv_path + "\nゲート JSON: " + res.saved_paths.join(", "),
        "success"
      );
    } catch (err) {
      showStatus(err.message, "error");
    } finally {
      el.exportCsvBtn.disabled = false;
    }
  });

  el.runFullAnalysisBtn.addEventListener("click", async () => {
    try {
      el.runFullAnalysisBtn.disabled = true;
      el.exportCsvBtn.disabled = true;
      showStatus(
        "CSV 出力・FSC/SSC 概要図・単染色ヒストグラム・共染色統計 (fig1〜fig5) を一括生成中です（20〜40秒ほどかかります）...",
        "info"
      );
      const res = await apiPost("/api/run-full-analysis", {
        dataset_id: state.currentDatasetId,
        dataset_name: el.datasetNameInput.value,
        gate_name: el.gateNameInput.value,
        save_to_data_dir: el.saveToDataDirChk.checked,
        include_ungated: el.includeUngatedChk.checked,
        gate: state.gate,
      });
      renderPreviewTable(res.summary);
      const lines = [
        "フル解析の生成が完了しました！",
        "ゲート結果フォルダ: " + res.gated_result.target_root,
        "FSC/SSC 概要図: " + res.gated_result.overview_png,
      ];
      if (res.gated_result.histograms_dir) lines.push("ヒストグラム: " + res.gated_result.histograms_dir);
      if (res.gated_result.stats_dir) lines.push("分極統計 (fig1〜5): " + res.gated_result.stats_dir);
      if (res.ungated_result) lines.push("ゲート無し (ungated): " + res.ungated_result.target_root);
      showStatus(lines.join("\n"), "success");
    } catch (err) {
      showStatus(err.message, "error");
    } finally {
      el.runFullAnalysisBtn.disabled = false;
      el.exportCsvBtn.disabled = false;
    }
  });

  bindNumericUpdates();
  initDatasets().catch((err) => showStatus("初期化エラー: " + err.message, "error"));
})();
