import { GENERA, GENUS_RUSSIAN, TAXONOMY } from "./taxonomy.js";
import {
  HOP_LENGTH,
  N_MELS,
  SR,
  chunkToHybrid2d,
  decodeAndResampleMono22050,
  getMelFrequencies,
  segmentAudio,
} from "./dsp.js";

const LOW_CONF_THRESHOLD = 0.45;
const MEL_FREQS = getMelFrequencies();

let wasmMod = null;
let mediaRecorder = null;
let micChunks = [];

const wasmStatusEl = document.getElementById("wasmStatus");
const fileInputEl = document.getElementById("fileInput");
const dropZoneEl = document.getElementById("dropZone");
const micBtnEl = document.getElementById("micBtn");
const fileMetaEl = document.getElementById("fileMeta");
const audioPlayerEl = document.getElementById("audioPlayer");
const examplesListEl = document.getElementById("examplesList");
const taxonomyTableEl = document.getElementById("taxonomyTable");
const statusBannerEl = document.getElementById("statusBanner");
const speciesBarsEl = document.getElementById("speciesBars");
const genusBarsEl = document.getElementById("genusBars");
const telemetryBoxEl = document.getElementById("telemetryBox");
const canvasTitleEl = document.getElementById("canvasTitle");
const graphStatsEl = document.getElementById("graphStats");
const specCanvasEl = document.getElementById("specCanvas");

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const probs = new Float64Array(logits.length);
  let sum = 0.0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    probs[i] = e;
    sum += e;
  }
  if (sum <= 0.0 || !Number.isFinite(sum)) {
    probs.fill(1.0 / logits.length);
    return probs;
  }
  for (let i = 0; i < logits.length; i++) probs[i] /= sum;
  return probs;
}

function magmaColor(t) {
  const stops = [
    [0, 0, 4],
    [59, 15, 112],
    [140, 41, 129],
    [222, 73, 104],
    [254, 159, 109],
    [252, 253, 191],
  ];
  const clamped = Math.max(0.0, Math.min(1.0, t));
  const pos = clamped * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(pos));
  const frac = pos - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + frac * (b[0] - a[0])),
    Math.round(a[1] + frac * (b[1] - a[1])),
    Math.round(a[2] + frac * (b[2] - a[2])),
  ];
}

function drawGraphSpectrogram(graph) {
  const ctx = specCanvasEl.getContext("2d");
  const W = specCanvasEl.width;
  const H = specCanvasEl.height;
  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, W, H);

  const padL = 56;
  const padR = 16;
  const padT = 14;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const { melDb, nFrames } = graph;
  let dbMin = Infinity;
  let dbMax = -Infinity;
  for (let i = 0; i < melDb.length; i++) {
    if (melDb[i] < dbMin) dbMin = melDb[i];
    if (melDb[i] > dbMax) dbMax = melDb[i];
  }
  const dbSpan = Math.max(dbMax - dbMin, 1e-6);

  const off = document.createElement("canvas");
  off.width = nFrames;
  off.height = N_MELS;
  const offCtx = off.getContext("2d");
  const img = offCtx.createImageData(nFrames, N_MELS);
  for (let f = 0; f < N_MELS; f++) {
    const rowY = N_MELS - 1 - f; // origin="lower"
    for (let t = 0; t < nFrames; t++) {
      const norm = (melDb[f * nFrames + t] - dbMin) / dbSpan;
      const [r, g, b] = magmaColor(norm);
      const p = (rowY * nFrames + t) * 4;
      img.data[p] = r;
      img.data[p + 1] = g;
      img.data[p + 2] = b;
      img.data[p + 3] = 255;
    }
  }
  offCtx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, padL, padT, plotW, plotH);

  // Draw k=5 edges and event peak nodes.
  if (!graph.noPeaks && graph.numPeaks > 0) {
    const pxX = (nt) => padL + nt * plotW;
    const pxY = (nf) => padT + (1.0 - nf) * plotH;

    ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    for (let e = 0; e < graph.numEdges; e++) {
      const s = graph.edgeSrc[e];
      const d = graph.edgeDst[e];
      ctx.moveTo(pxX(graph.normTime[s]), pxY(graph.normFreq[s]));
      ctx.lineTo(pxX(graph.normTime[d]), pxY(graph.normFreq[d]));
    }
    ctx.stroke();

    for (let i = 0; i < graph.numPeaks; i++) {
      const cx = pxX(graph.normTime[i]);
      const cy = pxY(graph.normFreq[i]);
      ctx.beginPath();
      ctx.arc(cx, cy, 3.6, 0, 2 * Math.PI);
      ctx.fillStyle = "#ef4444";
      ctx.fill();
      ctx.lineWidth = 0.8;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }
  } else {
    ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
    ctx.fillRect(padL + plotW * 0.18, padT + plotH * 0.42, plotW * 0.64, 34);
    ctx.fillStyle = "#f8fafc";
    ctx.font = "13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("No acoustic event peaks above +15 dB floor", padL + plotW / 2, padT + plotH / 2 + 5);
  }

  // Axes & labels.
  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  ctx.fillStyle = "#cbd5e1";
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "center";
  const durSec = (nFrames * HOP_LENGTH) / SR;
  for (let i = 0; i <= 6; i++) {
    const frac = i / 6;
    const x = padL + frac * plotW;
    ctx.fillText((frac * durSec).toFixed(1) + "s", x, padT + plotH + 18);
  }

  ctx.textAlign = "right";
  const binTicks = [0, 10, 20, 31, 42, 53, 63];
  for (const b of binTicks) {
    const y = padT + (1.0 - b / (N_MELS - 1)) * plotH + 4;
    ctx.fillText(`${Math.round(MEL_FREQS[b])}`, padL - 6, y);
  }
  ctx.save();
  ctx.translate(14, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText("Hz (Mel 250-8000)", 0, 0);
  ctx.restore();
}

function runWasmChunk(graph) {
  const nNodes = Math.min(graph.x.length / 16, 90);
  const nEdges = graph.numEdges;

  const xPtr = wasmMod._bgnn_wasm_x_ptr();
  wasmMod.HEAPF32.set(graph.x.subarray(0, nNodes * 16), xPtr >> 2);

  if (nEdges > 0) {
    const srcPtr = wasmMod._bgnn_wasm_src_ptr();
    const dstPtr = wasmMod._bgnn_wasm_dst_ptr();
    const eattrPtr = wasmMod._bgnn_wasm_eattr_ptr();
    wasmMod.HEAPU16.set(graph.edgeSrc, srcPtr >> 1);
    wasmMod.HEAPU16.set(graph.edgeDst, dstPtr >> 1);
    wasmMod.HEAPF32.set(graph.edgeAttr, eattrPtr >> 2);
  }

  const melPtr = wasmMod._bgnn_wasm_mel_ptr();
  wasmMod.HEAPU8.set(graph.melMap, melPtr);

  const t0 = performance.now();
  const rc = wasmMod._bgnn_wasm_run(nNodes, nEdges);
  const wasmMs = performance.now() - t0;
  if (rc !== 0) throw new Error(`bgnn_wasm_run returned error code ${rc}`);

  const logitsPtr = wasmMod._bgnn_wasm_logits_ptr();
  const logits = new Float32Array(25);
  logits.set(wasmMod.HEAPF32.subarray(logitsPtr >> 2, (logitsPtr >> 2) + 25));
  return { logits, wasmMs };
}

function renderBars(container, items) {
  container.innerHTML = "";
  for (const { label, prob } of items) {
    const pct = (prob * 100.0).toFixed(1);
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-label"><span>${label}</span><strong>${pct}%</strong></div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(1, prob * 100)}%"></div></div>
    `;
    container.appendChild(row);
  }
}

async function classifyArrayBuffer(arrayBuffer, labelName) {
  if (!wasmMod) return;
  fileMetaEl.textContent = labelName;
  statusBannerEl.className = "status-banner info";
  statusBannerEl.innerHTML = `<h3>Processing...</h3><p>Running DSP + WASM C99 INT8 on <code>${labelName}</code></p>`;

  try {
    const tDsp0 = performance.now();
    const { samples, origDurationSec } = await decodeAndResampleMono22050(arrayBuffer);
    const seg = segmentAudio(samples, origDurationSec);
    const graphs = seg.chunks.map(chunkToHybrid2d);
    const dspMs = performance.now() - tDsp0;

    const meanLogits = new Float64Array(25);
    let wasmMsTotal = 0.0;
    for (const g of graphs) {
      const { logits, wasmMs } = runWasmChunk(g);
      wasmMsTotal += wasmMs;
      for (let i = 0; i < 25; i++) meanLogits[i] += logits[i] / graphs.length;
    }

    const probs = softmax(meanLogits);
    const order = Array.from({ length: 25 }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
    const topIdx = order[0];
    const topSp = TAXONOMY[topIdx];
    const topProb = probs[topIdx];

    renderBars(
      speciesBarsEl,
      order.slice(0, 5).map((i) => ({
        label: `<em>${TAXONOMY[i].scientific}</em> (${TAXONOMY[i].russian})`,
        prob: probs[i],
      })),
    );

    const genusSums = new Float64Array(GENERA.length);
    for (const sp of TAXONOMY) genusSums[sp.genusIdx] += probs[sp.idx];
    const genusOrder = Array.from({ length: GENERA.length }, (_, i) => i).sort(
      (a, b) => genusSums[b] - genusSums[a],
    );
    renderBars(
      genusBarsEl,
      genusOrder.map((gi) => ({
        label: `<strong>${GENERA[gi]}</strong> (${GENUS_RUSSIAN[GENERA[gi]]})`,
        prob: genusSums[gi],
      })),
    );

    const allNoPeaks = graphs.every((g) => g.noPeaks);
    const isSilent = seg.isSilent || allNoPeaks;
    const topChunk = graphs[seg.topChunkPos];
    const chunkStart = seg.chunkStartsSec[seg.topChunkPos].toFixed(1);

    let note = "";
    if (seg.padded) {
      note = `clip ${origDurationSec.toFixed(2)}s &lt; 3.0s (right zero-padded to 3.0s)`;
    } else if (graphs.length > 1) {
      note = `recording-level logit average over ${graphs.length} active 3s chunks (Rec Acc 90.35%)`;
    } else {
      note = `1 active 3s chunk analyzed (duration ${origDurationSec.toFixed(1)}s)`;
    }

    if (isSilent) {
      statusBannerEl.className = "status-banner warn";
      statusBannerEl.innerHTML = `
        <h3>Silence or Flat Background Detected (<code>no_peaks</code>)</h3>
        <p>No acoustic peaks stood &gt; 15 dB above noise floor after 250–8000 Hz filtering (${note}).</p>
      `;
    } else if (topProb < LOW_CONF_THRESHOLD) {
      statusBannerEl.className = "status-banner warn";
      statusBannerEl.innerHTML = `
        <h3>Low Confidence (${(topProb * 100).toFixed(1)}%) — Possible Out-of-Distribution Audio</h3>
        <p>Top candidate: <strong><em>${topSp.scientific}</em></strong> (${topSp.russian}) — ${note}.
        Confidence &lt; 45% suggests a species outside the 25-class set or heavy background noise.</p>
      `;
    } else {
      statusBannerEl.className = "status-banner ok";
      statusBannerEl.innerHTML = `
        <h3>Predicted: <em>${topSp.scientific}</em> (${topSp.russian}) — ${(topProb * 100).toFixed(1)}%</h3>
        <p>Genus: <strong>${topSp.genus}</strong> (${GENUS_RUSSIAN[topSp.genus]}, ${(genusSums[topSp.genusIdx] * 100).toFixed(1)}%) — ${note}.</p>
      `;
    }

    telemetryBoxEl.innerHTML = `
      <strong>Browser Timings (Native WASM C99 INT8, no server):</strong>
      DSP + Graph: <code>${dspMs.toFixed(2)} ms</code> |
      WASM C99 INT8: <code>${wasmMsTotal.toFixed(2)} ms</code> (${graphs.length}/${seg.totalWindows} chunks) |
      Shown chunk (@${chunkStart}s): <code>${topChunk.numPeaks}</code> peaks, <code>${topChunk.numEdges}</code> edges
    `;
    canvasTitleEl.textContent = `Top-energy 3s chunk (@${chunkStart}s) — Mel Spectrogram & k=5 Event Graph`;
    graphStatsEl.textContent = `${topChunk.numPeaks} nodes, ${topChunk.numEdges} edges`;
    drawGraphSpectrogram(topChunk);
  } catch (err) {
    statusBannerEl.className = "status-banner err";
    statusBannerEl.innerHTML = `<h3>Audio Decode Error</h3><p>${err.message}</p>`;
  }
}

function populateTaxonomyTable() {
  let html = "<table><thead><tr><th>Genus</th><th>Species (5 per genus)</th></tr></thead><tbody>";
  for (let gi = 0; gi < GENERA.length; gi++) {
    const members = TAXONOMY.filter((s) => s.genusIdx === gi)
      .map((s) => `<em>${s.scientific}</em> (${s.russian}${s.isRare ? " · rare" : ""})`)
      .join(", ");
    html += `<tr><td><strong>${GENERA[gi]}</strong><br><span class="muted">${GENUS_RUSSIAN[GENERA[gi]]}</span></td><td>${members}</td></tr>`;
  }
  html += "</tbody></table>";
  taxonomyTableEl.innerHTML = html;
}

async function loadExamples() {
  try {
    let basePath = "./examples";
    let res = await fetch(`${basePath}/examples_manifest.json`);
    if (!res.ok) {
      basePath = ".";
      res = await fetch("./examples_manifest.json");
    }
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const creditsLink = document.querySelector(".credits-note a");
    if (creditsLink) {
      creditsLink.href = `${basePath}/CREDITS.md`;
    }
    const items = await res.json();
    examplesListEl.innerHTML = "";
    for (const item of items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "example-btn";
      btn.innerHTML = `
        <div><strong><em>${item.species}</em></strong> (${item.russian_name})</div>
        <span>${item.duration_sec}s · ${item.xc_id} · ${item.license_name}</span>
      `;
      btn.addEventListener("click", async () => {
        const url = `${basePath}/${item.filename}`;
        audioPlayerEl.src = url;
        audioPlayerEl.hidden = false;
        const r = await fetch(url);
        const buf = await r.arrayBuffer();
        await classifyArrayBuffer(buf, item.filename);
      });
      examplesListEl.appendChild(btn);
    }
  } catch (_err) {
    examplesListEl.innerHTML = `<p class="muted small">Examples manifest not found.</p>`;
  }
}

function setupInputs() {
  const handleFile = async (file) => {
    if (!file) return;
    audioPlayerEl.src = URL.createObjectURL(file);
    audioPlayerEl.hidden = false;
    const buf = await file.arrayBuffer();
    await classifyArrayBuffer(buf, file.name);
  };

  fileInputEl.addEventListener("change", (e) => handleFile(e.target.files[0]));
  dropZoneEl.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZoneEl.classList.add("drag");
  });
  dropZoneEl.addEventListener("dragleave", () => dropZoneEl.classList.remove("drag"));
  dropZoneEl.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZoneEl.classList.remove("drag");
    handleFile(e.dataTransfer.files[0]);
  });

  micBtnEl.addEventListener("click", async () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      micBtnEl.textContent = "Record Microphone";
      micBtnEl.classList.remove("recording");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) micChunks.push(ev.data);
      };
      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(micChunks, { type: mediaRecorder.mimeType || "audio/webm" });
        audioPlayerEl.src = URL.createObjectURL(blob);
        audioPlayerEl.hidden = false;
        const buf = await blob.arrayBuffer();
        await classifyArrayBuffer(buf, "microphone_recording.webm");
      };
      mediaRecorder.start();
      micBtnEl.textContent = "Stop Recording";
      micBtnEl.classList.add("recording");
    } catch (err) {
      statusBannerEl.className = "status-banner err";
      statusBannerEl.innerHTML = `<h3>Microphone Error</h3><p>${err.message}</p>`;
    }
  });
}

async function init() {
  populateTaxonomyTable();
  setupInputs();
  await loadExamples();

  try {
    wasmMod = await window.createBgnnModule();
    const wsBytes = wasmMod._bgnn_wasm_workspace_bytes();
    const flashBytes = wasmMod._bgnn_wasm_flash_bytes();
    const logit0 = wasmMod._bgnn_wasm_self_test();
    const diff = Math.abs(logit0 - 0.8315016);
    if (wsBytes !== 113216 || diff >= 1e-6) {
      throw new Error(`WASM parity check failed (ws=${wsBytes}, diff=${diff})`);
    }
    wasmStatusEl.className = "badge ok";
    wasmStatusEl.textContent = `WASM C99 INT8 Parity OK (ws=${wsBytes} B, flash=${flashBytes} B, diff=${diff.toExponential(2)})`;
  } catch (err) {
    wasmStatusEl.className = "badge err";
    wasmStatusEl.textContent = `WASM Init Failed: ${err.message}`;
  }
}

init();
