// Pure-JS v4.1 DSP bridge mirroring src/data_pipeline.py, src/graph_builder.py, and hybrid2d.

export const SR = 22050;
export const MAX_AUDIO_SEC = 90.0;
export const CHUNK_LEN = 66150; // 3.0 s @ 22050 Hz
export const HOP_LEN = 44100;   // 2.0 s step (1.0 s overlap)
export const RMS_FRACTION = 0.20;
export const MAX_CHUNKS_PER_REC = 8;

export const N_MELS = 64;
export const N_FFT = 1024;
export const HOP_LENGTH = 512;
export const MEL_FMIN = 250.0;
export const MEL_FMAX = 8000.0;
export const NOISE_MARGIN_DB = 15.0;
export const MAX_PEAKS = 90;
export const KNN_K = 5;
export const BANDWIDTH_DROP_DB = 6.0;
export const DURATION_DROP_DB = 6.0;
export const SLOPE_HALF_WIN = 2;
export const SLOPE_FREQ_RADIUS = 3;
export const MEL_MAP_FRAMES = 64;

// 4th-order Butterworth 250-8000 Hz @ 22050 Hz SOS coefficients [b0, b1, b2, a0, a1, a2].
const BANDPASS_SOS = [
  [0.726948879908525, 0.0, -0.726948879908525, 1.0, -1.943196989496053, 0.94818343777045],
  [0.726948879908525, 0.0, -0.726948879908525, 1.0, 1.010431414702539, 0.558579145523689],
  [0.726948879908525, 0.0, -0.726948879908525, 1.0, -1.868853777906382, 0.873884848942987],
  [0.726948879908525, 0.0, -0.726948879908525, 1.0, 0.741524347615594, 0.169198178282753],
];

// Slaney mel scale helpers matching librosa (htk=false, norm="slaney").
function hzToMel(hz) {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp; // 15.0
  const logStep = Math.log(6.4) / 27.0;
  return hz >= minLogHz ? minLogMel + Math.log(hz / minLogHz) / logStep : hz / fSp;
}

function melToHz(mel) {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  return mel >= minLogMel ? minLogHz * Math.exp(logStep * (mel - minLogMel)) : fSp * mel;
}

export function getMelFrequencies() {
  const mMin = hzToMel(MEL_FMIN);
  const mMax = hzToMel(MEL_FMAX);
  const freqs = new Float32Array(N_MELS);
  for (let i = 0; i < N_MELS; i++) {
    const m = mMin + ((mMax - mMin) * i) / (N_MELS - 1);
    freqs[i] = melToHz(m);
  }
  return freqs;
}

const MEL_FREQS = getMelFrequencies();

const [HARM_2X_BINS, SUB_HALF_BINS] = (() => {
  const harm = new Int32Array(N_MELS).fill(-1);
  const sub = new Int32Array(N_MELS).fill(-1);
  for (let b = 0; b < N_MELS; b++) {
    const f = MEL_FREQS[b];
    if (f * 2.0 <= MEL_FMAX) {
      let best = 0;
      let bestDist = Infinity;
      for (let c = 0; c < N_MELS; c++) {
        const d = Math.abs(MEL_FREQS[c] - f * 2.0);
        if (d < bestDist) {
          bestDist = d;
          best = c;
        }
      }
      if (best !== b) harm[b] = best;
    }
    if (f * 0.5 >= MEL_FMIN) {
      let best = 0;
      let bestDist = Infinity;
      for (let c = 0; c < N_MELS; c++) {
        const d = Math.abs(MEL_FREQS[c] - f * 0.5);
        if (d < bestDist) {
          bestDist = d;
          best = c;
        }
      }
      if (best !== b) sub[b] = best;
    }
  }
  return [harm, sub];
})();

const NUM_BINS = N_FFT / 2 + 1; // 513

const MEL_BASIS = (() => {
  const mMin = hzToMel(MEL_FMIN);
  const mMax = hzToMel(MEL_FMAX);
  const melPoints = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    melPoints[i] = melToHz(mMin + ((mMax - mMin) * i) / (N_MELS + 1));
  }
  const fftFreqs = new Float64Array(NUM_BINS);
  for (let k = 0; k < NUM_BINS; k++) {
    fftFreqs[k] = (k * SR) / N_FFT;
  }

  const basis = new Float32Array(N_MELS * NUM_BINS);
  for (let m = 0; m < N_MELS; m++) {
    const fLeft = melPoints[m];
    const fCenter = melPoints[m + 1];
    const fRight = melPoints[m + 2];
    const enorm = 2.0 / (fRight - fLeft);
    const dLow = fCenter - fLeft;
    const dHigh = fRight - fCenter;
    for (let k = 0; k < NUM_BINS; k++) {
      const f = fftFreqs[k];
      const lower = (f - fLeft) / dLow;
      const upper = (fRight - f) / dHigh;
      const w = Math.max(0.0, Math.min(lower, upper)) * enorm;
      basis[m * NUM_BINS + k] = w;
    }
  }
  return basis;
})();

const HANN_WIN = (() => {
  const w = new Float32Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    w[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / N_FFT));
  }
  return w;
})();

// Precomputed bit-reversal and twiddle tables for Radix-2 N_FFT = 1024.
const BIT_REV = (() => {
  const rev = new Uint16Array(N_FFT);
  const bits = 10;
  for (let i = 0; i < N_FFT; i++) {
    let x = i;
    let y = 0;
    for (let b = 0; b < bits; b++) {
      y = (y << 1) | (x & 1);
      x >>= 1;
    }
    rev[i] = y;
  }
  return rev;
})();

const TWIDDLE_COS = new Float64Array(N_FFT / 2);
const TWIDDLE_SIN = new Float64Array(N_FFT / 2);
for (let k = 0; k < N_FFT / 2; k++) {
  const angle = (-2.0 * Math.PI * k) / N_FFT;
  TWIDDLE_COS[k] = Math.cos(angle);
  TWIDDLE_SIN[k] = Math.sin(angle);
}

const _fftRe = new Float64Array(N_FFT);
const _fftIm = new Float64Array(N_FFT);

function fftPowerSpectrum(frame) {
  for (let i = 0; i < N_FFT; i++) {
    _fftRe[BIT_REV[i]] = frame[i] * HANN_WIN[i];
    _fftIm[BIT_REV[i]] = 0.0;
  }
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const half = size >> 1;
    const step = N_FFT / size;
    for (let start = 0; start < N_FFT; start += size) {
      for (let k = 0; k < half; k++) {
        const twIdx = k * step;
        const wr = TWIDDLE_COS[twIdx];
        const wi = TWIDDLE_SIN[twIdx];
        const idxEven = start + k;
        const idxOdd = idxEven + half;
        const tr = wr * _fftRe[idxOdd] - wi * _fftIm[idxOdd];
        const ti = wr * _fftIm[idxOdd] + wi * _fftRe[idxOdd];
        _fftRe[idxOdd] = _fftRe[idxEven] - tr;
        _fftIm[idxOdd] = _fftIm[idxEven] - ti;
        _fftRe[idxEven] += tr;
        _fftIm[idxEven] += ti;
      }
    }
  }
  const power = new Float32Array(NUM_BINS);
  for (let k = 0; k < NUM_BINS; k++) {
    const re = _fftRe[k];
    const im = _fftIm[k];
    power[k] = re * re + im * im;
  }
  return power;
}

export async function decodeAndResampleMono22050(arrayBuffer) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
  } finally {
    await ctx.close();
  }
  const origDurationSec = decoded.duration;
  const usedSec = Math.min(origDurationSec, MAX_AUDIO_SEC);
  const targetLen = Math.max(1, Math.round(usedSec * SR));
  const offline = new OfflineAudioContext(1, targetLen, SR);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0, 0, usedSec);
  const rendered = await offline.startRendering();
  return {
    samples: new Float32Array(rendered.getChannelData(0)),
    origDurationSec,
  };
}

export function sosfiltBandpass(input) {
  const n = input.length;
  const work = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = input[i];
    work[i] = Number.isFinite(v) ? v : 0.0;
  }
  for (const [b0, b1, b2, _a0, a1, a2] of BANDPASS_SOS) {
    let z0 = 0.0;
    let z1 = 0.0;
    for (let i = 0; i < n; i++) {
      const x = work[i];
      const w = b0 * x + z0;
      z0 = b1 * x - a1 * w + z1;
      z1 = b2 * x - a2 * w;
      work[i] = w;
    }
  }
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = work[i];
  return out;
}

function computeRms(arr) {
  let sum = 0.0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    sum += v * v;
  }
  return Math.sqrt(sum / Math.max(arr.length, 1));
}

export function segmentAudio(rawSamples, origDurationSec) {
  // Strict DSP invariant: apply 250-8000 Hz Butterworth bandpass BEFORE chunking & RMS.
  const y = sosfiltBandpass(rawSamples);

  if (y.length < CHUNK_LEN) {
    const padded = new Float32Array(CHUNK_LEN);
    padded.set(y);
    const rmsVal = computeRms(padded);
    return {
      chunks: [padded],
      chunkRms: [rmsVal],
      chunkStartsSec: [0.0],
      topChunkPos: 0,
      origDurationSec,
      padded: true,
      isSilent: rmsVal <= 1e-9,
      totalWindows: 1,
    };
  }

  const starts = [];
  for (let i = 0; i <= y.length - CHUNK_LEN; i += HOP_LEN) {
    starts.push(i);
  }
  const rawChunks = starts.map((s) => y.subarray(s, s + CHUNK_LEN));
  const rms = rawChunks.map(computeRms);
  const rmsMax = Math.max(...rms);

  if (rmsMax <= 1e-9) {
    return {
      chunks: [rawChunks[0]],
      chunkRms: [0.0],
      chunkStartsSec: [0.0],
      topChunkPos: 0,
      origDurationSec,
      padded: false,
      isSilent: true,
      totalWindows: rawChunks.length,
    };
  }

  const threshold = RMS_FRACTION * rmsMax;
  let candidates = [];
  for (let idx = 0; idx < rawChunks.length; idx++) {
    if (rms[idx] >= threshold && rms[idx] > 0.0) {
      candidates.push({ idx, chunk: rawChunks[idx], rms: rms[idx] });
    }
  }
  if (candidates.length === 0) {
    return {
      chunks: [rawChunks[0]],
      chunkRms: [0.0],
      chunkStartsSec: [0.0],
      topChunkPos: 0,
      origDurationSec,
      padded: false,
      isSilent: true,
      totalWindows: rawChunks.length,
    };
  }

  if (candidates.length > MAX_CHUNKS_PER_REC) {
    candidates.sort((a, b) => b.rms - a.rms);
    candidates = candidates.slice(0, MAX_CHUNKS_PER_REC);
    candidates.sort((a, b) => a.idx - b.idx);
  }

  let topChunkPos = 0;
  for (let i = 1; i < candidates.length; i++) {
    if (candidates[i].rms > candidates[topChunkPos].rms) topChunkPos = i;
  }

  return {
    chunks: candidates.map((c) => c.chunk),
    chunkRms: candidates.map((c) => c.rms),
    chunkStartsSec: candidates.map((c) => starts[c.idx] / SR),
    topChunkPos,
    origDurationSec,
    padded: false,
    isSilent: false,
    totalWindows: rawChunks.length,
  };
}

function percentileSorted(sortedArr, pct) {
  const n = sortedArr.length;
  if (n === 0) return 0.0;
  const pos = (pct / 100.0) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sortedArr[lo] + frac * (sortedArr[hi] - sortedArr[lo]);
}

function computeMelDb(chunk) {
  const pad = N_FFT / 2;
  const padded = new Float32Array(chunk.length + 2 * pad);
  padded.set(chunk, pad);

  const nFrames = 1 + Math.floor((padded.length - N_FFT) / HOP_LENGTH);
  const melPower = new Float32Array(N_MELS * nFrames);
  let maxPower = 0.0;

  for (let t = 0; t < nFrames; t++) {
    const start = t * HOP_LENGTH;
    const pwr = fftPowerSpectrum(padded.subarray(start, start + N_FFT));
    for (let m = 0; m < N_MELS; m++) {
      const basisRow = m * NUM_BINS;
      let acc = 0.0;
      for (let k = 0; k < NUM_BINS; k++) {
        acc += MEL_BASIS[basisRow + k] * pwr[k];
      }
      melPower[m * nFrames + t] = acc;
      if (acc > maxPower) maxPower = acc;
    }
  }

  const amin = 1e-10;
  const refLog = 10.0 * Math.log10(Math.max(maxPower, amin));
  const melDb = new Float32Array(N_MELS * nFrames);
  let dbMax = -Infinity;
  for (let i = 0; i < melPower.length; i++) {
    const val = 10.0 * Math.log10(Math.max(melPower[i], amin)) - refLog;
    melDb[i] = val;
    if (val > dbMax) dbMax = val;
  }
  const floorDb = dbMax - 80.0;
  for (let i = 0; i < melDb.length; i++) {
    if (melDb[i] < floorDb) melDb[i] = floorDb;
  }
  return { melDb, nFrames };
}

function localBandwidth(melDb, nFrames, fIdx, tIdx) {
  const cutoff = melDb[fIdx * nFrames + tIdx] - BANDWIDTH_DROP_DB;
  let low = fIdx;
  while (low > 0 && melDb[(low - 1) * nFrames + tIdx] >= cutoff) low--;
  let high = fIdx;
  while (high < N_MELS - 1 && melDb[(high + 1) * nFrames + tIdx] >= cutoff) high++;
  return (high - low + 1) / N_MELS;
}

function localDuration(melDb, nFrames, fIdx, tIdx) {
  const rowBase = fIdx * nFrames;
  const cutoff = melDb[rowBase + tIdx] - DURATION_DROP_DB;
  let left = tIdx;
  while (left > 0 && melDb[rowBase + left - 1] >= cutoff) left--;
  let right = tIdx;
  while (right < nFrames - 1 && melDb[rowBase + right + 1] >= cutoff) right++;
  return (right - left + 1) / Math.max(nFrames, 1);
}

function localSlope(melDb, nFrames, fIdx, tIdx) {
  const t0 = Math.max(0, tIdx - SLOPE_HALF_WIN);
  const t1 = Math.min(nFrames - 1, tIdx + SLOPE_HALF_WIN);
  const count = t1 - t0 + 1;
  if (count < 2) return 0.0;

  const f0 = Math.max(0, fIdx - SLOPE_FREQ_RADIUS);
  const f1 = Math.min(N_MELS, fIdx + SLOPE_FREQ_RADIUS + 1);
  const ridge = new Float32Array(count);
  let tMean = 0.0;
  let rMean = 0.0;

  for (let k = 0; k < count; k++) {
    const t = t0 + k;
    let bestF = f0;
    let bestV = melDb[f0 * nFrames + t];
    for (let f = f0 + 1; f < f1; f++) {
      const v = melDb[f * nFrames + t];
      if (v > bestV) {
        bestV = v;
        bestF = f;
      }
    }
    ridge[k] = bestF;
    tMean += t;
    rMean += bestF;
  }
  tMean /= count;
  rMean /= count;

  let num = 0.0;
  let denom = 0.0;
  for (let k = 0; k < count; k++) {
    const dt = t0 + k - tMean;
    num += dt * (ridge[k] - rMean);
    denom += dt * dt;
  }
  if (denom <= 1e-8) return 0.0;
  const slope = num / denom / Math.max(SLOPE_FREQ_RADIUS, 1);
  return Math.max(-1.0, Math.min(1.0, slope));
}

function computeMelMapUint8(melDb, excess, nFrames, dbMax) {
  const melMap = new Uint8Array(2 * N_MELS * MEL_MAP_FRAMES);
  if (nFrames === 0) return melMap;

  const edges = new Int32Array(MEL_MAP_FRAMES + 1);
  for (let j = 0; j <= MEL_MAP_FRAMES; j++) {
    edges[j] = Math.floor((j * nFrames) / MEL_MAP_FRAMES);
  }

  for (let m = 0; m < N_MELS; m++) {
    const rowBase = m * nFrames;
    for (let j = 0; j < MEL_MAP_FRAMES; j++) {
      const s = Math.min(edges[j], nFrames - 1);
      const e = Math.max(s + 1, Math.min(edges[j + 1], nFrames));
      let exMax = 0.0;
      let relSum = 0.0;
      for (let t = s; t < e; t++) {
        const exNorm = Math.max(0.0, Math.min(1.0, excess[rowBase + t] / 60.0));
        if (exNorm > exMax) exMax = exNorm;
        const rel = Math.max(0.0, Math.min(1.0, (melDb[rowBase + t] - dbMax + 70.0) / 70.0));
        relSum += rel;
      }
      const relMean = relSum / (e - s);
      melMap[m * MEL_MAP_FRAMES + j] = Math.max(0, Math.min(255, Math.round(exMax * 255.0)));
      melMap[(N_MELS + m) * MEL_MAP_FRAMES + j] = Math.max(
        0,
        Math.min(255, Math.round(relMean * 255.0)),
      );
    }
  }
  return melMap;
}

export function chunkToHybrid2d(chunk) {
  const { melDb, nFrames } = computeMelDb(chunk);
  const excess = new Float32Array(N_MELS * nFrames);

  let dbMin = Infinity;
  let dbMax = -Infinity;
  const rowScratch = new Float32Array(nFrames);
  for (let m = 0; m < N_MELS; m++) {
    const base = m * nFrames;
    for (let t = 0; t < nFrames; t++) {
      const v = melDb[base + t];
      rowScratch[t] = v;
      if (v < dbMin) dbMin = v;
      if (v > dbMax) dbMax = v;
    }
    rowScratch.sort();
    const floor = percentileSorted(rowScratch, 20.0);
    for (let t = 0; t < nFrames; t++) {
      excess[base + t] = melDb[base + t] - floor;
    }
  }

  let peaks = [];
  for (let f = 0; f < N_MELS; f++) {
    for (let t = 0; t < nFrames; t++) {
      const val = excess[f * nFrames + t];
      if (val <= NOISE_MARGIN_DB) continue;
      let isMax = true;
      for (let df = -2; df <= 2 && isMax; df++) {
        const nf = f + df;
        if (nf < 0 || nf >= N_MELS) continue;
        for (let dt = -2; dt <= 2; dt++) {
          const nt = t + dt;
          if (nt < 0 || nt >= nFrames) continue;
          if (excess[nf * nFrames + nt] > val) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) peaks.push({ f, t, ex: val });
    }
  }

  if (peaks.length > MAX_PEAKS) {
    peaks.sort((a, b) => b.ex - a.ex);
    peaks = peaks.slice(0, MAX_PEAKS);
  }
  peaks.sort((a, b) => (a.t !== b.t ? a.t - b.t : a.f - b.f));

  const melMap = computeMelMapUint8(melDb, excess, nFrames, dbMax);
  const nPeaks = peaks.length;

  if (nPeaks === 0) {
    return {
      x: new Float32Array(16),
      edgeSrc: new Uint16Array(0),
      edgeDst: new Uint16Array(0),
      edgeAttr: new Float32Array(0),
      melMap,
      melDb,
      nFrames,
      normTime: new Float32Array(0),
      normFreq: new Float32Array(0),
      numPeaks: 0,
      numEdges: 0,
      noPeaks: true,
    };
  }

  const normTime = new Float32Array(nPeaks);
  const normFreq = new Float32Array(nPeaks);
  const dbSpan = Math.max(dbMax - dbMin, 1e-6);
  const tDenom = Math.max(nFrames - 1, 1);

  let tSum = 0.0;
  for (let i = 0; i < nPeaks; i++) {
    normTime[i] = peaks[i].t / tDenom;
    normFreq[i] = peaks[i].f / N_MELS;
    tSum += normTime[i];
  }
  const tMean = tSum / nPeaks;

  const x = new Float32Array(nPeaks * 16);
  for (let i = 0; i < nPeaks; i++) {
    const { f, t, ex } = peaks[i];
    const row = i * 16;
    const normAmp = Math.max(0.0, Math.min(1.0, (melDb[f * nFrames + t] - dbMin) / dbSpan));

    const fLo = Math.max(0, f - 2);
    const fHi = Math.min(N_MELS - 1, f + 2);
    const specSharp = Math.max(
      0.0,
      Math.min(
        1.0,
        (melDb[f * nFrames + t] - 0.5 * (melDb[fLo * nFrames + t] + melDb[fHi * nFrames + t])) /
          30.0,
      ),
    );
    const specAsym = Math.max(
      -1.0,
      Math.min(1.0, (melDb[fHi * nFrames + t] - melDb[fLo * nFrames + t]) / 30.0),
    );

    const tLo = Math.max(0, t - 2);
    const tHi = Math.min(nFrames - 1, t + 2);
    const tempAsym = Math.max(
      -1.0,
      Math.min(1.0, (melDb[f * nFrames + tHi] - melDb[f * nFrames + tLo]) / 30.0),
    );

    const denomEx = Math.max(ex, 1.0);
    const b2 = HARM_2X_BINS[f];
    const bh = SUB_HALF_BINS[f];
    const harm2x = b2 >= 0 ? Math.max(0.0, Math.min(1.0, excess[b2 * nFrames + t] / denomEx)) : 0.0;
    const subHalf = bh >= 0 ? Math.max(0.0, Math.min(1.0, excess[bh * nFrames + t] / denomEx)) : 0.0;

    x[row + 0] = normTime[i] - tMean;
    x[row + 1] = normFreq[i];
    x[row + 2] = normAmp;
    x[row + 3] = localBandwidth(melDb, nFrames, f, t);
    x[row + 4] = localDuration(melDb, nFrames, f, t);
    x[row + 5] = localSlope(melDb, nFrames, f, t);
    x[row + 6] = Math.max(0.0, Math.min(1.0, ex / 60.0));
    x[row + 7] = specSharp;
    x[row + 8] = specAsym;
    x[row + 9] = tempAsym;
    x[row + 10] = harm2x;
    x[row + 11] = subHalf;

    if (i > 0) {
      x[row + 12] = Math.max(0.0, Math.min(1.0, normTime[i] - normTime[i - 1]));
      x[row + 14] = Math.max(-1.0, Math.min(1.0, normFreq[i] - normFreq[i - 1]));
    }
    if (i + 1 < nPeaks) {
      x[row + 13] = Math.max(0.0, Math.min(1.0, normTime[i + 1] - normTime[i]));
      x[row + 15] = Math.max(-1.0, Math.min(1.0, normFreq[i + 1] - normFreq[i]));
    }
  }

  // Directed k=5 nearest-neighbor edges in uncentered (normTime, normFreq).
  const kEff = Math.min(KNN_K, nPeaks - 1);
  const numEdges = nPeaks <= 1 ? 0 : nPeaks * kEff;
  const edgeSrc = new Uint16Array(numEdges);
  const edgeDst = new Uint16Array(numEdges);
  const edgeAttr = new Float32Array(numEdges * 3);

  if (kEff > 0) {
    let e = 0;
    for (let i = 0; i < nPeaks; i++) {
      const cands = [];
      for (let j = 0; j < nPeaks; j++) {
        if (i === j) continue;
        const dt = normTime[j] - normTime[i];
        const df = normFreq[j] - normFreq[i];
        const dist = Math.hypot(dt, df);
        cands.push({ j, dt, df, dist });
      }
      cands.sort((a, b) => a.dist - b.dist);
      for (let k = 0; k < kEff; k++) {
        const c = cands[k];
        edgeSrc[e] = i;
        edgeDst[e] = c.j;
        edgeAttr[e * 3 + 0] = c.dt;
        edgeAttr[e * 3 + 1] = c.df;
        edgeAttr[e * 3 + 2] = c.dist;
        e++;
      }
    }
  }

  return {
    x,
    edgeSrc,
    edgeDst,
    edgeAttr,
    melMap,
    melDb,
    nFrames,
    normTime,
    normFreq,
    numPeaks: nPeaks,
    numEdges,
    noPeaks: false,
  };
}
