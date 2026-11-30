/**
 * dsp.js — Pure JavaScript FFT / IFFT / Griffin-Lim / Color-Unmixing / WAV Engine
 * Zero external dependencies. Works in both browsers and Node.js.
 */

(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.Img2AudioDSP = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // -------------------------------------------------------------------------
  // Musical Note Parsing (English + Spanish/Latin + MIDI)
  // -------------------------------------------------------------------------
  const NOTE_OFFSETS = {
    c: 0, d: 2, e: 4, f: 5, g: 7, a: 9, b: 11,
    do: 0, re: 2, mi: 4, fa: 5, sol: 7, la: 9, si: 11,
  };
  const NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const NOTE_RE = /^\s*(do|re|mi|fa|sol|la|si|[a-g])\s*(#|♯|b|♭)?\s*(-?\d+)\s*$/i;

  function parseFreqOrNote(spec, scale) {
    const s = String(spec).trim();
    if (s.toLowerCase().endsWith("hz")) {
      return parseFloat(s.slice(0, -2).trim());
    }
    const m = NOTE_RE.exec(s);
    if (m) {
      let semi = NOTE_OFFSETS[m[1].toLowerCase()];
      const acc = m[2] || "";
      const oct = parseInt(m[3], 10);
      if (acc === "#" || acc === "♯") semi += 1;
      else if (acc === "b" || acc === "♭") semi -= 1;
      const midi = (oct + 1) * 12 + semi;
      return 440.0 * Math.pow(2.0, (midi - 69.0) / 12.0);
    }
    const v = parseFloat(s);
    if (Number.isNaN(v)) throw new Error(`Invalid frequency or note: "${spec}"`);
    if (scale === "notes") {
      return 440.0 * Math.pow(2.0, (v - 69.0) / 12.0);
    }
    return v;
  }

  function freqToMidi(f) {
    return 69.0 + 12.0 * Math.log2(Math.max(f, 1e-6) / 440.0);
  }

  function midiToNoteName(midi) {
    const m = Math.round(midi);
    const oct = Math.floor(m / 12) - 1;
    const pc = ((m % 12) + 12) % 12;
    return `${NOTE_NAMES_SHARP[pc]}${oct}`;
  }

  // -------------------------------------------------------------------------
  // Magma Colormap LUT (256 RGB entries)
  // -------------------------------------------------------------------------
  const MAGMA_STOPS = [
    [0.00, [0, 0, 4]],
    [0.14, [28, 16, 68]],
    [0.28, [79, 18, 123]],
    [0.42, [129, 37, 129]],
    [0.56, [181, 54, 122]],
    [0.70, [229, 89, 100]],
    [0.84, [251, 135, 97]],
    [0.93, [254, 194, 135]],
    [1.00, [252, 253, 191]],
  ];

  const MAGMA_LUT = new Uint8Array(256 * 3);
  (function buildMagma() {
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let s0 = MAGMA_STOPS[0];
      let s1 = MAGMA_STOPS[MAGMA_STOPS.length - 1];
      for (let j = 0; j < MAGMA_STOPS.length - 1; j++) {
        if (t >= MAGMA_STOPS[j][0] && t <= MAGMA_STOPS[j + 1][0]) {
          s0 = MAGMA_STOPS[j];
          s1 = MAGMA_STOPS[j + 1];
          break;
        }
      }
      const u = (t - s0[0]) / Math.max(s1[0] - s0[0], 1e-9);
      MAGMA_LUT[i * 3 + 0] = Math.round(s0[1][0] + u * (s1[1][0] - s0[1][0]));
      MAGMA_LUT[i * 3 + 1] = Math.round(s0[1][1] + u * (s1[1][1] - s0[1][1]));
      MAGMA_LUT[i * 3 + 2] = Math.round(s0[1][2] + u * (s1[1][2] - s0[1][2]));
    }
  })();

  // -------------------------------------------------------------------------
  // Named Colors & Multi-Channel Unmixing
  // -------------------------------------------------------------------------
  const NAMED_COLORS = {
    red: [1, 0, 0],
    green: [0, 0.8, 0],
    lime: [0, 1, 0],
    blue: [0, 0, 1],
    yellow: [1, 1, 0],
    cyan: [0, 1, 1],
    magenta: [1, 0, 1],
    orange: [1, 0.5, 0],
    purple: [0.6, 0, 0.8],
    violet: [0.55, 0, 1],
    pink: [1, 0.35, 0.7],
    teal: [0, 0.55, 0.55],
    black: [0, 0, 0],
    white: [1, 1, 1],
  };

  function parseHexColor(str) {
    const m = /^#?([0-9a-f]{6})$/i.exec(String(str).trim());
    if (!m) return null;
    const h = m[1];
    return [
      parseInt(h.slice(0, 2), 16) / 255,
      parseInt(h.slice(2, 4), 16) / 255,
      parseInt(h.slice(4, 6), 16) / 255,
    ];
  }

  function parseChannelSpec(token) {
    const t = String(token).trim().toLowerCase();
    if (["luma", "gray", "grey", "ink", "intensity"].includes(t)) return { label: t, kind: "luma", rgb: null };
    if (t === "alpha" || t === "a") return { label: "alpha", kind: "alpha", rgb: null };
    if (t === "inv_alpha" || t === "1-alpha") return { label: "inv_alpha", kind: "inv_alpha", rgb: null };
    if (t === "r") return { label: "r", kind: "raw_r", rgb: null };
    if (t === "g") return { label: "g", kind: "raw_g", rgb: null };
    if (t === "b") return { label: "b", kind: "raw_b", rgb: null };
    if (NAMED_COLORS[t]) return { label: t, kind: "color", rgb: NAMED_COLORS[t] };
    const hex = parseHexColor(t);
    if (hex) return { label: t.startsWith("#") ? t : `#${t}`, kind: "color", rgb: hex };
    throw new Error(`Unknown channel selector "${token}"`);
  }

  function detectBackground(rgbaU8, width, height, polarity, bgSpec) {
    const nPx = width * height;
    if (bgSpec && bgSpec !== "auto") {
      const rgb = NAMED_COLORS[bgSpec.toLowerCase()] || parseHexColor(bgSpec);
      if (!rgb) throw new Error(`Invalid background color "${bgSpec}"`);
      const luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
      const isDark = polarity === "dark" || (polarity === "auto" && luma >= 0.5);
      return { bg: rgb, isDark };
    }

    let opaqueCount = 0;
    const lumas = [];
    const step = Math.max(1, Math.floor(nPx / 8000));
    for (let i = 0; i < nPx; i += step) {
      const a = rgbaU8[i * 4 + 3] / 255;
      if (a > 0.5) {
        opaqueCount++;
        const r = rgbaU8[i * 4 + 0] / 255;
        const g = rgbaU8[i * 4 + 1] / 255;
        const b = rgbaU8[i * 4 + 2] / 255;
        lumas.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
      }
    }
    const sampledTotal = Math.ceil(nPx / step);
    const opaqueFrac = opaqueCount / Math.max(sampledTotal, 1);

    if (opaqueFrac < 0.85) {
      if (polarity === "dark") return { bg: [1, 1, 1], isDark: true };
      if (polarity === "light") return { bg: [0, 0, 0], isDark: false };
      if (lumas.length > 0) {
        lumas.sort((a, b) => a - b);
        const med = lumas[Math.floor(lumas.length / 2)];
        if (med < 0.25) return { bg: [1, 1, 1], isDark: true };
      }
      // Colored strokes on transparent canvas: white bg works cleanly for dark/saturated inks
      return { bg: [1, 1, 1], isDark: true };
    }

    if (polarity === "dark") return { bg: [1, 1, 1], isDark: true };
    if (polarity === "light") return { bg: [0, 0, 0], isDark: false };

    lumas.sort((a, b) => a - b);
    const med = lumas.length ? lumas[Math.floor(lumas.length / 2)] : 1.0;
    return med >= 0.5 ? { bg: [1, 1, 1], isDark: true } : { bg: [0, 0, 0], isDark: false };
  }

  function solveSmallSym(G, rhs, k) {
    // Gaussian elimination with partial pivoting for k <= 3
    const A = [];
    for (let i = 0; i < k; i++) {
      const row = new Float64Array(k + 1);
      for (let j = 0; j < k; j++) row[j] = G[i * k + j];
      row[k] = rhs[i];
      A.push(row);
    }
    for (let col = 0; col < k; col++) {
      let piv = col;
      for (let r = col + 1; r < k; r++) {
        if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
      }
      if (piv !== col) {
        const tmp = A[col];
        A[col] = A[piv];
        A[piv] = tmp;
      }
      const diag = A[col][col];
      if (Math.abs(diag) < 1e-12) return null;
      for (let r = col + 1; r < k; r++) {
        const f = A[r][col] / diag;
        for (let c = col; c <= k; c++) A[r][c] -= f * A[col][c];
      }
    }
    const x = new Float64Array(k);
    for (let i = k - 1; i >= 0; i--) {
      let s = A[i][k];
      for (let j = i + 1; j < k; j++) s -= A[i][j] * x[j];
      x[i] = s / A[i][i];
    }
    return x;
  }

  function invertSmallGram(V) {
    // V: array of M <= 3 vectors in R^3; returns M x M inverse of (V V^T + eps I) or null if singular
    const M = V.length;
    const G = new Float64Array(M * M);
    for (let i = 0; i < M; i++) {
      for (let j = 0; j < M; j++) {
        G[i * M + j] = V[i][0] * V[j][0] + V[i][1] * V[j][1] + V[i][2] * V[j][2] + (i === j ? 1e-9 : 0);
      }
    }
    // Check determinant / conditioning
    const inv = new Float64Array(M * M);
    for (let col = 0; col < M; col++) {
      const e = new Float64Array(M);
      e[col] = 1.0;
      const sol = solveSmallSym(G, e, M);
      if (!sol) return null;
      for (let r = 0; r < M; r++) inv[r * M + col] = sol[r];
    }
    // Verify well-conditioned
    let maxInv = 0;
    for (let i = 0; i < inv.length; i++) maxInv = Math.max(maxInv, Math.abs(inv[i]));
    if (maxInv > 500) return null;
    return inv;
  }

  function extractChannelMaps(rgbaU8, width, height, channelSpecs, opts = {}) {
    const polarity = opts.polarity || "auto";
    const bgSpec = opts.bg || "auto";
    const colorMode = opts.colorMode || "unmix";
    const colorSharpness = opts.colorSharpness != null ? opts.colorSharpness : 4.0;

    const { bg, isDark } = detectBackground(rgbaU8, width, height, polarity, bgSpec);
    const nPx = width * height;
    const parsed = channelSpecs.map(parseChannelSpec);
    const maps = parsed.map(() => new Float32Array(nPx));
    const labels = parsed.map((p) => p.label);

    // Pre-composite RGB over detected background
    const comp = new Float32Array(nPx * 3);
    for (let i = 0; i < nPx; i++) {
      const a = rgbaU8[i * 4 + 3] / 255;
      const ia = 1 - a;
      comp[i * 3 + 0] = (rgbaU8[i * 4 + 0] / 255) * a + bg[0] * ia;
      comp[i * 3 + 1] = (rgbaU8[i * 4 + 1] / 255) * a + bg[1] * ia;
      comp[i * 3 + 2] = (rgbaU8[i * 4 + 2] / 255) * a + bg[2] * ia;
    }

    const colorIndices = [];
    for (let c = 0; c < parsed.length; c++) {
      const kind = parsed[c].kind;
      const out = maps[c];
      if (kind === "luma") {
        for (let i = 0; i < nPx; i++) {
          const l = 0.2126 * comp[i * 3] + 0.7152 * comp[i * 3 + 1] + 0.0722 * comp[i * 3 + 2];
          out[i] = Math.max(0, Math.min(1, isDark ? 1 - l : l));
        }
      } else if (kind === "alpha") {
        for (let i = 0; i < nPx; i++) out[i] = rgbaU8[i * 4 + 3] / 255;
      } else if (kind === "inv_alpha") {
        for (let i = 0; i < nPx; i++) out[i] = 1 - rgbaU8[i * 4 + 3] / 255;
      } else if (kind === "raw_r" || kind === "raw_g" || kind === "raw_b") {
        const off = kind === "raw_r" ? 0 : kind === "raw_g" ? 1 : 2;
        for (let i = 0; i < nPx; i++) {
          const v = comp[i * 3 + off];
          out[i] = Math.max(0, Math.min(1, isDark ? 1 - v : v));
        }
      } else if (kind === "color") {
        colorIndices.push(c);
      }
    }

    if (colorIndices.length > 0) {
      if (colorMode === "raw") {
        for (const c of colorIndices) {
          const t = parsed[c].rgb;
          const sum = t[0] + t[1] + t[2] + 1e-12;
          const wr = t[0] / sum, wg = t[1] / sum, wb = t[2] / sum;
          const out = maps[c];
          for (let i = 0; i < nPx; i++) {
            const v = comp[i * 3] * wr + comp[i * 3 + 1] * wg + comp[i * 3 + 2] * wb;
            out[i] = Math.max(0, Math.min(1, isDark ? 1 - v : v));
          }
        }
      } else {
        const M = colorIndices.length;
        const V = colorIndices.map((c) => [
          parsed[c].rgb[0] - bg[0],
          parsed[c].rgb[1] - bg[1],
          parsed[c].rgb[2] - bg[2],
        ]);
        const Ginv = M <= 3 ? invertSmallGram(V) : null;

        if (Ginv) {
          // Precompute subset inverses for active-set NNLS (at most 7 subsets for M <= 3!)
          const subsets = [];
          for (let mask = 1; mask < (1 << M); mask++) {
            const idx = [];
            for (let j = 0; j < M; j++) if ((mask >> j) & 1) idx.push(j);
            const Vs = idx.map((j) => V[j]);
            const invS = invertSmallGram(Vs);
            if (invS) subsets.push({ idx, Vs, invS });
          }

          const rhs = new Float64Array(M);
          const w = new Float64Array(M);
          for (let i = 0; i < nPx; i++) {
            const dr = comp[i * 3 + 0] - bg[0];
            const dg = comp[i * 3 + 1] - bg[1];
            const db = comp[i * 3 + 2] - bg[2];
            const d2 = dr * dr + dg * dg + db * db;
            if (d2 < 1e-7) continue;

            for (let j = 0; j < M; j++) {
              rhs[j] = dr * V[j][0] + dg * V[j][1] + db * V[j][2];
            }
            let allPos = true;
            for (let j = 0; j < M; j++) {
              let s = 0;
              for (let k = 0; k < M; k++) s += Ginv[j * M + k] * rhs[k];
              w[j] = s;
              if (s < 0) allPos = false;
            }

            if (!allPos) {
              let bestErr = d2;
              w.fill(0);
              for (const sub of subsets) {
                const K = sub.idx.length;
                let valid = true;
                const ws = new Float64Array(K);
                for (let a = 0; a < K; a++) {
                  let s = 0;
                  for (let b = 0; b < K; b++) s += sub.invS[a * K + b] * rhs[sub.idx[b]];
                  if (s < 0) { valid = false; break; }
                  ws[a] = s;
                }
                if (!valid) continue;
                let rr = 0, rg = 0, rb = 0;
                for (let a = 0; a < K; a++) {
                  rr += ws[a] * sub.Vs[a][0];
                  rg += ws[a] * sub.Vs[a][1];
                  rb += ws[a] * sub.Vs[a][2];
                }
                const err = (dr - rr) ** 2 + (dg - rg) ** 2 + (db - rb) ** 2;
                if (err < bestErr) {
                  bestErr = err;
                  w.fill(0);
                  for (let a = 0; a < K; a++) w[sub.idx[a]] = ws[a];
                }
              }
            }

            for (let j = 0; j < M; j++) {
              maps[colorIndices[j]][i] = Math.max(0, Math.min(1, w[j]));
            }
          }
        } else {
          // General M >= 4 or collinear colors: directional cosine-sharpened projection
          const vNorms = V.map((v) => Math.hypot(v[0], v[1], v[2]));
          for (let i = 0; i < nPx; i++) {
            const dr = comp[i * 3 + 0] - bg[0];
            const dg = comp[i * 3 + 1] - bg[1];
            const db = comp[i * 3 + 2] - bg[2];
            const dn = Math.hypot(dr, dg, db);
            if (dn < 1e-5) continue;
            for (let j = 0; j < M; j++) {
              const vn = vNorms[j];
              if (vn < 1e-6) continue;
              const dot = dr * V[j][0] + dg * V[j][1] + db * V[j][2];
              if (dot <= 0) continue;
              const cosSim = Math.min(1, dot / (dn * vn));
              const proj = Math.min(1, dot / (vn * vn));
              maps[colorIndices[j]][i] = Math.min(1, proj * Math.pow(cosSim, colorSharpness));
            }
          }
        }
      }
    }

    return { maps, labels, bg, isDark };
  }

  // -------------------------------------------------------------------------
  // Fast Radix-2 Cooley-Tukey FFT / IFFT
  // -------------------------------------------------------------------------
  class Radix2FFT {
    constructor(n) {
      if ((n & (n - 1)) !== 0 || n < 2) throw new Error(`FFT size must be power of 2, got ${n}`);
      this.n = n;
      this.bits = Math.round(Math.log2(n));
      this.rev = new Uint32Array(n);
      for (let i = 0; i < n; i++) {
        let x = i, r = 0;
        for (let b = 0; b < this.bits; b++) {
          r = (r << 1) | (x & 1);
          x >>= 1;
        }
        this.rev[i] = r;
      }
      this.cos = new Float64Array(n >> 1);
      this.sin = new Float64Array(n >> 1);
      for (let i = 0; i < (n >> 1); i++) {
        const ang = (-2.0 * Math.PI * i) / n;
        this.cos[i] = Math.cos(ang);
        this.sin[i] = Math.sin(ang);
      }
    }

    transform(re, im, inverse = false) {
      const n = this.n;
      const rev = this.rev;
      for (let i = 0; i < n; i++) {
        const j = rev[i];
        if (j > i) {
          let t = re[i]; re[i] = re[j]; re[j] = t;
          t = im[i]; im[i] = im[j]; im[j] = t;
        }
      }
      const cos = this.cos;
      const sin = this.sin;
      const sign = inverse ? -1 : 1;
      for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1;
        const step = n / size;
        for (let i = 0; i < n; i += size) {
          for (let j = 0, k = 0; j < half; j++, k += step) {
            const wr = cos[k];
            const wi = sign * sin[k];
            const idx1 = i + j;
            const idx2 = idx1 + half;
            const tr = wr * re[idx2] - wi * im[idx2];
            const ti = wr * im[idx2] + wi * re[idx2];
            re[idx2] = re[idx1] - tr;
            im[idx2] = im[idx1] - ti;
            re[idx1] += tr;
            im[idx1] += ti;
          }
        }
      }
      if (inverse) {
        const invN = 1.0 / n;
        for (let i = 0; i < n; i++) {
          re[i] *= invN;
          im[i] *= invN;
        }
      }
    }
  }

  function makeHannWindow(n) {
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      w[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / n));
    }
    return w;
  }

  // Deterministic PRNG (Mulberry32) for reproducible phase initialization
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function blur2D(arr, W, H, sigma) {
    if (sigma <= 0.05) return arr;
    const rad = Math.max(1, Math.ceil(sigma * 3));
    const ker = new Float32Array(2 * rad + 1);
    let sum = 0;
    for (let i = -rad; i <= rad; i++) {
      const v = Math.exp(-(i * i) / (2 * sigma * sigma));
      ker[i + rad] = v;
      sum += v;
    }
    for (let i = 0; i < ker.length; i++) ker[i] /= sum;

    const tmp = new Float32Array(W * H);
    const out = new Float32Array(W * H);
    // Horizontal pass
    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        let acc = 0;
        for (let k = -rad; k <= rad; k++) {
          const xx = Math.max(0, Math.min(W - 1, x + k));
          acc += arr[row + xx] * ker[k + rad];
        }
        tmp[row + x] = acc;
      }
    }
    // Vertical pass
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let acc = 0;
        for (let k = -rad; k <= rad; k++) {
          const yy = Math.max(0, Math.min(H - 1, y + k));
          acc += tmp[yy * W + x] * ker[k + rad];
        }
        out[y * W + x] = acc;
      }
    }
    return out;
  }

  // -------------------------------------------------------------------------
  // 2D Time–Pitch Score Transformations (non-destructive & bake-to-canvas)
  // -------------------------------------------------------------------------
  function apply2dScoreTransform(arr, W, H, opts = {}) {
    const {
      pitchScale = 1.0,
      pitchAnchor = "center",
      reverseTime = false,
      invertPitch = false,
      timeShift = 0.0,
      shear = 0.0,
    } = opts;

    const needsGeom =
      reverseTime || invertPitch || Math.abs(timeShift) > 1e-6 ||
      Math.abs(pitchScale - 1.0) > 1e-5 || Math.abs(shear) > 1e-5;
    if (!needsGeom) return arr;

    const ps = Math.max(0.05, pitchScale);
    const anchorU = pitchAnchor === "bottom" ? 0.0 : 0.5;
    const out = new Float32Array(W * H);

    for (let y = 0; y < H; y++) {
      const uy = 1.0 - y / Math.max(H - 1, 1);
      const rowOff = y * W;
      for (let x = 0; x < W; x++) {
        const ux = x / Math.max(W - 1, 1);
        // Inverse mapping: pitch scale + shear -> invert -> shift -> reverse
        let srcUy = anchorU + (uy - anchorU) / ps + shear * (ux - 0.5);
        if (srcUy < 0 || srcUy > 1) continue;
        if (invertPitch) srcUy = 1.0 - srcUy;

        let srcUx = ux - timeShift;
        srcUx = srcUx - Math.floor(srcUx); // circular wrap in [0, 1)
        if (reverseTime) srcUx = 1.0 - srcUx;

        const sy = (1.0 - srcUy) * (H - 1);
        const sx = srcUx * (W - 1);
        const y0 = Math.floor(sy), x0 = Math.floor(sx);
        const y1 = Math.min(H - 1, y0 + 1), x1 = Math.min(W - 1, x0 + 1);
        const fy = sy - y0, fx = sx - x0;

        const v00 = arr[y0 * W + x0], v01 = arr[y0 * W + x1];
        const v10 = arr[y1 * W + x0], v11 = arr[y1 * W + x1];
        out[rowOff + x] = (1 - fy) * ((1 - fx) * v00 + fx * v01) + fy * ((1 - fx) * v10 + fx * v11);
      }
    }
    return out;
  }

  function transformRgbaImage(rgbaU8, W, H, opts = {}) {
    const {
      pitchScale = 1.0,
      pitchAnchor = "center",
      reverseTime = false,
      invertPitch = false,
      timeShift = 0.0,
      shear = 0.0,
      fillRgba = [255, 255, 255, 255],
    } = opts;

    const ps = Math.max(0.05, pitchScale);
    const anchorU = pitchAnchor === "bottom" ? 0.0 : 0.5;
    const out = new Uint8ClampedArray(W * H * 4);

    for (let y = 0; y < H; y++) {
      const uy = 1.0 - y / Math.max(H - 1, 1);
      for (let x = 0; x < W; x++) {
        const ux = x / Math.max(W - 1, 1);
        const dst = (y * W + x) * 4;
        let srcUy = anchorU + (uy - anchorU) / ps + shear * (ux - 0.5);
        if (srcUy < 0 || srcUy > 1) {
          out[dst] = fillRgba[0]; out[dst + 1] = fillRgba[1]; out[dst + 2] = fillRgba[2]; out[dst + 3] = fillRgba[3];
          continue;
        }
        if (invertPitch) srcUy = 1.0 - srcUy;
        let srcUx = ux - timeShift;
        srcUx = srcUx - Math.floor(srcUx);
        if (reverseTime) srcUx = 1.0 - srcUx;

        const sy = (1.0 - srcUy) * (H - 1);
        const sx = srcUx * (W - 1);
        const y0 = Math.floor(sy), x0 = Math.floor(sx);
        const y1 = Math.min(H - 1, y0 + 1), x1 = Math.min(W - 1, x0 + 1);
        const fy = sy - y0, fx = sx - x0;

        for (let c = 0; c < 4; c++) {
          const v00 = rgbaU8[(y0 * W + x0) * 4 + c];
          const v01 = rgbaU8[(y0 * W + x1) * 4 + c];
          const v10 = rgbaU8[(y1 * W + x0) * 4 + c];
          const v11 = rgbaU8[(y1 * W + x1) * 4 + c];
          out[dst + c] = Math.round((1 - fy) * ((1 - fx) * v00 + fx * v01) + fy * ((1 - fx) * v10 + fx * v11));
        }
      }
    }
    return out;
  }

  // -------------------------------------------------------------------------
  // Map 2D Image Intensity -> Linear-Frequency STFT Magnitude Matrix
  // -------------------------------------------------------------------------
  function mapImageToStftMag(map2d, W, H, opts) {
    const {
      sr, nFft, hop, duration, scale, fminHz, fmaxHz,
      threshold = 0, gamma = 1, blurPx = 0, equalLoudness = true,
      timbre = "pure", spectralTilt = 0,
      timeScale = 1.0, pitchScale = 1.0, pitchAnchor = "center",
      freqShiftHz = 0.0, reverseTime = false, invertPitch = false,
      timeShift = 0.0, shear = 0.0,
    } = opts;

    // Preprocess map (threshold, gamma, optional blur)
    let arr = new Float32Array(W * H);
    const denom = Math.max(1 - threshold, 1e-6);
    for (let i = 0; i < arr.length; i++) {
      let v = map2d[i];
      if (threshold > 0) v = Math.max(0, Math.min(1, (v - threshold) / denom));
      if (gamma !== 1.0 && v > 0) v = Math.pow(v, gamma);
      arr[i] = v;
    }
    if (blurPx > 0) arr = blur2D(arr, W, H, blurPx);

    arr = apply2dScoreTransform(arr, W, H, {
      pitchScale, pitchAnchor, reverseTime, invertPitch, timeShift, shear,
    });

    const effDuration = Math.max(0.1, duration * Math.max(0.1, timeScale));
    const nSamples = Math.round(effDuration * sr);
    const nFrames = Math.max(2, Math.ceil(nSamples / hop) + 1);
    const nBins = (nFft >> 1) + 1;

    // Resample horizontally (W -> nFrames) with box-averaging or linear interpolation
    const timeRes = new Float32Array(H * nFrames);
    const ratioX = W / nFrames;
    for (let y = 0; y < H; y++) {
      const srcRow = y * W;
      const dstRow = y * nFrames;
      if (ratioX >= 1.0) {
        for (let f = 0; f < nFrames; f++) {
          const x0 = Math.floor(f * ratioX);
          const x1 = Math.min(W, Math.max(x0 + 1, Math.ceil((f + 1) * ratioX)));
          let s = 0;
          for (let x = x0; x < x1; x++) s += arr[srcRow + x];
          timeRes[dstRow + f] = s / (x1 - x0);
        }
      } else {
        for (let f = 0; f < nFrames; f++) {
          const xf = (f / Math.max(nFrames - 1, 1)) * (W - 1);
          const x0 = Math.floor(xf);
          const x1 = Math.min(W - 1, x0 + 1);
          const fr = xf - x0;
          timeRes[dstRow + f] = (1 - fr) * arr[srcRow + x0] + fr * arr[srcRow + x1];
        }
      }
    }

    // Map linear FFT bins onto vertical image rows (row 0 = top = fmaxHz, row H-1 = bottom = fminHz)
    const df = sr / nFft;
    const nyq = sr * 0.5;
    const fLo = Math.max(scale === "linear" ? 0 : 1, fminHz);
    const fHi = Math.min(nyq, fmaxHz);
    if (fHi <= fLo) throw new Error(`fmax (${fHi} Hz) must exceed fmin (${fLo} Hz)`);

    const logLo = Math.log(Math.max(fLo, 1e-6));
    const logSpan = Math.log(Math.max(fHi, 1e-6)) - logLo;

    function freqToRow(f) {
      const u = scale === "linear"
        ? (f - fLo) / (fHi - fLo)
        : (Math.log(Math.max(f, 1e-6)) - logLo) / logSpan;
      return Math.max(0, Math.min(H - 1, (1 - u) * (H - 1)));
    }

    // mag layout: frame-major [frame * nBins + bin] for cache-friendly STFT/ISTFT!
    const mag = new Float32Array(nFrames * nBins);

    for (let k = 1; k < nBins; k++) {
      const fk = k * df;
      const fEval = fk - freqShiftHz;
      if (fEval < fLo - 0.5 * df || fEval > fHi + 0.5 * df) continue;
      const rTop = freqToRow(Math.min(fHi, fEval + 0.5 * df));
      const rBot = freqToRow(Math.max(fLo, fEval - 0.5 * df));

      let weight = 1.0;
      if (scale !== "linear") weight *= Math.sqrt(fLo / Math.max(fEval, fLo));
      if (equalLoudness) weight *= Math.pow(450.0 / Math.max(fk, 60.0), 0.20);

      if (rBot - rTop < 1.0) {
        const rMid = 0.5 * (rTop + rBot);
        const r0 = Math.floor(rMid);
        const r1 = Math.min(H - 1, r0 + 1);
        const fr = rMid - r0;
        const off0 = r0 * nFrames;
        const off1 = r1 * nFrames;
        for (let t = 0; t < nFrames; t++) {
          mag[t * nBins + k] = ((1 - fr) * timeRes[off0 + t] + fr * timeRes[off1 + t]) * weight;
        }
      } else {
        const i0 = Math.floor(rTop);
        const i1 = Math.min(H, Math.ceil(rBot) + 1);
        const cnt = Math.max(1, i1 - i0);
        for (let t = 0; t < nFrames; t++) {
          let sumSq = 0;
          let mx = 0;
          for (let r = i0; r < i1; r++) {
            const v = timeRes[r * nFrames + t];
            sumSq += v * v;
            if (v > mx) mx = v;
          }
          const rms = Math.sqrt(sumSq / cnt);
          mag[t * nBins + k] = (0.65 * rms + 0.35 * mx) * weight;
        }
      }
    }

    // Apply harmonic timbre shaping & spectral tilt
    const harmonicsMap = {
      pure: [],
      warm: [[2, 0.14], [3, 0.20], [5, 0.07]],
      bright: [[2, 0.45], [3, 0.28], [4, 0.20], [5, 0.14], [6, 0.10]],
      hollow: [[3, 0.35], [5, 0.20], [7, 0.12]],
      noise: [],
    };
    const harms = harmonicsMap[timbre] || [];
    if (harms.length > 0) {
      const srcCopy = new Float32Array(mag);
      for (const [mult, gain] of harms) {
        const maxSrc = Math.floor((nBins - 1) / mult);
        for (let t = 0; t < nFrames; t++) {
          const base = t * nBins;
          for (let k = 1; k <= maxSrc; k++) {
            mag[base + k * mult] += gain * srcCopy[base + k];
          }
        }
      }
    } else if (timbre === "noise") {
      // Gentle 3-bin spectral smoothing for filtered-noise character
      const srcCopy = new Float32Array(mag);
      for (let t = 0; t < nFrames; t++) {
        const base = t * nBins;
        for (let k = 1; k < nBins - 1; k++) {
          mag[base + k] = 0.25 * srcCopy[base + k - 1] + 0.5 * srcCopy[base + k] + 0.25 * srcCopy[base + k + 1];
        }
      }
    }

    if (Math.abs(spectralTilt) > 1e-6) {
      const gains = new Float32Array(nBins);
      for (let k = 1; k < nBins; k++) {
        const oct = Math.log2(Math.max(k * df, 20.0) / 500.0);
        gains[k] = Math.max(0.05, Math.min(8.0, Math.pow(10.0, (spectralTilt * oct) / 20.0)));
      }
      for (let t = 0; t < nFrames; t++) {
        const base = t * nBins;
        for (let k = 1; k < nBins; k++) mag[base + k] *= gains[k];
      }
    }

    return { mag, nFrames, nBins, nSamples };
  }

  // -------------------------------------------------------------------------
  // ISTFT + Fast Griffin-Lim Phase Reconstruction
  // -------------------------------------------------------------------------
  function istftFromComplex(reSpec, imSpec, nFrames, nFft, hop, nSamples, fft, win) {
    const nBins = (nFft >> 1) + 1;
    const totalLen = (nFrames - 1) * hop + nFft;
    const out = new Float64Array(totalLen);
    const norm = new Float64Array(totalLen);
    const re = new Float64Array(nFft);
    const im = new Float64Array(nFft);

    for (let f = 0; f < nFrames; f++) {
      const base = f * nBins;
      re[0] = reSpec[base];
      im[0] = 0;
      for (let k = 1; k < nBins - 1; k++) {
        const r = reSpec[base + k];
        const m = imSpec[base + k];
        re[k] = r;
        im[k] = m;
        re[nFft - k] = r;
        im[nFft - k] = -m;
      }
      re[nBins - 1] = reSpec[base + nBins - 1];
      im[nBins - 1] = 0;

      fft.transform(re, im, true);

      const pos = f * hop;
      for (let i = 0; i < nFft; i++) {
        const w = win[i];
        out[pos + i] += re[i] * w;
        norm[pos + i] += w * w;
      }
    }

    const half = nFft >> 1;
    const result = new Float32Array(nSamples);
    for (let i = 0; i < nSamples; i++) {
      const idx = i + half;
      const d = idx < totalLen ? norm[idx] : 0;
      result[i] = d > 1e-8 ? out[idx] / d : 0;
    }
    return result;
  }

  function stftAnalyze(signal, nFrames, nFft, hop, fft, win, outRe, outIm) {
    const nBins = (nFft >> 1) + 1;
    const half = nFft >> 1;
    const re = new Float64Array(nFft);
    const im = new Float64Array(nFft);
    const nSig = signal.length;

    for (let f = 0; f < nFrames; f++) {
      const start = f * hop - half;
      for (let i = 0; i < nFft; i++) {
        const si = start + i;
        re[i] = si >= 0 && si < nSig ? signal[si] * win[i] : 0;
        im[i] = 0;
      }
      fft.transform(re, im, false);
      const base = f * nBins;
      for (let k = 0; k < nBins; k++) {
        outRe[base + k] = re[k];
        outIm[base + k] = im[k];
      }
    }
  }

  function griffinLimSynthesize(mag, nFrames, nFft, hop, nSamples, opts = {}) {
    const phaseMode = opts.phase || "griffin-lim";
    const nIter = opts.iters != null ? opts.iters : 20;
    const seed = opts.seed || 42;
    const nBins = (nFft >> 1) + 1;

    let maxMag = 0;
    for (let i = 0; i < mag.length; i++) if (mag[i] > maxMag) maxMag = mag[i];
    if (maxMag < 1e-12) return new Float32Array(nSamples);

    const fft = new Radix2FFT(nFft);
    const win = makeHannWindow(nFft);
    const totalBins = nFrames * nBins;

    const sRe = new Float32Array(totalBins);
    const sIm = new Float32Array(totalBins);

    if (phaseMode === "zero") {
      sRe.set(mag);
      return applyEdgeFade(istftFromComplex(sRe, sIm, nFrames, nFft, hop, nSamples, fft, win));
    }

    const rng = mulberry32(seed);
    for (let i = 0; i < totalBins; i++) {
      const m = mag[i];
      if (m > 0) {
        const ang = rng() * 2.0 * Math.PI;
        sRe[i] = m * Math.cos(ang);
        sIm[i] = m * Math.sin(ang);
      }
    }

    if (phaseMode === "random" || nIter <= 0) {
      return applyEdgeFade(istftFromComplex(sRe, sIm, nFrames, nFft, hop, nSamples, fft, win));
    }

    // Fast Griffin-Lim with momentum
    const prevRe = new Float32Array(sRe);
    const prevIm = new Float32Array(sIm);
    const estRe = new Float32Array(totalBins);
    const estIm = new Float32Array(totalBins);
    const alpha = 0.99;

    for (let it = 0; it < nIter; it++) {
      const x = istftFromComplex(sRe, sIm, nFrames, nFft, hop, nSamples, fft, win);
      stftAnalyze(x, nFrames, nFft, hop, fft, win, estRe, estIm);
      for (let i = 0; i < totalBins; i++) {
        const m = mag[i];
        if (m <= 0) {
          sRe[i] = 0; sIm[i] = 0; prevRe[i] = 0; prevIm[i] = 0;
          continue;
        }
        const er = estRe[i], ei = estIm[i];
        const em = Math.hypot(er, ei) + 1e-12;
        const pr = (er / em) * m;
        const pi = (ei / em) * m;
        sRe[i] = pr + alpha * (pr - prevRe[i]);
        sIm[i] = pi + alpha * (pi - prevIm[i]);
        prevRe[i] = pr;
        prevIm[i] = pi;
      }
    }

    return applyEdgeFade(istftFromComplex(prevRe, prevIm, nFrames, nFft, hop, nSamples, fft, win));
  }

  function applyEdgeFade(sig) {
    const fade = Math.min(480, Math.floor(sig.length * 0.01), Math.floor(sig.length / 4));
    for (let i = 0; i < fade; i++) {
      const w = 0.5 * (1 - Math.cos((Math.PI * i) / fade));
      sig[i] *= w;
      sig[sig.length - 1 - i] *= w;
    }
    return sig;
  }

  // -------------------------------------------------------------------------
  // Phase-Coherent First-Order Ambisonics B-Format (FuMa: W=Alpha, X=R, Y=G, Z=B)
  // -------------------------------------------------------------------------
  function mapSignedFieldToStft(signed2d, weight2d, W, H, opts) {
    const { sr, nFft, hop, duration, timeScale = 1.0, scale, fminHz, fmaxHz, freqShiftHz = 0.0 } = opts;
    const effDur = Math.max(0.1, duration * Math.max(0.1, timeScale));
    const nSamples = Math.round(effDur * sr);
    const nFrames = Math.max(2, Math.ceil(nSamples / hop) + 1);
    const nBins = (nFft >> 1) + 1;

    const numT = new Float32Array(H * nFrames);
    const denT = new Float32Array(H * nFrames);
    const ratioX = W / nFrames;
    for (let y = 0; y < H; y++) {
      const sRow = y * W;
      const dRow = y * nFrames;
      if (ratioX >= 1.0) {
        for (let f = 0; f < nFrames; f++) {
          const x0 = Math.floor(f * ratioX);
          const x1 = Math.min(W, Math.max(x0 + 1, Math.ceil((f + 1) * ratioX)));
          let sn = 0, sd = 0;
          for (let x = x0; x < x1; x++) {
            const wv = weight2d[sRow + x];
            sn += signed2d[sRow + x] * wv;
            sd += wv;
          }
          const inv = 1 / (x1 - x0);
          numT[dRow + f] = sn * inv;
          denT[dRow + f] = sd * inv;
        }
      } else {
        for (let f = 0; f < nFrames; f++) {
          const xf = (f / Math.max(nFrames - 1, 1)) * (W - 1);
          const x0 = Math.floor(xf);
          const x1 = Math.min(W - 1, x0 + 1);
          const fr = xf - x0;
          const w0 = weight2d[sRow + x0], w1 = weight2d[sRow + x1];
          numT[dRow + f] = (1 - fr) * signed2d[sRow + x0] * w0 + fr * signed2d[sRow + x1] * w1;
          denT[dRow + f] = (1 - fr) * w0 + fr * w1;
        }
      }
    }

    const df = sr / nFft;
    const fLo = Math.max(scale === "linear" ? 0 : 1, fminHz);
    const fHi = Math.min(sr * 0.5, fmaxHz);
    const logLo = Math.log(Math.max(fLo, 1e-6));
    const logSpan = Math.log(Math.max(fHi, 1e-6)) - logLo;
    const freqToRow = (f) => {
      const u = scale === "linear" ? (f - fLo) / (fHi - fLo) : (Math.log(Math.max(f, 1e-6)) - logLo) / logSpan;
      return Math.max(0, Math.min(H - 1, (1 - u) * (H - 1)));
    };

    const dirStft = new Float32Array(nFrames * nBins);
    for (let k = 1; k < nBins; k++) {
      const fEval = k * df - freqShiftHz;
      if (fEval < fLo - 0.5 * df || fEval > fHi + 0.5 * df) continue;
      const rTop = freqToRow(Math.min(fHi, fEval + 0.5 * df));
      const rBot = freqToRow(Math.max(fLo, fEval - 0.5 * df));
      if (rBot - rTop < 1.0) {
        const rMid = 0.5 * (rTop + rBot);
        const r0 = Math.floor(rMid);
        const r1 = Math.min(H - 1, r0 + 1);
        const fr = rMid - r0;
        const o0 = r0 * nFrames, o1 = r1 * nFrames;
        for (let t = 0; t < nFrames; t++) {
          const nv = (1 - fr) * numT[o0 + t] + fr * numT[o1 + t];
          const dv = (1 - fr) * denT[o0 + t] + fr * denT[o1 + t];
          dirStft[t * nBins + k] = Math.max(-1, Math.min(1, nv / Math.max(dv, 1e-8)));
        }
      } else {
        const i0 = Math.floor(rTop), i1 = Math.min(H, Math.ceil(rBot) + 1);
        for (let t = 0; t < nFrames; t++) {
          let nv = 0, dv = 0;
          for (let r = i0; r < i1; r++) {
            nv += numT[r * nFrames + t];
            dv += denT[r * nFrames + t];
          }
          dirStft[t * nBins + k] = Math.max(-1, Math.min(1, nv / Math.max(dv, 1e-8)));
        }
      }
    }
    return dirStft;
  }

  function synthesizeAmbisonicsBFormat(rgbaU8, W, H, opts) {
    const {
      sr, nFft, hop, duration, timeScale = 1.0, scale, fminHz, fmaxHz,
      threshold = 0, gamma = 1, blurPx = 0, equalLoudness = true,
      timbre = "pure", spectralTilt = 0, phase = "griffin-lim", iters = 18,
      pitchScale = 1.0, pitchAnchor = "center", freqShiftHz = 0.0,
      reverseTime = false, invertPitch = false, timeShift = 0.0, shear = 0.0,
    } = opts;

    const nPx = W * H;
    const wRaw = new Float32Array(nPx);
    const wProc = new Float32Array(nPx);
    const dx = new Float32Array(nPx);
    const dy = new Float32Array(nPx);
    const dz = new Float32Array(nPx);
    const denom = Math.max(1 - threshold, 1e-6);

    // Check if image has transparency: if yes, Alpha = W directly; if 100% opaque,
    // auto-calculate W from color contrast against canvas background!
    let transparentCount = 0;
    for (let i = 0; i < nPx; i++) {
      if (rgbaU8[i * 4 + 3] < 250) transparentCount++;
    }
    const useAlphaAsW = transparentCount >= Math.max(1, Math.floor(nPx * 0.01));

    let bgR = 0.5, bgG = 0.5, bgB = 0.5;
    if (!useAlphaAsW) {
      const srArr = [], sgArr = [], sbArr = [];
      const stride = Math.max(1, Math.floor(nPx / 4096));
      for (let i = 0; i < nPx; i += stride) {
        srArr.push(rgbaU8[i * 4 + 0] / 255);
        sgArr.push(rgbaU8[i * 4 + 1] / 255);
        sbArr.push(rgbaU8[i * 4 + 2] / 255);
      }
      srArr.sort((a, b) => a - b);
      sgArr.sort((a, b) => a - b);
      sbArr.sort((a, b) => a - b);
      const mid = srArr.length >> 1;
      bgR = srArr[mid]; bgG = sgArr[mid]; bgB = sbArr[mid];
    }

    for (let i = 0; i < nPx; i++) {
      const r01 = rgbaU8[i * 4 + 0] / 255;
      const g01 = rgbaU8[i * 4 + 1] / 255;
      const b01 = rgbaU8[i * 4 + 2] / 255;
      const a = useAlphaAsW
        ? (rgbaU8[i * 4 + 3] / 255)
        : Math.min(1.0, Math.hypot(r01 - bgR, g01 - bgG, b01 - bgB) * 2.0);
      wRaw[i] = a;
      let wp = threshold > 0 ? Math.max(0, Math.min(1, (a - threshold) / denom)) : a;
      if (gamma !== 1.0 && wp > 0) wp = Math.pow(wp, gamma);
      wProc[i] = wp;

      let vx = 2 * r01 - 1;
      let vy = 2 * g01 - 1;
      let vz = 2 * b01 - 1;
      // Snap 8-bit neutral midpoint (#7f / #80 -> +-0.0039) to exact 0.0 for zero dipole crosstalk!
      if (Math.abs(vx) < 0.006) vx = 0;
      if (Math.abs(vy) < 0.006) vy = 0;
      if (Math.abs(vz) < 0.006) vz = 0;
      const r = Math.hypot(vx, vy, vz);
      if (r > 1.0) { vx /= r; vy /= r; vz /= r; }
      dx[i] = vx; dy[i] = vy; dz[i] = vz;
    }

    const wBlur = blurPx > 0 ? blur2D(wProc, W, H, blurPx) : wProc;
    const txOpts = { pitchScale, pitchAnchor, reverseTime, invertPitch, timeShift, shear };
    const wTx = apply2dScoreTransform(wBlur, W, H, txOpts);
    const dxTx = apply2dScoreTransform(dx, W, H, txOpts);
    const dyTx = apply2dScoreTransform(dy, W, H, txOpts);
    const dzTx = apply2dScoreTransform(dz, W, H, txOpts);

    // 1. Reconstruct phase ONCE on omni channel W (Alpha)
    const stftW = mapImageToStftMag(wRaw, W, H, opts);
    const wMono = griffinLimSynthesize(stftW.mag, stftW.nFrames, nFft, hop, stftW.nSamples, {
      phase, iters, seed: 100,
    });

    // Analyze coherent complex STFT of reconstructed W
    const fft = new Radix2FFT(nFft);
    const win = makeHannWindow(nFft);
    const totalBins = stftW.nFrames * stftW.nBins;
    const wRe = new Float32Array(totalBins);
    const wIm = new Float32Array(totalBins);
    stftAnalyze(wMono, stftW.nFrames, nFft, hop, fft, win, wRe, wIm);

    // 2. Map signed spatial dipoles onto exact STFT grid
    const dirOpts = { sr, nFft, hop, duration, timeScale, scale, fminHz, fmaxHz, freqShiftHz };
    const Dx = mapSignedFieldToStft(dxTx, wTx, W, H, dirOpts);
    const Dy = mapSignedFieldToStft(dyTx, wTx, W, H, dirOpts);
    const Dz = mapSignedFieldToStft(dzTx, wTx, W, H, dirOpts);

    // 3. Modulate complex W spectrum to yield exact phase-coherent FuMa [W, X, Y, Z]
    const invSqrt2 = Math.SQRT1_2;
    const chW = new Float32Array(wMono.length);
    for (let i = 0; i < wMono.length; i++) chW[i] = wMono[i] * invSqrt2;

    const modRe = new Float32Array(totalBins);
    const modIm = new Float32Array(totalBins);
    const makeDipole = (D) => {
      for (let i = 0; i < totalBins; i++) {
        const d = D[i];
        modRe[i] = wRe[i] * d;
        modIm[i] = wIm[i] * d;
      }
      return applyEdgeFade(istftFromComplex(modRe, modIm, stftW.nFrames, nFft, hop, stftW.nSamples, fft, win));
    };

    const chX = makeDipole(Dx);
    const chY = makeDipole(Dy);
    const chZ = makeDipole(Dz);

    return {
      channels: [chW, chX, chY, chZ],
      labels: ["W (Omni / Alpha)", "X (Front-Back / R)", "Y (Left-Right / G)", "Z (Up-Down / B)"],
    };
  }

  // -------------------------------------------------------------------------
  // Compute Magma RGBA Spectrogram Image of Synthesized Audio
  // -------------------------------------------------------------------------
  function computeSpectrogramImage(sig, sr, nFft, hop, scale, fminHz, fmaxHz, outH = 512, dynDb = 60) {
    const nBins = (nFft >> 1) + 1;
    // Use a dense display hop when synthesis hop is huge (e.g. N=65536 @ 4x -> hop=16384)
    // so horizontal resolution stays crisp instead of stretching ~34 frames across the screen!
    const targetFrames = nFft >= 32768 ? 160 : (nFft >= 16384 ? 220 : 320);
    const dispHop = Math.min(hop, Math.max(256, Math.floor(sig.length / targetFrames)));
    const nFrames = Math.max(2, Math.ceil(sig.length / dispHop) + 1);
    const fft = new Radix2FFT(nFft);
    const win = makeHannWindow(nFft);
    const re = new Float32Array(nFrames * nBins);
    const im = new Float32Array(nFrames * nBins);
    stftAnalyze(sig, nFrames, nFft, dispHop, fft, win, re, im);

    let sumSq = 0;
    for (let i = 0; i < sig.length; i++) sumSq += sig[i] * sig[i];
    const rms = Math.sqrt(sumSq / Math.max(1, sig.length));
    const rmsDb = 20 * Math.log10(Math.max(rms, 1e-12));

    const magDb = new Float32Array(nFrames * nBins);
    let vmax = -200;
    for (let i = 0; i < magDb.length; i++) {
      const m = Math.hypot(re[i], im[i]) + 1e-10;
      const db = 20 * Math.log10(m);
      magDb[i] = db;
      if (db > vmax) vmax = db;
    }
    if (rms < 1e-10) vmax = 0;
    const vmin = vmax - dynDb;

    const df = sr / nFft;
    const fLo = Math.max(scale === "linear" ? 0 : 1, fminHz);
    const fHi = Math.min(sr * 0.5, fmaxHz);
    const logLo = Math.log(Math.max(fLo, 1e-6));
    const logHi = Math.log(Math.max(fHi, 1e-6));
    const uToFreq = (u) => (scale === "linear" ? fLo + u * (fHi - fLo) : Math.exp(logLo + u * (logHi - logLo)));

    const rgba = new Uint8ClampedArray(nFrames * outH * 4);
    const invSpan = 1.0 / Math.max(outH - 1, 1);
    const invDyn = 1.0 / Math.max(vmax - vmin, 1e-6);

    for (let y = 0; y < outH; y++) {
      const uTop = 1 - Math.max(0, y - 0.5) * invSpan;
      const uBot = 1 - Math.min(outH - 1, y + 0.5) * invSpan;
      const bLo = Math.max(0, Math.min(nBins - 1.0001, uToFreq(uBot) / df));
      const bHi = Math.max(bLo, Math.min(nBins - 1.0001, uToFreq(uTop) / df));
      const rowOff = y * nFrames * 4;

      if (bHi - bLo <= 1.0) {
        // Sub-bin vertical resolution: smooth linear interpolation between adjacent bins
        const bf = 0.5 * (bLo + bHi);
        const b0 = Math.floor(bf);
        const b1 = Math.min(nBins - 1, b0 + 1);
        const fr = bf - b0;
        for (let t = 0; t < nFrames; t++) {
          const base = t * nBins;
          const db = (1 - fr) * magDb[base + b0] + fr * magDb[base + b1];
          const norm = Math.max(0, Math.min(1, (db - vmin) * invDyn));
          const idx = Math.round(norm * 255) * 3;
          const p = rowOff + t * 4;
          rgba[p + 0] = MAGMA_LUT[idx + 0];
          rgba[p + 1] = MAGMA_LUT[idx + 1];
          rgba[p + 2] = MAGMA_LUT[idx + 2];
          rgba[p + 3] = 255;
        }
      } else {
        // Multiple FFT bins per pixel row (e.g., N=32768/65536!): peak-preserving pooling
        // so zero thin spectral lines are skipped or aliased!
        const k0 = Math.max(0, Math.floor(bLo));
        const k1 = Math.min(nBins - 1, Math.ceil(bHi));
        for (let t = 0; t < nFrames; t++) {
          const base = t * nBins;
          let db = magDb[base + k0];
          for (let k = k0 + 1; k <= k1; k++) {
            const v = magDb[base + k];
            if (v > db) db = v;
          }
          const norm = Math.max(0, Math.min(1, (db - vmin) * invDyn));
          const idx = Math.round(norm * 255) * 3;
          const p = rowOff + t * 4;
          rgba[p + 0] = MAGMA_LUT[idx + 0];
          rgba[p + 1] = MAGMA_LUT[idx + 1];
          rgba[p + 2] = MAGMA_LUT[idx + 2];
          rgba[p + 3] = 255;
        }
      }
    }
    return { rgba, width: nFrames, height: outH, rmsDb, nFft, hop: dispHop };
  }

  // -------------------------------------------------------------------------
  // Multi-Channel 16-bit PCM WAV Encoder
  // -------------------------------------------------------------------------
  function encodeWav(channels, sr) {
    const nCh = channels.length;
    const nSamples = channels[0].length;
    const bytesPerSample = 2;
    const blockAlign = nCh * bytesPerSample;
    const dataSize = nSamples * blockAlign;
    const buffer = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buffer);

    function writeStr(off, str) {
      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    }

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + dataSize, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, nCh, true);
    view.setUint32(24, sr, true);
    view.setUint32(28, sr * blockAlign, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, dataSize, true);

    let offset = 44;
    for (let i = 0; i < nSamples; i++) {
      for (let c = 0; c < nCh; c++) {
        const s = Math.max(-1, Math.min(1, channels[c][i]));
        view.setInt16(offset, Math.round(s * 32767), true);
        offset += 2;
      }
    }
    return buffer;
  }

  return {
    NAMED_COLORS,
    parseFreqOrNote,
    freqToMidi,
    midiToNoteName,
    parseChannelSpec,
    parseHexColor,
    extractChannelMaps,
    Radix2FFT,
    apply2dScoreTransform,
    transformRgbaImage,
    mapImageToStftMag,
    griffinLimSynthesize,
    synthesizeAmbisonicsBFormat,
    computeSpectrogramImage,
    encodeWav,
  };
});
