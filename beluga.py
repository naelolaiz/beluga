#!/usr/bin/env python3
"""
beluga.py — Image / SVG / PDF to Multi-Channel Audio Synthesizer via IFFT (ISTFT)

Named in homage to Fernando von Reichenbach's 1967 "Catalina" (Convertidor Gráfico Analógico,
CLAEM / Instituto Torcuato Di Tella). Treats an image (bitmap, SVG, or PDF) as a time-frequency
spectrogram and synthesizes audio via Inverse Short-Time Fourier Transform (IFFT / ISTFT) with
Fast Griffin-Lim phase reconstruction.

Features:
  - Input formats: PNG, JPG, TIFF, BMP, WebP, SVG (via rsvg-convert/inkscape/cairosvg),
    and PDF (via pdftoppm).
  - Frequency axis modes (--scale):
      * notes  : Musical pitch axis (logarithmic / 12-TET), e.g. --fmin C3 --fmax G6
                 (supports English "C3", "Bb4", "F#5", Spanish "do3", "sib4", "fa#5",
                 or MIDI numbers "48", "91").
      * log    : Logarithmic frequency in Hz (e.g. --fmin 130.81 --fmax 1567.98).
      * linear : Linear frequency in Hz (e.g. --fmin 100 --fmax 8000).
  - Multi-channel color mapping (--channels):
      * Map 1 to 4 (or more) user-selected color intensities (and/or alpha) to
        separate audio channels in a multi-channel WAV file.
      * Examples:
          --channels luma
          --channels red,blue
          --channels blue,yellow,red
          --channels blue,yellow,red,alpha
          --channels #0066ff,#ffdd00,#ee2222,alpha
          --channels r,g,b,a --color-mode raw
  - Independent horizontal & vertical audio transformations:
      * --time-scale, --pitch-scale, --pitch-anchor, --freq-shift-hz,
        --reverse-time, --invert-pitch, --time-shift, --shear
  - Automatic verification spectrogram PNG of the generated audio (per channel),
    plotted on the matching frequency scale (notes, log, or linear).

Examples:
  # 1. Synthesize Pedro Caryevschi's clean PDF score (cropped to the plot region):
  python3 beluga.py examples/AR-BeUNQ_FFVR-ITDT-67_clean.pdf -o score_ifft.wav \\
      --scale notes --fmin C3 --fmax G6 --duration 30 \\
      --crop 0.106,0.045,0.936,0.911 --threshold 0.35 --gamma 1.5

  # 2. Synthesize a 4-channel SVG using blue, yellow, red, and alpha channels:
  python3 beluga.py my_score.svg -o quad.wav \\
      --scale log --fmin 150 --fmax 3000 --duration 12 \\
      --channels blue,yellow,red,alpha

  # 3. Synthesize a linear-frequency bitmap spectrogram:
  python3 beluga.py spec.png -o out.wav --scale linear --fmin 0 --fmax 8000 --duration 10
"""

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import istft, stft

# Use non-interactive matplotlib backend so CLI works headlessly
import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# ---------------------------------------------------------------------------
# Musical note parsing (English + Spanish/Latin + MIDI)
# ---------------------------------------------------------------------------

_NOTE_OFFSETS: Dict[str, int] = {
    # English
    "c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11,
    # Spanish / Italian / French solfège
    "do": 0, "re": 2, "mi": 4, "fa": 5, "sol": 7, "la": 9, "si": 11,
}

_NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

_NOTE_REGEX = re.compile(
    r"^\s*(do|re|mi|fa|sol|la|si|[a-g])\s*(#|♯|b|♭)?\s*(-?\d+)\s*$",
    re.IGNORECASE,
)


def parse_freq_or_note(spec: str, scale: str) -> float:
    """
    Parse a frequency specification into Hz.
      - If scale == 'notes': accepts note names ('C3', 'G6', 'Bb4', 'fa#5', 'sol6')
        or MIDI numbers ('48', '91') or explicit Hz ('440Hz').
      - If scale in ('linear', 'log'): accepts Hz (float) or note names.
    """
    s = spec.strip()
    if s.lower().endswith("hz"):
        return float(s[:-2].strip())

    m = _NOTE_REGEX.match(s)
    if m:
        name = m.group(1).lower()
        acc = m.group(2) or ""
        octave = int(m.group(3))
        semitone = _NOTE_OFFSETS[name]
        if acc in ("#", "♯"):
            semitone += 1
        elif acc in ("b", "♭"):
            semitone -= 1
        midi = (octave + 1) * 12 + semitone
        return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))

    val = float(s)
    if scale == "notes":
        # Interpret bare numeric input in --scale notes as a MIDI note number
        return 440.0 * (2.0 ** ((val - 69.0) / 12.0))
    return val


def freq_to_midi(freq_hz: float) -> float:
    return 69.0 + 12.0 * math.log2(max(freq_hz, 1e-6) / 440.0)


def midi_to_note_name(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{_NOTE_NAMES_SHARP[midi % 12]}{octave}"


# ---------------------------------------------------------------------------
# Color definitions & multi-channel extraction
# ---------------------------------------------------------------------------

NAMED_COLORS: Dict[str, Tuple[float, float, float]] = {
    "red":     (1.0, 0.0, 0.0),
    "green":   (0.0, 0.8, 0.0),
    "lime":    (0.0, 1.0, 0.0),
    "blue":    (0.0, 0.0, 1.0),
    "yellow":  (1.0, 1.0, 0.0),
    "cyan":    (0.0, 1.0, 1.0),
    "magenta": (1.0, 0.0, 1.0),
    "orange":  (1.0, 0.5, 0.0),
    "purple":  (0.6, 0.0, 0.8),
    "violet":  (0.55, 0.0, 1.0),
    "pink":    (1.0, 0.35, 0.7),
    "teal":    (0.0, 0.55, 0.55),
    "black":   (0.0, 0.0, 0.0),
    "white":   (1.0, 1.0, 1.0),
}

SPECIAL_CHANNELS = {
    "luma", "gray", "grey", "ink", "intensity",
    "r", "g", "b", "a", "alpha", "inv_alpha",
}


def parse_hex_color(s: str) -> Optional[Tuple[float, float, float]]:
    m = re.match(r"^#?([0-9a-fA-F]{6})$", s.strip())
    if not m:
        return None
    h = m.group(1)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def parse_channel_spec(token: str) -> Tuple[str, str, Optional[Tuple[float, float, float]]]:
    """
    Returns (label, kind, rgb_tuple_or_None) where kind is one of:
      'luma', 'alpha', 'inv_alpha', 'raw_r', 'raw_g', 'raw_b', 'color'
    """
    t = token.strip().lower()
    if t in ("luma", "gray", "grey", "ink", "intensity"):
        return (t, "luma", None)
    if t in ("alpha", "a"):
        return ("alpha", "alpha", None)
    if t in ("inv_alpha", "1-alpha", "transparency"):
        return ("inv_alpha", "inv_alpha", None)
    if t == "r":
        return ("r", "raw_r", None)
    if t == "g":
        return ("g", "raw_g", None)
    if t == "b":
        return ("b", "raw_b", None)
    if t in NAMED_COLORS:
        return (t, "color", NAMED_COLORS[t])
    rgb = parse_hex_color(t)
    if rgb is not None:
        return (t if t.startswith("#") else f"#{t}", "color", rgb)
    raise ValueError(
        f"Unknown channel specifier '{token}'. Use one of: luma, alpha, inv_alpha, "
        f"r, g, b, named colors ({', '.join(sorted(NAMED_COLORS))}), or #RRGGBB hex."
    )


def detect_background_rgb(rgba: np.ndarray, polarity: str, bg_spec: str) -> Tuple[np.ndarray, bool]:
    """
    Determine reference background RGB in [0,1]^3 and whether the image is dark-on-light.
    Returns (bg_rgb, is_dark_on_light).
    """
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]

    if bg_spec != "auto":
        if bg_spec.lower() in NAMED_COLORS:
            bg = np.array(NAMED_COLORS[bg_spec.lower()], dtype=np.float64)
        else:
            parsed = parse_hex_color(bg_spec)
            if parsed is None:
                raise ValueError(f"Invalid --bg value: {bg_spec}")
            bg = np.array(parsed, dtype=np.float64)
        bg_luma = float(0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2])
        is_dark = (polarity == "dark") or (polarity == "auto" and bg_luma >= 0.5)
        return bg, is_dark

    # If image has significant transparency, default background depends on polarity
    opaque_frac = float(np.mean(alpha > 0.5))
    if opaque_frac < 0.85:
        if polarity == "dark":
            return np.array([1.0, 1.0, 1.0], dtype=np.float64), True
        # Transparent canvas with colored/bright strokes: black background in premultiplied sense
        # Wait: check median luminance of opaque pixels to guess if strokes are dark (like black ink)
        opaque_rgb = rgb[alpha > 0.5]
        if len(opaque_rgb) > 0:
            med_luma = float(np.median(0.2126 * opaque_rgb[:, 0] + 0.7152 * opaque_rgb[:, 1] + 0.0722 * opaque_rgb[:, 2]))
            if polarity == "auto" and med_luma < 0.25:
                return np.array([1.0, 1.0, 1.0], dtype=np.float64), True
        return np.array([0.0, 0.0, 0.0], dtype=np.float64), False

    # Opaque image: estimate background from overall canvas median (immune to dark axes on crop borders!)
    sample_rgb = rgb[::4, ::4].reshape(-1, 3)
    med_rgb = np.median(sample_rgb, axis=0)
    med_luma = float(0.2126 * med_rgb[0] + 0.7152 * med_rgb[1] + 0.0722 * med_rgb[2])

    if polarity == "dark":
        return np.array([1.0, 1.0, 1.0], dtype=np.float64), True
    if polarity == "light":
        return np.array([0.0, 0.0, 0.0], dtype=np.float64), False

    # Auto polarity
    if med_luma >= 0.5:
        return np.array([1.0, 1.0, 1.0], dtype=np.float64), True
    return np.array([0.0, 0.0, 0.0], dtype=np.float64), False


def _nnls_unmix_small(D: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Fast vectorized non-negative least squares unmixing for M <= 3 basis vectors in R^3.
    Solves for each pixel i:  min_{w >= 0} || D[i] - w @ V ||^2
      D: shape (N, 3) pixel difference vectors (pixel_rgb - bg_rgb)
      V: shape (M, 3) target color difference vectors (target_rgb - bg_rgb)
    Returns W of shape (N, M) in [0, +inf).
    """
    M = V.shape[0]
    N = D.shape[0]
    if M == 1:
        denom = float(np.dot(V[0], V[0])) + 1e-12
        w = np.maximum(0.0, (D @ V[0]) / denom)
        return w[:, None]

    # Try unconstrained least squares first; where any weight < 0, solve active subsets
    G = V @ V.T + 1e-10 * np.eye(M)
    rhs = D @ V.T  # (N, M)
    W = np.linalg.solve(G, rhs.T).T  # (N, M)

    bad = np.any(W < 0.0, axis=1)
    if not np.any(bad):
        return W

    # Evaluate all non-empty subsets of {0..M-1} (at most 2^3 - 1 = 7 subsets!) on bad pixels
    D_bad = D[bad]
    N_bad = D_bad.shape[0]
    best_err = np.sum(D_bad ** 2, axis=1)  # empty subset (w = 0)
    best_W = np.zeros((N_bad, M), dtype=np.float64)

    for mask in range(1, 1 << M):
        idx = [j for j in range(M) if (mask >> j) & 1]
        Vs = V[idx]  # (k, 3)
        Gs = Vs @ Vs.T + 1e-10 * np.eye(len(idx))
        ws = np.linalg.solve(Gs, (D_bad @ Vs.T).T).T  # (N_bad, k)
        valid = np.all(ws >= 0.0, axis=1)
        if not np.any(valid):
            continue
        recon = ws @ Vs
        err = np.sum((D_bad - recon) ** 2, axis=1)
        improve = valid & (err < best_err)
        if np.any(improve):
            best_err[improve] = err[improve]
            tmp = np.zeros((int(np.sum(improve)), M), dtype=np.float64)
            tmp[:, idx] = ws[improve]
            best_W[improve] = tmp

    W[bad] = best_W
    return W


def extract_channel_maps(
    rgba: np.ndarray,
    channel_specs: List[str],
    polarity: str = "auto",
    bg_spec: str = "auto",
    color_mode: str = "unmix",
    color_sharpness: float = 4.0,
) -> Tuple[List[np.ndarray], List[str], np.ndarray, bool]:
    """
    Extract one 2D intensity map (H, W) in [0, 1] per requested channel.
    Returns (maps, labels, bg_rgb, is_dark_on_light).
    """
    H, W, _ = rgba.shape
    bg_rgb, is_dark = detect_background_rgb(rgba, polarity, bg_spec)

    raw_rgb = rgba[..., :3]
    alpha = rgba[..., 3]
    # Composite RGB over background cleanly for color/luma extraction
    comp_rgb = raw_rgb * alpha[..., None] + bg_rgb[None, None, :] * (1.0 - alpha[..., None])

    parsed = [parse_channel_spec(tok) for tok in channel_specs]
    labels = [p[0] for p in parsed]

    # Collect indices of color channels for joint unmixing
    color_indices = [i for i, p in enumerate(parsed) if p[1] == "color"]
    maps: List[Optional[np.ndarray]] = [None] * len(parsed)

    # 1. Handle special channels (luma, alpha, raw R/G/B)
    for i, (lbl, kind, _) in enumerate(parsed):
        if kind == "luma":
            luma = 0.2126 * comp_rgb[..., 0] + 0.7152 * comp_rgb[..., 1] + 0.0722 * comp_rgb[..., 2]
            maps[i] = np.clip(1.0 - luma if is_dark else luma, 0.0, 1.0)
        elif kind == "alpha":
            maps[i] = np.clip(alpha, 0.0, 1.0)
        elif kind == "inv_alpha":
            maps[i] = np.clip(1.0 - alpha, 0.0, 1.0)
        elif kind == "raw_r":
            c = comp_rgb[..., 0]
            maps[i] = np.clip(1.0 - c if is_dark else c, 0.0, 1.0)
        elif kind == "raw_g":
            c = comp_rgb[..., 1]
            maps[i] = np.clip(1.0 - c if is_dark else c, 0.0, 1.0)
        elif kind == "raw_b":
            c = comp_rgb[..., 2]
            maps[i] = np.clip(1.0 - c if is_dark else c, 0.0, 1.0)

    # 2. Handle color channels
    if color_indices:
        if color_mode == "raw":
            for i in color_indices:
                rgb_t = np.array(parsed[i][2], dtype=np.float64)
                # Weighted dot product of raw channels
                w_norm = rgb_t / (np.sum(rgb_t) + 1e-12)
                c = np.tensordot(comp_rgb, w_norm, axes=([-1], [0]))
                maps[i] = np.clip(1.0 - c if is_dark else c, 0.0, 1.0)
        else:
            # Difference from background vector field
            D = (comp_rgb - bg_rgb[None, None, :]).reshape(-1, 3)  # (H*W, 3)
            V = np.array([np.array(parsed[i][2], dtype=np.float64) - bg_rgb for i in color_indices])

            # Check linear independence & count (M <= 3 => exact NNLS color unmixing!)
            M = len(color_indices)
            use_nnls = False
            if M <= 3:
                # Verify condition number is healthy (non-degenerate target colors)
                svals = np.linalg.svd(V, compute_uv=False)
                if len(svals) == M and svals[-1] > 0.08 * svals[0] and svals[-1] > 1e-3:
                    use_nnls = True

            if use_nnls:
                W_mat = _nnls_unmix_small(D, V)  # (H*W, M)
                for j, i in enumerate(color_indices):
                    maps[i] = np.clip(W_mat[:, j].reshape(H, W), 0.0, 1.0)
            else:
                # General M >= 4 (or collinear colors): angular directional projection in RGB-diff space
                D_norm = np.linalg.norm(D, axis=1, keepdims=True) + 1e-12
                D_unit = D / D_norm
                for j, i in enumerate(color_indices):
                    v = V[j]
                    v_norm = float(np.linalg.norm(v))
                    if v_norm < 1e-6:
                        maps[i] = np.zeros((H, W), dtype=np.float64)
                        continue
                    v_unit = v / v_norm
                    cos_sim = np.clip(D_unit @ v_unit, 0.0, 1.0)
                    # Projected magnitude relative to full target color strength, sharpened by cos^p
                    proj_mag = np.clip((D @ v_unit) / v_norm, 0.0, 1.0)
                    intensity = proj_mag * (cos_sim ** color_sharpness)
                    maps[i] = np.clip(intensity.reshape(H, W), 0.0, 1.0)

    return [m for m in maps if m is not None], labels, bg_rgb, is_dark


# ---------------------------------------------------------------------------
# Image / SVG / PDF loader
# ---------------------------------------------------------------------------

def load_input_image(
    path: Path,
    dpi: int = 200,
    svg_width: Optional[int] = None,
    pdf_page: int = 1,
    crop: Optional[Tuple[float, float, float, float]] = None,
    ignore_text: bool = True,
) -> np.ndarray:
    """
    Load bitmap, SVG, or PDF into an RGBA float64 numpy array of shape (H, W, 4) in [0, 1].
    When ignore_text=True (default), text layers (<text>/<tspan> in SVG, PDF text operators
    via Ghostscript -dFILTERTEXT) are excluded so titles and annotations are not synthesized.
    """
    ext = path.suffix.lower()

    if ext == ".svg":
        img = _rasterize_svg(path, dpi=dpi, width=svg_width, ignore_text=ignore_text)
    elif ext == ".pdf":
        img = _rasterize_pdf(path, dpi=dpi, page=pdf_page, ignore_text=ignore_text)
    else:
        img = Image.open(path).convert("RGBA")

    if crop is not None:
        x0, y0, x1, y1 = crop
        w, h = img.size
        # Interpret values <= 1.0 as normalized coordinates; > 1.0 as pixel coordinates
        if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0001:
            box = (int(round(x0 * w)), int(round(y0 * h)), int(round(x1 * w)), int(round(y1 * h)))
        else:
            box = (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))
        box = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Invalid crop region {crop} -> pixel box {box} for image {w}x{h}")
        img = img.crop(box)

    arr = np.asarray(img, dtype=np.float64) / 255.0
    return arr


def _strip_svg_text_file(path: Path) -> Optional[Path]:
    """Return path to a temp SVG with <text>/<tspan>/<textPath> nodes removed."""
    import xml.etree.ElementTree as ET
    try:
        tree = ET.parse(str(path))
        root = tree.getroot()
        text_tags = {"text", "tspan", "textpath"}
        def _prune(elem):
            for child in list(elem):
                local = child.tag.split("}")[-1].lower()
                if local in text_tags:
                    elem.remove(child)
                else:
                    _prune(child)
        _prune(root)
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as tf:
            tmp_svg = Path(tf.name)
        tree.write(str(tmp_svg), encoding="utf-8", xml_declaration=True)
        return tmp_svg
    except Exception:
        return None


def _rasterize_svg(path: Path, dpi: int = 200, width: Optional[int] = None, ignore_text: bool = True) -> Image.Image:
    tmp_svg: Optional[Path] = _strip_svg_text_file(path) if ignore_text else None
    src_path = tmp_svg if tmp_svg is not None else path
    try:
        # Try cairosvg first if installed
        try:
            import cairosvg  # type: ignore
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_png = tf.name
            try:
                kwargs = {"url": str(src_path), "write_to": tmp_png, "dpi": dpi}
                if width:
                    kwargs["output_width"] = width
                cairosvg.svg2png(**kwargs)
                return Image.open(tmp_png).convert("RGBA")
            finally:
                if os.path.exists(tmp_png):
                    os.unlink(tmp_png)
        except ImportError:
            pass

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_png = tf.name
        try:
            if shutil.which("rsvg-convert"):
                cmd = ["rsvg-convert", "--format=png", f"--dpi-x={dpi}", f"--dpi-y={dpi}"]
                if width:
                    cmd += [f"--width={width}"]
                cmd += ["-o", tmp_png, str(src_path)]
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                return Image.open(tmp_png).convert("RGBA")
            if shutil.which("inkscape"):
                cmd = ["inkscape", str(src_path), f"--export-filename={tmp_png}", f"--export-dpi={dpi}"]
                if width:
                    cmd += [f"--export-width={width}"]
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                return Image.open(tmp_png).convert("RGBA")
            if shutil.which("convert"):
                cmd = ["convert", "-background", "none", "-density", str(dpi), str(src_path), tmp_png]
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                return Image.open(tmp_png).convert("RGBA")
            raise RuntimeError(
                "Cannot rasterize SVG: install 'rsvg-convert' (librsvg), 'inkscape', "
                "'ImageMagick', or 'pip install cairosvg'."
            )
        finally:
            if os.path.exists(tmp_png):
                os.unlink(tmp_png)
    finally:
        if tmp_svg is not None and tmp_svg.exists():
            tmp_svg.unlink()


def _rasterize_pdf(path: Path, dpi: int = 200, page: int = 1, ignore_text: bool = True) -> Image.Image:
    # When ignore_text=True, Ghostscript -dFILTERTEXT cleanly excludes PDF text/metadata layers!
    if ignore_text and shutil.which("gs"):
        with tempfile.TemporaryDirectory() as td:
            out_png = os.path.join(td, "page.png")
            cmd = [
                "gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE",
                "-dFILTERTEXT", "-sDEVICE=png16m", f"-r{dpi}",
                f"-dFirstPage={page}", f"-dLastPage={page}",
                f"-sOutputFile={out_png}", str(path),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if os.path.exists(out_png):
                return Image.open(out_png).convert("RGBA")

    if not shutil.which("pdftoppm"):
        raise RuntimeError("Cannot rasterize PDF: 'gs' (Ghostscript) or 'pdftoppm' (poppler-utils) is required.")
    with tempfile.TemporaryDirectory() as td:
        prefix = os.path.join(td, "page")
        cmd = [
            "pdftoppm", "-png", "-r", str(dpi),
            "-f", str(page), "-l", str(page), "-singlefile",
            str(path), prefix,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return Image.open(prefix + ".png").convert("RGBA")


# ---------------------------------------------------------------------------
# Image -> Linear-Frequency STFT Magnitude Matrix -> IFFT Audio Synthesis
# ---------------------------------------------------------------------------

def apply_2d_score_transform(
    arr: np.ndarray,
    pitch_scale: float = 1.0,
    pitch_anchor: str = "center",
    reverse_time: bool = False,
    invert_pitch: bool = False,
    time_shift: float = 0.0,
    shear: float = 0.0,
    cval: float = 0.0,
) -> np.ndarray:
    """
    Apply geometric 2D time–pitch transformations to a 2D channel map (H, W)
    or an RGBA image (H, W, C). Row 0 = top (high pitch), Row H-1 = bottom (low pitch).
      - reverse_time : horizontal flip (musical retrograde)
      - invert_pitch : vertical flip (musical inversion)
      - time_shift   : circular horizontal shift in [-0.5, +0.5]
      - pitch_scale  : vertical interval stretch/compression (>1 expands, <1 compresses)
      - pitch_anchor : 'center' (u0=0.5) or 'bottom' (u0=0.0)
      - shear        : tilts horizontal lines into glissandi (u_src_y += shear * (u_x - 0.5))
    """
    out = arr.copy()
    if reverse_time:
        out = out[:, ::-1, ...]
    if invert_pitch:
        out = out[::-1, :, ...]
    if abs(time_shift) > 1e-6:
        shift_px = int(round(time_shift * out.shape[1]))
        out = np.roll(out, shift_px, axis=1)

    if abs(pitch_scale - 1.0) > 1e-5 or abs(shear) > 1e-5:
        H, W = out.shape[:2]
        ps = max(0.05, float(pitch_scale))
        anchor_u = 0.0 if pitch_anchor == "bottom" else 0.5
        # u_y = 0 at bottom (row H-1), 1 at top (row 0)
        y_idx = np.arange(H, dtype=np.float64)
        x_idx = np.arange(W, dtype=np.float64)
        u_y = 1.0 - y_idx / max(H - 1, 1)
        u_x = x_idx / max(W - 1, 1)
        UY, UX = np.meshgrid(u_y, u_x, indexing="ij")
        u_src_y = anchor_u + (UY - anchor_u) / ps + shear * (UX - 0.5)
        src_r = (1.0 - u_src_y) * (H - 1)
        src_c = UX * (W - 1)
        coords = np.array([src_r, src_c])
        if out.ndim == 2:
            out = map_coordinates(out, coords, order=1, mode="constant", cval=cval)
        else:
            res = np.empty_like(out)
            for ch in range(out.shape[2]):
                cv = cval[ch] if isinstance(cval, (tuple, list, np.ndarray)) else cval
                res[..., ch] = map_coordinates(out[..., ch], coords, order=1, mode="constant", cval=cv)
            out = res
    return out


def map_image_to_stft_mag(
    img_2d: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
    duration: float,
    scale: str,
    fmin: float,
    fmax: float,
    threshold: float = 0.0,
    gamma: float = 1.0,
    blur_px: float = 0.0,
    equal_loudness: bool = True,
    pitch_scale: float = 1.0,
    pitch_anchor: str = "center",
    freq_shift_hz: float = 0.0,
    reverse_time: bool = False,
    invert_pitch: bool = False,
    time_shift: float = 0.0,
    shear: float = 0.0,
) -> np.ndarray:
    """
    Resample a 2D image intensity map (H, W) in [0, 1] (top row = fmax, bottom row = fmin)
    onto the exact linear STFT magnitude grid (n_fft // 2 + 1, n_frames).

    Supports optional non-destructive 2D time-frequency audio transformations.
    """
    arr = np.clip(img_2d.astype(np.float64), 0.0, 1.0)
    if threshold > 0.0:
        arr = np.clip((arr - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)
    if gamma != 1.0:
        arr = arr ** gamma
    if blur_px > 0.0:
        arr = gaussian_filter(arr, sigma=blur_px)

    arr = apply_2d_score_transform(
        arr,
        pitch_scale=pitch_scale,
        pitch_anchor=pitch_anchor,
        reverse_time=reverse_time,
        invert_pitch=invert_pitch,
        time_shift=time_shift,
        shear=shear,
        cval=0.0,
    )

    H, W = arr.shape
    n_samples = int(round(duration * sr))
    n_frames = max(2, int(math.ceil(n_samples / hop)) + 1)
    n_bins = n_fft // 2 + 1

    # 1. Resample time axis (columns W -> n_frames) via smooth PIL resize (preserving thin strokes)
    im_w = Image.fromarray(arr.astype(np.float32), mode="F")
    resample_mode = Image.Resampling.BOX if n_frames < W else Image.Resampling.BILINEAR
    time_resampled = np.asarray(im_w.resize((n_frames, H), resample=resample_mode), dtype=np.float64)
    time_resampled = np.clip(time_resampled, 0.0, 1.0)

    # 2. Map linear FFT frequency bins to vertical image rows (row 0 = fmax, row H-1 = fmin)
    freqs = np.linspace(0.0, sr / 2.0, n_bins)
    df = freqs[1] - freqs[0]
    mag = np.zeros((n_bins, n_frames), dtype=np.float64)

    nyquist = sr / 2.0
    fmin_c = max(0.0 if scale == "linear" else 1.0, fmin)
    fmax_c = min(nyquist, fmax)
    if fmax_c <= fmin_c:
        raise ValueError(f"fmax ({fmax_c} Hz) must be greater than fmin ({fmin_c} Hz).")

    def freq_to_row(f: float) -> float:
        if scale == "linear":
            u = (f - fmin_c) / (fmax_c - fmin_c)
        else:
            u = (math.log(max(f, 1e-6)) - math.log(fmin_c)) / (math.log(fmax_c) - math.log(fmin_c))
        return (1.0 - u) * (H - 1)

    for k in range(n_bins):
        fk = freqs[k]
        # Linear Hz frequency shift (Bode frequency-shifter style: shifts spectrum by +freq_shift_hz)
        f_eval = fk - freq_shift_hz
        if f_eval < fmin_c - 0.5 * df or f_eval > fmax_c + 0.5 * df:
            continue
        f_lo = max(fmin_c, f_eval - 0.5 * df)
        f_hi = min(fmax_c, f_eval + 0.5 * df)
        r_top = freq_to_row(f_hi)
        r_bot = freq_to_row(f_lo)
        r_top = float(np.clip(r_top, 0.0, H - 1.0))
        r_bot = float(np.clip(r_bot, 0.0, H - 1.0))

        if r_bot - r_top < 1.0:
            r_mid = 0.5 * (r_top + r_bot)
            r0 = int(math.floor(r_mid))
            r1 = min(H - 1, r0 + 1)
            frac = r_mid - r0
            row_val = (1.0 - frac) * time_resampled[r0] + frac * time_resampled[r1]
        else:
            i0 = int(math.floor(r_top))
            i1 = min(H, int(math.ceil(r_bot)) + 1)
            band = time_resampled[i0:i1]
            rms_val = np.sqrt(np.mean(band ** 2, axis=0))
            max_val = np.max(band, axis=0)
            row_val = 0.65 * rms_val + 0.35 * max_val

        if scale in ("log", "notes") and f_eval > 0.0:
            density_w = math.sqrt(fmin_c / max(f_eval, fmin_c))
            row_val = row_val * density_w
        if equal_loudness and fk > 0.0:
            el_w = (450.0 / max(fk, 60.0)) ** 0.20
            row_val = row_val * el_w

        mag[k] = row_val

    mag[0, :] = 0.0
    return mag


def apply_spectral_timbre(
    mag: np.ndarray,
    timbre: str = "pure",
    spectral_tilt_db_per_oct: float = 0.0,
    sr: int = 48000,
) -> np.ndarray:
    """
    Apply optional harmonic timbre synthesis and spectral tilt directly in the
    linear-frequency STFT magnitude domain prior to IFFT / Griffin-Lim.
      - 'pure'   : exact spectrogram magnitude (sine-like for thin lines)
      - 'warm'   : gentle analog warmth (soft 2nd/3rd/5th harmonics)
      - 'bright' : sawtooth-like harmonic series (2nd..6th harmonics)
      - 'hollow' : square/clarinet-like odd harmonics (3rd, 5th, 7th)
      - 'noise'  : slight spectral smoothing (paired with random phase for filtered noise)
    """
    n_bins, n_frames = mag.shape
    out = mag.copy()

    harmonics_map: Dict[str, List[Tuple[int, float]]] = {
        "pure":   [],
        "warm":   [(2, 0.14), (3, 0.20), (5, 0.07)],
        "bright": [(2, 0.45), (3, 0.28), (4, 0.20), (5, 0.14), (6, 0.10)],
        "hollow": [(3, 0.35), (5, 0.20), (7, 0.12)],
        "noise":  [],
    }

    if timbre == "noise":
        out = gaussian_filter(out, sigma=(1.2, 0.5))
    else:
        for h_mult, h_gain in harmonics_map.get(timbre, []):
            # Add harmonic h_mult * k -> bin h_mult * k (accumulating cleanly up to Nyquist)
            max_src = (n_bins - 1) // h_mult
            if max_src >= 1:
                src_bins = np.arange(1, max_src + 1)
                dst_bins = src_bins * h_mult
                out[dst_bins, :] += h_gain * mag[src_bins, :]

    if abs(spectral_tilt_db_per_oct) > 1e-6:
        freqs = np.linspace(0.0, sr / 2.0, n_bins)
        ref_f = 500.0
        octaves = np.log2(np.maximum(freqs, 20.0) / ref_f)
        gain_curve = 10.0 ** ((spectral_tilt_db_per_oct * octaves) / 20.0)
        gain_curve = np.clip(gain_curve, 0.05, 8.0)
        out *= gain_curve[:, None]

    out[0, :] = 0.0
    return out


def _map_signed_field_to_stft(
    signed_2d: np.ndarray,
    weight_2d: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
    duration: float,
    scale: str,
    fmin: float,
    fmax: float,
    freq_shift_hz: float = 0.0,
) -> np.ndarray:
    """
    Map a signed spatial direction field d(y, x) in [-1, 1] (weighted by omni energy w(y, x))
    onto the exact linear STFT grid (n_fft // 2 + 1, n_frames) in [-1, 1].
    """
    H, W = signed_2d.shape
    n_samples = int(round(duration * sr))
    n_frames = max(2, int(math.ceil(n_samples / hop)) + 1)
    n_bins = n_fft // 2 + 1

    # Resample numerator (d * w) and denominator (w) along time axis
    num_im = Image.fromarray((signed_2d * weight_2d).astype(np.float32), mode="F")
    den_im = Image.fromarray(weight_2d.astype(np.float32), mode="F")
    rmode = Image.Resampling.BOX if n_frames < W else Image.Resampling.BILINEAR
    num_t = np.asarray(num_im.resize((n_frames, H), resample=rmode), dtype=np.float64)
    den_t = np.asarray(den_im.resize((n_frames, H), resample=rmode), dtype=np.float64)

    freqs = np.linspace(0.0, sr / 2.0, n_bins)
    df = freqs[1] - freqs[0]
    nyquist = sr / 2.0
    fmin_c = max(0.0 if scale == "linear" else 1.0, fmin)
    fmax_c = min(nyquist, fmax)

    def freq_to_row(f: float) -> float:
        if scale == "linear":
            u = (f - fmin_c) / (fmax_c - fmin_c)
        else:
            u = (math.log(max(f, 1e-6)) - math.log(fmin_c)) / (math.log(fmax_c) - math.log(fmin_c))
        return (1.0 - u) * (H - 1)

    dir_stft = np.zeros((n_bins, n_frames), dtype=np.float64)
    for k in range(1, n_bins):
        fk = freqs[k]
        f_eval = fk - freq_shift_hz
        if f_eval < fmin_c - 0.5 * df or f_eval > fmax_c + 0.5 * df:
            continue
        f_lo = max(fmin_c, f_eval - 0.5 * df)
        f_hi = min(fmax_c, f_eval + 0.5 * df)
        r_top = float(np.clip(freq_to_row(f_hi), 0.0, H - 1.0))
        r_bot = float(np.clip(freq_to_row(f_lo), 0.0, H - 1.0))
        if r_bot - r_top < 1.0:
            r_mid = 0.5 * (r_top + r_bot)
            r0 = int(math.floor(r_mid))
            r1 = min(H - 1, r0 + 1)
            fr = r_mid - r0
            n_val = (1.0 - fr) * num_t[r0] + fr * num_t[r1]
            d_val = (1.0 - fr) * den_t[r0] + fr * den_t[r1]
        else:
            i0 = int(math.floor(r_top))
            i1 = min(H, int(math.ceil(r_bot)) + 1)
            n_val = np.sum(num_t[i0:i1], axis=0)
            d_val = np.sum(den_t[i0:i1], axis=0)
        dir_stft[k] = np.clip(n_val / np.maximum(d_val, 1e-8), -1.0, 1.0)
    return dir_stft


def synthesize_ambisonics_bformat(
    rgba: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
    duration: float,
    scale: str,
    fmin_hz: float,
    fmax_hz: float,
    phase_mode: str = "griffin-lim",
    n_iter: int = 24,
    timbre: str = "pure",
    spectral_tilt: float = 0.0,
    threshold: float = 0.0,
    gamma: float = 1.0,
    blur_px: float = 0.0,
    equal_loudness: bool = True,
    pitch_scale: float = 1.0,
    pitch_anchor: str = "center",
    freq_shift_hz: float = 0.0,
    reverse_time: bool = False,
    invert_pitch: bool = False,
    time_shift: float = 0.0,
    shear: float = 0.0,
) -> Tuple[np.ndarray, List[str], List[np.ndarray]]:
    """
    Phase-coherent First-Order Ambisonics B-Format (FuMa: W, X, Y, Z) synthesis from RGBA:
      - Alpha (A) = W (Omnidirectional sound pressure, -3 dB FuMa convention: W = s / sqrt(2))
      - Red   (R) = X = 2*R - 1  (Front +1, Back -1)
      - Green (G) = Y = 2*G - 1  (Left  +1, Right -1)
      - Blue  (B) = Z = 2*B - 1  (Up    +1, Down -1)
    Phase is reconstructed ONCE on the omni channel W via Griffin-Lim, then exact signed
    spatial weights (D_X, D_Y, D_Z) modulate the complex spectrum S_W so all 4 channels
    maintain exact 0°/180° phase coherence for clean spatial decoding.
    """
    alpha = np.clip(rgba[..., 3].astype(np.float64), 0.0, 1.0)
    # Use Alpha directly as W when canvas has transparency; if 100% opaque,
    # automatically calculate W from color contrast against canvas background!
    if float(np.mean(alpha < 0.98)) >= 0.01:
        w_raw = alpha
    else:
        bg_rgb = np.median(rgba[::4, ::4, :3].reshape(-1, 3), axis=0)
        dist = np.linalg.norm(rgba[..., :3].astype(np.float64) - bg_rgb[None, None, :], axis=-1)
        w_raw = np.clip(dist * 2.0, 0.0, 1.0)

    if threshold > 0.0:
        w_proc = np.clip((w_raw - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)
    else:
        w_proc = w_raw.copy()
    if gamma != 1.0:
        w_proc = w_proc ** gamma
    if blur_px > 0.0:
        w_proc = gaussian_filter(w_proc, sigma=blur_px)

    # Signed spatial unit vectors from RGB centered at 0.5
    # Snap 8-bit neutral midpoint (#7f / #80 -> +-0.0039) to exact 0.0 for zero dipole crosstalk!
    dx = 2.0 * rgba[..., 0].astype(np.float64) - 1.0
    dy = 2.0 * rgba[..., 1].astype(np.float64) - 1.0
    dz = 2.0 * rgba[..., 2].astype(np.float64) - 1.0
    dx[np.abs(dx) < 0.006] = 0.0
    dy[np.abs(dy) < 0.006] = 0.0
    dz[np.abs(dz) < 0.006] = 0.0
    rad = np.sqrt(dx * dx + dy * dy + dz * dz)
    over = rad > 1.0
    if np.any(over):
        dx[over] /= rad[over]
        dy[over] /= rad[over]
        dz[over] /= rad[over]

    # Apply matching 2D score transformations to W and spatial vectors
    w_tx = apply_2d_score_transform(
        w_proc, pitch_scale=pitch_scale, pitch_anchor=pitch_anchor,
        reverse_time=reverse_time, invert_pitch=invert_pitch, time_shift=time_shift, shear=shear, cval=0.0,
    )
    dx_tx = apply_2d_score_transform(
        dx, pitch_scale=pitch_scale, pitch_anchor=pitch_anchor,
        reverse_time=reverse_time, invert_pitch=invert_pitch, time_shift=time_shift, shear=shear, cval=0.0,
    )
    dy_tx = apply_2d_score_transform(
        dy, pitch_scale=pitch_scale, pitch_anchor=pitch_anchor,
        reverse_time=reverse_time, invert_pitch=invert_pitch, time_shift=time_shift, shear=shear, cval=0.0,
    )
    dz_tx = apply_2d_score_transform(
        dz, pitch_scale=pitch_scale, pitch_anchor=pitch_anchor,
        reverse_time=reverse_time, invert_pitch=invert_pitch, time_shift=time_shift, shear=shear, cval=0.0,
    )

    # 1. Compute omni STFT magnitude M_W and reconstruct phase ONCE
    mag_w = map_image_to_stft_mag(
        w_raw, sr=sr, n_fft=n_fft, hop=hop, duration=duration,
        scale=scale, fmin=fmin_hz, fmax=fmax_hz,
        threshold=threshold, gamma=gamma, blur_px=blur_px,
        equal_loudness=equal_loudness,
        pitch_scale=pitch_scale, pitch_anchor=pitch_anchor,
        freq_shift_hz=freq_shift_hz, reverse_time=reverse_time,
        invert_pitch=invert_pitch, time_shift=time_shift, shear=shear,
    )
    mag_w = apply_spectral_timbre(mag_w, timbre=timbre, spectral_tilt_db_per_oct=spectral_tilt, sr=sr)

    n_samples = int(round(duration * sr))
    eff_phase = "random" if timbre == "noise" else phase_mode
    eff_iters = 0 if timbre == "noise" else n_iter
    w_mono = griffin_lim_istft(mag_w, sr=sr, n_fft=n_fft, hop=hop, n_samples=n_samples,
                               phase_mode=eff_phase, n_iter=eff_iters, seed=100)

    # Extract coherent complex STFT of reconstructed W
    noverlap = n_fft - hop
    _, _, S_w = stft(w_mono, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, nfft=n_fft)
    S_w = _match_shape(S_w, mag_w.shape)

    # 2. Map signed spatial directions onto STFT grid
    D_x = _map_signed_field_to_stft(dx_tx, w_tx, sr, n_fft, hop, duration, scale, fmin_hz, fmax_hz, freq_shift_hz)
    D_y = _map_signed_field_to_stft(dy_tx, w_tx, sr, n_fft, hop, duration, scale, fmin_hz, fmax_hz, freq_shift_hz)
    D_z = _map_signed_field_to_stft(dz_tx, w_tx, sr, n_fft, hop, duration, scale, fmin_hz, fmax_hz, freq_shift_hz)

    # 3. Synthesize phase-coherent FuMa B-Format [W, X, Y, Z]
    audio = np.zeros((n_samples, 4), dtype=np.float64)
    audio[:, 0] = w_mono * (1.0 / math.sqrt(2.0))  # W (FuMa -3 dB omni)
    for idx, D in enumerate((D_x, D_y, D_z), start=1):
        _, sig = istft(S_w * D, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, nfft=n_fft)
        audio[:, idx] = _fit_length(sig, n_samples)

    labels = ["W (Omni / Alpha)", "X (Front-Back / R)", "Y (Left-Right / G)", "Z (Up-Down / B)"]
    maps = [w_raw, np.abs(dx) * w_raw, np.abs(dy) * w_raw, np.abs(dz) * w_raw]
    return audio, labels, maps


def griffin_lim_istft(
    mag: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
    n_samples: int,
    phase_mode: str = "griffin-lim",
    n_iter: int = 32,
    seed: int = 42,
) -> np.ndarray:
    """
    Reconstruct a time-domain waveform from an STFT magnitude spectrogram via IFFT (ISTFT).
    Supports:
      - 'griffin-lim': fast momentum Griffin-Lim iterative phase reconstruction (cleanest!)
      - 'random'     : single-pass ISTFT with uniform random phase (noisy/textural)
      - 'zero'       : single-pass ISTFT with zero phase (impulsive/buzzy)
    """
    if np.max(mag) <= 1e-12:
        return np.zeros(n_samples, dtype=np.float64)

    rng = np.random.default_rng(seed)
    window = "hann"
    noverlap = n_fft - hop

    if phase_mode == "zero":
        S = mag.astype(np.complex128)
        _, x = istft(S, fs=sr, window=window, nperseg=n_fft, noverlap=noverlap, nfft=n_fft)
        return _fit_length(x, n_samples)

    angles = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=mag.shape))
    S = mag * angles

    if phase_mode == "random" or n_iter <= 0:
        _, x = istft(S, fs=sr, window=window, nperseg=n_fft, noverlap=noverlap, nfft=n_fft)
        return _fit_length(x, n_samples)

    # Fast Griffin-Lim (Perraudin et al., 2013) with momentum alpha = 0.99
    momentum = 0.99
    S_prev = S.copy()
    for _ in range(n_iter):
        _, x = istft(S, fs=sr, window=window, nperseg=n_fft, noverlap=noverlap, nfft=n_fft)
        _, _, S_est = stft(x, fs=sr, window=window, nperseg=n_fft, noverlap=noverlap, nfft=n_fft)
        # Match frame dimensions if boundary padding differs by 1
        S_est = _match_shape(S_est, mag.shape)
        # Update phase with momentum acceleration
        S_proj = mag * np.exp(1j * np.angle(S_est))
        S = S_proj + momentum * (S_proj - S_prev)
        S_prev = S_proj

    _, x = istft(S_prev, fs=sr, window=window, nperseg=n_fft, noverlap=noverlap, nfft=n_fft)
    return _fit_length(x, n_samples)


def _match_shape(arr: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    out = np.zeros(target_shape, dtype=arr.dtype)
    r = min(arr.shape[0], target_shape[0])
    c = min(arr.shape[1], target_shape[1])
    out[:r, :c] = arr[:r, :c]
    return out


def _fit_length(x: np.ndarray, n_samples: int) -> np.ndarray:
    if len(x) >= n_samples:
        y = x[:n_samples].copy()
    else:
        y = np.zeros(n_samples, dtype=np.float64)
        y[:len(x)] = x
    # Tiny 10 ms edge fades to avoid boundary clicks
    fade = min(int(0.01 * n_samples), 480, n_samples // 4)
    if fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    return y


# ---------------------------------------------------------------------------
# Spectrogram Visualization of Generated Audio
# ---------------------------------------------------------------------------

def plot_audio_spectrogram(
    audio: np.ndarray,
    sr: int,
    labels: List[str],
    out_png: Path,
    scale: str,
    fmin: float,
    fmax: float,
    n_fft: int = 4096,
    hop: int = 512,
    input_maps: Optional[List[np.ndarray]] = None,
) -> None:
    """
    Plot and save a publication-grade spectrogram of every generated audio channel
    using the same frequency scale (notes, log, or linear) as the synthesis.
    If input_maps is provided, places the extracted input channel map side-by-side
    with the synthesized audio spectrogram for direct visual comparison!
    """
    n_samples, n_ch = audio.shape
    duration = n_samples / sr
    show_input = input_maps is not None and len(input_maps) == n_ch

    ncols = 2 if show_input else 1
    fig_w = 14.0 if show_input else 11.0
    fig_h = max(4.2, 3.3 * n_ch)
    fig, axes = plt.subplots(n_ch, ncols, figsize=(fig_w, fig_h), dpi=150, squeeze=False)

    f_lo = max(1.0 if scale != "linear" else 0.0, fmin)
    f_hi = min(sr / 2.0, fmax)

    # Precompute musical note ticks if scale == 'notes'
    note_ticks = []
    note_tick_labels = []
    if scale == "notes":
        m_lo = int(math.ceil(freq_to_midi(f_lo)))
        m_hi = int(math.floor(freq_to_midi(f_hi)))
        span = m_hi - m_lo
        step = 1 if span <= 14 else (3 if span <= 30 else 6)
        # Prefer C and G (or octave C) ticks for clean readability
        for m in range(m_lo, m_hi + 1):
            pc = m % 12
            if span <= 14 or (span <= 36 and pc in (0, 5, 7)) or (span > 36 and pc in (0, 7)):
                note_ticks.append(440.0 * (2.0 ** ((m - 69.0) / 12.0)))
                note_tick_labels.append(midi_to_note_name(m))

    for ch in range(n_ch):
        sig = audio[:, ch]
        disp_hop = min(hop, max(256, len(sig) // 240))
        freqs, times, Zxx = stft(sig, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - disp_hop, nfft=n_fft)
        mag_db = 20.0 * np.log10(np.abs(Zxx) + 1e-10)
        vmax = float(np.max(mag_db)) if np.max(np.abs(sig)) > 1e-10 else 0.0
        vmin = vmax - 60.0

        # Mask frequency range for plotting
        mask = (freqs >= max(0.0, f_lo * 0.92)) & (freqs <= min(sr / 2.0, f_hi * 1.08))
        freqs_m = freqs[mask]
        mag_m = mag_db[mask, :]

        if show_input:
            ax_in = axes[ch, 0]
            ax_in.imshow(input_maps[ch], aspect="auto", origin="upper", cmap="gray_r",
                         extent=[0.0, duration, 0.0, 1.0], vmin=0.0, vmax=1.0)
            ax_in.set_title(f"Ch {ch + 1} [{labels[ch]}] — Extracted Input Map", fontsize=10, fontweight="bold")
            ax_in.set_yticks([])
            if ch == n_ch - 1:
                ax_in.set_xlabel("Time (s)")

        ax = axes[ch, 1 if show_input else 0]
        pcm = ax.pcolormesh(times, freqs_m, mag_m, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
        if scale in ("log", "notes"):
            ax.set_yscale("log")
        ax.set_ylim(f_lo, f_hi)
        ax.set_xlim(0.0, duration)

        if scale == "notes" and note_ticks:
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.set_yticks(note_ticks)
            ax.set_yticklabels(note_tick_labels, fontsize=8.5)
            ax.set_ylabel("Pitch (note)")
        else:
            if scale == "log":
                ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
                ax.yaxis.set_minor_formatter(mticker.NullFormatter())
            ax.set_ylabel("Frequency (Hz)")

        rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(sig ** 2))), 1e-12))
        ax.set_title(
            f"Ch {ch + 1} [{labels[ch]}] — Synthesized Audio Spectrogram (RMS {rms_db:.1f} dBFS)",
            fontsize=10, fontweight="bold",
        )
        if ch == n_ch - 1:
            ax.set_xlabel("Time (s)")
        fig.colorbar(pcm, ax=ax, pad=0.015, label="dB")

    fig.suptitle(
        f"IFFT Audio Synthesis Spectrogram  |  scale={scale}, range={f_lo:.1f}–{f_hi:.1f} Hz, "
        f"{n_ch} ch @ {sr} Hz",
        fontsize=11.5, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    fig.savefig(out_png)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Synchronized Video Export via FFmpeg (Score + Stacked Spectrograms + Cursor)
# ---------------------------------------------------------------------------

BFORMAT_STEREO_MATRIX = (
    (0.7071,  0.7071),  # W (Omni)
    (0.25,    0.25),    # X (Front/Back cardioid bias)
    (0.65,   -0.65),    # Y (Left + / Right -)
    (0.12,    0.12),    # Z (subtle elevation cue on stereo monitor)
)


def _load_ttf_font(size: int, mono: bool = False):
    candidates = (
        [
            "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/liberation-fonts/LiberationMono-Regular.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ]
        if mono
        else [
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/liberation-fonts/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _label_rgb_tuple(label: str) -> Tuple[int, int, int]:
    l = label.lower()
    if l.startswith("w ("):
        return (230, 235, 245)
    if l.startswith("x ("):
        return (255, 112, 112)
    if l.startswith("y ("):
        return (107, 224, 136)
    if l.startswith("z ("):
        return (107, 168, 255)
    if l in NAMED_COLORS:
        r, g, b = NAMED_COLORS[l]
        return (int(min(1.0, 0.35 + 0.65 * r) * 255),
                int(min(1.0, 0.35 + 0.65 * g) * 255),
                int(min(1.0, 0.35 + 0.65 * b) * 255))
    parsed = parse_hex_color(l)
    if parsed:
        r, g, b = parsed
        return (int(min(1.0, 0.3 + 0.7 * r) * 255),
                int(min(1.0, 0.3 + 0.7 * g) * 255),
                int(min(1.0, 0.3 + 0.7 * b) * 255))
    return (212, 220, 235)


def _compute_freq_ticks_video(scale: str, fmin_hz: float, fmax_hz: float, panel_h: int) -> List[Tuple[float, str]]:
    f_lo = max(1.0 if scale != "linear" else 0.0, fmin_hz)
    f_hi = max(f_lo + 1.0, fmax_hz)
    ticks: List[Tuple[float, str]] = []

    def freq_to_yfrac(f: float) -> float:
        if scale in ("log", "notes"):
            u = (math.log(max(f, 1e-6)) - math.log(f_lo)) / (math.log(f_hi) - math.log(f_lo))
        else:
            u = (f - f_lo) / (f_hi - f_lo)
        return 1.0 - u

    if scale == "notes":
        m_lo = int(math.ceil(freq_to_midi(f_lo)))
        m_hi = int(math.floor(freq_to_midi(f_hi)))
        span = max(1, m_hi - m_lo)
        px_per_semi = panel_h / float(span)
        for m in range(m_lo, m_hi + 1):
            pc = m % 12
            show = (
                True if px_per_semi >= 13.5 else
                (pc in (0, 2, 4, 5, 7, 9, 11) if px_per_semi >= 6.5 else
                 (pc in (0, 5, 7) if px_per_semi >= 4.0 else pc in (0, 7)))
            )
            if show:
                f = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
                ticks.append((freq_to_yfrac(f), midi_to_note_name(m)))
    elif scale == "log":
        cands = [20, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 750,
                 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 16000, 20000]
        last_y = -999.0
        for f in cands:
            if f_lo <= f <= f_hi:
                yf = freq_to_yfrac(f)
                py = yf * panel_h
                if abs(py - last_y) < 18.0:
                    continue
                last_y = py
                lbl = f"{f / 1000:.1f}k" if f >= 1000 and f % 1000 != 0 else (f"{f // 1000}k" if f >= 1000 else str(f))
                ticks.append((yf, lbl))
    else:
        n_t = max(5, min(14, panel_h // 28))
        for f in np.linspace(f_lo, f_hi, n_t + 1):
            lbl = f"{f / 1000:.1f}k" if f >= 1000 else f"{int(round(f))}"
            ticks.append((freq_to_yfrac(float(f)), lbl))
    return ticks


def _render_magma_spec_rgb(
    sig: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
    scale: str,
    fmin_hz: float,
    fmax_hz: float,
    out_h: int = 512,
    dyn_range_db: float = 60.0,
) -> Tuple[np.ndarray, float]:
    rms = float(np.sqrt(np.mean(sig ** 2))) if len(sig) else 0.0
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    disp_hop = min(hop, max(256, len(sig) // 240)) if len(sig) > 0 else hop
    freqs, _, Zxx = stft(sig, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - disp_hop, nfft=n_fft)
    mag_db = 20.0 * np.log10(np.abs(Zxx) + 1e-10)
    vmax = float(np.max(mag_db)) if rms > 1e-10 else 0.0
    vmin = vmax - dyn_range_db

    f_lo = max(1.0 if scale != "linear" else 0.0, fmin_hz)
    f_hi = min(sr / 2.0, fmax_hz)
    df = freqs[1] - freqs[0]
    n_bins = len(freqs)
    n_frames = mag_db.shape[1]

    y_idx = np.arange(out_h, dtype=np.float64)
    u_top = 1.0 - np.clip(y_idx - 0.5, 0.0, max(out_h - 1, 1)) / max(out_h - 1, 1)
    u_bot = 1.0 - np.clip(y_idx + 0.5, 0.0, max(out_h - 1, 1)) / max(out_h - 1, 1)
    if scale in ("log", "notes"):
        log_lo = math.log(max(f_lo, 1e-6))
        log_hi = math.log(max(f_hi, 1e-6))
        f_top = np.exp(log_lo + u_top * (log_hi - log_lo))
        f_bot = np.exp(log_lo + u_bot * (log_hi - log_lo))
    else:
        f_top = f_lo + u_top * (f_hi - f_lo)
        f_bot = f_lo + u_bot * (f_hi - f_lo)

    b_lo = np.clip(f_bot / df, 0.0, n_bins - 1.0001)
    b_hi = np.clip(f_top / df, b_lo, n_bins - 1.0001)

    grid_db = np.empty((out_h, n_frames), dtype=np.float64)
    for y in range(out_h):
        lo_y = float(b_lo[y])
        hi_y = float(b_hi[y])
        if hi_y - lo_y <= 1.0:
            bf = 0.5 * (lo_y + hi_y)
            k0 = int(math.floor(bf))
            k1 = min(k0 + 1, n_bins - 1)
            fr = bf - k0
            grid_db[y] = (1.0 - fr) * mag_db[k0] + fr * mag_db[k1]
        else:
            k0 = max(0, int(math.floor(lo_y)))
            k1 = min(n_bins - 1, int(math.ceil(hi_y)))
            grid_db[y] = np.max(mag_db[k0 : k1 + 1], axis=0)

    lut = (colormaps["magma"](np.linspace(0.0, 1.0, 256))[:, :3] * 255.0).astype(np.uint8)
    norm = np.clip((grid_db - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    return np.ascontiguousarray(lut[(norm * 255.0).astype(np.uint8)]), rms_db


def mix_audio_to_stereo(audio: np.ndarray, is_ambisonics: bool = False) -> np.ndarray:
    """Mix 1..N channel audio cleanly to stereo for universal video playback."""
    if audio.ndim == 1:
        audio = audio[:, None]
    n_samples, n_ch = audio.shape
    out = np.zeros((n_samples, 2), dtype=np.float64)
    if is_ambisonics and n_ch == 4:
        for c, (ml, mr) in enumerate(BFORMAT_STEREO_MATRIX):
            out[:, 0] += audio[:, c] * ml
            out[:, 1] += audio[:, c] * mr
    elif n_ch == 1:
        out[:, 0] = audio[:, 0]
        out[:, 1] = audio[:, 0]
    elif n_ch == 2:
        out[:, 0] = audio[:, 0]
        out[:, 1] = audio[:, 1]
    else:
        pans = np.linspace(-0.65, 0.65, n_ch)
        for c in range(n_ch):
            ang = (pans[c] + 1.0) * (math.pi / 4.0)
            out[:, 0] += audio[:, c] * math.cos(ang)
            out[:, 1] += audio[:, c] * math.sin(ang)
    pk = float(np.max(np.abs(out)))
    target = 10.0 ** (-1.0 / 20.0)
    if pk > target:
        out *= target / pk
    return out


def export_video_ffmpeg(
    rgba: Optional[np.ndarray],
    audio: np.ndarray,
    sr: int,
    labels: List[str],
    out_video: Path,
    scale: str = "notes",
    fmin_hz: float = 130.81,
    fmax_hz: float = 1567.98,
    n_fft: int = 4096,
    hop: int = 512,
    title: str = "Beluga",
    is_ambisonics: bool = False,
    stereo_audio: Optional[np.ndarray] = None,
    spec_rgbs: Optional[List[np.ndarray]] = None,
    rms_dbs: Optional[List[float]] = None,
    fps: int = 30,
    width: int = 1280,
    plots: str = "both",
    progress_cb=None,
) -> None:
    """
    Export a synchronized video (.mp4 / .webm / .mkv) showing the original/drawn score,
    per-channel spectrograms, or both stacked together with a smooth glowing cyan playhead
    sweeping in exact sync with the synthesized audio, encoded via ffmpeg.

    plots: 'both' (score + spectrograms), 'image' (input image only), or 'spectrogram' (spectrograms only).
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg was not found in PATH. Please install ffmpeg to export video.")

    plots = str(plots).strip().lower()
    if plots not in ("both", "image", "spectrogram"):
        raise ValueError(f"Unsupported video plots mode: {plots!r}. Choose 'both', 'image', or 'spectrogram'.")
    include_image = plots in ("both", "image")
    include_spec = plots in ("both", "spectrogram")
    if include_image and rgba is None:
        raise ValueError("Input image RGBA array is required when video plots includes 'image'.")

    if audio.ndim == 1:
        audio = audio[:, None]
    n_samples, n_ch = audio.shape
    st_audio = stereo_audio if stereo_audio is not None else mix_audio_to_stereo(audio, is_ambisonics=is_ambisonics)
    duration = len(st_audio) / float(sr)
    fps = max(10, min(60, int(fps)))
    # Ensure even width (required by yuv420p / H.264)
    W = max(640, int(width) & ~1)

    panel_entries: List[Tuple[str, Optional[int]]] = []
    if include_image:
        panel_entries.append(("image", None))
    if include_spec:
        for c in range(n_ch):
            panel_entries.append(("spec", c))
    n_panels = len(panel_entries)

    # Compute layout geometry (always even total height for yuv420p!)
    top_bar = 38
    left_m = 70
    right_m = 22
    header_h = 22
    gap = 12
    bottom_axis = 30
    plot_x = left_m
    plot_w = W - left_m - right_m

    # Target crisp 16:9-friendly panel heights based on visible panel count
    if n_panels == 1:
        panel_h = 560
    elif n_panels == 2:
        panel_h = 260
    elif n_panels == 3:
        panel_h = 195
    elif n_panels == 4:
        panel_h = 155
    else:
        panel_h = 132
    H_raw = top_bar + n_panels * (header_h + panel_h) + (n_panels - 1) * gap + bottom_axis + 8
    H = H_raw + (H_raw % 2)  # exact even height

    # Compute per-channel spectrograms if needed and not pre-supplied
    if include_spec and (spec_rgbs is None or rms_dbs is None or len(spec_rgbs) != n_ch):
        spec_rgbs = []
        rms_dbs = []
        spec_out_h = max(512, panel_h)
        for c in range(n_ch):
            rgb, rms_db = _render_magma_spec_rgb(
                audio[:, c], sr=sr, n_fft=n_fft, hop=hop,
                scale=scale, fmin_hz=fmin_hz, fmax_hz=fmax_hz, out_h=spec_out_h,
            )
            spec_rgbs.append(rgb)
            rms_dbs.append(rms_db)

    # Build static backdrop once with PIL
    bg = Image.new("RGB", (W, H), (22, 24, 29))
    draw = ImageDraw.Draw(bg)
    font_title = _load_ttf_font(15, mono=False)
    font_hdr = _load_ttf_font(12, mono=False)
    font_tick = _load_ttf_font(11, mono=True)
    font_tc = _load_ttf_font(14, mono=True)

    # Top title bar
    draw.rectangle([0, 0, W, top_bar - 2], fill=(28, 32, 40))
    draw.line([(0, top_bar - 2), (W, top_bar - 2)], fill=(48, 55, 70), width=1)
    mode_str = "Ambisonics B-Format (FuMa)" if is_ambisonics else f"{n_ch} ch"
    draw.text((16, 10), f"Beluga  —  {title}   ({scale}: {fmin_hz:.1f}–{fmax_hz:.1f} Hz | {mode_str})",
              fill=(228, 234, 244), font=font_title)

    ticks = _compute_freq_ticks_video(scale, fmin_hz, fmax_hz, panel_h)
    df_hz = sr / float(max(1, n_fft))

    panel_ys: List[int] = []
    cur_y = top_bar + 6
    for kind, ch_idx in panel_entries:
        py = cur_y + header_h
        panel_ys.append(py)
        if kind == "image":
            assert rgba is not None
            draw.text((plot_x, py - 17), f"Score / Canvas ({title})", fill=(220, 226, 238), font=font_hdr)
            # Composite RGBA over checkerboard (visible when transparent)
            rgba_u8 = np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8)
            src_im = Image.fromarray(rgba_u8, mode="RGBA").resize((plot_w, panel_h), Image.Resampling.LANCZOS)
            # Build fast checkerboard tile
            yy = (np.arange(panel_h) // 10)[:, None]
            xx = (np.arange(plot_w) // 10)[None, :]
            chk = np.where(((xx + yy) & 1) == 1, 196, 216).astype(np.uint8)
            chk_im = Image.fromarray(np.repeat(chk[:, :, None], 3, axis=2), mode="RGB").convert("RGBA")
            comp = Image.alpha_composite(chk_im, src_im).convert("RGB")
            bg.paste(comp, (plot_x, py))
        else:
            assert ch_idx is not None and spec_rgbs is not None and rms_dbs is not None
            c = ch_idx
            hdr_col = _label_rgb_tuple(labels[c])
            hdr_txt = f"Channel {c + 1} [{labels[c]}]  —  Spectrogram (RMS {rms_dbs[c]:.1f} dBFS)  [N={n_fft}, Δf={df_hz:.2f} Hz]"
            draw.text((plot_x, py - 17), hdr_txt, fill=hdr_col, font=font_hdr)
            sp_im = Image.fromarray(spec_rgbs[c], mode="RGB").resize((plot_w, panel_h), Image.Resampling.BILINEAR)
            bg.paste(sp_im, (plot_x, py))

        # Border + left pitch/frequency ticks
        draw.rectangle([plot_x, py, plot_x + plot_w - 1, py + panel_h - 1], outline=(68, 76, 92), width=1)
        for yf, tlbl in ticks:
            if -0.02 <= yf <= 1.02:
                ty = int(round(py + yf * (panel_h - 1)))
                draw.line([(plot_x - 5, ty), (plot_x, ty)], fill=(120, 130, 150), width=1)
                bbox = draw.textbbox((0, 0), tlbl, font=font_tick)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                draw.text((plot_x - 8 - tw, ty - th // 2 - 1), tlbl, fill=(176, 184, 198), font=font_tick)

        cur_y = py + panel_h + gap

    top_cursor_y = panel_ys[0]
    bot_cursor_y = panel_ys[-1] + panel_h - 1

    # Shared bottom time axis
    axis_y = bot_cursor_y + 2
    target_ticks = max(5, min(16, plot_w // 95))
    raw_step = duration / float(target_ticks)
    nice_steps = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0]
    t_step = nice_steps[-1]
    for s in nice_steps:
        if s >= raw_step:
            t_step = s
            break
    t_val = 0.0
    while t_val <= duration + 1e-6:
        frac = min(1.0, t_val / max(duration, 1e-6))
        tx = int(round(plot_x + frac * (plot_w - 1)))
        draw.line([(tx, bot_cursor_y), (tx, axis_y + 4)], fill=(120, 130, 150), width=1)
        tlbl = f"{t_val:.1f}s"
        bbox = draw.textbbox((0, 0), tlbl, font=font_tick)
        tw = bbox[2] - bbox[0]
        draw.text((tx - tw // 2, axis_y + 6), tlbl, fill=(176, 184, 198), font=font_tick)
        t_val += t_step

    base_arr = np.asarray(bg, dtype=np.uint8)
    tc_box = (W - 210, 5, W - 12, top_bar - 7)
    tc_w = tc_box[2] - tc_box[0]
    tc_h = tc_box[3] - tc_box[1]

    def fmt_tc(sec: float) -> str:
        m = int(sec // 60)
        s = sec % 60.0
        return f"{m:02d}:{s:05.2f}"

    dur_str = fmt_tc(duration)
    out_video = Path(out_video)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    ext = out_video.suffix.lower()

    with tempfile.TemporaryDirectory() as td:
        tmp_wav = Path(td) / "mux_audio.wav"
        _write_wav(tmp_wav, sr, st_audio, bit_depth=16)

        cmd = [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
            "-i", str(tmp_wav),
        ]
        if ext == ".webm":
            cmd += ["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0", "-pix_fmt", "yuv420p",
                    "-c:a", "libopus", "-b:a", "160k", "-shortest", str(out_video)]
        else:
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(out_video)]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        n_frames = max(1, int(math.ceil(duration * fps)))
        halo_color = np.array([0.0, 230.0, 255.0], dtype=np.float32)

        try:
            assert proc.stdin is not None
            for f_idx in range(n_frames):
                t_sec = min(duration, f_idx / float(fps))
                frac = t_sec / max(duration, 1e-6)
                cx = int(round(plot_x + frac * (plot_w - 1)))

                frame = base_arr.copy()

                # Soft 5px cyan glow halo across all stacked panels
                x0 = max(plot_x, cx - 2)
                x1 = min(plot_x + plot_w, cx + 3)
                region = frame[top_cursor_y : bot_cursor_y + 1, x0:x1].astype(np.float32)
                frame[top_cursor_y : bot_cursor_y + 1, x0:x1] = np.clip(
                    0.72 * region + 0.28 * halo_color, 0, 255
                ).astype(np.uint8)

                # Crisp 2px bright cyan center cursor line
                cx0 = max(plot_x, cx)
                cx1 = min(plot_x + plot_w, cx + 2)
                frame[top_cursor_y : bot_cursor_y + 1, cx0:cx1] = (80, 245, 255)

                # Top playhead marker triangle above Panel 0
                for dy in range(7):
                    half_w = 6 - dy
                    ty = top_cursor_y - 7 + dy
                    if 0 <= ty < H:
                        tx0 = max(0, cx - half_w)
                        tx1 = min(W, cx + half_w + 1)
                        frame[ty, tx0:tx1] = (80, 245, 255)

                # Live updating timecode badge in top-right corner
                tc_im = Image.new("RGB", (tc_w, tc_h), (18, 21, 28))
                tc_draw = ImageDraw.Draw(tc_im)
                tc_draw.rectangle([0, 0, tc_w - 1, tc_h - 1], outline=(52, 62, 78), width=1)
                tc_txt = f"{fmt_tc(t_sec)} / {dur_str}"
                bbox = tc_draw.textbbox((0, 0), tc_txt, font=font_tc)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                tc_draw.text(((tc_w - tw) // 2, (tc_h - th) // 2 - 1), tc_txt, fill=(80, 245, 255), font=font_tc)
                frame[tc_box[1] : tc_box[3], tc_box[0] : tc_box[2]] = np.asarray(tc_im, dtype=np.uint8)

                proc.stdin.write(frame.tobytes())
                if progress_cb is not None and (f_idx % max(1, fps // 3) == 0 or f_idx == n_frames - 1):
                    progress_cb(f_idx + 1, n_frames)

            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr else b""
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg exited with code {ret}: {stderr_bytes.decode('utf-8', errors='replace')}")
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            raise


# ---------------------------------------------------------------------------
# High-level Python API & CLI
# ---------------------------------------------------------------------------

def synthesize_image_to_audio(
    input_path: str,
    output_wav: str,
    duration: float = 10.0,
    scale: str = "notes",
    fmin: Optional[str] = None,
    fmax: Optional[str] = None,
    channels: Optional[List[str]] = None,
    polarity: str = "auto",
    bg: str = "auto",
    color_mode: str = "unmix",
    color_sharpness: float = 4.0,
    sr: int = 48000,
    n_fft: int = 4096,
    hop: Optional[int] = None,
    phase: str = "griffin-lim",
    griffin_lim_iters: int = 32,
    timbre: str = "pure",
    octave_shift: float = 0.0,
    spectral_tilt: float = 0.0,
    time_scale: float = 1.0,
    pitch_scale: float = 1.0,
    pitch_anchor: str = "center",
    freq_shift_hz: float = 0.0,
    reverse_time: bool = False,
    invert_pitch: bool = False,
    time_shift: float = 0.0,
    shear: float = 0.0,
    threshold: float = 0.0,
    gamma: float = 1.0,
    blur_px: float = 0.0,
    equal_loudness: bool = True,
    normalize_mode: str = "global",
    peak_db: float = -1.0,
    bit_depth: int = 16,
    dpi: int = 200,
    svg_width: Optional[int] = None,
    pdf_page: int = 1,
    crop: Optional[Tuple[float, float, float, float]] = None,
    ignore_text: bool = True,
    spectrogram_path: Optional[str] = None,
    show_input_in_plot: bool = False,
    split_channels: bool = False,
    video_path: Optional[str] = None,
    video_fps: int = 30,
    video_width: int = 1280,
    video_plots: str = "both",
) -> Tuple[np.ndarray, int, List[str]]:
    """
    Full pipeline: load image/SVG/PDF -> extract color/alpha channels -> map to STFT ->
    synthesize multi-channel audio via IFFT -> write WAV & verification spectrogram.
    """
    in_path = Path(input_path)
    out_path = Path(output_wav)
    if hop is None:
        hop = n_fft // 8  # high temporal resolution (e.g. 512 @ 4096 FFT)

    # Sensible defaults for frequency range per scale mode
    if fmin is None:
        fmin = "C3" if scale == "notes" else ("100" if scale == "log" else "0")
    if fmax is None:
        fmax = "G6" if scale == "notes" else ("8000" if scale == "log" else "8000")

    shift_mult = 2.0 ** octave_shift
    fmin_hz = parse_freq_or_note(fmin, scale) * shift_mult
    fmax_hz = min(sr / 2.0, parse_freq_or_note(fmax, scale) * shift_mult)
    eff_phase = "random" if timbre == "noise" else phase
    eff_iters = 0 if timbre == "noise" else griffin_lim_iters

    ch_list = channels if channels else ["luma"]

    print(f"[1/4] Loading {in_path} ...")
    rgba = load_input_image(in_path, dpi=dpi, svg_width=svg_width, pdf_page=pdf_page, crop=crop, ignore_text=ignore_text)
    print(f"      Image size: {rgba.shape[1]}x{rgba.shape[0]} RGBA")

    eff_duration = max(0.1, duration * max(0.1, time_scale))
    n_samples = int(round(eff_duration * sr))

    if color_mode == "ambisonics":
        print(f"[2/4] Ambisonics B-Format (FuMa: W=Alpha, X=R, Y=G, Z=B) ...")
        print(f"[3/4] Synthesizing phase-coherent FOA via IFFT (scale={scale}, {fmin_hz:.2f}–{fmax_hz:.2f} Hz, dur={eff_duration:.2f}s) ...")
        audio, labels, maps = synthesize_ambisonics_bformat(
            rgba, sr=sr, n_fft=n_fft, hop=hop, duration=eff_duration,
            scale=scale, fmin_hz=fmin_hz, fmax_hz=fmax_hz,
            phase_mode=eff_phase, n_iter=eff_iters, timbre=timbre, spectral_tilt=spectral_tilt,
            threshold=threshold, gamma=gamma, blur_px=blur_px, equal_loudness=equal_loudness,
            pitch_scale=pitch_scale, pitch_anchor=pitch_anchor, freq_shift_hz=freq_shift_hz,
            reverse_time=reverse_time, invert_pitch=invert_pitch, time_shift=time_shift, shear=shear,
        )
        n_ch = 4
        normalize_mode = "global"  # preserve exact W:X:Y:Z spatial ratios!
    else:
        print(f"[2/4] Extracting {len(ch_list)} channel(s): {', '.join(ch_list)} (mode={color_mode}, polarity={polarity}) ...")
        maps, labels, bg_rgb, is_dark = extract_channel_maps(
            rgba, ch_list, polarity=polarity, bg_spec=bg,
            color_mode=color_mode, color_sharpness=color_sharpness,
        )
        print(f"      Background RGB: ({bg_rgb[0]:.2f}, {bg_rgb[1]:.2f}, {bg_rgb[2]:.2f}) | dark-on-light={is_dark}")

        n_ch = len(maps)
        audio = np.zeros((n_samples, n_ch), dtype=np.float64)

        print(f"[3/4] Synthesizing via IFFT (scale={scale}, {fmin_hz:.2f}–{fmax_hz:.2f} Hz, dur={eff_duration:.2f}s, "
              f"timbre={timbre}, n_fft={n_fft}, hop={hop}, phase={eff_phase}, iters={eff_iters}) ...")
        for c in range(n_ch):
            m_max = float(np.max(maps[c]))
            m_mean = float(np.mean(maps[c]))
            print(f"      Ch {c + 1} [{labels[c]}]: map max={m_max:.3f}, mean={m_mean:.4f}")
            mag = map_image_to_stft_mag(
                maps[c], sr=sr, n_fft=n_fft, hop=hop, duration=eff_duration,
                scale=scale, fmin=fmin_hz, fmax=fmax_hz,
                threshold=threshold, gamma=gamma, blur_px=blur_px,
                equal_loudness=equal_loudness,
                pitch_scale=pitch_scale, pitch_anchor=pitch_anchor,
                freq_shift_hz=freq_shift_hz, reverse_time=reverse_time,
                invert_pitch=invert_pitch, time_shift=time_shift, shear=shear,
            )
            mag = apply_spectral_timbre(mag, timbre=timbre, spectral_tilt_db_per_oct=spectral_tilt, sr=sr)
            audio[:, c] = griffin_lim_istft(
                mag, sr=sr, n_fft=n_fft, hop=hop, n_samples=n_samples,
                phase_mode=eff_phase, n_iter=eff_iters, seed=100 + c,
            )

    # Normalize audio cleanly
    target_peak = 10.0 ** (peak_db / 20.0)
    if normalize_mode == "per-channel":
        for c in range(n_ch):
            pk = float(np.max(np.abs(audio[:, c])))
            if pk > 1e-12:
                audio[:, c] *= target_peak / pk
    else:
        pk = float(np.max(np.abs(audio)))
        if pk > 1e-12:
            audio *= target_peak / pk

    # Write WAV (16-bit PCM or 32-bit IEEE float)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_wav(out_path, sr, audio, bit_depth=bit_depth)
    print(f"[4/4] Wrote {n_ch}-channel WAV ({duration:.2f}s, {sr} Hz, {bit_depth}-bit): {out_path}")

    if split_channels and n_ch > 1:
        for c in range(n_ch):
            safe_lbl = re.sub(r"[^a-zA-Z0-9_-]+", "_", labels[c]).strip("_")
            ch_wav = out_path.with_name(f"{out_path.stem}_ch{c + 1}_{safe_lbl}{out_path.suffix}")
            _write_wav(ch_wav, sr, audio[:, c:c + 1], bit_depth=bit_depth)
            print(f"      Wrote split channel: {ch_wav}")

    if spectrogram_path is not None:
        spec_out = Path(spectrogram_path)
        spec_out.parent.mkdir(parents=True, exist_ok=True)
        plot_audio_spectrogram(
            audio, sr=sr, labels=labels, out_png=spec_out,
            scale=scale, fmin=fmin_hz, fmax=fmax_hz,
            n_fft=n_fft, hop=hop,
            input_maps=maps if show_input_in_plot else None,
        )
        print(f"      Wrote verification spectrogram: {spec_out}")

    if video_path is not None:
        vid_out = Path(video_path)
        print(f"      Rendering synchronized video via ffmpeg ({video_fps} fps, {video_width}px, plots={video_plots}): {vid_out} ...")
        export_video_ffmpeg(
            rgba=rgba, audio=audio, sr=sr, labels=labels, out_video=vid_out,
            scale=scale, fmin_hz=fmin_hz, fmax_hz=fmax_hz, n_fft=n_fft, hop=hop,
            title=in_path.name, is_ambisonics=(color_mode == "ambisonics"),
            fps=video_fps, width=video_width, plots=video_plots,
        )
        print(f"      Wrote synchronized video: {vid_out}")

    return audio, sr, labels


def _write_wav(path: Path, sr: int, audio: np.ndarray, bit_depth: int = 16) -> None:
    # Squeeze to 1D for mono WAV, keep (N, C) for multi-channel WAV
    data = audio[:, 0] if audio.shape[1] == 1 else audio
    if bit_depth == 32:
        wavfile.write(str(path), sr, data.astype(np.float32))
    else:
        rng = np.random.default_rng(7)
        dither = (rng.uniform(-1.0, 1.0, data.shape) + rng.uniform(-1.0, 1.0, data.shape)) / (2.0 * 32767.0)
        pcm16 = np.clip(np.round((data + dither) * 32767.0), -32768, 32767).astype(np.int16)
        wavfile.write(str(path), sr, pcm16)


def parse_crop_arg(s: Optional[str]) -> Optional[Tuple[float, float, float, float]]:
    if not s:
        return None
    parts = [float(p.strip()) for p in s.split(",")]
    if len(parts) != 4:
        raise ValueError("--crop must have 4 comma-separated numbers: x0,y0,x1,y1")
    return (parts[0], parts[1], parts[2], parts[3])


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Synthesize multi-channel audio from a bitmap, SVG, or PDF treated as a spectrogram (IFFT / ISTFT).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input", help="Input image path (.png, .jpg, .svg, .pdf, .tif, .bmp, ...)")
    p.add_argument("-o", "--output", default=None, help="Output WAV path (default: <input>_ifft.wav)")

    # Frequency / time mapping
    p.add_argument("--scale", choices=["notes", "log", "linear"], default="notes",
                   help="Vertical frequency axis scale: 'notes' (musical log pitch), 'log' (Hz), or 'linear' (Hz). Default: notes")
    p.add_argument("--fmin", default=None,
                   help="Bottom frequency or note (e.g. C3, do3, 48, 130.81). Defaults: C3 (notes), 100 (log), 0 (linear)")
    p.add_argument("--fmax", default=None,
                   help="Top frequency or note (e.g. G6, sol6, 91, 1567.98). Defaults: G6 (notes), 8000 (log/linear)")
    p.add_argument("-d", "--duration", type=float, default=10.0,
                   help="Output audio duration in seconds (default: 10.0)")

    # Multi-channel color mapping
    p.add_argument("-c", "--channels", default="luma",
                   help="Comma-separated list of color/alpha selectors for output audio channels (1 to 4+ channels). "
                        "Examples: 'luma', 'red,blue', 'blue,yellow,red,alpha', '#0055ff,#ffcc00,#ee2222,alpha', 'r,g,b,a'. "
                        "Default: luma")
    p.add_argument("--color-mode", choices=["unmix", "raw", "ambisonics"], default="unmix",
                   help="'unmix' separates colored inks cleanly; 'raw' reads literal RGBA channels; "
                        "'ambisonics' synthesizes phase-coherent FOA B-Format (W=Alpha, X=R, Y=G, Z=B). Default: unmix")
    p.add_argument("--polarity", choices=["auto", "dark", "light"], default="auto",
                   help="'dark' for dark lines on bright paper (scores), 'light' for bright traces on dark background, "
                        "'auto' to detect automatically. Default: auto")
    p.add_argument("--bg", default="auto",
                   help="Reference background color for unmixing: 'auto', 'white', 'black', or '#RRGGBB'. Default: auto")
    p.add_argument("--color-sharpness", type=float, default=4.0,
                   help="Angular selectivity when unmixing >3 RGB colors (default: 4.0)")
    p.add_argument("--split-channels", action="store_true",
                   help="Also export each audio channel as a separate mono WAV file")

    # Image preprocessing & cropping
    p.add_argument("--crop", default=None,
                   help="Optional crop box 'x0,y0,x1,y1' in normalized [0..1] coords or pixel coords (useful to exclude score margins)")
    p.add_argument("--threshold", type=float, default=0.0,
                   help="Intensity floor cutoff in [0..1] to suppress faint paper grain or gray gridlines (default: 0.0)")
    p.add_argument("--gamma", type=float, default=1.0,
                   help="Contrast exponent applied to intensity (>1 sharpens strong lines, <1 boosts faint lines). Default: 1.0")
    p.add_argument("--blur", type=float, default=0.0,
                   help="Optional Gaussian blur sigma in pixels before STFT mapping (default: 0.0)")
    p.add_argument("--dpi", type=int, default=200, help="Rasterization DPI for SVG/PDF inputs (default: 200)")
    p.add_argument("--svg-width", type=int, default=None, help="Optional target pixel width for SVG rasterization")
    p.add_argument("--pdf-page", type=int, default=1, help="Page number to render for PDF inputs (default: 1)")
    p.add_argument("--keep-text", action="store_true",
                   help="Include SVG/PDF text layers in synthesis (by default, text/metadata layers are ignored)")

    # IFFT / STFT parameters
    p.add_argument("--sr", type=int, default=48000, help="Audio sample rate in Hz (default: 48000)")
    p.add_argument("--nfft", type=int, default=4096, help="FFT size for IFFT/ISTFT (default: 4096)")
    p.add_argument("--hop", type=int, default=None, help="STFT hop size in samples (default: nfft // 8)")
    p.add_argument("--phase", choices=["griffin-lim", "random", "zero"], default="griffin-lim",
                   help="Phase reconstruction method (default: griffin-lim)")
    p.add_argument("--griffin-lim", type=int, default=32, dest="gl_iters",
                   help="Number of Griffin-Lim iterations (default: 32)")
    p.add_argument("--timbre", choices=["pure", "warm", "bright", "hollow", "noise"], default="pure",
                   help="Spectral timbre shaping before IFFT: pure, warm, bright, hollow, or noise (default: pure)")
    p.add_argument("--octave-shift", type=float, default=0.0,
                   help="Transpose frequency range by octaves (e.g. -1.0, +0.5, +1.0). Default: 0.0")
    p.add_argument("--spectral-tilt", type=float, default=0.0,
                   help="Spectral brightness tilt in dB/octave (e.g. -3 warm, +3 bright). Default: 0.0")
    p.add_argument("--time-scale", type=float, default=1.0,
                   help="Independent horizontal time scale factor (0.25..4.0, stretches duration without changing pitch). Default: 1.0")
    p.add_argument("--pitch-scale", type=float, default=1.0,
                   help="Independent vertical pitch/interval scale factor (0.25..3.0). Default: 1.0")
    p.add_argument("--pitch-anchor", choices=["center", "bottom"], default="center",
                   help="Anchor point for vertical pitch scaling: 'center' or 'bottom'. Default: center")
    p.add_argument("--freq-shift-hz", type=float, default=0.0,
                   help="Linear frequency shift in Hz (inharmonic Bode-style shift). Default: 0.0")
    p.add_argument("--reverse-time", action="store_true",
                   help="Flip score horizontally (musical retrograde)")
    p.add_argument("--invert-pitch", action="store_true",
                   help="Flip score vertically (musical pitch inversion)")
    p.add_argument("--time-shift", type=float, default=0.0,
                   help="Circular horizontal time shift in [-0.5..+0.5]. Default: 0.0")
    p.add_argument("--shear", type=float, default=0.0,
                   help="2D time-to-pitch shear factor in [-1.0..+1.0]. Default: 0.0")
    p.add_argument("--no-equal-loudness", action="store_true",
                   help="Disable gentle perceptual frequency weighting")
    p.add_argument("--normalize", choices=["global", "per-channel"], default="global",
                   help="Peak normalization across all channels together ('global') or independently ('per-channel'). Default: global")
    p.add_argument("--peak-db", type=float, default=-1.0, help="Target peak level in dBFS (default: -1.0)")
    p.add_argument("--bit-depth", type=int, choices=[16, 32], default=16,
                   help="WAV output bit depth: 16 (PCM) or 32 (IEEE float). Default: 16")

    # Spectrogram & Video output
    p.add_argument("--spectrogram", default=None,
                   help="Output PNG path for generated audio spectrogram (default: <output>_spectrogram.png)")
    p.add_argument("--no-spectrogram", action="store_true",
                   help="Skip generating the verification spectrogram PNG")
    p.add_argument("--show-input", action="store_true",
                   help="Include the extracted input image channel maps next to the audio spectrograms")
    p.add_argument("--video", default=None,
                   help="Optional synchronized video export path (.mp4 or .webm) rendered via ffmpeg with moving playhead cursor")
    p.add_argument("--video-fps", type=int, default=30, help="Frame rate for --video export (default: 30)")
    p.add_argument("--video-width", type=int, default=1280, help="Pixel width for --video export (default: 1280)")
    p.add_argument("--video-plots", choices=["both", "image", "spectrogram"], default="both",
                   help="Which plot(s) to include in --video export: 'both' (input image + spectrograms), "
                        "'image' (input image only), or 'spectrogram' (spectrograms only). Default: both")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    out_wav = Path(args.output) if args.output else in_path.with_name(f"{in_path.stem}_ifft.wav")

    spec_path = None
    if not args.no_spectrogram:
        spec_path = args.spectrogram if args.spectrogram else str(out_wav.with_name(f"{out_wav.stem}_spectrogram.png"))

    ch_list = [tok.strip() for tok in args.channels.split(",") if tok.strip()]

    synthesize_image_to_audio(
        input_path=str(in_path),
        output_wav=str(out_wav),
        duration=args.duration,
        scale=args.scale,
        fmin=args.fmin,
        fmax=args.fmax,
        channels=ch_list,
        polarity=args.polarity,
        bg=args.bg,
        color_mode=args.color_mode,
        color_sharpness=args.color_sharpness,
        sr=args.sr,
        n_fft=args.nfft,
        hop=args.hop,
        phase=args.phase,
        griffin_lim_iters=args.gl_iters,
        timbre=args.timbre,
        octave_shift=args.octave_shift,
        spectral_tilt=args.spectral_tilt,
        time_scale=args.time_scale,
        pitch_scale=args.pitch_scale,
        pitch_anchor=args.pitch_anchor,
        freq_shift_hz=args.freq_shift_hz,
        reverse_time=args.reverse_time,
        invert_pitch=args.invert_pitch,
        time_shift=args.time_shift,
        shear=args.shear,
        threshold=args.threshold,
        gamma=args.gamma,
        blur_px=args.blur,
        equal_loudness=not args.no_equal_loudness,
        normalize_mode=args.normalize,
        peak_db=args.peak_db,
        bit_depth=args.bit_depth,
        dpi=args.dpi,
        svg_width=args.svg_width,
        pdf_page=args.pdf_page,
        crop=parse_crop_arg(args.crop),
        ignore_text=not args.keep_text,
        spectrogram_path=spec_path,
        show_input_in_plot=args.show_input,
        split_channels=args.split_channels,
        video_path=args.video,
        video_fps=args.video_fps,
        video_width=args.video_width,
        video_plots=args.video_plots,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
