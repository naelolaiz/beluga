#!/usr/bin/env python3
"""
beluga_qt.py — Beluga Interactive Qt Audio Player, IFFT Synthesizer & Direct Drawing Studio

Uses PyQt6 (or PySide6) as GUI backend.
Run:
  python3 beluga_qt.py [optional_image_or_pdf_path]
"""

import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import stft

# Import core synthesis engine from sibling module beluga.py
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import beluga as core

# Matplotlib colormap only (rendering is native Qt QPainter for 60 FPS smoothness!)
import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps

# Qt6 binding abstraction (PyQt6 preferred, PySide6 fallback)
try:
    from PyQt6 import QtCore, QtGui, QtWidgets
    QT_API = "PyQt6"
    Signal = QtCore.pyqtSignal
except ImportError:
    from PySide6 import QtCore, QtGui, QtWidgets
    QT_API = "PySide6"
    Signal = QtCore.Signal


# ---------------------------------------------------------------------------
# Helpers: Colormap, Axis Ticks, QImage <-> NumPy RGBA Conversions
# ---------------------------------------------------------------------------

_MAGMA_LUT = (colormaps["magma"](np.linspace(0.0, 1.0, 256))[:, :3] * 255.0).astype(np.uint8)

COLOR_PRESETS = [
    "luma", "blue", "yellow", "red", "alpha",
    "green", "cyan", "magenta", "orange", "purple", "black", "white",
    "inv_alpha", "r", "g", "b",
]


def spectrogram_to_rgb(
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

    # Adaptive dense display hop so large windows (e.g. N=65536 @ 4x) never stretch ~34 cols!
    disp_hop = min(hop, max(256, len(sig) // 220)) if len(sig) > 0 else hop
    freqs, _, Zxx = stft(sig, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - disp_hop, nfft=n_fft)
    mag_db = 20.0 * np.log10(np.abs(Zxx) + 1e-10)
    vmax = float(np.max(mag_db)) if rms > 1e-10 else 0.0
    vmin = vmax - dyn_range_db

    f_lo = max(1.0 if scale != "linear" else 0.0, fmin_hz)
    f_hi = min(sr / 2.0, fmax_hz)
    df = freqs[1] - freqs[0]
    n_bins = len(freqs)
    n_frames = mag_db.shape[1]

    # Compute pixel-edge frequencies so rows spanning >1 FFT bin (e.g. N=65536) use peak pooling!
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

    norm = np.clip((grid_db - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    lut_idx = (norm * 255.0).astype(np.uint8)
    rgb = _MAGMA_LUT[lut_idx]
    return np.ascontiguousarray(rgb), rms_db


def compute_freq_ticks(scale: str, fmin_hz: float, fmax_hz: float, panel_h: int = 220) -> List[Tuple[float, str]]:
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
        m_lo = int(math.ceil(core.freq_to_midi(f_lo)))
        m_hi = int(math.floor(core.freq_to_midi(f_hi)))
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
                ticks.append((freq_to_yfrac(f), core.midi_to_note_name(m)))
    elif scale == "log":
        candidates = [20, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 750, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 16000, 20000]
        last_y = -999.0
        for f in candidates:
            if f_lo <= f <= f_hi:
                yf = freq_to_yfrac(f)
                py = yf * panel_h
                if abs(py - last_y) < 16.0:
                    continue
                last_y = py
                lbl = f"{f / 1000:.1f}k" if f >= 1000 and f % 1000 != 0 else (f"{f // 1000}k" if f >= 1000 else str(f))
                ticks.append((yf, lbl))
    else:
        n_t = max(5, min(20, panel_h // 28))
        for f in np.linspace(f_lo, f_hi, n_t + 1):
            lbl = f"{f / 1000:.1f}k" if f >= 1000 else f"{int(round(f))}"
            ticks.append((freq_to_yfrac(float(f)), lbl))
    return ticks


def yfrac_to_freq(yfrac: float, scale: str, fmin_hz: float, fmax_hz: float) -> float:
    u = float(np.clip(1.0 - yfrac, 0.0, 1.0))
    f_lo = max(1.0 if scale != "linear" else 0.0, fmin_hz)
    if scale in ("log", "notes"):
        return math.exp(math.log(f_lo) + u * (math.log(fmax_hz) - math.log(f_lo)))
    return f_lo + u * (fmax_hz - f_lo)


def rgba_float_to_qimage_rgba(rgba: np.ndarray) -> QtGui.QImage:
    """Convert float64 RGBA [0,1] (H, W, 4) into an editable QImage (Format_RGBA8888)."""
    h, w, _ = rgba.shape
    u8 = np.ascontiguousarray(np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8))
    qimg = QtGui.QImage(u8.data, w, h, 4 * w, QtGui.QImage.Format.Format_RGBA8888)
    return qimg.copy()


def qimage_rgba_to_float(qimg: QtGui.QImage) -> np.ndarray:
    """Convert QImage to float64 RGBA [0,1] array of shape (H, W, 4)."""
    img = qimg.convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    bpl = img.bytesPerLine()
    ptr = img.constBits()
    if hasattr(ptr, "setsize"):
        ptr.setsize(h * bpl)
        buf = np.frombuffer(ptr, dtype=np.uint8).reshape((h, bpl))
    else:
        buf = np.frombuffer(ptr, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
    arr = buf[:, : w * 4].reshape((h, w, 4)).copy()
    return arr.astype(np.float64) / 255.0


def rgb_u8_to_qimage(rgb: np.ndarray) -> QtGui.QImage:
    h, w, _ = rgb.shape
    u8 = np.ascontiguousarray(rgb)
    qimg = QtGui.QImage(u8.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888)
    return qimg.copy()


def channel_spec_to_qcolor(spec: str, bg_mode: str = "white") -> QtGui.QColor:
    s = spec.strip().lower()
    if s in ("luma", "gray", "grey", "ink", "intensity"):
        return QtGui.QColor(255, 255, 255) if bg_mode == "black" else QtGui.QColor(17, 17, 17)
    if s in ("alpha", "inv_alpha", "a"):
        return QtGui.QColor(255, 255, 255)
    if s == "r":
        return QtGui.QColor(255, 0, 0)
    if s == "g":
        return QtGui.QColor(0, 255, 0)
    if s == "b":
        return QtGui.QColor(0, 0, 255)
    if s in core.NAMED_COLORS:
        r, g, b = core.NAMED_COLORS[s]
        return QtGui.QColor(int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
    parsed = core.parse_hex_color(s)
    if parsed:
        r, g, b = parsed
        return QtGui.QColor(int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
    return QtGui.QColor(17, 17, 17)


# ---------------------------------------------------------------------------
# Streaming Real-Time Multi-Channel Audio Engine (sounddevice or pw-play/paplay/aplay)
# ---------------------------------------------------------------------------

# FuMa B-Format [W, X, Y, Z] -> stereo cardioid monitor matrix (gainL, gainR)
BFORMAT_STEREO_MATRIX = (
    (0.7071,  0.7071),  # W (Omni)
    (0.25,    0.25),    # X (Front/Back cardioid bias)
    (0.65,   -0.65),    # Y (Left + / Right -)
    (0.12,    0.12),    # Z (subtle elevation cue on stereo monitor)
)


class StreamingAudioPlayer:
    def __init__(self):
        self._lock = threading.Lock()
        self.audio: Optional[np.ndarray] = None
        self.sr: int = 48000
        self.n_ch: int = 0
        self.ambisonics_decode: bool = False

        self.gains: List[float] = [1.0, 1.0, 1.0, 1.0]
        self.pans: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.mutes: List[bool] = [False, False, False, False]
        self.solos: List[bool] = [False, False, False, False]
        self.master_gain: float = 0.85
        self.loop: bool = False
        self.playback_rate: float = 1.0

        self._playing: bool = False
        self._pos_samples: float = 0.0
        self._play_start_samples: float = 0.0
        self._play_start_wall: float = 0.0
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._sd_stream = None
        self.backend_name = self._detect_backend()

    def _detect_backend(self) -> str:
        try:
            import sounddevice  # type: ignore  # noqa: F401
            return "sounddevice"
        except Exception:
            pass
        for cmd in ("pw-play", "paplay", "aplay", "play"):
            if shutil.which(cmd):
                return cmd
        return "none"

    def set_audio(self, audio: np.ndarray, sr: int) -> None:
        self.stop()
        with self._lock:
            self.audio = np.asarray(audio, dtype=np.float64)
            if self.audio.ndim == 1:
                self.audio = self.audio[:, None]
            self.sr = int(sr)
            self.n_ch = self.audio.shape[1]
            self._pos_samples = 0

    @property
    def duration(self) -> float:
        if self.audio is None or self.sr <= 0:
            return 0.0
        return len(self.audio) / float(self.sr)

    @property
    def is_playing(self) -> bool:
        return self._playing

    def set_playback_rate(self, rate: float) -> None:
        r = float(np.clip(rate, 0.25, 2.0))
        with self._lock:
            if self._playing and self.audio is not None and self.sr > 0:
                now = time.monotonic()
                elapsed = max(0.0, now - self._play_start_wall) * self.playback_rate
                cur = self._play_start_samples + elapsed * self.sr
                total = len(self.audio)
                if self.loop and total > 0:
                    cur = cur % total
                else:
                    cur = min(cur, float(total))
                self._play_start_samples = cur
                self._play_start_wall = now
            self.playback_rate = r

    def current_time(self) -> float:
        with self._lock:
            if self.audio is None or self.sr <= 0:
                return 0.0
            if not self._playing:
                return self._pos_samples / float(self.sr)
            elapsed = max(0.0, time.monotonic() - self._play_start_wall) * self.playback_rate
            t = (self._play_start_samples / float(self.sr)) + elapsed
            dur = len(self.audio) / float(self.sr)
            if self.loop and dur > 0:
                return t % dur
            return min(t, dur)

    def _mix_block(self, start: float, count: int) -> Tuple[np.ndarray, float, bool]:
        with self._lock:
            if self.audio is None or len(self.audio) == 0:
                return np.zeros((count, 2), dtype=np.float64), 0.0, True
            total = len(self.audio)
            any_solo = any(self.solos[:self.n_ch])
            ch_weights = []
            use_bformat = self.ambisonics_decode and self.n_ch == 4
            for c in range(self.n_ch):
                active = self.solos[c] if any_solo else (not self.mutes[c])
                g = (self.gains[c] if active else 0.0) * self.master_gain
                if use_bformat:
                    ml, mr = BFORMAT_STEREO_MATRIX[c]
                    ch_weights.append((g * ml, g * mr))
                else:
                    pan = float(np.clip(self.pans[c], -1.0, 1.0))
                    ang = (pan + 1.0) * (math.pi / 4.0)
                    ch_weights.append((g * math.cos(ang), g * math.sin(ang)))
            loop = self.loop
            rate = self.playback_rate

        # Fractional sample stepping with linear interpolation for live Tape Speed!
        idx = start + np.arange(count, dtype=np.float64) * rate
        finished = False
        if loop:
            idx = np.mod(idx, total)
            next_pos = float((start + count * rate) % total)
        else:
            valid_mask = idx < (total - 1)
            if not np.all(valid_mask):
                n_valid = int(np.sum(valid_mask))
                idx = idx[:n_valid]
                finished = True
                next_pos = float(total)
            else:
                next_pos = float(start + count * rate)

        n_out = len(idx)
        if n_out == 0:
            return np.zeros((0, 2), dtype=np.float64), next_pos, True

        i0 = np.floor(idx).astype(np.int64)
        i1 = np.minimum(i0 + 1, total - 1)
        fr = (idx - i0)[:, None]
        seg = (1.0 - fr) * self.audio[i0] + fr * self.audio[i1]  # (n_out, n_ch)

        out = np.zeros((n_out, 2), dtype=np.float64)
        for c, (wl, wr) in enumerate(ch_weights):
            if wl != 0.0:
                out[:, 0] += seg[:, c] * wl
            if wr != 0.0:
                out[:, 1] += seg[:, c] * wr

        out = np.tanh(out * 0.95) / 0.95
        return out, next_pos, finished

    def play(self, start_time: Optional[float] = None) -> None:
        if self.audio is None or len(self.audio) == 0 or self.backend_name == "none":
            return
        self.pause()
        with self._lock:
            if start_time is not None:
                self._pos_samples = int(np.clip(start_time * self.sr, 0, len(self.audio) - 1))
            elif self._pos_samples >= len(self.audio) - 1:
                self._pos_samples = 0
            self._playing = True
            self._play_start_samples = self._pos_samples
            self._play_start_wall = time.monotonic()
            self._stop_evt.clear()

        if self.backend_name == "sounddevice":
            self._start_sounddevice()
        else:
            self._thread = threading.Thread(target=self._pipe_worker, daemon=True)
            self._thread.start()

    def pause(self) -> None:
        if self._playing:
            cur_t = self.current_time()
            with self._lock:
                self._pos_samples = int(np.clip(cur_t * self.sr, 0, max(0, len(self.audio) - 1))) if self.audio is not None else 0
                self._playing = False
        self._stop_evt.set()
        self._cleanup_backend()

    def stop(self) -> None:
        self.pause()
        with self._lock:
            self._pos_samples = 0

    def seek(self, time_sec: float) -> None:
        was_playing = self._playing
        if self.audio is None:
            return
        t = float(np.clip(time_sec, 0.0, self.duration))
        if was_playing:
            self.play(start_time=t)
        else:
            with self._lock:
                self._pos_samples = int(np.clip(t * self.sr, 0, max(0, len(self.audio) - 1)))

    def _cleanup_backend(self) -> None:
        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=0.4)
            self._thread = None

    def _start_sounddevice(self) -> None:
        import sounddevice as sd  # type: ignore

        def callback(outdata, frames, time_info, status):
            if self._stop_evt.is_set():
                outdata[:] = 0
                raise sd.CallbackStop()
            block, next_pos, finished = self._mix_block(self._pos_samples, frames)
            self._pos_samples = next_pos
            if len(block) < frames:
                outdata[:len(block)] = block.astype(np.float32)
                outdata[len(block):] = 0
            else:
                outdata[:] = block.astype(np.float32)
            if finished:
                self._playing = False
                raise sd.CallbackStop()

        self._sd_stream = sd.OutputStream(
            samplerate=self.sr, channels=2, dtype="float32", blocksize=1024, callback=callback
        )
        self._sd_stream.start()

    def _pipe_worker(self) -> None:
        sr = self.sr
        if self.backend_name == "pw-play":
            cmd = ["pw-play", "--raw", f"--rate={sr}", "--channels=2", "--format=s16", "-"]
        elif self.backend_name == "paplay":
            cmd = ["paplay", "--raw", f"--rate={sr}", "--channels=2", "--format=s16le", "--latency-msec=40"]
        elif self.backend_name == "aplay":
            cmd = ["aplay", "-q", "-t", "raw", "-r", str(sr), "-c", "2", "-f", "S16_LE"]
        else:
            cmd = ["play", "-q", "-t", "raw", "-r", str(sr), "-c", "2", "-e", "signed-integer", "-b", "16", "-"]

        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._proc = proc
        except Exception:
            self._playing = False
            return

        chunk = 1024
        pos = self._pos_samples
        self._play_start_samples = pos
        self._play_start_wall = time.monotonic()

        try:
            while not self._stop_evt.is_set() and proc.poll() is None:
                block, next_pos, finished = self._mix_block(pos, chunk)
                pos = next_pos
                self._pos_samples = pos
                if len(block) > 0 and proc.stdin:
                    pcm = np.clip(np.round(block * 32767.0), -32768, 32767).astype("<i2")
                    proc.stdin.write(pcm.tobytes())
                    proc.stdin.flush()
                if finished:
                    if proc.stdin:
                        proc.stdin.close()
                    while proc.poll() is None and not self._stop_evt.is_set():
                        time.sleep(0.02)
                    break
        except (BrokenPipeError, OSError):
            pass
        finally:
            if not self._stop_evt.is_set():
                self._playing = False


# ---------------------------------------------------------------------------
# Background Synthesis Worker Thread (supports direct in-memory RGBA canvas!)
# ---------------------------------------------------------------------------

class SynthWorker(QtCore.QThread):
    progress = Signal(str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, params: dict):
        super().__init__()
        self.params = params

    def run(self):
        try:
            p = self.params
            if p.get("rgba") is not None:
                rgba = p["rgba"]
            else:
                self.progress.emit("Loading image / SVG / PDF...")
                rgba = core.load_input_image(
                    Path(p["input_path"]), dpi=p["dpi"], pdf_page=p["pdf_page"], crop=p["crop"],
                    ignore_text=bool(p.get("ignore_text", True)),
                )

            scale = p["scale"]
            sr = p["sr"]
            n_fft = p["n_fft"]
            hop = p["hop"]
            time_scale = max(0.1, float(p.get("time_scale", 1.0)))
            duration = max(0.1, float(p["duration"]) * time_scale)
            shift_mult = 2.0 ** p["octave_shift"]
            fmin_hz = core.parse_freq_or_note(p["fmin"], scale) * shift_mult
            fmax_hz = min(sr / 2.0, core.parse_freq_or_note(p["fmax"], scale) * shift_mult)

            eff_phase = "random" if p["timbre"] == "noise" else p["phase"]
            eff_iters = 0 if p["timbre"] == "noise" else p["gl_iters"]
            is_ambisonics = (p["color_mode"] == "ambisonics")

            if is_ambisonics:
                self.progress.emit("Synthesizing 4-ch Ambisonics B-Format (W=Alpha, X/Y/Z=R/G/B)...")
                audio, labels, maps = core.synthesize_ambisonics_bformat(
                    rgba, sr=sr, n_fft=n_fft, hop=hop, duration=duration,
                    scale=scale, fmin_hz=fmin_hz, fmax_hz=fmax_hz,
                    phase_mode=eff_phase, n_iter=eff_iters,
                    timbre=p["timbre"], spectral_tilt=p["spectral_tilt"],
                    threshold=p["threshold"], gamma=p["gamma"], blur_px=p["blur"],
                    equal_loudness=p["equal_loudness"],
                    pitch_scale=float(p.get("pitch_scale", 1.0)),
                    pitch_anchor=str(p.get("pitch_anchor", "center")),
                    freq_shift_hz=float(p.get("freq_shift_hz", 0.0)),
                    reverse_time=bool(p.get("reverse_time", False)),
                    invert_pitch=bool(p.get("invert_pitch", False)),
                    time_shift=float(p.get("time_shift", 0.0)),
                    shear=float(p.get("shear", 0.0)),
                )
                n_ch = 4
                bg_rgb = np.array([0.0, 0.0, 0.0])
                is_dark = False
            else:
                self.progress.emit(f"Extracting {len(p['channels'])} channel(s)...")
                maps, labels, bg_rgb, is_dark = core.extract_channel_maps(
                    rgba, p["channels"],
                    polarity=p["polarity"], bg_spec=p["bg"], color_mode=p["color_mode"],
                )

                n_samples = int(round(duration * sr))
                n_ch = len(maps)
                audio = np.zeros((n_samples, n_ch), dtype=np.float64)

                for c in range(n_ch):
                    self.progress.emit(f"Synthesizing Ch {c + 1}/{n_ch} [{labels[c]}] via IFFT...")
                    mag = core.map_image_to_stft_mag(
                        maps[c], sr=sr, n_fft=n_fft, hop=hop, duration=duration,
                        scale=scale, fmin=fmin_hz, fmax=fmax_hz,
                        threshold=p["threshold"], gamma=p["gamma"], blur_px=p["blur"],
                        equal_loudness=p["equal_loudness"],
                        pitch_scale=float(p.get("pitch_scale", 1.0)),
                        pitch_anchor=str(p.get("pitch_anchor", "center")),
                        freq_shift_hz=float(p.get("freq_shift_hz", 0.0)),
                        reverse_time=bool(p.get("reverse_time", False)),
                        invert_pitch=bool(p.get("invert_pitch", False)),
                        time_shift=float(p.get("time_shift", 0.0)),
                        shear=float(p.get("shear", 0.0)),
                    )
                    mag = core.apply_spectral_timbre(
                        mag, timbre=p["timbre"], spectral_tilt_db_per_oct=p["spectral_tilt"], sr=sr
                    )
                    audio[:, c] = core.griffin_lim_istft(
                        mag, sr=sr, n_fft=n_fft, hop=hop, n_samples=n_samples,
                        phase_mode=eff_phase, n_iter=eff_iters, seed=100 + c,
                    )

            # Always global-normalize Ambisonics so exact W:X:Y:Z spatial ratios are preserved!
            eff_norm = "global" if is_ambisonics else p["normalize"]
            target_peak = 10.0 ** (-1.0 / 20.0)
            if eff_norm == "per-channel":
                for c in range(n_ch):
                    pk = float(np.max(np.abs(audio[:, c])))
                    if pk > 1e-12:
                        audio[:, c] *= target_peak / pk
            else:
                pk = float(np.max(np.abs(audio)))
                if pk > 1e-12:
                    audio *= target_peak / pk

            self.progress.emit("Computing per-channel spectrograms...")
            spec_rgbs = []
            rms_dbs = []
            for c in range(n_ch):
                rgb, rms_db = spectrogram_to_rgb(
                    audio[:, c], sr=sr, n_fft=n_fft, hop=hop,
                    scale=scale, fmin_hz=fmin_hz, fmax_hz=fmax_hz, out_h=512,
                )
                spec_rgbs.append(rgb)
                rms_dbs.append(rms_db)

            self.finished_ok.emit({
                "rgba": rgba,
                "maps": maps,
                "labels": labels,
                "audio": audio,
                "sr": sr,
                "n_fft": n_fft,
                "hop": hop,
                "duration": duration,
                "scale": scale,
                "fmin_hz": fmin_hz,
                "fmax_hz": fmax_hz,
                "spec_rgbs": spec_rgbs,
                "rms_dbs": rms_dbs,
                "bg_rgb": bg_rgb,
                "is_dark": is_dark,
                "is_ambisonics": is_ambisonics,
            })
        except Exception as exc:
            self.failed.emit(str(exc))


class VideoExportWorker(QtCore.QThread):
    progress = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, kwargs: dict):
        super().__init__()
        self.kwargs = kwargs

    def run(self):
        try:
            out_path = Path(self.kwargs["out_video"])
            def _cb(done: int, total: int):
                pct = int(round(100.0 * done / max(1, total)))
                self.progress.emit(f"Exporting video via ffmpeg… {pct}% ({done}/{total} frames)")
            core.export_video_ffmpeg(**self.kwargs, progress_cb=_cb)
            self.finished_ok.emit(str(out_path))
        except Exception as exc:
            self.failed.emit(str(exc))


# ---------------------------------------------------------------------------
# Ambisonics 3D Spatial Brush Helper & Interactive Radar Pad Widget
# ---------------------------------------------------------------------------

def ambi_dir_to_vec_qcolor(az_deg: float, el_deg: float, radius: float = 1.0) -> Tuple[float, float, float, QtGui.QColor]:
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    r = float(np.clip(radius, 0.0, 1.0))
    cos_el = math.cos(el)
    x = r * cos_el * math.cos(az)
    y = r * cos_el * math.sin(az)
    z = r * math.sin(el)
    cr = int(round(np.clip(0.5 * (x + 1.0), 0.0, 1.0) * 255))
    cg = int(round(np.clip(0.5 * (y + 1.0), 0.0, 1.0) * 255))
    cb = int(round(np.clip(0.5 * (z + 1.0), 0.0, 1.0) * 255))
    return x, y, z, QtGui.QColor(cr, cg, cb)


class AmbisonicsRadarWidget(QtWidgets.QWidget):
    """Interactive top-down 2D Azimuth & Directivity radar pad (F=top, L=left, B=bottom, R=right)."""
    directionChanged = Signal(float, float)  # (az_deg, radius)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(62, 62)
        self.setCursor(QtCore.Qt.CursorShape.CrossCursor)
        self.az_deg: float = 0.0
        self.el_deg: float = 0.0
        self.radius: float = 1.0
        self._dragging: bool = False

    def set_state(self, az_deg: float, el_deg: float, radius: float) -> None:
        self.az_deg = float(az_deg)
        self.el_deg = float(el_deg)
        self.radius = float(np.clip(radius, 0.0, 1.0))
        self.update()

    def _update_from_pos(self, pos: QtCore.QPointF) -> None:
        cx, cy = self.width() * 0.5, self.height() * 0.5
        rad = max(1.0, min(cx, cy) - 5.0)
        sx = (pos.x() - cx) / rad
        sy = (pos.y() - cy) / rad
        x = -sy  # Front (+X) = UP
        y = -sx  # Left (+Y) = LEFT
        r = min(1.0, math.hypot(x, y))
        self.radius = 0.0 if r < 0.12 else r
        if r >= 0.05:
            self.az_deg = math.degrees(math.atan2(y, x))
        self.update()
        self.directionChanged.emit(self.az_deg, self.radius)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._dragging = True
            self._update_from_pos(event.position())

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._update_from_pos(event.position())

    def mouseReleaseEvent(self, event):
        self._dragging = False

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        cx, cy = self.width() * 0.5, self.height() * 0.5
        rad = min(cx, cy) - 4.0

        p.setBrush(QtGui.QColor(27, 33, 45))
        p.setPen(QtGui.QPen(QtGui.QColor(72, 85, 110), 1.4))
        p.drawEllipse(QtCore.QPointF(cx, cy), rad, rad)

        # Colored directional perimeter segments
        steps = 36
        rect_f = QtCore.QRectF(cx - rad + 1.5, cy - rad + 1.5, 2 * (rad - 1.5), 2 * (rad - 1.5))
        for i in range(steps):
            a0 = (i / steps) * 360.0
            _, _, _, col = ambi_dir_to_vec_qcolor(a0, self.el_deg, 1.0)
            p.setPen(QtGui.QPen(col, 2.8))
            # Qt startAngle: 0=3 o'clock, positive=CCW; Front (az=0) is 12 o'clock (90 deg)
            start_deg = 90.0 + a0
            p.drawArc(rect_f, int(round(start_deg * 16)), int(round((360.0 / steps) * 16)))

        # Crosshair & inner omni ring
        p.setPen(QtGui.QPen(QtGui.QColor(180, 195, 220, 65), 1.0))
        p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        p.drawEllipse(QtCore.QPointF(cx, cy), rad * 0.5, rad * 0.5)
        p.drawLine(QtCore.QPointF(cx - rad + 4, cy), QtCore.QPointF(cx + rad - 4, cy))
        p.drawLine(QtCore.QPointF(cx, cy - rad + 4), QtCore.QPointF(cx, cy + rad - 4))

        # Cardinal F/B/L/R labels
        p.setFont(QtGui.QFont("Sans Serif", 7, QtGui.QFont.Weight.Bold))
        p.setPen(QtGui.QColor(200, 212, 234))
        p.drawText(QtCore.QRectF(cx - 6, cy - rad + 2, 12, 11), QtCore.Qt.AlignmentFlag.AlignCenter, "F")
        p.drawText(QtCore.QRectF(cx - 6, cy + rad - 13, 12, 11), QtCore.Qt.AlignmentFlag.AlignCenter, "B")
        p.drawText(QtCore.QRectF(cx - rad + 2, cy - 6, 11, 12), QtCore.Qt.AlignmentFlag.AlignCenter, "L")
        p.drawText(QtCore.QRectF(cx + rad - 13, cy - 6, 11, 12), QtCore.Qt.AlignmentFlag.AlignCenter, "R")

        # Aim vector & handle
        x, y, _, col = ambi_dir_to_vec_qcolor(self.az_deg, self.el_deg, self.radius)
        px = cx - y * (rad - 5.0)
        py = cy - x * (rad - 5.0)
        p.setPen(QtGui.QPen(QtGui.QColor(80, 245, 255), 1.4))
        p.drawLine(QtCore.QPointF(cx, cy), QtCore.QPointF(px, py))
        p.setBrush(col)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 1.4))
        p.drawEllipse(QtCore.QPointF(px, py), 4.2, 4.2)


# ---------------------------------------------------------------------------
# Synchronized Vertically Stacked Drawing & Spectrogram Viewer Widget
# ---------------------------------------------------------------------------

class StackedSpectrogramWidget(QtWidgets.QWidget):
    """
    Renders:
      - Row 0     : Interactive editable RGBA canvas (with non-destructive pitch/time guide grid)
      - Rows 1..C : Per-channel synthesized audio spectrograms
    Drawing tools act on Row 0; Rows 1..C always scrub/seek the playhead immediately!
    """

    seekRequested = Signal(float)
    hoverChanged = Signal(str)
    canvasModified = Signal()
    historyChanged = Signal(bool, bool)  # (can_undo, can_redo)
    statusHint = Signal(str)
    zoomChanged = Signal(float, float)   # (zoom_x, zoom_y)
    wheelZoomXRequested = Signal(float, float)  # (factor, anchor_x_in_widget)

    LEFT_MARGIN = 62
    RIGHT_MARGIN = 16
    TOP_HEADER = 22
    BOTTOM_AXIS = 26
    PANEL_GAP = 14
    MAX_UNDO = 30

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(460)

        # Editable RGBA canvas + history
        self.work_qimg: Optional[QtGui.QImage] = None
        self.canvas_bg_mode: str = "white"  # "white" | "black" | "transparent"
        self.canvas_label: str = "Canvas"
        self.undo_stack: List[QtGui.QImage] = []
        self.redo_stack: List[QtGui.QImage] = []

        # Per-channel spectrograms
        self.spec_qimgs: List[QtGui.QImage] = []
        self.labels: List[str] = []
        self.rms_dbs: List[float] = []
        self.synth_sr: int = 48000
        self.synth_n_fft: int = 4096
        self.duration: float = 15.0
        self.scale: str = "notes"
        self.fmin_hz: float = 130.81
        self.fmax_hz: float = 1567.98
        self.freq_ticks: List[Tuple[float, str]] = compute_freq_ticks("notes", 130.81, 1567.98)

        # Drawing tool configuration
        self.tool: str = "brush"  # "scrub" | "brush" | "line" | "arc" | "curve" | "eraser"
        self.draw_color: QtGui.QColor = QtGui.QColor(17, 17, 17)
        self.brush_size: float = 5.0
        self.brush_opacity: float = 1.0
        self.brush_softness: float = 0.0
        self.arc_curvature: float = 0.42
        self.guide_grid: bool = True
        self.snap_pitch: bool = False
        # Ambisonics 360° orbit stroke state
        self.ambi_orbit_active: bool = False
        self.ambi_az_deg: float = 0.0
        self.ambi_el_deg: float = 0.0
        self.ambi_radius: float = 1.0

        # Active gesture state
        self.cursor_time: float = 0.0
        self._scrubbing: bool = False
        self._drawing: bool = False
        self._last_pt: Optional[QtCore.QPointF] = None
        self._start_pt: Optional[QtCore.QPointF] = None
        self._curr_pt: Optional[QtCore.QPointF] = None
        self._shift_down: bool = False
        self._alt_down: bool = False
        # 2-step quadratic Bézier curve state
        self._curve_stage: int = 0  # 0=idle, 1=drag start->end, 2=bend control point
        self._curve_p0: Optional[QtCore.QPointF] = None
        self._curve_p2: Optional[QtCore.QPointF] = None
        self._curve_ctrl: Optional[QtCore.QPointF] = None

        self._panel_rects: List[QtCore.QRect] = []
        self._checker_brush = self._make_checker_brush()

        # Independent View Scaling (Zoom X / Zoom Y + draggable bottom border)
        self.zoom_x: float = 1.0
        self.zoom_y: float = 1.0
        self._viewport_w: int = 860
        self._scroll_x: int = 0
        self._base_panel_h: int = 235
        self._hover_border_idx: int = -1
        self._resizing_y: bool = False
        self._resize_panel_idx: int = -1
        self._resize_start_global_y: float = 0.0
        self._resize_start_zoom_y: float = 1.0

    @staticmethod
    def _make_checker_brush() -> QtGui.QBrush:
        tile = QtGui.QPixmap(20, 20)
        p = QtGui.QPainter(tile)
        p.fillRect(0, 0, 20, 20, QtGui.QColor(216, 221, 230))
        p.fillRect(0, 0, 10, 10, QtGui.QColor(196, 203, 214))
        p.fillRect(10, 10, 10, 10, QtGui.QColor(196, 203, 214))
        p.end()
        return QtGui.QBrush(tile)

    # ---- Canvas Lifecycle & Undo/Redo ----
    def _push_undo(self):
        if self.work_qimg is None:
            return
        self.undo_stack.append(self.work_qimg.copy())
        if len(self.undo_stack) > self.MAX_UNDO:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self._emit_history()

    def _emit_history(self):
        self.historyChanged.emit(len(self.undo_stack) > 1, len(self.redo_stack) > 0)

    def create_blank_canvas(self, mode: str, width: int = 1000, height: int = 500) -> None:
        self.cancel_pending_curve()
        self.canvas_bg_mode = mode
        self.canvas_label = f"Drawn Canvas ({mode})"
        img = QtGui.QImage(width, height, QtGui.QImage.Format.Format_RGBA8888)
        if mode == "transparent":
            img.fill(QtGui.QColor(0, 0, 0, 0))
        elif mode == "black":
            img.fill(QtGui.QColor(0, 0, 0, 255))
        else:
            img.fill(QtGui.QColor(255, 255, 255, 255))
        self.work_qimg = img
        self.undo_stack = [img.copy()]
        self.redo_stack = []
        self._emit_history()
        self.update()

    def load_rgba_into_canvas(self, rgba: np.ndarray, label: str, scale: str, fmin_hz: float, fmax_hz: float, duration: float) -> None:
        self.cancel_pending_curve()
        self.work_qimg = rgba_float_to_qimage_rgba(rgba)
        self.canvas_label = label
        # Detect background mode for smart eraser
        alpha_frac = float(np.mean(rgba[..., 3] < 0.5))
        if alpha_frac > 0.15:
            self.canvas_bg_mode = "transparent"
        else:
            luma = 0.2126 * rgba[..., 0] + 0.7152 * rgba[..., 1] + 0.0722 * rgba[..., 2]
            self.canvas_bg_mode = "black" if float(np.median(luma)) < 0.5 else "white"
        self.undo_stack = [self.work_qimg.copy()]
        self.redo_stack = []
        self._emit_history()
        self.update_axis_params(scale, fmin_hz, fmax_hz, duration)
        self.spec_qimgs = []
        self.labels = []
        self.rms_dbs = []
        self.refresh_geometry()

    def set_zoom(self, zx: float, zy: float, emit: bool = False) -> None:
        self.zoom_x = float(np.clip(zx, 1.0, 12.0))
        self.zoom_y = float(np.clip(zy, 0.5, 5.0))
        self.refresh_geometry()
        if emit:
            self.zoomChanged.emit(self.zoom_x, self.zoom_y)

    def set_viewport_metrics(self, viewport_w: int, scroll_x: int) -> None:
        changed_w = abs(viewport_w - self._viewport_w) > 2
        self._viewport_w = max(320, int(viewport_w))
        self._scroll_x = max(0, int(scroll_x))
        if changed_w:
            self.refresh_geometry()
        else:
            self.update()

    def refresh_geometry(self) -> None:
        n_panels = (1 if self.work_qimg is not None else 0) + len(self.spec_qimgs)
        base_plot_w = max(200, self._viewport_w - self.LEFT_MARGIN - self.RIGHT_MARGIN - 4)
        plot_w = int(round(base_plot_w * self.zoom_x))
        total_w = self.LEFT_MARGIN + plot_w + self.RIGHT_MARGIN

        if n_panels <= 1:
            base_h = 300
        elif n_panels == 2:
            base_h = 235
        elif n_panels == 3:
            base_h = 195
        else:
            base_h = 170
        self._base_panel_h = base_h
        panel_h = max(68, int(round(base_h * self.zoom_y)))
        total_h = 380 if n_panels == 0 else (12 + n_panels * (self.TOP_HEADER + panel_h) + (n_panels - 1) * self.PANEL_GAP + self.BOTTOM_AXIS)
        self.freq_ticks = compute_freq_ticks(self.scale, self.fmin_hz, self.fmax_hz, panel_h)
        self.setMinimumSize(total_w, total_h)
        self.resize(total_w, total_h)
        self.update()

    def clear_canvas(self) -> None:
        if self.work_qimg is None:
            return
        self.cancel_pending_curve()
        if self.canvas_bg_mode == "transparent":
            self.work_qimg.fill(QtGui.QColor(0, 0, 0, 0))
        elif self.canvas_bg_mode == "black":
            self.work_qimg.fill(QtGui.QColor(0, 0, 0, 255))
        else:
            self.work_qimg.fill(QtGui.QColor(255, 255, 255, 255))
        self._push_undo()
        self.update()
        self.canvasModified.emit()

    def undo(self) -> None:
        if len(self.undo_stack) <= 1 or self.work_qimg is None:
            return
        self.cancel_pending_curve()
        self.redo_stack.append(self.undo_stack.pop())
        self.work_qimg = self.undo_stack[-1].copy()
        self._emit_history()
        self.update()
        self.canvasModified.emit()

    def redo(self) -> None:
        if not self.redo_stack or self.work_qimg is None:
            return
        self.cancel_pending_curve()
        nxt = self.redo_stack.pop()
        self.undo_stack.append(nxt)
        self.work_qimg = nxt.copy()
        self._emit_history()
        self.update()
        self.canvasModified.emit()

    def get_rgba_float(self) -> Optional[np.ndarray]:
        if self.work_qimg is None:
            return None
        return qimage_rgba_to_float(self.work_qimg)

    def set_tool(self, tool: str) -> None:
        self.cancel_pending_curve()
        self.tool = tool
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor if tool == "scrub" else QtCore.Qt.CursorShape.CrossCursor)
        self.update()

    def cancel_pending_curve(self) -> None:
        self._curve_stage = 0
        self._curve_p0 = None
        self._curve_p2 = None
        self._curve_ctrl = None
        self._drawing = False
        self._start_pt = None
        self._curr_pt = None

    def update_axis_params(self, scale: str, fmin_hz: float, fmax_hz: float, duration: float) -> None:
        self.scale = scale
        self.fmin_hz = float(fmin_hz)
        self.fmax_hz = float(fmax_hz)
        self.duration = float(duration)
        self.freq_ticks = compute_freq_ticks(self.scale, self.fmin_hz, self.fmax_hz)
        self.update()

    def set_synth_data(self, result: dict) -> None:
        if self.work_qimg is None and result.get("rgba") is not None:
            self.work_qimg = rgba_float_to_qimage_rgba(result["rgba"])
            self.undo_stack = [self.work_qimg.copy()]
            self.redo_stack = []
            self._emit_history()
        self.spec_qimgs = [rgb_u8_to_qimage(rgb) for rgb in result["spec_rgbs"]]
        self.labels = list(result["labels"])
        self.rms_dbs = list(result["rms_dbs"])
        self.synth_sr = int(result.get("sr", 48000))
        self.synth_n_fft = int(result.get("n_fft", 4096))
        self.update_axis_params(result["scale"], result["fmin_hz"], result["fmax_hz"], result["duration"])
        self.cursor_time = 0.0
        self.refresh_geometry()

    def set_cursor_time(self, t: float) -> None:
        if abs(t - self.cursor_time) > 1e-4:
            self.cursor_time = t
            self.update()

    def _stroke_color_at_x(self, work_x: float) -> QtGui.QColor:
        if self.ambi_orbit_active and self.work_qimg is not None and self.work_qimg.width() > 1:
            az = self.ambi_az_deg + (work_x / float(self.work_qimg.width())) * 360.0
            _, _, _, col = ambi_dir_to_vec_qcolor(az, self.ambi_el_deg, max(0.25, self.ambi_radius))
            return col
        return self.draw_color

    # ---- Programmatic Drawing Primitives (also usable from tests!) ----
    def _configure_painter(self, painter: QtGui.QPainter, is_eraser: bool = False, override_color: Optional[QtGui.QColor] = None) -> QtGui.QPen:
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        if is_eraser:
            if self.canvas_bg_mode == "transparent":
                painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_Clear)
                col = QtGui.QColor(0, 0, 0, 0)
            else:
                painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
                col = QtGui.QColor(0, 0, 0, 255) if self.canvas_bg_mode == "black" else QtGui.QColor(255, 255, 255, 255)
        else:
            painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
            col = QtGui.QColor(override_color if override_color is not None else self.draw_color)
            col.setAlphaF(float(np.clip(self.brush_opacity, 0.01, 1.0)))

        pen = QtGui.QPen(col, self.brush_size, QtCore.Qt.PenStyle.SolidLine,
                         QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        return pen

    def _stamp_soft_segment(self, painter: QtGui.QPainter, p0: QtCore.QPointF, p1: QtCore.QPointF, override_color: Optional[QtGui.QColor] = None):
        """Render soft radial-feathered stroke when brush_softness > 0."""
        dist = math.hypot(p1.x() - p0.x(), p1.y() - p0.y())
        rad = max(1.5, 0.5 * self.brush_size + self.brush_softness)
        steps = max(1, int(math.ceil(dist / max(1.0, rad * 0.25))))
        base_col = override_color if override_color is not None else self.draw_color
        col_c = QtGui.QColor(base_col)
        col_c.setAlphaF(float(np.clip(self.brush_opacity * 0.35, 0.02, 1.0)))
        col_edge = QtGui.QColor(base_col)
        col_edge.setAlphaF(0.0)

        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        for i in range(steps + 1):
            t = i / float(steps)
            cx = p0.x() + t * (p1.x() - p0.x())
            cy = p0.y() + t * (p1.y() - p0.y())
            grad = QtGui.QRadialGradient(cx, cy, rad)
            inner = max(0.05, min(0.85, (0.5 * self.brush_size) / rad))
            grad.setColorAt(0.0, col_c)
            grad.setColorAt(inner, col_c)
            grad.setColorAt(1.0, col_edge)
            painter.setBrush(QtGui.QBrush(grad))
            painter.drawEllipse(QtCore.QPointF(cx, cy), rad, rad)

    def draw_stroke_line(self, p0: QtCore.QPointF, p1: QtCore.QPointF, is_eraser: bool = False, commit: bool = True) -> None:
        if self.work_qimg is None:
            return
        painter = QtGui.QPainter(self.work_qimg)
        if not is_eraser and self.ambi_orbit_active and math.hypot(p1.x() - p0.x(), p1.y() - p0.y()) > 8.0:
            steps = 48
            for i in range(steps):
                t0 = i / float(steps)
                t1 = (i + 1) / float(steps)
                a = QtCore.QPointF(p0.x() + t0 * (p1.x() - p0.x()), p0.y() + t0 * (p1.y() - p0.y()))
                b = QtCore.QPointF(p0.x() + t1 * (p1.x() - p0.x()), p0.y() + t1 * (p1.y() - p0.y()))
                col = self._stroke_color_at_x(0.5 * (a.x() + b.x()))
                if self.brush_softness > 0.25:
                    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
                    self._stamp_soft_segment(painter, a, b, override_color=col)
                else:
                    self._configure_painter(painter, is_eraser=False, override_color=col)
                    painter.drawLine(a, b)
        else:
            col = None if is_eraser else self._stroke_color_at_x(0.5 * (p0.x() + p1.x()))
            if not is_eraser and self.brush_softness > 0.25:
                painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
                self._stamp_soft_segment(painter, p0, p1, override_color=col)
            else:
                self._configure_painter(painter, is_eraser=is_eraser, override_color=col)
                painter.drawLine(p0, p1)
        painter.end()
        if commit:
            self._push_undo()
            self.update()
            self.canvasModified.emit()

    def draw_stroke_quad(self, p0: QtCore.QPointF, ctrl: QtCore.QPointF, p2: QtCore.QPointF, commit: bool = True) -> None:
        if self.work_qimg is None:
            return
        painter = QtGui.QPainter(self.work_qimg)
        if self.brush_softness > 0.25 or self.ambi_orbit_active:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            prev = p0
            steps = 64
            for i in range(1, steps + 1):
                t = i / float(steps)
                mt = 1.0 - t
                pt = QtCore.QPointF(
                    mt * mt * p0.x() + 2 * mt * t * ctrl.x() + t * t * p2.x(),
                    mt * mt * p0.y() + 2 * mt * t * ctrl.y() + t * t * p2.y(),
                )
                col = self._stroke_color_at_x(0.5 * (prev.x() + pt.x()))
                if self.brush_softness > 0.25:
                    self._stamp_soft_segment(painter, prev, pt, override_color=col)
                else:
                    self._configure_painter(painter, is_eraser=False, override_color=col)
                    painter.drawLine(prev, pt)
                prev = pt
        else:
            self._configure_painter(painter, is_eraser=False)
            path = QtGui.QPainterPath(p0)
            path.quadTo(ctrl, p2)
            painter.drawPath(path)
        painter.end()
        if commit:
            self._push_undo()
            self.update()
            self.canvasModified.emit()

    @staticmethod
    def _compute_arc_ctrl(p0: QtCore.QPointF, p1: QtCore.QPointF, curvature: float, flip: bool) -> QtCore.QPointF:
        dx = p1.x() - p0.x()
        dy = p1.y() - p0.y()
        mx = 0.5 * (p0.x() + p1.x())
        my = 0.5 * (p0.y() + p1.y())
        sign = -1.0 if flip else 1.0
        return QtCore.QPointF(mx - dy * curvature * sign, my + dx * curvature * sign)

    @staticmethod
    def _apply_shift_snap(p0: QtCore.QPointF, p1: QtCore.QPointF, shift: bool) -> QtCore.QPointF:
        if not shift:
            return p1
        if abs(p1.x() - p0.x()) >= abs(p1.y() - p0.y()):
            return QtCore.QPointF(p1.x(), p0.y())
        return QtCore.QPointF(p0.x(), p1.y())

    # ---- Layout & Painting ----
    def _compute_layout(self) -> Tuple[int, int, List[QtCore.QRect]]:
        n_panels = (1 if self.work_qimg is not None else 0) + len(self.spec_qimgs)
        plot_x = self.LEFT_MARGIN
        plot_w = max(40, self.width() - self.LEFT_MARGIN - self.RIGHT_MARGIN)
        if n_panels == 0:
            return plot_x, plot_w, []

        panel_h = max(68, int(round(self._base_panel_h * self.zoom_y)))
        rects: List[QtCore.QRect] = []
        y = 6
        for _ in range(n_panels):
            rects.append(QtCore.QRect(plot_x, y + self.TOP_HEADER, plot_w, panel_h))
            y += self.TOP_HEADER + panel_h + self.PANEL_GAP
        return plot_x, plot_w, rects

    def _screen_to_work(self, sx: float, sy: float) -> Optional[QtCore.QPointF]:
        if not self._panel_rects or self.work_qimg is None:
            return None
        r = self._panel_rects[0]
        nx = float(np.clip((sx - r.left()) / max(r.width(), 1), 0.0, 1.0))
        ny = float(np.clip((sy - r.top()) / max(r.height(), 1), 0.0, 1.0))
        if self.snap_pitch and self.scale == "notes":
            f_lo = max(1.0, self.fmin_hz)
            f_hi = max(f_lo + 1.0, self.fmax_hz)
            f = math.exp(math.log(f_lo) + (1.0 - ny) * (math.log(f_hi) - math.log(f_lo)))
            m_snap = round(core.freq_to_midi(f))
            f_snap = 440.0 * (2.0 ** ((m_snap - 69.0) / 12.0))
            ny = float(np.clip(1.0 - (math.log(f_snap) - math.log(f_lo)) / (math.log(f_hi) - math.log(f_lo)), 0.0, 1.0))
        return QtCore.QPointF(nx * self.work_qimg.width(), ny * self.work_qimg.height())

    def _work_to_screen(self, pt: QtCore.QPointF) -> QtCore.QPointF:
        r = self._panel_rects[0]
        return QtCore.QPointF(
            r.left() + (pt.x() / max(self.work_qimg.width(), 1)) * r.width(),
            r.top() + (pt.y() / max(self.work_qimg.height(), 1)) * r.height(),
        )

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)

        p.fillRect(self.rect(), QtGui.QColor(22, 24, 29))
        plot_x, plot_w, rects = self._compute_layout()
        self._panel_rects = rects

        if not rects:
            p.setPen(QtGui.QColor(150, 158, 172))
            p.setFont(QtGui.QFont("Sans Serif", 11))
            p.drawText(
                self.rect(),
                QtCore.Qt.AlignmentFlag.AlignCenter,
                "Click 'New White / Black / Transp.' to draw, or drop a bitmap / SVG / PDF",
            )
            return

        title_font = QtGui.QFont("Sans Serif", 9, QtGui.QFont.Weight.Bold)
        tick_font = QtGui.QFont("Monospace", 8)
        scroll_x = self._scroll_x
        title_x = plot_x + max(0, scroll_x)

        for idx, rect in enumerate(rects):
            p.setFont(title_font)
            if idx == 0:
                mode_tag = "Scrub" if self.tool == "scrub" else f"Draw: {self.tool}"
                p.setPen(QtGui.QColor(220, 226, 238))
                title = f"{self.canvas_label}  —  {self.scale}: {self.fmin_hz:.1f}–{self.fmax_hz:.1f} Hz   [{mode_tag}]"
                p.drawText(title_x, rect.top() - 6, title)
                p.fillRect(rect, self._checker_brush)
                if self.work_qimg is not None:
                    p.drawImage(rect, self.work_qimg)
                if self.guide_grid:
                    self._paint_guide_grid(p, rect)
                self._paint_live_preview(p, rect)
            else:
                ch = idx - 1
                lbl = self.labels[ch]
                rms_db = self.rms_dbs[ch]
                p.setPen(self._badge_color(lbl))
                df_hz = self.synth_sr / float(max(1, self.synth_n_fft))
                title = f"Channel {ch + 1}  [{lbl}]  —  Spectrogram (RMS {rms_db:.1f} dBFS)  [N={self.synth_n_fft}, Δf={df_hz:.2f} Hz]"
                p.drawText(title_x, rect.top() - 6, title)
                p.drawImage(rect, self.spec_qimgs[ch])

            border_col = QtGui.QColor(0, 152, 200) if (idx == 0 and self.tool != "scrub") else QtGui.QColor(66, 72, 86)
            p.setPen(QtGui.QPen(border_col, 1.4 if (idx == 0 and self.tool != "scrub") else 1.0))
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.drawRect(rect)

            # Draggable bottom border grip indicator (glows cyan on hover/drag!)
            is_hot = (self._hover_border_idx == idx) or (self._resizing_y and self._resize_panel_idx == idx)
            by = rect.bottom()
            grip_cx = int(min(rect.right() - 30, max(rect.left() + 30, scroll_x + self._viewport_w * 0.5)))
            if is_hot:
                p.setPen(QtGui.QPen(QtGui.QColor(80, 245, 255), 2.6))
                p.drawLine(rect.left(), by, rect.right(), by)
            p.fillRect(grip_cx - 20, by - 1, 40, 3, QtGui.QColor(80, 245, 255) if is_hot else QtGui.QColor(130, 145, 170, 120))

        # Shared bottom time axis (adaptive density for horizontal zoom!)
        if self.duration > 0 and rects:
            bottom_y = rects[-1].bottom() + 4
            p.setFont(tick_font)
            p.setPen(QtGui.QColor(175, 182, 196))
            target_ticks = max(5, min(120, plot_w // 75))
            raw_step = self.duration / float(target_ticks)
            nice_steps = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0]
            t_step = nice_steps[-1]
            for s in nice_steps:
                if s >= raw_step:
                    t_step = s
                    break
            dec = 2 if t_step < 0.1 else 1
            t_val = 0.0
            while t_val <= self.duration + 1e-6:
                frac = min(1.0, t_val / max(self.duration, 1e-6))
                tx = int(round(plot_x + frac * plot_w))
                p.drawLine(tx, rects[-1].bottom(), tx, bottom_y + 2)
                p.drawText(tx - 24, bottom_y + 3, 48, 16, QtCore.Qt.AlignmentFlag.AlignCenter, f"{t_val:.{dec}f}s")
                t_val += t_step

        # Synchronized moving playback cursor bar across ALL stacked panels
        if self.duration > 0 and rects and self.spec_qimgs:
            frac = float(np.clip(self.cursor_time / self.duration, 0.0, 1.0))
            cx = int(round(plot_x + frac * plot_w))
            top_y = rects[0].top()
            bot_y = rects[-1].bottom()

            p.setPen(QtGui.QPen(QtGui.QColor(0, 230, 255, 70), 5.0))
            p.drawLine(cx, top_y, cx, bot_y)
            p.setPen(QtGui.QPen(QtGui.QColor(80, 245, 255, 240), 1.8))
            p.drawLine(cx, top_y, cx, bot_y)
            tri = QtGui.QPolygon([
                QtCore.QPoint(cx - 5, top_y - 7),
                QtCore.QPoint(cx + 5, top_y - 7),
                QtCore.QPoint(cx, top_y),
            ])
            p.setBrush(QtGui.QColor(80, 245, 255))
            p.setPen(QtCore.Qt.PenStyle.NoPen)
            p.drawPolygon(tri)

        # Sticky Left Frequency-Axis Gutter (remains pinned on left when scrolled horizontally!)
        gutter_x = max(0, scroll_x)
        gutter_bg = QtGui.QColor(22, 24, 29, 236) if scroll_x > 0 else QtGui.QColor(22, 24, 29)
        p.fillRect(gutter_x, 0, self.LEFT_MARGIN, self.height(), gutter_bg)
        if scroll_x > 0:
            p.setPen(QtGui.QPen(QtGui.QColor(54, 62, 78), 1.0))
            p.drawLine(gutter_x + self.LEFT_MARGIN - 1, 0, gutter_x + self.LEFT_MARGIN - 1, rects[-1].bottom())
        p.setFont(tick_font)
        p.setPen(QtGui.QColor(175, 182, 196))
        for rect in rects:
            for yfrac, tlabel in self.freq_ticks:
                if -0.02 <= yfrac <= 1.02:
                    ty = int(round(rect.top() + yfrac * rect.height()))
                    p.drawLine(gutter_x + self.LEFT_MARGIN - 4, ty, gutter_x + self.LEFT_MARGIN, ty)
                    p.drawText(gutter_x + 2, ty - 7, self.LEFT_MARGIN - 8, 14,
                               QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter, tlabel)

    def _paint_guide_grid(self, p: QtGui.QPainter, rect: QtCore.QRect):
        p.save()
        p.setClipRect(rect)
        light_bg = self.canvas_bg_mode != "black"
        h_col = QtGui.QColor(0, 120, 175, 52) if light_bg else QtGui.QColor(80, 220, 255, 58)
        v_col = QtGui.QColor(0, 0, 0, 26) if light_bg else QtGui.QColor(255, 255, 255, 32)
        h_pen = QtGui.QPen(h_col, 1.0, QtCore.Qt.PenStyle.DashLine)
        p.setPen(h_pen)
        for yfrac, _ in self.freq_ticks:
            if 0.01 < yfrac < 0.99:
                ty = int(round(rect.top() + yfrac * rect.height()))
                p.drawLine(rect.left(), ty, rect.right(), ty)
        n_v = 10 if self.duration >= 10 else max(4, int(round(self.duration)))
        p.setPen(QtGui.QPen(v_col, 1.0, QtCore.Qt.PenStyle.DashLine))
        for i in range(1, n_v):
            tx = int(round(rect.left() + (i / float(n_v)) * rect.width()))
            p.drawLine(tx, rect.top(), tx, rect.bottom())
        p.restore()

    def _paint_live_preview(self, p: QtGui.QPainter, rect: QtCore.QRect):
        if self.work_qimg is None:
            return
        scale_avg = 0.5 * (rect.width() / max(self.work_qimg.width(), 1) + rect.height() / max(self.work_qimg.height(), 1))
        col = QtGui.QColor(self.draw_color)
        col.setAlphaF(float(np.clip(self.brush_opacity, 0.1, 1.0)))
        pen = QtGui.QPen(col, max(1.2, self.brush_size * scale_avg),
                         QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap)

        p.save()
        p.setClipRect(rect)
        if self.tool == "line" and self._drawing and self._start_pt and self._curr_pt:
            end_pt = self._apply_shift_snap(self._start_pt, self._curr_pt, self._shift_down)
            p.setPen(pen)
            p.drawLine(self._work_to_screen(self._start_pt), self._work_to_screen(end_pt))
        elif self.tool == "arc" and self._drawing and self._start_pt and self._curr_pt:
            ctrl = self._compute_arc_ctrl(self._start_pt, self._curr_pt, self.arc_curvature, self._alt_down)
            a, b, c = self._work_to_screen(self._start_pt), self._work_to_screen(self._curr_pt), self._work_to_screen(ctrl)
            p.setPen(pen)
            path = QtGui.QPainterPath(a)
            path.quadTo(c, b)
            p.drawPath(path)
            p.setPen(QtGui.QPen(QtGui.QColor(80, 245, 255, 170), 1.0, QtCore.Qt.PenStyle.DashLine))
            p.drawLine(a, c)
            p.drawLine(c, b)
        elif self.tool == "curve" and self._curve_stage > 0 and self._curve_p0:
            p2 = self._curr_pt if self._curve_stage == 1 else self._curve_p2
            if p2 is not None:
                a, b = self._work_to_screen(self._curve_p0), self._work_to_screen(p2)
                if self._curve_stage == 1:
                    p.setPen(pen)
                    p.drawLine(a, b)
                elif self._curve_stage == 2 and self._curve_ctrl is not None:
                    c = self._work_to_screen(self._curve_ctrl)
                    p.setPen(pen)
                    path = QtGui.QPainterPath(a)
                    path.quadTo(c, b)
                    p.drawPath(path)
                    p.setPen(QtGui.QPen(QtGui.QColor(80, 245, 255, 200), 1.1, QtCore.Qt.PenStyle.DashLine))
                    p.drawLine(a, c)
                    p.drawLine(c, b)
                    p.setBrush(QtGui.QColor(80, 245, 255))
                    p.setPen(QtCore.Qt.PenStyle.NoPen)
                    p.drawEllipse(c, 4.5, 4.5)
        p.restore()

    @staticmethod
    def _badge_color(label: str) -> QtGui.QColor:
        l = label.lower()
        if l.startswith("w ("):
            return QtGui.QColor(230, 235, 245)
        if l.startswith("x ("):
            return QtGui.QColor(255, 112, 112)
        if l.startswith("y ("):
            return QtGui.QColor(107, 224, 136)
        if l.startswith("z ("):
            return QtGui.QColor(107, 168, 255)
        if l in core.NAMED_COLORS:
            r, g, b = core.NAMED_COLORS[l]
            return QtGui.QColor(int(min(1.0, 0.35 + 0.65 * r) * 255),
                                int(min(1.0, 0.35 + 0.65 * g) * 255),
                                int(min(1.0, 0.35 + 0.65 * b) * 255))
        parsed = core.parse_hex_color(l)
        if parsed:
            r, g, b = parsed
            return QtGui.QColor(int(min(1.0, 0.3 + 0.7 * r) * 255),
                                int(min(1.0, 0.3 + 0.7 * g) * 255),
                                int(min(1.0, 0.3 + 0.7 * b) * 255))
        return QtGui.QColor(210, 220, 235)

    def _hit_panel(self, x: float, y: float) -> int:
        for i, r in enumerate(self._panel_rects):
            if r.left() <= x <= r.right() and r.top() <= y <= r.bottom():
                return i
        return -1

    def _hit_bottom_border(self, x: float, y: float) -> int:
        for i, r in enumerate(self._panel_rects):
            if r.left() <= x <= r.right() and abs(y - r.bottom()) <= 6:
                return i
        return -1

    def _x_to_time(self, x: float) -> Optional[float]:
        if not self._panel_rects or self.duration <= 0:
            return None
        r = self._panel_rects[0]
        return float(np.clip((x - r.left()) / max(r.width(), 1), 0.0, 1.0)) * self.duration

    # ---- Mouse Events (Drag bottom border = Zoom Y, Draw on Panel 0, Scrub on Panels 1..N) ----
    def mousePressEvent(self, event):
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        x, y = pos.x(), pos.y()

        b_idx = self._hit_bottom_border(x, y)
        if b_idx >= 0:
            self._resizing_y = True
            self._resize_panel_idx = b_idx
            self._resize_start_global_y = event.globalPosition().y()
            self._resize_start_zoom_y = self.zoom_y
            self.setCursor(QtCore.Qt.CursorShape.SizeVerCursor)
            self.update()
            return

        p_idx = self._hit_panel(x, y)
        if p_idx < 0:
            return

        if p_idx >= 1 or self.tool == "scrub":
            t = self._x_to_time(x)
            if t is not None and self.spec_qimgs:
                self._scrubbing = True
                self.cursor_time = t
                self.update()
                self.seekRequested.emit(t)
            return

        pt = self._screen_to_work(x, y)
        if pt is None:
            return
        mods = event.modifiers()
        self._shift_down = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)
        self._alt_down = bool(mods & QtCore.Qt.KeyboardModifier.AltModifier)

        if self.tool in ("brush", "eraser"):
            self._drawing = True
            self._last_pt = pt
            self.draw_stroke_line(pt, QtCore.QPointF(pt.x() + 0.1, pt.y() + 0.1),
                                  is_eraser=(self.tool == "eraser"), commit=False)
            self.update()
        elif self.tool in ("line", "arc"):
            self._drawing = True
            self._start_pt = pt
            self._curr_pt = pt
            self.update()
        elif self.tool == "curve":
            if self._curve_stage == 0:
                self._curve_stage = 1
                self._curve_p0 = pt
                self._curr_pt = pt
                self.update()
            elif self._curve_stage == 2 and self._curve_p0 and self._curve_p2:
                p0, p2 = self._curve_p0, self._curve_p2
                self.cancel_pending_curve()
                self.draw_stroke_quad(p0, pt, p2, commit=True)
                self.statusHint.emit("Parabolic curve committed.")

    def mouseMoveEvent(self, event):
        pos = event.position()
        x, y = pos.x(), pos.y()
        mods = event.modifiers()
        self._shift_down = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)
        self._alt_down = bool(mods & QtCore.Qt.KeyboardModifier.AltModifier)

        if self._resizing_y:
            dy = event.globalPosition().y() - self._resize_start_global_y
            panels_above = self._resize_panel_idx + 1
            start_h = self._base_panel_h * self._resize_start_zoom_y
            next_h = start_h + dy / float(panels_above)
            self.set_zoom(self.zoom_x, next_h / max(self._base_panel_h, 1), emit=True)
            return

        if not self._drawing and not self._scrubbing and self._curve_stage == 0:
            b_idx = self._hit_bottom_border(x, y)
            if b_idx != self._hover_border_idx:
                self._hover_border_idx = b_idx
                if b_idx >= 0:
                    self.setCursor(QtCore.Qt.CursorShape.SizeVerCursor)
                else:
                    self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor if self.tool == "scrub" else QtCore.Qt.CursorShape.CrossCursor)
                self.update()

        t = self._x_to_time(x)
        p_idx = self._hit_panel(x, y)
        if t is not None and p_idx >= 0:
            r = self._panel_rects[p_idx]
            yf = (y - r.top()) / max(r.height(), 1)
            f = yfrac_to_freq(yf, self.scale, self.fmin_hz, self.fmax_hz)
            midi = core.freq_to_midi(f)
            m_round = int(round(midi))
            cents = int(round((midi - m_round) * 100))
            sign = "+" if cents >= 0 else ""
            self.hoverChanged.emit(f"t = {t:6.2f} s   |   f = {f:7.1f} Hz  ({core.midi_to_note_name(m_round)} {sign}{cents}¢)")

        if self._scrubbing and t is not None:
            self.cursor_time = t
            self.update()
            self.seekRequested.emit(t)
            return

        pt = self._screen_to_work(x, y)
        if pt is None:
            return

        if self.tool in ("brush", "eraser") and self._drawing and self._last_pt is not None:
            self.draw_stroke_line(self._last_pt, pt, is_eraser=(self.tool == "eraser"), commit=False)
            self._last_pt = pt
            self.update()
        elif self.tool in ("line", "arc") and self._drawing:
            self._curr_pt = pt
            self.update()
        elif self.tool == "curve" and self._curve_stage == 1:
            self._curr_pt = pt
            self.update()
        elif self.tool == "curve" and self._curve_stage == 2:
            self._curve_ctrl = pt
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        if self._resizing_y:
            self._resizing_y = False
            self._resize_panel_idx = -1
            self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor if self.tool == "scrub" else QtCore.Qt.CursorShape.CrossCursor)
            self.update()
            return
        if self._scrubbing:
            self._scrubbing = False
            return

        pos = event.position()
        pt = self._screen_to_work(pos.x(), pos.y())
        mods = event.modifiers()
        shift = bool(mods & QtCore.Qt.KeyboardModifier.ShiftModifier)
        alt = bool(mods & QtCore.Qt.KeyboardModifier.AltModifier)

        if self.tool in ("brush", "eraser") and self._drawing:
            self._drawing = False
            self._last_pt = None
            self._push_undo()
            self.canvasModified.emit()
        elif self.tool == "line" and self._drawing and self._start_pt is not None:
            p0 = self._start_pt
            p1 = self._apply_shift_snap(p0, pt or self._curr_pt or p0, shift)
            self._drawing = False
            self._start_pt = None
            self._curr_pt = None
            self.draw_stroke_line(p0, p1, is_eraser=False, commit=True)
        elif self.tool == "arc" and self._drawing and self._start_pt is not None:
            p0 = self._start_pt
            p1 = pt or self._curr_pt or p0
            ctrl = self._compute_arc_ctrl(p0, p1, self.arc_curvature, alt)
            self._drawing = False
            self._start_pt = None
            self._curr_pt = None
            self.draw_stroke_quad(p0, ctrl, p1, commit=True)
        elif self.tool == "curve" and self._curve_stage == 1 and self._curve_p0 is not None:
            self._curve_p2 = pt or self._curr_pt or self._curve_p0
            self._curve_ctrl = QtCore.QPointF(
                0.5 * (self._curve_p0.x() + self._curve_p2.x()),
                0.5 * (self._curve_p0.y() + self._curve_p2.y()),
            )
            self._curve_stage = 2
            self.update()
            self.statusHint.emit("Curve step 2/2: move mouse to bend parabola, click to commit (Esc to cancel).")

    def wheelEvent(self, event):
        mods = event.modifiers()
        if self.tool == "arc" and self._drawing:
            delta = 0.08 if event.angleDelta().y() > 0 else -0.08
            self.arc_curvature = float(np.clip(self.arc_curvature + delta, -1.4, 1.4))
            self.statusHint.emit(f"Arc curvature: {self.arc_curvature:.2f}")
            self.update()
            event.accept()
            return
        if mods & QtCore.Qt.KeyboardModifier.ControlModifier:
            factor = 1.2 if event.angleDelta().y() > 0 else (1.0 / 1.2)
            self.wheelZoomXRequested.emit(factor, event.position().x())
            event.accept()
            return
        if mods & QtCore.Qt.KeyboardModifier.ShiftModifier:
            factor = 1.15 if event.angleDelta().y() > 0 else (1.0 / 1.15)
            self.set_zoom(self.zoom_x, self.zoom_y * factor, emit=True)
            event.accept()
            return
        super().wheelEvent(event)


# ---------------------------------------------------------------------------
# Main Qt Application Window
# ---------------------------------------------------------------------------

class Img2AudioWindow(QtWidgets.QMainWindow):
    def __init__(self, initial_file: Optional[str] = None):
        super().__init__()
        self.setWindowTitle(f"Beluga — Graphic Score & Spectrogram IFFT Synthesizer ({QT_API})")
        self.resize(1420, 900)
        self.setAcceptDrops(True)

        self.input_path: Optional[str] = None
        self.last_result: Optional[dict] = None
        self.worker: Optional[SynthWorker] = None
        self.video_worker: Optional[VideoExportWorker] = None
        self.player = StreamingAudioPlayer()
        self.active_swatch: int = 0

        self._apply_dark_theme()
        self._build_ui()

        # Debounce timer for Auto-Synth
        self.auto_synth_timer = QtCore.QTimer(self)
        self.auto_synth_timer.setSingleShot(True)
        self.auto_synth_timer.setInterval(240)
        self.auto_synth_timer.timeout.connect(self._maybe_auto_synth_fire)

        # 60 FPS timer for smooth playback cursor & timecode updates
        self.ui_timer = QtCore.QTimer(self)
        self.ui_timer.setInterval(16)
        self.ui_timer.timeout.connect(self._on_tick)
        self.ui_timer.start()

        self._setup_shortcuts()

        if initial_file and os.path.exists(initial_file):
            self._load_file(initial_file)
        else:
            default_score = SCRIPT_DIR / "examples" / "caryevschi_paraboloides_1.svg"
            if not default_score.exists():
                default_score = SCRIPT_DIR / "examples" / "AR-BeUNQ_FFVR-ITDT-67_clean.pdf"
            if default_score.exists():
                self._apply_caryevschi_preset()
            else:
                self._new_blank_canvas("white")

    def _apply_dark_theme(self):
        app = QtWidgets.QApplication.instance()
        if app:
            app.setStyle("Fusion")
            pal = QtGui.QPalette()
            pal.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(28, 31, 38))
            pal.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(232, 236, 244))
            pal.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(20, 22, 27))
            pal.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(34, 38, 46))
            pal.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor(232, 236, 244))
            pal.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(44, 49, 60))
            pal.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(235, 240, 248))
            pal.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(0, 175, 220))
            pal.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor(15, 18, 22))
            app.setPalette(pal)

    def _setup_shortcuts(self):
        def add_sc(key, fn):
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.activated.connect(fn)
            return sc

        add_sc(QtCore.Qt.Key.Key_Space, self._toggle_play)
        add_sc("Ctrl+Z", self.viewer.undo)
        add_sc("Ctrl+Shift+Z", self.viewer.redo)
        add_sc("Ctrl+Y", self.viewer.redo)
        add_sc("Escape", lambda: (self.viewer.cancel_pending_curve(), self.viewer.update()))
        add_sc("S", lambda: self._select_tool("scrub"))
        add_sc("B", lambda: self._select_tool("brush"))
        add_sc("L", lambda: self._select_tool("line"))
        add_sc("A", lambda: self._select_tool("arc"))
        add_sc("Q", lambda: self._select_tool("curve"))
        add_sc("E", lambda: self._select_tool("eraser"))
        add_sc("0", self._reset_view_zoom)

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        # ---- LEFT SIDEBAR (Scrollable Controls) ----
        sidebar_scroll = QtWidgets.QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFixedWidth(365)
        sidebar_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar = QtWidgets.QWidget()
        sb = QtWidgets.QVBoxLayout(sidebar)
        sb.setSpacing(8)
        sidebar_scroll.setWidget(sidebar)
        root.addWidget(sidebar_scroll)

        # 1. File & Preset Group
        grp_file = QtWidgets.QGroupBox("1. Source Image / SVG / PDF")
        gf = QtWidgets.QVBoxLayout(grp_file)
        row_open = QtWidgets.QHBoxLayout()
        self.btn_open = QtWidgets.QPushButton("Open File…")
        self.btn_open.clicked.connect(self._open_file_dialog)
        self.btn_preset = QtWidgets.QPushButton("Caryevschi")
        self.btn_preset.setToolTip("Load AR-BeUNQ_FFVR-ITDT-67_clean.pdf with exact plot crop & musical note settings")
        self.btn_preset.clicked.connect(self._apply_caryevschi_preset)
        self.btn_bformat = QtWidgets.QPushButton("B-Format Demo")
        self.btn_bformat.setToolTip("Load First-Order Ambisonics B-Format demo (Alpha=W, R/G/B=X/Y/Z)")
        self.btn_bformat.clicked.connect(self._apply_ambisonics_demo)
        row_open.addWidget(self.btn_open)
        row_open.addWidget(self.btn_preset)
        row_open.addWidget(self.btn_bformat)
        gf.addLayout(row_open)

        self.lbl_file = QtWidgets.QLabel("No file loaded (draw directly or drop image/SVG/PDF)")
        self.lbl_file.setWordWrap(True)
        self.lbl_file.setStyleSheet("color: #9aa4b8; font-size: 11px;")
        gf.addWidget(self.lbl_file)

        grid_crop = QtWidgets.QGridLayout()
        grid_crop.addWidget(QtWidgets.QLabel("Import Crop (x0, y0, x1, y1):"), 0, 0, 1, 4)
        self.sp_x0 = self._mk_dspin(0.0, 1.0, 0.0, 0.01, 4)
        self.sp_y0 = self._mk_dspin(0.0, 1.0, 0.0, 0.01, 4)
        self.sp_x1 = self._mk_dspin(0.0, 1.0, 1.0, 0.01, 4)
        self.sp_y1 = self._mk_dspin(0.0, 1.0, 1.0, 0.01, 4)
        for i, sp in enumerate((self.sp_x0, self.sp_y0, self.sp_x1, self.sp_y1)):
            grid_crop.addWidget(sp, 1, i)
        gf.addLayout(grid_crop)

        form_img = QtWidgets.QFormLayout()
        self.cb_polarity = QtWidgets.QComboBox()
        self.cb_polarity.addItems(["auto", "dark", "light"])
        self.cb_bg = QtWidgets.QComboBox()
        self.cb_bg.setEditable(True)
        self.cb_bg.addItems(["auto", "white", "black"])
        self.sp_threshold = self._mk_dspin(0.0, 0.95, 0.0, 0.05, 2)
        self.sp_gamma = self._mk_dspin(0.2, 5.0, 1.0, 0.1, 2)
        self.sp_blur = self._mk_dspin(0.0, 8.0, 0.0, 0.25, 2)
        self.sp_dpi = QtWidgets.QSpinBox()
        self.sp_dpi.setRange(72, 400)
        self.sp_dpi.setValue(180)
        self.chk_ignore_text = QtWidgets.QCheckBox("Ignore SVG/PDF text layers")
        self.chk_ignore_text.setChecked(True)
        self.chk_ignore_text.setToolTip("Exclude text/title/metadata layers when rasterizing PDF or SVG files")
        self.chk_ignore_text.toggled.connect(lambda _: self._load_file(self.input_path) if self.input_path else None)
        form_img.addRow("Polarity:", self.cb_polarity)
        form_img.addRow("Background:", self.cb_bg)
        form_img.addRow("Threshold:", self.sp_threshold)
        form_img.addRow("Gamma:", self.sp_gamma)
        form_img.addRow("Blur (px):", self.sp_blur)
        form_img.addRow("SVG/PDF DPI:", self.sp_dpi)
        form_img.addRow("", self.chk_ignore_text)
        gf.addLayout(form_img)
        sb.addWidget(grp_file)

        # 2. Frequency & Time Mapping Group
        grp_freq = QtWidgets.QGroupBox("2. Frequency && Time Axis")
        ff = QtWidgets.QFormLayout(grp_freq)
        self.cb_scale = QtWidgets.QComboBox()
        self.cb_scale.addItems(["notes", "log", "linear"])
        self.cb_scale.currentTextChanged.connect(self._on_scale_changed)
        self.ed_fmin = QtWidgets.QLineEdit("C3")
        self.ed_fmax = QtWidgets.QLineEdit("G6")
        self.sp_duration = self._mk_dspin(0.5, 180.0, 15.0, 1.0, 2)
        self.sp_octave = self._mk_dspin(-2.0, 2.0, 0.0, 0.25, 2)
        ff.addRow("Scale:", self.cb_scale)
        ff.addRow("Bottom (fmin):", self.ed_fmin)
        ff.addRow("Top (fmax):", self.ed_fmax)
        ff.addRow("Duration (s):", self.sp_duration)
        ff.addRow("Octave Shift:", self.sp_octave)
        sb.addWidget(grp_freq)

        # 3. Multi-Channel Color & Live Mixer Group
        grp_ch = QtWidgets.QGroupBox("3. Channels (up to 4) && Live Mixer")
        vc = QtWidgets.QVBoxLayout(grp_ch)

        row_cm = QtWidgets.QHBoxLayout()
        row_cm.addWidget(QtWidgets.QLabel("Color Mode:"))
        self.cb_color_mode = QtWidgets.QComboBox()
        self.cb_color_mode.addItems(["unmix", "raw", "ambisonics"])
        self.cb_color_mode.currentTextChanged.connect(lambda _: self._sync_ambi_brush_ui(apply_color=(self.cb_color_mode.currentText() == "ambisonics")))
        row_cm.addWidget(self.cb_color_mode)
        btn_4ch = QtWidgets.QPushButton("B/Y/R/A")
        btn_4ch.setToolTip("Quick-enable 4 channels: blue, yellow, red, alpha")
        btn_4ch.clicked.connect(self._preset_byra_channels)
        row_cm.addWidget(btn_4ch)
        vc.addLayout(row_cm)

        self.ch_rows = []
        default_ch = [("luma", True), ("yellow", False), ("red", False), ("alpha", False)]
        for i in range(4):
            box = QtWidgets.QFrame()
            box.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
            bl = QtWidgets.QVBoxLayout(box)
            bl.setContentsMargins(5, 4, 5, 4)
            bl.setSpacing(3)

            r1 = QtWidgets.QHBoxLayout()
            chk = QtWidgets.QCheckBox(f"Ch {i + 1}")
            chk.setChecked(default_ch[i][1])
            chk.toggled.connect(self._refresh_swatches)
            cmb = QtWidgets.QComboBox()
            cmb.setEditable(True)
            cmb.addItems(COLOR_PRESETS)
            cmb.setCurrentText(default_ch[i][0])
            cmb.currentTextChanged.connect(self._refresh_swatches)
            btn_pick = QtWidgets.QPushButton("🎨")
            btn_pick.setFixedWidth(28)
            btn_pick.setToolTip("Pick custom hex color")
            btn_pick.clicked.connect(lambda _=False, idx=i: self._pick_channel_color(idx))

            btn_m = QtWidgets.QPushButton("M")
            btn_m.setCheckable(True)
            btn_m.setFixedWidth(26)
            btn_m.setStyleSheet("QPushButton:checked { background: #c0392b; color: white; font-weight: bold; }")
            btn_s = QtWidgets.QPushButton("S")
            btn_s.setCheckable(True)
            btn_s.setFixedWidth(26)
            btn_s.setStyleSheet("QPushButton:checked { background: #d4ac0d; color: black; font-weight: bold; }")

            btn_m.toggled.connect(lambda val, idx=i: self._set_ch_mute(idx, val))
            btn_s.toggled.connect(lambda val, idx=i: self._set_ch_solo(idx, val))

            r1.addWidget(chk)
            r1.addWidget(cmb, 1)
            r1.addWidget(btn_pick)
            r1.addWidget(btn_m)
            r1.addWidget(btn_s)
            bl.addLayout(r1)

            r2 = QtWidgets.QHBoxLayout()
            r2.addWidget(QtWidgets.QLabel("Gain"))
            sl_gain = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            sl_gain.setRange(0, 150)
            sl_gain.setValue(100)
            sl_gain.valueChanged.connect(lambda val, idx=i: self._set_ch_gain(idx, val / 100.0))
            r2.addWidget(sl_gain, 1)

            r2.addWidget(QtWidgets.QLabel("Pan"))
            sl_pan = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            sl_pan.setRange(-100, 100)
            sl_pan.setValue(0)
            sl_pan.valueChanged.connect(lambda val, idx=i: self._set_ch_pan(idx, val / 100.0))
            r2.addWidget(sl_pan, 1)
            bl.addLayout(r2)

            vc.addWidget(box)
            self.ch_rows.append({
                "chk": chk, "cmb": cmb, "mute": btn_m, "solo": btn_s, "gain": sl_gain, "pan": sl_pan
            })
        sb.addWidget(grp_ch)

        # 4. IFFT & Synth Parameters Group
        grp_synth = QtWidgets.QGroupBox("4. IFFT && Synth Parameters")
        fs = QtWidgets.QFormLayout(grp_synth)
        self.cb_nfft = QtWidgets.QComboBox()
        self.cb_nfft.addItems(["512", "1024", "2048", "4096", "8192", "16384", "32768", "65536"])
        self.cb_nfft.setCurrentText("4096")
        self.cb_hop_div = QtWidgets.QComboBox()
        self.cb_hop_div.addItems(["4 (N/4)", "8 (N/8)", "16 (N/16)", "32 (N/32)"])
        self.cb_hop_div.setCurrentIndex(1)
        self.cb_phase = QtWidgets.QComboBox()
        self.cb_phase.addItems(["griffin-lim", "random", "zero"])
        self.sp_gl = QtWidgets.QSpinBox()
        self.sp_gl.setRange(0, 100)
        self.sp_gl.setValue(24)
        self.cb_timbre = QtWidgets.QComboBox()
        self.cb_timbre.addItems(["pure", "warm", "bright", "hollow", "noise"])
        self.sp_tilt = self._mk_dspin(-6.0, 6.0, 0.0, 0.5, 1)
        self.chk_eq = QtWidgets.QCheckBox("Equal-loudness balance")
        self.chk_eq.setChecked(True)
        self.cb_norm = QtWidgets.QComboBox()
        self.cb_norm.addItems(["global", "per-channel"])

        fs.addRow("FFT Size:", self.cb_nfft)
        fs.addRow("Overlap (Hop):", self.cb_hop_div)
        fs.addRow("Phase:", self.cb_phase)
        fs.addRow("Griffin-Lim iters:", self.sp_gl)
        fs.addRow("Timbre:", self.cb_timbre)
        fs.addRow("Tilt (dB/oct):", self.sp_tilt)
        fs.addRow("Normalize:", self.cb_norm)
        fs.addRow("", self.chk_eq)
        sb.addWidget(grp_synth)

        # 5. Audio Transformations Group (Independent H/V DSP Transforms)
        grp_tx = QtWidgets.QGroupBox("5. Audio Transformations")
        ftx = QtWidgets.QFormLayout(grp_tx)
        self.sp_time_scale = self._mk_dspin(0.25, 4.0, 1.0, 0.05, 2)
        self.sp_pitch_scale = self._mk_dspin(0.25, 3.0, 1.0, 0.05, 2)
        self.cb_pitch_anchor = QtWidgets.QComboBox()
        self.cb_pitch_anchor.addItems(["center", "bottom"])
        self.sp_freq_shift = self._mk_dspin(-1000.0, 1000.0, 0.0, 10.0, 0)
        self.sp_time_shift = self._mk_dspin(-50.0, 50.0, 0.0, 1.0, 0)
        self.sp_shear = self._mk_dspin(-1.0, 1.0, 0.0, 0.05, 2)
        self.chk_rev_time = QtWidgets.QCheckBox("Retrograde (Flip X)")
        self.chk_inv_pitch = QtWidgets.QCheckBox("Invert Pitch (Flip Y)")

        ftx.addRow("Time Scale (×):", self.sp_time_scale)
        ftx.addRow("Pitch Scale (×):", self.sp_pitch_scale)
        ftx.addRow("Pitch Anchor:", self.cb_pitch_anchor)
        ftx.addRow("Linear Shift (Hz):", self.sp_freq_shift)
        ftx.addRow("Time Shift (%):", self.sp_time_shift)
        ftx.addRow("Shear:", self.sp_shear)
        row_flips = QtWidgets.QHBoxLayout()
        row_flips.addWidget(self.chk_rev_time)
        row_flips.addWidget(self.chk_inv_pitch)
        ftx.addRow(row_flips)

        row_tx_btn = QtWidgets.QHBoxLayout()
        btn_reset_tx = QtWidgets.QPushButton("Reset")
        btn_reset_tx.clicked.connect(self._reset_audio_transforms)
        btn_bake_tx = QtWidgets.QPushButton("Bake to Canvas")
        btn_bake_tx.setToolTip("Apply Pitch Scale / Shear / Flips / Time Shift permanently to the editable canvas (undoable)")
        btn_bake_tx.clicked.connect(self._bake_transform_to_canvas)
        row_tx_btn.addWidget(btn_reset_tx)
        row_tx_btn.addWidget(btn_bake_tx)
        ftx.addRow(row_tx_btn)
        sb.addWidget(grp_tx)

        # 6. Synthesize & Export Actions
        self.btn_synth = QtWidgets.QPushButton("⚡ Synthesize Audio (IFFT)")
        self.btn_synth.setMinimumHeight(38)
        self.btn_synth.setStyleSheet(
            "QPushButton { background: #0098c8; color: white; font-weight: bold; font-size: 13px; border-radius: 4px; }"
            "QPushButton:hover { background: #00b2eb; }"
            "QPushButton:disabled { background: #3b4252; color: #8892a6; }"
        )
        self.btn_synth.clicked.connect(self._run_synthesis)
        sb.addWidget(self.btn_synth)

        row_exp = QtWidgets.QHBoxLayout()
        self.btn_exp_wav = QtWidgets.QPushButton("Export WAV…")
        self.btn_exp_wav.setEnabled(False)
        self.btn_exp_wav.clicked.connect(self._export_wav)
        self.btn_exp_png = QtWidgets.QPushButton("Export Spec PNG…")
        self.btn_exp_png.setEnabled(False)
        self.btn_exp_png.clicked.connect(self._export_spec_png)
        row_exp.addWidget(self.btn_exp_wav)
        row_exp.addWidget(self.btn_exp_png)
        sb.addLayout(row_exp)

        self.btn_exp_draw = QtWidgets.QPushButton("Export Drawing PNG…")
        self.btn_exp_draw.clicked.connect(self._export_drawing_png)
        sb.addWidget(self.btn_exp_draw)

        row_exp_vid = QtWidgets.QHBoxLayout()
        self.cb_video_plots = QtWidgets.QComboBox()
        self.cb_video_plots.addItem("Video: Both Plots", "both")
        self.cb_video_plots.addItem("Video: Input Image", "image")
        self.cb_video_plots.addItem("Video: Spectrogram", "spectrogram")
        self.cb_video_plots.setToolTip("Select which plot(s) to include in exported video")
        self.btn_exp_vid = QtWidgets.QPushButton("Export Video…")
        self.btn_exp_vid.setToolTip("Export synchronized MP4 / WebM video with moving playback cursor via ffmpeg")
        self.btn_exp_vid.setEnabled(False)
        self.btn_exp_vid.clicked.connect(self._export_video)
        row_exp_vid.addWidget(self.cb_video_plots, 1)
        row_exp_vid.addWidget(self.btn_exp_vid, 1)
        sb.addLayout(row_exp_vid)
        sb.addStretch(1)

        # ---- RIGHT AREA (Transport + Drawing Toolbar + Vertically Stacked Viewer) ----
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(6)
        root.addLayout(right, 1)

        # Transport Bar
        trans = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton("▶ Play")
        self.btn_play.setEnabled(False)
        self.btn_play.setFixedWidth(92)
        self.btn_play.clicked.connect(self._toggle_play)

        self.btn_stop = QtWidgets.QPushButton("■ Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setFixedWidth(74)
        self.btn_stop.clicked.connect(self._stop_play)

        self.chk_loop = QtWidgets.QCheckBox("Loop")
        self.chk_loop.toggled.connect(self._on_loop_toggled)

        self.lbl_time = QtWidgets.QLabel("00:00.00 / 00:00.00")
        self.lbl_time.setStyleSheet(
            "font-family: monospace; font-size: 13px; font-weight: bold; "
            "color: #50f5ff; background: #14171d; padding: 3px 8px; border-radius: 4px;"
        )

        self.lbl_hover = QtWidgets.QLabel("Draw on top panel • Scrub on lower spectrograms")
        self.lbl_hover.setStyleSheet("font-family: monospace; font-size: 11px; color: #9aa4b8;")

        trans.addWidget(self.btn_play)
        trans.addWidget(self.btn_stop)
        trans.addWidget(self.chk_loop)
        trans.addSpacing(10)
        trans.addWidget(self.lbl_time)
        trans.addSpacing(12)
        trans.addWidget(self.lbl_hover, 1)
        self.lbl_speed = QtWidgets.QLabel("Speed 1.00×")
        self.lbl_speed.setStyleSheet("font-size: 11px; color: #9aa4b8;")
        trans.addWidget(self.lbl_speed)
        self.sl_speed = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sl_speed.setRange(25, 200)
        self.sl_speed.setValue(100)
        self.sl_speed.setFixedWidth(85)
        self.sl_speed.setToolTip("Live playback tape speed (coupled speed + pitch)")
        self.sl_speed.valueChanged.connect(self._on_speed_changed)
        trans.addWidget(self.sl_speed)
        trans.addWidget(QtWidgets.QLabel("Master:"))
        self.sl_master = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sl_master.setRange(0, 120)
        self.sl_master.setValue(85)
        self.sl_master.setFixedWidth(95)
        self.sl_master.valueChanged.connect(self._on_master_changed)
        trans.addWidget(self.sl_master)

        lbl_be = QtWidgets.QLabel(f"[{self.player.backend_name}]")
        lbl_be.setStyleSheet("color: #7d879c; font-size: 10px;")
        trans.addWidget(lbl_be)
        right.addLayout(trans)

        # Drawing Toolbar (2 compact rows inside styled frame)
        draw_bar = QtWidgets.QFrame()
        draw_bar.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        draw_bar_layout = QtWidgets.QVBoxLayout(draw_bar)
        draw_bar_layout.setContentsMargins(6, 4, 6, 4)
        draw_bar_layout.setSpacing(4)

        dr1 = QtWidgets.QHBoxLayout()
        dr1.setSpacing(4)
        btn_nw = QtWidgets.QPushButton("New White")
        btn_nw.clicked.connect(lambda: self._new_blank_canvas("white"))
        btn_nb = QtWidgets.QPushButton("New Black")
        btn_nb.clicked.connect(lambda: self._new_blank_canvas("black"))
        btn_nt = QtWidgets.QPushButton("New Transp.")
        btn_nt.setToolTip("New transparent RGBA canvas (ideal for 4-channel color + alpha)")
        btn_nt.clicked.connect(lambda: self._new_blank_canvas("transparent"))
        btn_nf = QtWidgets.QPushButton("New FOA")
        btn_nf.setToolTip("New Ambisonics B-Format canvas (draw 3D direction colors; W=Alpha auto-calculated)")
        btn_nf.clicked.connect(self._new_ambisonics_canvas)
        btn_clr = QtWidgets.QPushButton("Clear")
        btn_clr.clicked.connect(lambda: self.viewer.clear_canvas())
        self.btn_undo = QtWidgets.QPushButton("↶")
        self.btn_undo.setFixedWidth(30)
        self.btn_undo.setToolTip("Undo (Ctrl+Z)")
        self.btn_undo.setEnabled(False)
        self.btn_redo = QtWidgets.QPushButton("↷")
        self.btn_redo.setFixedWidth(30)
        self.btn_redo.setToolTip("Redo (Ctrl+Shift+Z)")
        self.btn_redo.setEnabled(False)
        for b in (btn_nw, btn_nb, btn_nt, btn_nf, btn_clr, self.btn_undo, self.btn_redo):
            dr1.addWidget(b)

        dr1.addSpacing(8)
        self.tool_buttons = {}
        tool_defs = [
            ("scrub", "Scrub", "Scrub playhead on all panels (S)"),
            ("brush", "✎ Brush", "Freehand brush (B)"),
            ("line", "╱ Line", "Straight glissando line — Shift snaps H/V (L)"),
            ("arc", "⌢ Arc", "1-drag parabolic arc — Alt flips bend, wheel adjusts curvature (A)"),
            ("curve", "⌒ Curve", "2-step quadratic Bézier parabola — Esc cancels (Q)"),
            ("eraser", "⌫ Eraser", "Eraser (E)"),
        ]
        for tid, tlbl, tip in tool_defs:
            tb = QtWidgets.QPushButton(tlbl)
            tb.setCheckable(True)
            tb.setToolTip(tip)
            tb.setStyleSheet("QPushButton:checked { background: #0098c8; color: white; font-weight: bold; }")
            tb.clicked.connect(lambda _=False, t=tid: self._select_tool(t))
            dr1.addWidget(tb)
            self.tool_buttons[tid] = tb
        self.tool_buttons["brush"].setChecked(True)
        dr1.addStretch(1)
        draw_bar_layout.addLayout(dr1)

        dr2 = QtWidgets.QHBoxLayout()
        dr2.setSpacing(6)
        dr2.addWidget(QtWidgets.QLabel("Swatches:"))
        self.swatch_btns: List[QtWidgets.QPushButton] = []
        for i in range(4):
            sb_btn = QtWidgets.QPushButton()
            sb_btn.setFixedSize(22, 22)
            sb_btn.clicked.connect(lambda _=False, idx=i: self._select_swatch(idx))
            dr2.addWidget(sb_btn)
            self.swatch_btns.append(sb_btn)
        self.btn_custom_col = QtWidgets.QPushButton("🎨")
        self.btn_custom_col.setFixedWidth(28)
        self.btn_custom_col.setToolTip("Pick custom drawing color")
        self.btn_custom_col.clicked.connect(self._pick_draw_color)
        dr2.addWidget(self.btn_custom_col)

        dr2.addSpacing(8)
        dr2.addWidget(QtWidgets.QLabel("Size:"))
        self.sp_bsize = QtWidgets.QSpinBox()
        self.sp_bsize.setRange(1, 40)
        self.sp_bsize.setValue(5)
        self.sp_bsize.valueChanged.connect(lambda v: setattr(self.viewer, "brush_size", float(v)))
        dr2.addWidget(self.sp_bsize)

        dr2.addWidget(QtWidgets.QLabel("Opac:"))
        self.sp_bopac = self._mk_dspin(0.05, 1.0, 1.0, 0.05, 2)
        self.sp_bopac.setFixedWidth(64)
        self.sp_bopac.valueChanged.connect(lambda v: setattr(self.viewer, "brush_opacity", float(v)))
        dr2.addWidget(self.sp_bopac)

        dr2.addWidget(QtWidgets.QLabel("Soft:"))
        self.sp_bsoft = QtWidgets.QSpinBox()
        self.sp_bsoft.setRange(0, 12)
        self.sp_bsoft.setValue(0)
        self.sp_bsoft.valueChanged.connect(lambda v: setattr(self.viewer, "brush_softness", float(v)))
        dr2.addWidget(self.sp_bsoft)

        dr2.addSpacing(8)
        self.chk_grid = QtWidgets.QCheckBox("Grid")
        self.chk_grid.setChecked(True)
        self.chk_grid.setToolTip("Non-destructive visual pitch & time guide grid")
        self.chk_grid.toggled.connect(lambda v: (setattr(self.viewer, "guide_grid", v), self.viewer.update()))
        dr2.addWidget(self.chk_grid)

        self.chk_snap = QtWidgets.QCheckBox("Snap Pitch")
        self.chk_snap.setToolTip("Snap brush/line vertical position to nearest semitone in 'notes' mode")
        self.chk_snap.toggled.connect(lambda v: setattr(self.viewer, "snap_pitch", v))
        dr2.addWidget(self.chk_snap)

        self.chk_autosynth = QtWidgets.QCheckBox("Auto-Synth")
        self.chk_autosynth.setToolTip("Automatically re-synthesize after each drawn stroke")
        dr2.addWidget(self.chk_autosynth)

        dr2.addSpacing(10)
        dr2.addWidget(QtWidgets.QLabel("Zoom X:"))
        self.sp_zoom_x = self._mk_dspin(1.0, 12.0, 1.0, 0.2, 1)
        self.sp_zoom_x.setFixedWidth(58)
        self.sp_zoom_x.setToolTip("Horizontal view scale (Ctrl+Wheel)")
        self.sp_zoom_x.valueChanged.connect(self._on_zoom_spin_changed)
        dr2.addWidget(self.sp_zoom_x)

        dr2.addWidget(QtWidgets.QLabel("Zoom Y:"))
        self.sp_zoom_y = self._mk_dspin(0.5, 5.0, 1.0, 0.1, 2)
        self.sp_zoom_y.setFixedWidth(62)
        self.sp_zoom_y.setToolTip("Vertical view scale (Shift+Wheel or drag any panel's bottom border)")
        self.sp_zoom_y.valueChanged.connect(self._on_zoom_spin_changed)
        dr2.addWidget(self.sp_zoom_y)

        btn_fit = QtWidgets.QPushButton("Fit")
        btn_fit.setFixedWidth(36)
        btn_fit.setToolTip("Reset View Zoom to 1:1 (key: 0)")
        btn_fit.clicked.connect(self._reset_view_zoom)
        dr2.addWidget(btn_fit)

        self.chk_follow = QtWidgets.QCheckBox("Follow")
        self.chk_follow.setChecked(True)
        self.chk_follow.setToolTip("Auto-scroll horizontally to follow playhead when zoomed in")
        dr2.addWidget(self.chk_follow)

        dr2.addStretch(1)
        draw_bar_layout.addLayout(dr2)

        right.addWidget(draw_bar)

        # Ambisonics B-Format 3D Spatial Brush Bar (shown automatically in Ambisonics mode)
        self.ambi_bar = QtWidgets.QFrame()
        self.ambi_bar.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.ambi_bar.setStyleSheet("QFrame { background: #141a24; border: 1px solid #29384f; border-radius: 4px; }")
        ambi_l = QtWidgets.QHBoxLayout(self.ambi_bar)
        ambi_l.setContentsMargins(8, 3, 8, 3)
        ambi_l.setSpacing(7)

        lbl_ab = QtWidgets.QLabel("AMBISONICS 3D BRUSH")
        lbl_ab.setStyleSheet("color: #50f5ff; font-weight: bold; font-size: 10px; border: none;")
        ambi_l.addWidget(lbl_ab)

        self.ambi_radar = AmbisonicsRadarWidget()
        self.ambi_radar.directionChanged.connect(self._on_ambi_radar_changed)
        ambi_l.addWidget(self.ambi_radar)

        self.lbl_ambi_el = QtWidgets.QLabel("Elev 0°")
        self.lbl_ambi_el.setStyleSheet("font-size: 11px; color: #b7c4db; border: none;")
        ambi_l.addWidget(self.lbl_ambi_el)
        self.sl_ambi_el = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sl_ambi_el.setRange(-90, 90)
        self.sl_ambi_el.setSingleStep(5)
        self.sl_ambi_el.setValue(0)
        self.sl_ambi_el.setFixedWidth(72)
        self.sl_ambi_el.valueChanged.connect(self._on_ambi_elev_changed)
        ambi_l.addWidget(self.sl_ambi_el)

        for label, az, el, rad in (
            ("Front", 0.0, 0.0, 1.0),
            ("Left", 90.0, 0.0, 1.0),
            ("Back", 180.0, 0.0, 1.0),
            ("Right", -90.0, 0.0, 1.0),
            ("Up", 0.0, 90.0, 1.0),
            ("Down", 0.0, -90.0, 1.0),
            ("Omni", 0.0, 0.0, 0.0),
        ):
            b = QtWidgets.QPushButton(label)
            b.setMaximumWidth(48)
            b.clicked.connect(lambda _=False, a=az, e=el, r=rad: self._set_ambi_direction(a, e, r))
            ambi_l.addWidget(b)

        self.chk_ambi_orbit = QtWidgets.QCheckBox("360° Orbit Stroke")
        self.chk_ambi_orbit.setToolTip("Smoothly sweep azimuth 360° along the stroke across time")
        self.chk_ambi_orbit.toggled.connect(self._on_ambi_orbit_toggled)
        ambi_l.addWidget(self.chk_ambi_orbit)

        self.lbl_ambi_swatch = QtWidgets.QLabel()
        self.lbl_ambi_swatch.setFixedSize(20, 20)
        ambi_l.addWidget(self.lbl_ambi_swatch)

        self.lbl_ambi_readout = QtWidgets.QLabel("")
        self.lbl_ambi_readout.setStyleSheet("font-family: monospace; font-size: 10.5px; color: #b7c4db; border: none;")
        ambi_l.addWidget(self.lbl_ambi_readout, 1)

        self.ambi_bar.setVisible(False)
        right.addWidget(self.ambi_bar)

        # Vertically Stacked Scrollable Viewer (both H and V scrolling for independent Zoom X / Zoom Y!)
        self.viewer_scroll = QtWidgets.QScrollArea()
        self.viewer_scroll.setWidgetResizable(False)
        self.viewer = StackedSpectrogramWidget()
        self.viewer.seekRequested.connect(self._on_seek)
        self.viewer.hoverChanged.connect(self.lbl_hover.setText)
        self.viewer.canvasModified.connect(self._on_canvas_modified)
        self.viewer.historyChanged.connect(self._on_history_changed)
        self.viewer.zoomChanged.connect(self._on_viewer_zoom_changed)
        self.viewer.wheelZoomXRequested.connect(self._on_wheel_zoom_x)
        self.btn_undo.clicked.connect(self.viewer.undo)
        self.btn_redo.clicked.connect(self.viewer.redo)
        self.viewer_scroll.setWidget(self.viewer)
        self.viewer_scroll.horizontalScrollBar().valueChanged.connect(self._sync_viewer_metrics)
        right.addWidget(self.viewer_scroll, 1)

        # Status bar
        self.status_lbl = QtWidgets.QLabel("Ready — draw on the top panel or open an image/SVG/PDF.")
        self.statusBar().addWidget(self.status_lbl, 1)
        self.viewer.statusHint.connect(self.status_lbl.setText)

        self._refresh_swatches()
        self._sync_ambi_brush_ui(apply_color=False)

    # ---- Ambisonics 3D Spatial Brush Handlers ----
    def _set_ambi_direction(self, az_deg: float, el_deg: float, radius: float):
        self.viewer.ambi_az_deg = float(az_deg)
        self.viewer.ambi_el_deg = float(el_deg)
        self.viewer.ambi_radius = float(radius)
        self._sync_ambi_brush_ui(apply_color=True)

    def _on_ambi_radar_changed(self, az_deg: float, radius: float):
        self.viewer.ambi_az_deg = float(az_deg)
        self.viewer.ambi_radius = float(radius)
        self._sync_ambi_brush_ui(apply_color=True)

    def _on_ambi_elev_changed(self, val: int):
        self.viewer.ambi_el_deg = float(val)
        if self.viewer.ambi_radius < 0.05:
            self.viewer.ambi_radius = 1.0
        self._sync_ambi_brush_ui(apply_color=True)

    def _on_ambi_orbit_toggled(self, checked: bool):
        self.viewer.ambi_orbit_active = bool(checked) and (self.cb_color_mode.currentText() == "ambisonics")
        self._sync_ambi_brush_ui(apply_color=False)

    def _sync_ambi_brush_ui(self, apply_color: bool = False):
        if not hasattr(self, "ambi_bar"):
            return
        is_ambi = self.cb_color_mode.currentText() == "ambisonics"
        self.ambi_bar.setVisible(is_ambi)
        self.viewer.ambi_orbit_active = is_ambi and self.chk_ambi_orbit.isChecked()

        az = self.viewer.ambi_az_deg
        el = self.viewer.ambi_el_deg
        rad = self.viewer.ambi_radius
        x, y, z, col = ambi_dir_to_vec_qcolor(az, el, rad)

        self.ambi_radar.set_state(az, el, rad)
        self.sl_ambi_el.blockSignals(True)
        self.sl_ambi_el.setValue(int(round(el)))
        self.sl_ambi_el.blockSignals(False)
        self.lbl_ambi_el.setText(f"Elev {int(round(el))}°")
        self.lbl_ambi_swatch.setStyleSheet(
            f"background: {col.name()}; border: 1px solid #6b7a94; border-radius: 3px;"
        )
        orbit_tag = " [360° Orbit]" if self.viewer.ambi_orbit_active else ""
        self.lbl_ambi_readout.setText(
            f"Az {int(round(az))}° El {int(round(el))}° | X:{x:+.2f} Y:{y:+.2f} Z:{z:+.2f} | W=auto (α){orbit_tag}"
        )
        if apply_color and is_ambi:
            self.active_swatch = -1
            self.viewer.draw_color = col
            if self.viewer.tool in ("scrub", "eraser"):
                self._select_tool("brush")
            self._refresh_swatches()

    def _new_ambisonics_canvas(self):
        self._new_blank_canvas("transparent")
        self.cb_color_mode.setCurrentText("ambisonics")
        self.sp_threshold.setValue(0.02)
        self.sp_gamma.setValue(1.0)
        for i, spec in enumerate(("alpha", "r", "g", "b")):
            self.ch_rows[i]["chk"].setChecked(True)
            self.ch_rows[i]["cmb"].setCurrentText(spec)
            self.ch_rows[i]["pan"].setValue(0)
        self._set_ambi_direction(0.0, 0.0, 1.0)
        self._select_tool("brush")
        self.status_lbl.setText(
            "New Ambisonics B-Format canvas — aim the 3D radar or enable 360° Orbit Stroke; W (Alpha) is auto-calculated!"
        )

    @staticmethod
    def _mk_dspin(lo: float, hi: float, val: float, step: float, decimals: int) -> QtWidgets.QDoubleSpinBox:
        sp = QtWidgets.QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setDecimals(decimals)
        sp.setValue(val)
        return sp

    # ---- Drawing Toolbar Handlers ----
    def _select_tool(self, tool: str):
        for tid, btn in self.tool_buttons.items():
            btn.setChecked(tid == tool)
        self.viewer.set_tool(tool)

    def _refresh_swatches(self):
        bg_mode = self.viewer.canvas_bg_mode if hasattr(self, "viewer") else "white"
        for i, btn in enumerate(self.swatch_btns):
            spec = self.ch_rows[i]["cmb"].currentText().strip()
            enabled = self.ch_rows[i]["chk"].isChecked()
            col = channel_spec_to_qcolor(spec, bg_mode)
            ring = "2px solid #50f5ff" if self.active_swatch == i else "1px solid #556075"
            if spec.lower() in ("alpha", "inv_alpha", "a"):
                bg_css = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #888, stop:0.5 #fff, stop:1 #888)"
            else:
                bg_css = col.name()
            btn.setStyleSheet(
                f"QPushButton {{ background: {bg_css}; border: {ring}; border-radius: 11px; "
                f"opacity: {1.0 if enabled else 0.45}; }}"
            )
            btn.setToolTip(f"Draw with Ch {i + 1} [{spec}]")

    def _select_swatch(self, idx: int):
        self.active_swatch = idx
        spec = self.ch_rows[idx]["cmb"].currentText().strip()
        col = channel_spec_to_qcolor(spec, self.viewer.canvas_bg_mode)
        self.viewer.draw_color = col
        if not self.ch_rows[idx]["chk"].isChecked():
            self.ch_rows[idx]["chk"].setChecked(True)
        if self.viewer.tool in ("scrub", "eraser"):
            self._select_tool("brush")
        self._refresh_swatches()

    def _pick_draw_color(self):
        c = QtWidgets.QColorDialog.getColor(self.viewer.draw_color, self, "Select Drawing Color")
        if c.isValid():
            self.active_swatch = -1
            self.viewer.draw_color = c
            if self.viewer.tool in ("scrub", "eraser"):
                self._select_tool("brush")
            self._refresh_swatches()

    def _new_blank_canvas(self, mode: str):
        self.player.stop()
        self.input_path = None
        self.lbl_file.setText(f"Drawn Canvas ({mode}, 1000×500)")
        self.sp_x0.setValue(0.0); self.sp_y0.setValue(0.0); self.sp_x1.setValue(1.0); self.sp_y1.setValue(1.0)
        self.viewer.create_blank_canvas(mode, 1000, 500)
        if mode == "white":
            self.cb_polarity.setCurrentText("dark")
            self.cb_bg.setCurrentText("white")
            self.viewer.draw_color = QtGui.QColor(17, 17, 17)
        elif mode == "black":
            self.cb_polarity.setCurrentText("light")
            self.cb_bg.setCurrentText("black")
            self.viewer.draw_color = QtGui.QColor(255, 255, 255)
        else:
            self.cb_polarity.setCurrentText("auto")
            self.cb_bg.setCurrentText("white")
            self._select_swatch(0)
        self._refresh_swatches()
        if self.viewer.tool == "scrub":
            self._select_tool("brush")
        self.status_lbl.setText(f"Created blank {mode} canvas. Draw on top panel, then click ⚡ Synthesize!")

    def _on_history_changed(self, can_undo: bool, can_redo: bool):
        self.btn_undo.setEnabled(can_undo)
        self.btn_redo.setEnabled(can_redo)

    def _on_canvas_modified(self):
        if self.chk_autosynth.isChecked():
            self.auto_synth_timer.start()

    def _maybe_auto_synth_fire(self):
        if self.worker is None or not self.worker.isRunning():
            self._run_synthesis()

    # ---- Drag & Drop ----
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path and os.path.isfile(path):
                self._load_file(path)

    # ---- File & Presets ----
    def _open_file_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Image, SVG, or PDF", str(SCRIPT_DIR),
            "Images / SVG / PDF (*.png *.jpg *.jpeg *.svg *.pdf *.tif *.tiff *.bmp *.webp);;All Files (*)",
        )
        if path:
            self._load_file(path)

    def _load_file(self, path: str):
        self.input_path = path
        self.lbl_file.setText(Path(path).name)
        self.lbl_file.setToolTip(path)
        self.status_lbl.setText(f"Loaded: {path}")
        try:
            rgba = core.load_input_image(
                Path(path), dpi=self.sp_dpi.value(), crop=self._current_crop(),
                ignore_text=self.chk_ignore_text.isChecked(),
            )
            scale = self.cb_scale.currentText()
            fmin_hz = core.parse_freq_or_note(self.ed_fmin.text(), scale) * (2.0 ** self.sp_octave.value())
            fmax_hz = core.parse_freq_or_note(self.ed_fmax.text(), scale) * (2.0 ** self.sp_octave.value())
            self.viewer.load_rgba_into_canvas(rgba, Path(path).name, scale, fmin_hz, fmax_hz, self.sp_duration.value())
            self._refresh_swatches()
        except Exception as exc:
            self.status_lbl.setText(f"Preview error: {exc}")

    def _apply_caryevschi_preset(self):
        svg = SCRIPT_DIR / "examples" / "caryevschi_paraboloides_1.svg"
        if svg.exists():
            self.sp_x0.setValue(0.0)
            self.sp_y0.setValue(0.0)
            self.sp_x1.setValue(1.0)
            self.sp_y1.setValue(1.0)
            self.cb_polarity.setCurrentText("dark")
            self.cb_bg.setCurrentText("white")
            self.sp_threshold.setValue(0.15)
            self.sp_gamma.setValue(1.40)
            self.cb_scale.setCurrentText("notes")
            self.ed_fmin.setText("C3")
            self.ed_fmax.setText("G6")
            self.sp_duration.setValue(30.0)
            self.sp_octave.setValue(0.0)
            self.cb_color_mode.setCurrentText("unmix")
            self.ch_rows[0]["chk"].setChecked(True)
            self.ch_rows[0]["cmb"].setCurrentText("luma")
            for i in range(1, 4):
                self.ch_rows[i]["chk"].setChecked(False)
            self._load_file(str(svg))
            return

        pdf = SCRIPT_DIR / "examples" / "AR-BeUNQ_FFVR-ITDT-67_clean.pdf"
        if not pdf.exists():
            pdf = SCRIPT_DIR / "AR-BeUNQ_FFVR-ITDT-67_clean.pdf"
        if not pdf.exists():
            pdf = SCRIPT_DIR / "AR-BeUNQ_FFVR-ITDT-67.pdf"
        if not pdf.exists():
            QtWidgets.QMessageBox.information(self, "Preset", "Caryevschi example score not found.")
            return
        self.sp_x0.setValue(0.1070)
        self.sp_y0.setValue(0.0450)
        self.sp_x1.setValue(0.9360)
        self.sp_y1.setValue(0.9040)
        self.cb_polarity.setCurrentText("dark")
        self.cb_bg.setCurrentText("white")
        self.sp_threshold.setValue(0.35)
        self.sp_gamma.setValue(1.50)
        self.cb_scale.setCurrentText("notes")
        self.ed_fmin.setText("C3")
        self.ed_fmax.setText("G6")
        self.sp_duration.setValue(30.0)
        self.sp_octave.setValue(0.0)
        self.cb_color_mode.setCurrentText("unmix")
        self.ch_rows[0]["chk"].setChecked(True)
        self.ch_rows[0]["cmb"].setCurrentText("luma")
        for i in range(1, 4):
            self.ch_rows[i]["chk"].setChecked(False)
        self._load_file(str(pdf))

    def _apply_ambisonics_demo(self):
        svg = SCRIPT_DIR / "examples" / "ambisonics_bformat_orbit.svg"
        if not svg.exists():
            QtWidgets.QMessageBox.information(self, "Ambisonics Demo", "examples/ambisonics_bformat_orbit.svg not found.")
            return
        self.sp_x0.setValue(0.0)
        self.sp_y0.setValue(0.0)
        self.sp_x1.setValue(1.0)
        self.sp_y1.setValue(1.0)
        self.cb_polarity.setCurrentText("auto")
        self.cb_bg.setCurrentText("white")
        self.sp_threshold.setValue(0.02)
        self.sp_gamma.setValue(1.0)
        self.cb_scale.setCurrentText("notes")
        self.ed_fmin.setText("C3")
        self.ed_fmax.setText("C6")
        self.sp_duration.setValue(8.0)
        self.sp_octave.setValue(0.0)
        self.cb_color_mode.setCurrentText("ambisonics")
        for i, spec in enumerate(("alpha", "r", "g", "b")):
            self.ch_rows[i]["chk"].setChecked(True)
            self.ch_rows[i]["cmb"].setCurrentText(spec)
            self.ch_rows[i]["pan"].setValue(0)
        self._load_file(str(svg))
        self.status_lbl.setText(
            "Loaded Ambisonics B-Format demo (Alpha=W, R/G/B=X/Y/Z). Click ⚡ Synthesize!"
        )

    def _preset_byra_channels(self):
        self.cb_color_mode.setCurrentText("unmix")
        presets = ["blue", "yellow", "red", "alpha"]
        pans = [-60, -20, 20, 60]
        for i, (col, pan) in enumerate(zip(presets, pans)):
            self.ch_rows[i]["chk"].setChecked(True)
            self.ch_rows[i]["cmb"].setCurrentText(col)
            self.ch_rows[i]["pan"].setValue(pan)
        self._select_swatch(0)

    def _pick_channel_color(self, idx: int):
        c = QtWidgets.QColorDialog.getColor(parent=self, title=f"Select Color for Channel {idx + 1}")
        if c.isValid():
            self.ch_rows[idx]["cmb"].setCurrentText(c.name())
            self.ch_rows[idx]["chk"].setChecked(True)
            self._refresh_swatches()

    def _on_scale_changed(self, scale: str):
        if scale == "notes":
            self.ed_fmin.setText("C3")
            self.ed_fmax.setText("G6")
        elif scale == "log":
            self.ed_fmin.setText("100")
            self.ed_fmax.setText("4000")
        else:
            self.ed_fmin.setText("100")
            self.ed_fmax.setText("8000")
        try:
            fmin_hz = core.parse_freq_or_note(self.ed_fmin.text(), scale) * (2.0 ** self.sp_octave.value())
            fmax_hz = core.parse_freq_or_note(self.ed_fmax.text(), scale) * (2.0 ** self.sp_octave.value())
            self.viewer.update_axis_params(scale, fmin_hz, fmax_hz, self.sp_duration.value())
        except Exception:
            pass

    def _current_crop(self) -> Optional[Tuple[float, float, float, float]]:
        vals = (self.sp_x0.value(), self.sp_y0.value(), self.sp_x1.value(), self.sp_y1.value())
        if vals == (0.0, 0.0, 1.0, 1.0):
            return None
        return vals

    def _run_synthesis(self):
        rgba = self.viewer.get_rgba_float()
        if rgba is None:
            self._new_blank_canvas("white")
            rgba = self.viewer.get_rgba_float()
        ch_specs = [r["cmb"].currentText().strip() for r in self.ch_rows if r["chk"].isChecked() and r["cmb"].currentText().strip()]
        if self.cb_color_mode.currentText() != "ambisonics" and not ch_specs:
            QtWidgets.QMessageBox.warning(self, "No Channels", "Please enable at least one output channel.")
            return

        self.player.stop()
        self.btn_synth.setEnabled(False)
        self.btn_play.setEnabled(False)
        self.btn_stop.setEnabled(False)

        n_fft = int(self.cb_nfft.currentText())
        hop_div = int(self.cb_hop_div.currentText().split()[0])
        params = {
            "rgba": rgba,
            "input_path": self.input_path or "",
            "dpi": self.sp_dpi.value(),
            "pdf_page": 1,
            "crop": None,
            "ignore_text": self.chk_ignore_text.isChecked(),
            "channels": ch_specs,
            "polarity": self.cb_polarity.currentText(),
            "bg": self.cb_bg.currentText().strip() or "auto",
            "color_mode": self.cb_color_mode.currentText(),
            "scale": self.cb_scale.currentText(),
            "fmin": self.ed_fmin.text().strip(),
            "fmax": self.ed_fmax.text().strip(),
            "duration": self.sp_duration.value(),
            "octave_shift": self.sp_octave.value(),
            "sr": 48000,
            "n_fft": n_fft,
            "hop": max(64, n_fft // hop_div),
            "phase": self.cb_phase.currentText(),
            "gl_iters": self.sp_gl.value(),
            "timbre": self.cb_timbre.currentText(),
            "spectral_tilt": self.sp_tilt.value(),
            "threshold": self.sp_threshold.value(),
            "gamma": self.sp_gamma.value(),
            "blur": self.sp_blur.value(),
            "equal_loudness": self.chk_eq.isChecked(),
            "normalize": self.cb_norm.currentText(),
            "time_scale": self.sp_time_scale.value(),
            "pitch_scale": self.sp_pitch_scale.value(),
            "pitch_anchor": self.cb_pitch_anchor.currentText(),
            "freq_shift_hz": self.sp_freq_shift.value(),
            "time_shift": self.sp_time_shift.value() / 100.0,
            "shear": self.sp_shear.value(),
            "reverse_time": self.chk_rev_time.isChecked(),
            "invert_pitch": self.chk_inv_pitch.isChecked(),
        }
        self.worker = SynthWorker(params)
        self.worker.progress.connect(self.status_lbl.setText)
        self.worker.finished_ok.connect(self._on_synth_done)
        self.worker.failed.connect(self._on_synth_error)
        self.worker.start()

    def _on_synth_done(self, result: dict):
        self.last_result = result
        is_ambisonics = bool(result.get("is_ambisonics", False))
        self.viewer.set_synth_data(result)
        self.player.ambisonics_decode = is_ambisonics
        self.player.set_audio(result["audio"], result["sr"])
        self._sync_mixer_to_player()

        self.btn_synth.setEnabled(True)
        self.btn_play.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.btn_exp_wav.setEnabled(True)
        self.btn_exp_png.setEnabled(True)
        self.btn_exp_vid.setEnabled(True)
        self.btn_play.setText("▶ Play")
        extra = (
            " [B-Format decoded to stereo headphones; Export WAV saves raw FuMa W,X,Y,Z]"
            if is_ambisonics
            else " Draw on top panel or scrub any lower spectrogram!"
        )
        self.status_lbl.setText(
            f"Synthesized {result['audio'].shape[1]} ch ({result['duration']:.2f}s @ {result['sr']} Hz).{extra}"
        )

    def _on_synth_error(self, msg: str):
        self.btn_synth.setEnabled(True)
        self.status_lbl.setText(f"Error: {msg}")
        QtWidgets.QMessageBox.critical(self, "Synthesis Error", msg)

    # ---- Mixer & Transport ----
    def _sync_mixer_to_player(self):
        enabled_rows = [r for r in self.ch_rows if r["chk"].isChecked()]
        for c, r in enumerate(enabled_rows):
            self.player.gains[c] = r["gain"].value() / 100.0
            self.player.pans[c] = r["pan"].value() / 100.0
            self.player.mutes[c] = r["mute"].isChecked()
            self.player.solos[c] = r["solo"].isChecked()

    def _row_to_active_ch(self, row_idx: int) -> Optional[int]:
        if not self.ch_rows[row_idx]["chk"].isChecked():
            return None
        return sum(1 for i in range(row_idx) if self.ch_rows[i]["chk"].isChecked())

    def _set_ch_mute(self, row_idx: int, val: bool):
        ch = self._row_to_active_ch(row_idx)
        if ch is not None and ch < 4:
            self.player.mutes[ch] = val

    def _set_ch_solo(self, row_idx: int, val: bool):
        ch = self._row_to_active_ch(row_idx)
        if ch is not None and ch < 4:
            self.player.solos[ch] = val

    def _set_ch_gain(self, row_idx: int, val: float):
        ch = self._row_to_active_ch(row_idx)
        if ch is not None and ch < 4:
            self.player.gains[ch] = val

    def _set_ch_pan(self, row_idx: int, val: float):
        ch = self._row_to_active_ch(row_idx)
        if ch is not None and ch < 4:
            self.player.pans[ch] = val

    def _on_master_changed(self, val: int):
        self.player.master_gain = val / 100.0

    def _on_speed_changed(self, val: int):
        rate = val / 100.0
        self.player.set_playback_rate(rate)
        self.lbl_speed.setText(f"Speed {rate:.2f}×")

    def _on_loop_toggled(self, val: bool):
        self.player.loop = val

    # ---- View Zoom X/Y & Scroll Synchronization ----
    def _sync_viewer_metrics(self):
        if hasattr(self, "viewer") and hasattr(self, "viewer_scroll"):
            vw = self.viewer_scroll.viewport().width()
            sx = self.viewer_scroll.horizontalScrollBar().value()
            self.viewer.set_viewport_metrics(vw, sx)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_viewer_metrics()

    def showEvent(self, event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self._sync_viewer_metrics)

    def _on_zoom_spin_changed(self):
        self.viewer.set_zoom(self.sp_zoom_x.value(), self.sp_zoom_y.value(), emit=False)

    def _on_viewer_zoom_changed(self, zx: float, zy: float):
        self.sp_zoom_x.blockSignals(True)
        self.sp_zoom_y.blockSignals(True)
        self.sp_zoom_x.setValue(zx)
        self.sp_zoom_y.setValue(zy)
        self.sp_zoom_x.blockSignals(False)
        self.sp_zoom_y.blockSignals(False)

    def _on_wheel_zoom_x(self, factor: float, anchor_x: float):
        hbar = self.viewer_scroll.horizontalScrollBar()
        old_plot_w = max(1, self.viewer.width() - self.viewer.LEFT_MARGIN - self.viewer.RIGHT_MARGIN)
        frac = float(np.clip((anchor_x - self.viewer.LEFT_MARGIN) / float(old_plot_w), 0.0, 1.0))
        rel_x = anchor_x - hbar.value()
        new_zx = float(np.clip(self.viewer.zoom_x * factor, 1.0, 12.0))
        self.viewer.set_zoom(new_zx, self.viewer.zoom_y, emit=True)
        new_plot_w = max(1, self.viewer.width() - self.viewer.LEFT_MARGIN - self.viewer.RIGHT_MARGIN)
        new_x = self.viewer.LEFT_MARGIN + frac * new_plot_w
        hbar.setValue(int(max(0, round(new_x - rel_x))))
        self._sync_viewer_metrics()

    def _reset_view_zoom(self):
        self.viewer.set_zoom(1.0, 1.0, emit=True)
        self.viewer_scroll.horizontalScrollBar().setValue(0)
        self._sync_viewer_metrics()

    # ---- Audio Transformations (Reset & Bake to Canvas) ----
    def _reset_audio_transforms(self):
        self.sp_time_scale.setValue(1.0)
        self.sp_pitch_scale.setValue(1.0)
        self.cb_pitch_anchor.setCurrentText("center")
        self.sp_freq_shift.setValue(0.0)
        self.sp_time_shift.setValue(0.0)
        self.sp_shear.setValue(0.0)
        self.chk_rev_time.setChecked(False)
        self.chk_inv_pitch.setChecked(False)

    def _bake_transform_to_canvas(self):
        rgba = self.viewer.get_rgba_float()
        if rgba is None:
            return
        bg_mode = self.viewer.canvas_bg_mode
        cval = (0.0, 0.0, 0.0, 0.0) if bg_mode == "transparent" else (
            (0.0, 0.0, 0.0, 1.0) if bg_mode == "black" else (1.0, 1.0, 1.0, 1.0)
        )
        transformed = core.apply_2d_score_transform(
            rgba,
            pitch_scale=self.sp_pitch_scale.value(),
            pitch_anchor=self.cb_pitch_anchor.currentText(),
            reverse_time=self.chk_rev_time.isChecked(),
            invert_pitch=self.chk_inv_pitch.isChecked(),
            time_shift=self.sp_time_shift.value() / 100.0,
            shear=self.sp_shear.value(),
            cval=cval,
        )
        self.viewer.work_qimg = rgba_float_to_qimage_rgba(transformed)
        self.viewer._push_undo()
        self.viewer.update()
        # Reset baked geometric sliders so they aren't applied twice
        self.sp_pitch_scale.setValue(1.0)
        self.sp_time_shift.setValue(0.0)
        self.sp_shear.setValue(0.0)
        self.chk_rev_time.setChecked(False)
        self.chk_inv_pitch.setChecked(False)
        self.viewer.canvasModified.emit()
        self.status_lbl.setText("Baked 2D transform onto canvas (Undo available with Ctrl+Z).")

    def _toggle_play(self):
        if self.last_result is None:
            return
        if self.player.is_playing:
            self.player.pause()
            self.btn_play.setText("▶ Play")
        else:
            self.player.play()
            self.btn_play.setText("⏸ Pause")

    def _stop_play(self):
        self.player.stop()
        self.btn_play.setText("▶ Play")
        self.viewer.set_cursor_time(0.0)

    def _on_seek(self, t: float):
        self.player.seek(t)

    def _on_tick(self):
        dur = self.player.duration
        t = self.player.current_time()
        self.viewer.set_cursor_time(t)
        self.lbl_time.setText(f"{self._fmt_time(t)} / {self._fmt_time(dur)}")
        # Auto-follow playhead horizontally when zoomed in
        if self.player.is_playing and self.chk_follow.isChecked() and self.viewer.zoom_x > 1.02 and dur > 0:
            hbar = self.viewer_scroll.horizontalScrollBar()
            plot_w = max(1, self.viewer.width() - self.viewer.LEFT_MARGIN - self.viewer.RIGHT_MARGIN)
            cx = self.viewer.LEFT_MARGIN + (t / dur) * plot_w
            target_scroll = int(max(0, round(cx - self.viewer_scroll.viewport().width() * 0.45)))
            if abs(hbar.value() - target_scroll) > 2:
                hbar.setValue(target_scroll)
        if not self.player.is_playing and self.btn_play.text().startswith("⏸"):
            self.btn_play.setText("▶ Play")

    @staticmethod
    def _fmt_time(sec: float) -> str:
        m = int(sec // 60)
        s = sec % 60.0
        return f"{m:02d}:{s:05.2f}"

    # ---- Exports ----
    def _export_wav(self):
        if self.last_result is None:
            return
        base = Path(self.input_path).stem if self.input_path else "drawing"
        default_name = str(SCRIPT_DIR / f"{base}_ifft.wav")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export Multi-Channel WAV", default_name, "WAV Audio (*.wav)")
        if path:
            core._write_wav(Path(path), self.last_result["sr"], self.last_result["audio"], bit_depth=16)
            self.status_lbl.setText(f"Exported WAV: {path}")

    def _export_spec_png(self):
        if self.last_result is None:
            return
        base = Path(self.input_path).stem if self.input_path else "drawing"
        default_name = str(SCRIPT_DIR / f"{base}_spectrogram.png")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export Spectrogram PNG", default_name, "PNG Image (*.png)")
        if path:
            r = self.last_result
            core.plot_audio_spectrogram(
                r["audio"], sr=r["sr"], labels=r["labels"], out_png=Path(path),
                scale=r["scale"], fmin=r["fmin_hz"], fmax=r["fmax_hz"],
                n_fft=r["n_fft"], hop=r["hop"], input_maps=r["maps"],
            )
            self.status_lbl.setText(f"Exported spectrogram PNG: {path}")

    def _export_drawing_png(self):
        if self.viewer.work_qimg is None:
            return
        base = Path(self.input_path).stem if self.input_path else "drawing"
        default_name = str(SCRIPT_DIR / f"{base}_canvas.png")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export Drawing PNG", default_name, "PNG Image (*.png)")
        if path:
            self.viewer.work_qimg.save(path, "PNG")
            self.status_lbl.setText(f"Exported drawing PNG: {path}")

    def _export_video(self):
        if self.last_result is None:
            return
        if self.video_worker is not None and self.video_worker.isRunning():
            return
        if not shutil.which("ffmpeg"):
            QtWidgets.QMessageBox.warning(
                self, "FFmpeg Not Found",
                "Export Video requires 'ffmpeg' installed in your PATH.",
            )
            return
        base = Path(self.input_path).stem if self.input_path else "beluga_drawing"
        default_name = str(SCRIPT_DIR / f"{base}_beluga.mp4")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Synchronized Video (FFmpeg)", default_name,
            "MP4 Video (*.mp4);;WebM Video (*.webm);;All Files (*)",
        )
        if not path:
            return
        r = self.last_result
        # Mix rendered audio using exact live mixer settings (Mute/Solo/Gain/Pan/Ambisonics/Tape Speed)
        audio = r["audio"]
        n_samples, n_ch = audio.shape
        rate = float(np.clip(self.player.playback_rate, 0.25, 2.0))
        if abs(rate - 1.0) > 1e-4:
            n_out = max(1, int(round(n_samples / rate)))
            idx = np.clip(np.arange(n_out, dtype=np.float64) * rate, 0.0, n_samples - 1.0001)
            i0 = np.floor(idx).astype(np.int64)
            i1 = np.minimum(i0 + 1, n_samples - 1)
            fr = (idx - i0)[:, None]
            audio_mixed_src = (1.0 - fr) * audio[i0] + fr * audio[i1]
        else:
            audio_mixed_src = audio
        stereo = np.zeros((len(audio_mixed_src), 2), dtype=np.float64)
        any_solo = any(self.player.solos[:n_ch])
        use_bformat = bool(r.get("is_ambisonics", False)) and n_ch == 4
        for c in range(n_ch):
            active = self.player.solos[c] if any_solo else (not self.player.mutes[c])
            g = (self.player.gains[c] if active else 0.0) * self.player.master_gain
            if use_bformat:
                ml, mr = BFORMAT_STEREO_MATRIX[c]
                stereo[:, 0] += audio_mixed_src[:, c] * (g * ml)
                stereo[:, 1] += audio_mixed_src[:, c] * (g * mr)
            else:
                pan = float(np.clip(self.player.pans[c], -1.0, 1.0))
                ang = (pan + 1.0) * (math.pi / 4.0)
                stereo[:, 0] += audio_mixed_src[:, c] * (g * math.cos(ang))
                stereo[:, 1] += audio_mixed_src[:, c] * (g * math.sin(ang))
        stereo = np.tanh(stereo * 0.95) / 0.95

        rgba = self.viewer.get_rgba_float()
        if rgba is None:
            rgba = r["rgba"]
        video_plots = str(self.cb_video_plots.currentData() or "both")

        self.btn_exp_vid.setEnabled(False)
        self.cb_video_plots.setEnabled(False)
        self.status_lbl.setText("Starting ffmpeg video export…")
        kwargs = {
            "rgba": rgba,
            "audio": audio,
            "sr": r["sr"],
            "labels": r["labels"],
            "out_video": Path(path),
            "scale": r["scale"],
            "fmin_hz": r["fmin_hz"],
            "fmax_hz": r["fmax_hz"],
            "n_fft": r["n_fft"],
            "hop": r["hop"],
            "title": self.viewer.canvas_label or base,
            "is_ambisonics": bool(r.get("is_ambisonics", False)),
            "stereo_audio": stereo,
            "spec_rgbs": r["spec_rgbs"],
            "rms_dbs": r["rms_dbs"],
            "fps": 30,
            "width": 1280,
            "plots": video_plots,
        }
        self.video_worker = VideoExportWorker(kwargs)
        self.video_worker.progress.connect(self.status_lbl.setText)
        self.video_worker.finished_ok.connect(self._on_video_export_done)
        self.video_worker.failed.connect(self._on_video_export_error)
        self.video_worker.start()

    def _on_video_export_done(self, path: str):
        self.btn_exp_vid.setEnabled(True)
        self.cb_video_plots.setEnabled(True)
        self.status_lbl.setText(f"Exported synchronized video: {path}")

    def _on_video_export_error(self, msg: str):
        self.btn_exp_vid.setEnabled(True)
        self.cb_video_plots.setEnabled(True)
        self.status_lbl.setText(f"Video export error: {msg}")
        QtWidgets.QMessageBox.critical(self, "Video Export Error", msg)

    def closeEvent(self, event):
        self.player.stop()
        super().closeEvent(event)


def main():
    app = QtWidgets.QApplication(sys.argv)
    init_file = sys.argv[1] if len(sys.argv) > 1 else None
    win = Img2AudioWindow(init_file)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
