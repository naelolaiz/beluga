# Beluga

**Beluga** is an interactive graphic-score-to-audio synthesizer and player — available as both a zero-dependency **Web Audio / JavaScript** app (ready for GitHub Pages) and a **Python Qt** desktop studio + CLI.

Draw directly on an editable time–frequency canvas or import any bitmap, SVG, or PDF, and synthesize it into multi-channel audio via **Inverse FFT (ISTFT) & Fast Griffin-Lim phase reconstruction**.

> **Live Web App:** [`https://naelolaiz.github.io/beluga/`](https://naelolaiz.github.io/beluga/)

---

## Why *Beluga*? — From *Catalina* (1967) to Today

In 1967, at the electronic music laboratory of the **CLAEM** (*Centro Latinoamericano de Altos Estudios Musicales*) inside the **Instituto Torcuato Di Tella** in Buenos Aires, Argentine engineer and pioneer **Fernando von Reichenbach** built the ***Convertidor Gráfico Analógico*** — one of the world's earliest graphical sound-synthesis machines.

Using a closed-circuit television camera mounted over a motorized roll of paper, the device optically scanned composers' hand-drawn lines, curves, and geometric figures and translated them directly into control voltages driving analog oscillators and filters. Landmark Latin American electroacoustic works — including **Pedro Caryevschi's *Analogías Parabolóides* (1970)** and **José Maranzano's *Mnemon I* (1970)** — were composed by drawing directly for this machine.

Rather than giving his bulky, heavy, cable-tangled laboratory contraption a grand futuristic title, von Reichenbach affectionately nicknamed it **"Catalina"** — a playful nod to the lumbering flying boats of the era (both the giant **Catalina** amphibians and, as recounted in Argentine press and archival profiles, a tongue-in-cheek send-up of the old **CAUSA** planes that rumbled low across the Río de la Plata toward Uruguay). It didn't look sleek, yet somehow it took off and made drawings sing.

**Beluga** carries that same spirit into the digital era: named after the **Airbus Beluga** — today's most gloriously bloated, unlikely-looking heavy cargo plane — it replaces the TV camera and analog paper roll with an interactive drawing studio, multi-channel color unmixing, and real-time IFFT resynthesis.

---

## Screenshots

### Direct Multi-Channel Drawing (`blue`, `yellow`, `red`, `alpha`)
![Beluga 4-channel transparent drawing and separated per-channel spectrograms](docs/screenshots/beluga_drawing_4ch.png)

### Independent H/V View Scaling (`Zoom X / Zoom Y` + Sticky Axis) & Audio Transformations
![Beluga zoomed view with sticky frequency axis, draggable bottom border, and pitch-compressed + sheared spectrogram](docs/screenshots/beluga_zoom_transform.png)

---

## Features

- **Draw or Import:**
  - Sketch directly on an editable RGBA canvas (`New White`, `New Black`, `New Transparent`, `Clear`, 30-step `Undo`/`Redo`, and `Export Drawing PNG`) or import any **PNG / JPG / WebP / SVG** *(plus **PDF** in Python)* — and even draw/erase directly on top of an imported score.
  - **Tools:** Freehand **Brush (`B`)** (size, opacity/intensity, softness), straight glissando **Line (`L`)** (`Shift` snaps horizontal sustained pitches or vertical broadband transients), 1-drag parabolic **Arc (`A`)** (`Alt` flips bend, mouse wheel adjusts curvature), 2-step quadratic Bézier **Curve (`Q`)**, transparent-aware **Eraser (`E`)**, and **Scrub (`S`)**.
  - Optional **non-destructive Guide Grid** (visual pitch/time lines never baked into audio), **Semitone Pitch Snapping**, and **Auto-Synth** on stroke release.
- **Frequency Scales:**
  - `notes`: logarithmic 12-TET musical pitch scale (supports English `C3`/`Bb4`/`G6`, Spanish `do3`/`sib4`/`sol6`, and MIDI numbers `48`–`91`).
  - `log`: logarithmic Hz.
  - `linear`: linear Hz.
- **Up to 4 Selectable Color / Alpha Channels & First-Order Ambisonics B-Format:**
  - Map colors (`blue`, `yellow`, `red`, `alpha`, `luma`, any named color, or custom `#RRGGBB`) via vectorized non-negative least-squares ink unmixing (or raw RGBA mode) to independent output audio channels.
  - **Ambisonics B-Format (`--color-mode ambisonics`):** Phase-coherent FuMa First-Order Ambisonics **`[W, X, Y, Z]`** where **`Alpha = W`** (omnidirectional pressure, `-3 dB` FuMa; auto-calculated from opacity or background contrast) and **`R / G / B = X / Y / Z`** (`2c - 1` signed front/back, left/right, up/down dipoles). Includes an interactive **Ambisonics 3D Spatial Brush** (2D azimuth radar pad, elevation slider, cardinal presets, and **360° Orbit Stroke**) plus real-time stereo cardioid monitoring and raw 4-channel FuMa WAV export.
  - Live **Mute / Solo / Gain / Stereo Pan** mixer during playback + channel-synced drawing swatches.
- **High-Resolution IFFT Engine:**
  - Configurable **FFT Window Size** (`512` up to `65536` samples, down to `0.67 Hz` bin resolution) and **Overlap / Hop** (`4×` to `32×`), with peak-preserving high-resolution spectrogram rendering.
- **Independent View Scaling (Visual Only):**
  - Scale **Zoom X** (`1.0×–12.0×`, `Ctrl+Wheel`) and **Zoom Y** (`0.5×–5.0×`, `Shift+Wheel` or **drag any panel's bottom border**) independently, with a **sticky left frequency-axis gutter**, adaptive semitone/time ticks, `Fit 1:1` (`0` key), and **Playhead Auto-Follow**.
- **Audio & Score Transformations:**
  - Non-destructive (or undoably **Bake to Canvas**) **Time Scale** (`0.25×–4.0×` without changing pitch), **Pitch/Interval Scale** (`0.25×–3.0×` around center or bottom anchor), **Linear Hz Shift** (Bode-style), **Retrograde** (`Flip X`), **Pitch Inversion** (`Flip Y`), **Circular Time Shift**, **2D Shear**, **Timbre** (`pure`, `warm`, `bright`, `hollow`, `noise`), **Spectral Tilt**, and real-time **Tape Speed** (`0.25×–2.0×`).
- **Synchronized Stacked Player & Export:**
  - Vertically stacked, pixel-aligned view of the original/drawn canvas and all per-channel synthesized spectrograms with a 60 FPS cyan playhead cursor, click/drag scrubbing on any lower spectrogram, and export to **multi-channel WAV**, **Spectrogram PNG**, **Drawing PNG**, and **Synchronized Video (`.mp4` / `.webm`)** with moving playhead cursor and selectable layout (**Both Plots**, **Input Image**, or **Spectrogram** — via `ffmpeg` in Python CLI & Qt, and WebCodecs MP4 / `MediaRecorder` in the Web App).

---

## Quick Start

### 1. Web App (Zero Build Step / GitHub Pages)
Open [`docs/index.html`](docs/index.html) directly in any modern browser, or serve it locally:
```bash
cd docs && python3 -m http.server 8000
# open http://127.0.0.1:8000
```
Includes three 1-click demos: **Caryevschi Paraboloides 1**, **4-Ch Colors (`blue / yellow / red / alpha`)**, and **Ambisonics B-Format (`W=α, XYZ=RGB`)**.

### 2. Python Qt Desktop App
```bash
# Recommended with uv:
uv sync
uv run beluga-qt

# Or with pip:
pip install -r requirements.txt
python3 beluga_qt.py
```
*(On Linux, audio playback works automatically via `pw-play`, `paplay`, `aplay`, `sox`, or `sounddevice`. SVG/PDF rasterization uses `rsvg-convert`/`inkscape` and `pdftoppm`.)*

### 3. Python CLI (`beluga.py`)
```bash
# Synthesize the included clean vector reconstruction of Pedro Caryevschi's score:
python3 beluga.py examples/AR-BeUNQ_FFVR-ITDT-67_clean.pdf -o caryevschi_ifft.wav \
  --scale notes --fmin do3 --fmax sol6 --duration 30 \
  --crop 0.106,0.045,0.936,0.911 --threshold 0.35 --gamma 1.5 --show-input

# 4-channel SVG (blue, yellow, red, alpha) with audio transformations:
python3 beluga.py score.svg -o quad.wav \
  --scale log --fmin 150 --fmax 3000 --duration 12 \
  --channels blue,yellow,red,alpha --pitch-scale 0.75 --timbre warm --split-channels

# Phase-coherent First-Order Ambisonics B-Format (FuMa: W=Alpha, X=R, Y=G, Z=B) + MP4 video:
# (--video-plots accepts 'both', 'image', or 'spectrogram')
python3 beluga.py examples/ambisonics_bformat_orbit.svg -o orbit_bformat.wav \
  --color-mode ambisonics --scale notes --fmin C3 --fmax C6 --duration 8 \
  --video orbit_bformat.mp4 --video-fps 30 --video-plots both

# See all CLI flags:
python3 beluga.py --help
```

### Ambisonics B-Format RGBA Encoding (`--color-mode ambisonics`)

| RGBA Channel | B-Format (FuMa) | Spatial Axis | Example Color (`Alpha = 1.0`) |
|---|---|---|---|
| **Alpha (`A`)** | **`W`** (Omni, `-3 dB`) | Omnidirectional pressure *(auto from opacity/contrast)* | `#808080` = Pure Omni |
| **Red (`R`)** | **`X = 2R - 1`** | Front (`+1`) / Back (`-1`) | `#ff8080` Front · `#008080` Back |
| **Green (`G`)** | **`Y = 2G - 1`** | Left (`+1`) / Right (`-1`) | `#80ff80` Left · `#800080` Right |
| **Blue (`B`)** | **`Z = 2B - 1`** | Up / Zenith (`+1`) / Down / Nadir (`-1`) | `#8080ff` Up · `#808000` Down |

Phase is reconstructed **once** on `W` via Griffin-Lim and modulated coherently onto `[X, Y, Z]` so all 4 channels maintain exact `0° / 180°` phase alignment for any Ambisonics decoder (HOA/FOA DAW plugins, binaural, or speaker domes). In-app playback decodes `[W, X, Y, Z]` to stereo headphones via a virtual cardioid matrix, while **Export WAV** writes the raw 4-channel FuMa B-Format file.

---

## Keyboard Shortcuts (Web & Qt)

| Key | Action |
|---|---|
| `Space` | Play / Pause |
| `B` / `L` / `A` / `Q` / `E` / `S` | Brush / Line / 1-Drag Arc / 2-Step Curve / Eraser / Scrub |
| `Shift` *(while dragging Line)* | Snap horizontal (sustained pitch) or vertical (broadband transient) |
| `Alt` / `Wheel` *(while dragging Arc)* | Flip bend direction / adjust parabolic curvature |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / Redo |
| `Ctrl+Wheel` / `Shift+Wheel` | Zoom X (horizontal) / Zoom Y (vertical) |
| Drag any panel's bottom border | Resize vertical view scale (`Zoom Y`) interactively |
| `0` | Reset View Zoom to `1:1 Fit` |
| `Esc` | Cancel pending 2-step Curve |

---

## Repository Layout

```text
beluga/
├── beluga.py              # Core IFFT / Griffin-Lim DSP engine & CLI
├── beluga_qt.py           # PyQt6 / PySide6 interactive desktop studio
├── docs/                  # GitHub Pages–ready zero-dependency Web App
│   ├── index.html
│   ├── style.css
│   ├── dsp.js             # Pure JS Radix-2 FFT/IFFT, Griffin-Lim, NNLS unmixing, WAV encoder
│   ├── mp4mux.js          # Zero-dependency ISO-BMFF (+faststart) MP4 muxer for WebCodecs export
│   ├── app.js             # Web Audio multi-channel player, drawing tools & stacked canvas UI
│   └── screenshots/       # Verified app screenshots
├── examples/
│   ├── AR-BeUNQ_FFVR-ITDT-67_clean.pdf   # Clean vector reconstruction of Caryevschi's score
│   └── ambisonics_bformat_orbit.svg      # First-Order Ambisonics B-Format 3D orbit demo
├── pyproject.toml         # uv / PEP 621 project metadata & console scripts (beluga, beluga-qt)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Historical Lineage, Archive & Credits

### The Archivo Fernando von Reichenbach (UNQ)
Pedro Caryevschi's *Analogías Parabolóides 1* score sheet (`AR-BeUNQ_FFVR-ITDT-67`) — along with *Catalina*'s other surviving analog scores, circuit schematics, and tapes — has been preserved and made publicly accessible thanks first to **Fernando von Reichenbach himself**, who tirelessly documented and safeguarded decades of Latin American electroacoustic history across his work at CLAEM/Di Tella, CICMAT, LIPM, and UNQ; to the generous donation of his personal collection by his wife **Mary Mac Donagh** and his family (including his granddaughter **Rocío von Reichenbach**); and to the dedicated archival work of **Cecilia Castro** and the **Archivo Fernando von Reichenbach (Archivo FvR)**, today part of the ***Archivo de Música y Arte Sonoro FvR*** hosted by the **Biblioteca "Laura Manzo"** at the **Universidad Nacional de Quilmes (UNQ)**, Argentina.

Following von Reichenbach's passing in 2005, composer, researcher, and former student **Cecilia Castro** (Lic. in Electroacoustic Composition, UNQ; M.A. in Social Anthropology) took on the vital task of rescuing, organizing, and cataloging his personal archive — working together with his family and colleagues such as composer **Martín Liut** to formally establish the collection at UNQ in **2012**. Under Castro's coordination, the archive has digitized and opened to the public thousands of magnetic tapes, hand-drawn analog scores, schematics, photographs, and recordings of classes and concerts, later expanding to safeguard additional Argentine experimental-music fonds (including *Buenos Aires Sonora*, Eduardo Kusnir, and Luis Arias).

### Credits & Related Lineage
- **Fernando von Reichenbach (1931–2005)** — *Convertidor Gráfico Analógico ("Catalina")*, CLAEM / Instituto Torcuato Di Tella (1967).
- **Mary Mac Donagh & the von Reichenbach family** — Generous donation of Fernando von Reichenbach's personal archive to the Universidad Nacional de Quilmes.
- **Cecilia Castro & Archivo de Música y Arte Sonoro FvR (UNQ)** — Rescue, cataloging, digitization, and public preservation of the *Fondo Fernando von Reichenbach* (`AR-BeUNQ_FFVR`).
- **Pedro Caryevschi** — *Analogías Parabolóides 1 (Estructura Original)* (`AR-BeUNQ_FFVR-ITDT-67`).
- Related graphic-synthesis lineage: Evgeny Murzin's *ANS Synthesizer*, Daphne Oram's *Oramics*, and Iannis Xenakis's *UPIC*.
