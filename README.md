# Kheerganga Trek — Free Local Video Engine

A 100% free, open-source, offline video cataloging, beat/style analysis, 60fps kinetic motion-graphics, and FFmpeg rendering pipeline built with Python, Pillow, OpenCV, PySceneDetect, librosa, and FFmpeg.

## Features
- **Media Cataloging (`engine/probe_media.py`)**: Scans `raw-media/` for `.mp4`/`.jpg` assets, extracts EXIF/QuickTime capture timestamps, handles rotation metadata, computes quality metrics, and builds contact sheets and optional 720p proxies.
- **Style & Beat Analysis (`engine/analyze_style.py`)**: Analyzes reference media/audio in `style-reference/` for shot pacing (`PySceneDetect`), color profiles, BPM, and beat timestamps (`librosa`).
- **60fps Resolution-Aware Kinetic Overlays (`engine/motion_overlays.py` & `engine/overlays.py`)**: Renders lossless RGBA `.mov` (`qtrle`) overlays scaled cleanly to `1080p`, `2K`, and `4K`:
  - `kinetic_hero` masked letter-by-letter reveal, `kinetic_chapter` bar-mask slide-outs, `kinetic_pill`, `chalo_caption`, `kinetic_outro`, and continuous `elevation_hud` with vector trek progress line.
- **Animated Composites & Protected Person Path (`engine/build_composites.py`)**:
  - `comp_person_polaroids.mp4`: Uses `ImageOps.contain` inside rotating archival cards with zero cropping, zero brightness/color adjustments, and snow particles drawn strictly behind the cards.
  - `comp_waterfall_diptych.mp4` & `comp_night_camp.mp4`: Target-resolution 60fps LANCZOS-resized scenic diptych and night-camp Polaroid sequences.
- **Procedural SFX (`engine/sfx.py`)**: Synthesizes stereo `whoosh`, `whip`, `shutter`, sub-bass `impact`, and `campfire` crackle sound effects locally with NumPy & SciPy.
- **Lossless-Mezzanine Renderer & Face Protection (`engine/render_engine.py`)**:
  - Encodes Stage-1 intermediates as lossless `utvideo` + `pcm_s16le` `.mkv` files so final H.264 compression runs only once.
  - Central `PROTECTED_ASSETS` enforcement + `validate_timeline()` (`--validate-only`): locks `preserve_face` clips to `contain` or `blur_bg`, `1.0x` speed, `stabilize=False`, `ken_burns="none"`, zero grading, and hard cuts only (`cut` in & out).
  - Retains 10-bit HLG/PQ (`arib-std-b67`, `smpte2084`) to Rec.709 Hable tone mapping, `flags=lanczos+accurate_rnd` scaling, explicit `duck_windows` + `sidechaincompress` audio ducking, and `bt709` color tagging.

## Setup (Free Tools Only, $0)

1. **Install FFmpeg** (Windows):
   ```powershell
   winget install --id Gyan.FFmpeg --exact
   ```
2. **Create a Python virtual environment and install dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **Run preflight & validation checks**:
   ```powershell
   .\.venv\Scripts\python.exe .\engine\check_engine.py
   ```

## Usage

1. **Build 60fps composites** (`1080p`, `2k`, or `4k`):
   ```powershell
   .\.venv\Scripts\python.exe .\engine\build_composites.py --quality 1080p --fps 60
   ```
2. **Render a 1080p60 preview** (`export/Kheerganga_Reel_Preview_1080p.mp4`):
   ```powershell
   .\.venv\Scripts\python.exe .\engine\render_engine.py .\timelines\kheerganga_reel.json --quality 1080p --preview --cpu-only
   ```
3. **Render the 4K60 master** (`export/Kheerganga_Reel_4K_Master.mp4`):
   ```powershell
   .\.venv\Scripts\python.exe .\engine\build_composites.py --quality 4k --fps 60
   .\.venv\Scripts\python.exe .\engine\render_engine.py .\timelines\kheerganga_reel.json --quality 4k --cpu-only
   ```

## Project Layout
- `engine/` — Core Python video engine modules
- `timelines/` — Declarative JSON edit timelines (`kheerganga_reel.json`, `kheerganga_reel_v2.json`, `example.timeline.json`)
- `raw-media/` — Source `.mp4`/`.jpg` files (gitignored)
- `style-reference/` — Optional reference media/audio (gitignored)
- `export/` — Rendered final videos (gitignored)
- `.cache/` — Lossless mezzanine segments, composites, overlays, proxies, and thumbnails (gitignored)
