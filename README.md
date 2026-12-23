# Kheerganga Trek — Free Local Video Engine

A 100% free, open-source, offline video cataloging, beat/style analysis, kinetic motion-graphics, and FFmpeg rendering pipeline built with Python, Pillow, OpenCV, PySceneDetect, librosa, and FFmpeg.

## Features
- **Media Cataloging (`engine/probe_media.py`)**: Scans `raw-media/` for `.mp4`/`.jpg` assets, extracts EXIF/QuickTime capture timestamps, handles rotation metadata, computes quality metrics, and builds 3-frame contact sheets and optional 720p proxies.
- **Style & Beat Analysis (`engine/analyze_style.py`)**: Analyzes reference videos/images/audio in `style-reference/` for shot pacing (`PySceneDetect`), color profiles, BPM, and beat timestamps (`librosa`).
- **30fps Kinetic Typography (`engine/motion_overlays.py` & `engine/overlays.py`)**: Renders lossless RGBA `.mov` (`qtrle`) overlays with masked letter-by-letter hero reveals, slide-out chapter banners, animated telemetry pills, and outro cards.
- **Animated Polaroid Collages & Local SFX (`engine/build_composites.py` & `engine/sfx.py`)**: Generates spring-eased Polaroid drop-in sequences and synthesized stereo whoosh/whip/snap transition sound effects locally with NumPy and SciPy.
- **Two-Stage FFmpeg Timeline Compiler (`engine/render_engine.py`)**:
  - Automatic 10-bit HLG/PQ HDR (`arib-std-b67`, `smpte2084`) to Rec.709 Hable tone mapping.
  - Explicit asset rules (`face`, `composite`, `scenic`) and pre-render validation (`--validate-only`): `preserve_face` clips default to uncropped `contain` (or `blur_bg`), force `1.0x` speed, disable `stabilize`/`ken_burns`/grading, and reject blurring/overlapping transitions into or out of protected clips.
  - Directional motion-blur whip transitions (`whip_left`, `whip_up`, `zoom_blur`), `xfade`/`acrossfade`, `vidstab` stabilization, Ken Burns motion, `sidechaincompress` audio ducking, EBU R128 `loudnorm`, and Intel QSV / NVIDIA NVENC / `libx264` support.

## Setup (Free Tools Only)

1. **Install FFmpeg** (Windows):
   ```powershell
   winget install --id Gyan.FFmpeg --exact
   ```
2. **Create a Python virtual environment and install dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **Run the engine self-test**:
   ```powershell
   .\.venv\Scripts\python.exe .\engine\check_engine.py
   ```

## Usage

1. Place raw camera footage in `raw-media/` and optional references/music in `style-reference/`.
2. Catalog media:
   ```powershell
   .\.venv\Scripts\python.exe .\engine\probe_media.py --thumbnails --quality
   ```
3. Render a timeline JSON (e.g. `timelines/kheerganga_reel_v2.json`) to `export/`:
   ```powershell
   .\.venv\Scripts\python.exe .\engine\render_engine.py .\timelines\kheerganga_reel_v2.json --preset draft_vertical
   .\.venv\Scripts\python.exe .\engine\render_engine.py .\timelines\kheerganga_reel_v2.json --preset vertical_1080p
   ```

## Project Layout
- `engine/` — Core Python video engine modules
- `timelines/` — Declarative JSON edit timelines (`kheerganga_reel.json`, `kheerganga_reel_v2.json`, `example.timeline.json`)
- `raw-media/` — Source `.mp4`/`.jpg` files (gitignored)
- `style-reference/` — Optional reference media/audio (gitignored)
- `export/` — Rendered final videos (gitignored)
- `.cache/` — Intermediate segments, overlays, proxies, and thumbnails (gitignored)
