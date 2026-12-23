# Free Local Video Engine (`FFmpeg` + Python)

100% free, open-source, offline video cataloging, style/beat analysis, and rendering pipeline configured for **D:\Downloads\Kheerganga Trek**.

## Folder Layout
- `raw-media/` — Original camera `.mp4` clips and `.jpg` photos
- `style-reference/` — Optional reference video(s), photo(s), or background music track(s)
- `timelines/` — Declarative `.json` edit timelines
- `export/` — Final rendered videos
- `.cache/` — Proxy videos, thumbnail contact sheets, normalized Stage-1 segments, overlays, and pip cache (kept on `D:`)
- `.venv/` — Isolated Python 3.13 environment (`scenedetect`, `librosa`, `soundfile`, `opencv-python`, `pillow`, `numpy`, `scipy`, `tqdm`)

## Quick Commands (run from project root)

1. **Verify tools & run synthetic smoke test**
   ```powershell
   .\.venv\Scripts\python.exe .\engine\check_engine.py
   ```

2. **Catalog `raw-media/` (metadata + contact sheets + optional 720p proxies)**
   ```powershell
   .\.venv\Scripts\python.exe .\engine\probe_media.py --thumbnails --quality
   ```
   Add `--proxies` to prebuild fast 720p draft proxies in `.cache/proxies/`.

3. **Analyze `style-reference/` (cut pacing, color profile, BPM & beat timestamps)**
   ```powershell
   .\.venv\Scripts\python.exe .\engine\analyze_style.py
   ```

4. **Render a timeline JSON to `export/`**
   ```powershell
   .\.venv\Scripts\python.exe .\engine\render_engine.py .\timelines\my_edit.json --preset draft
   .\.venv\Scripts\python.exe .\engine\render_engine.py .\timelines\my_edit.json --preset landscape_1080p
   ```

## Available Render Presets
- `draft` — `1280x720`, 30fps, ultrafast preview
- `draft_vertical` — `720x1280`, 30fps, ultrafast vertical preview
- `landscape_1080p` — `1920x1080`, 30fps, high quality
- `vertical_1080p` — `1080x1920`, 30fps, high quality (Reels / Shorts)
- `landscape_4k` — `3840x2160`, 30fps, high quality
