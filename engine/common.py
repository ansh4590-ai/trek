"""Shared utilities for the local free FFmpeg + Python video engine."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ENGINE_DIR.parent
RAW_MEDIA_DIR = PROJECT_ROOT / "raw-media"
STYLE_REF_DIR = PROJECT_ROOT / "style-reference"
EXPORT_DIR = PROJECT_ROOT / "export"
TIMELINES_DIR = PROJECT_ROOT / "timelines"
CACHE_DIR = PROJECT_ROOT / ".cache"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mts"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus"}


def ensure_dirs() -> None:
    """Create standard workspace directories if missing."""
    for folder in (
        RAW_MEDIA_DIR,
        STYLE_REF_DIR,
        EXPORT_DIR,
        TIMELINES_DIR,
        CACHE_DIR,
        CACHE_DIR / "proxies",
        CACHE_DIR / "thumbnails",
        CACHE_DIR / "segments",
        CACHE_DIR / "overlays",
        CACHE_DIR / "vidstab",
    ):
        folder.mkdir(parents=True, exist_ok=True)


def _find_binary(exe_name: str) -> str:
    """Locate ffmpeg or ffprobe on PATH or in WinGet install directories."""
    on_path = shutil.which(exe_name)
    if on_path:
        return on_path

    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates: list[Path] = []
    if local_app:
        winget_link = Path(local_app) / "Microsoft" / "WinGet" / "Links" / exe_name
        candidates.append(winget_link)
        packages_dir = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if packages_dir.exists():
            for match in packages_dir.glob(f"Gyan.FFmpeg*/**/{exe_name}"):
                candidates.append(match)

    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    for root in (Path(program_files) / "ffmpeg", Path("C:/ffmpeg")):
        if root.exists():
            for match in root.glob(f"**/{exe_name}"):
                candidates.append(match)

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    raise FileNotFoundError(
        f"Could not find '{exe_name}' on PATH or in standard WinGet/FFmpeg locations."
    )


def find_ffmpeg() -> str:
    """Return path to ffmpeg executable."""
    return _find_binary("ffmpeg.exe" if os.name == "nt" else "ffmpeg")


def find_ffprobe() -> str:
    """Return path to ffprobe executable."""
    return _find_binary("ffprobe.exe" if os.name == "nt" else "ffprobe")


def run_cmd(cmd: list[str], capture: bool = True, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command cleanly with UTF-8 output decoding and clear stderr errors."""
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd[:6])} ...\n{err_msg}"
        )
    return proc


def ffprobe_json(media_path: Path) -> dict[str, Any]:
    """Run ffprobe on a media file and return parsed JSON metadata."""
    ffprobe = find_ffprobe()
    proc = run_cmd(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ]
    )
    return json.loads(proc.stdout or "{}")


def parse_fraction(value: str | None) -> float:
    """Parse an ffprobe fraction like '30000/1001' or '30/1' into a float."""
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    if "/" in value:
        num, den = value.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f else 0.0
    return float(value)


def get_video_rotation(stream: dict[str, Any]) -> int:
    """Extract normalized clockwise rotation degrees (0, 90, 180, 270) from stream metadata."""
    rot = 0
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rot = int(float(tags["rotate"]))
        except (TypeError, ValueError):
            rot = 0
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                # FFmpeg Display Matrix rotation is often negative for clockwise 90 deg.
                rot = -int(round(float(side["rotation"])))
            except (TypeError, ValueError):
                pass
    return rot % 360


def stable_hash(payload: Any) -> str:
    """Compute a short deterministic SHA-256 hex digest for caching."""
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def load_json(path: Path) -> Any:
    """Read UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    """Write formatted UTF-8 JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def resolve_media_path(raw_path: str) -> Path:
    """Resolve a clip path against absolute path, raw-media/, style-reference/, or project root."""
    candidate = Path(raw_path)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    for base in (PROJECT_ROOT, RAW_MEDIA_DIR, STYLE_REF_DIR, TIMELINES_DIR):
        joined = (base / candidate).resolve()
        if joined.exists():
            return joined
    raise FileNotFoundError(f"Media file not found: {raw_path}")


def extract_filename_timestamp(name: str) -> str | None:
    """Extract YYYY-MM-DDTHH:MM:SS from typical phone filenames like 20261219_115725.mp4."""
    match = re.search(r"(20\d{2})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})", name)
    if not match:
        return None
    y, m, d, hh, mm, ss = match.groups()
    return f"{y}-{m}-{d}T{hh}:{mm}:{ss}"


def test_h264_encoder(encoder: str) -> bool:
    """Verify an FFmpeg H.264 encoder works on this machine via a tiny synthetic encode."""
    ffmpeg = find_ffmpeg()
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:r=30:d=0.1",
                "-c:v",
                encoder,
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
        return proc.returncode == 0
    except Exception:
        return False


def detect_best_h264_encoder(prefer_hw: bool = True) -> str:
    """Pick the best working H.264 encoder on this system."""
    if prefer_hw:
        for candidate in ("h264_qsv", "h264_nvenc"):
            if test_h264_encoder(candidate):
                return candidate
    return "libx264"


def list_ffmpeg_filters() -> set[str]:
    """Return set of filter names supported by the installed FFmpeg build."""
    ffmpeg = find_ffmpeg()
    proc = run_cmd([ffmpeg, "-hide_banner", "-filters"])
    filters: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        # Lines look like: " TS xfade            VV->V      Cross fade one video..."
        if len(parts) >= 4 and re.match(r"^[TSC.]{2,4}$", parts[0]) and "->" in parts[2]:
            filters.add(parts[1])
    return filters
