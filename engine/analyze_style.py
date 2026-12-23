"""Analyze reference videos, images, and music tracks for pacing, color, and beat timestamps."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import librosa
import numpy as np
from PIL import Image, ImageOps
from scenedetect import SceneManager, open_video
from scenedetect.detectors import AdaptiveDetector

from common import (
    AUDIO_EXTENSIONS,
    CACHE_DIR,
    IMAGE_EXTENSIONS,
    STYLE_REF_DIR,
    VIDEO_EXTENSIONS,
    ensure_dirs,
    ffprobe_json,
    find_ffmpeg,
    get_video_rotation,
    parse_fraction,
    run_cmd,
    save_json,
)


def analyze_audio_beats(audio_or_video_path: Path) -> dict[str, Any]:
    """Extract BPM, beat timestamps, and 1-second energy curve using librosa."""
    ensure_dirs()
    ffmpeg = find_ffmpeg()
    tmp_wav = CACHE_DIR / f"_tmp_audio_{audio_or_video_path.stem}.wav"
    try:
        proc = run_cmd(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(audio_or_video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "22050",
                str(tmp_wav),
            ],
            check=False,
        )
        if proc.returncode != 0 or not tmp_wav.is_file() or tmp_wav.stat().st_size < 1024:
            return {"has_audio": False}

        y, sr = librosa.load(str(tmp_wav), sr=22050, mono=True)
        duration = round(float(len(y) / sr), 3)
        if duration <= 0.1 or float(np.max(np.abs(y))) < 1e-5:
            return {"has_audio": False, "duration": duration}

        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        bpm = round(float(np.atleast_1d(tempo)[0]), 2)
        beat_times = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr)]

        rms = librosa.feature.rms(y=y)[0]
        rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr)
        energy_1s: list[dict[str, float]] = []
        max_sec = int(np.ceil(duration))
        rms_norm = rms / (float(np.max(rms)) + 1e-8)
        for sec in range(max_sec):
            mask = (rms_times >= sec) & (rms_times < sec + 1)
            val = float(np.mean(rms_norm[mask])) if np.any(mask) else 0.0
            energy_1s.append({"sec": sec, "energy": round(val, 3)})

        return {
            "has_audio": True,
            "duration": duration,
            "bpm": bpm,
            "beat_count": len(beat_times),
            "beat_times": beat_times,
            "downbeat_times_4_4": beat_times[::4],
            "energy_per_sec": energy_1s,
        }
    finally:
        tmp_wav.unlink(missing_ok=True)


def _sample_color_profile(frames_bgr: list[np.ndarray]) -> dict[str, Any]:
    """Compute brightness, contrast, saturation, and RGB color cast from BGR frames."""
    if not frames_bgr:
        return {}
    brightness_vals: list[float] = []
    contrast_vals: list[float] = []
    sat_vals: list[float] = []
    bgr_means: list[np.ndarray] = []

    for frame in frames_bgr:
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        brightness_vals.append(float(np.mean(hsv[:, :, 2])) / 255.0)
        contrast_vals.append(float(np.std(gray)) / 128.0)
        sat_vals.append(float(np.mean(hsv[:, :, 1])) / 255.0)
        bgr_means.append(np.mean(small, axis=(0, 1)))

    mean_bgr = np.mean(bgr_means, axis=0)
    b, g, r = [float(x) for x in mean_bgr]
    warmth = round((r - b) / 255.0, 3)
    return {
        "brightness": round(float(np.mean(brightness_vals)), 3),
        "contrast": round(float(np.mean(contrast_vals)), 3),
        "saturation": round(float(np.mean(sat_vals)), 3),
        "warmth_r_minus_b": warmth,
        "mean_rgb": [round(r, 1), round(g, 1), round(b, 1)],
    }


def analyze_reference_video(path: Path) -> dict[str, Any]:
    """Extract technical format, cut pacing (PySceneDetect), color profile, and beat profile."""
    info = ffprobe_json(path)
    fmt = info.get("format") or {}
    v_stream = next((s for s in info.get("streams") or [] if s.get("codec_type") == "video"), None)
    if not v_stream:
        raise ValueError(f"No video stream in {path}")

    raw_w = int(v_stream.get("width", 0))
    raw_h = int(v_stream.get("height", 0))
    rot = get_video_rotation(v_stream)
    w, h = (raw_h, raw_w) if rot in (90, 270) else (raw_w, raw_h)
    duration = round(float(fmt.get("duration") or v_stream.get("duration") or 0.0), 3)
    fps = round(parse_fraction(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate")), 3)

    video = open_video(str(path))
    scene_manager = SceneManager()
    scene_manager.add_detector(AdaptiveDetector())
    scene_manager.detect_scenes(video, show_progress=False)
    scene_list = scene_manager.get_scene_list()

    shots: list[dict[str, float]] = []
    if scene_list:
        for start_tc, end_tc in scene_list:
            st = round(float(start_tc.seconds), 3)
            en = round(float(end_tc.seconds), 3)
            shots.append({"start": st, "end": en, "duration": round(max(0.0, en - st), 3)})
    elif duration > 0:
        shots.append({"start": 0.0, "end": duration, "duration": duration})

    durations = [s["duration"] for s in shots if s["duration"] > 0]
    pacing = {
        "shot_count": len(shots),
        "cuts_per_minute": round((len(shots) / duration) * 60.0, 2) if duration > 0 else 0.0,
        "avg_shot_sec": round(float(np.mean(durations)), 3) if durations else 0.0,
        "median_shot_sec": round(float(np.median(durations)), 3) if durations else 0.0,
        "min_shot_sec": round(float(np.min(durations)), 3) if durations else 0.0,
        "max_shot_sec": round(float(np.max(durations)), 3) if durations else 0.0,
        "shots": shots,
    }

    cap = cv2.VideoCapture(str(path))
    sampled_frames: list[np.ndarray] = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_count = min(12, max(3, len(shots)))
    for i in range(sample_count):
        frac = (i + 0.5) / sample_count
        if total_frames > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * frac))
        ok, frame = cap.read()
        if ok and frame is not None:
            sampled_frames.append(frame)
    cap.release()

    color_profile = _sample_color_profile(sampled_frames)
    audio_profile = analyze_audio_beats(path)

    return {
        "filename": path.name,
        "path": str(path),
        "type": "video",
        "width": w,
        "height": h,
        "aspect_ratio": round(w / h, 4) if h else 0.0,
        "orientation": "landscape" if w > h else ("portrait" if h > w else "square"),
        "fps": fps,
        "duration": duration,
        "pacing": pacing,
        "color_profile": color_profile,
        "audio_profile": audio_profile,
    }


def analyze_reference_image(path: Path) -> dict[str, Any]:
    """Analyze a still style-reference image for dimensions and color look."""
    with Image.open(path) as img:
        fixed = ImageOps.exif_transpose(img).convert("RGB")
        w, h = fixed.size
        bgr = cv2.cvtColor(np.array(fixed), cv2.COLOR_RGB2BGR)
    return {
        "filename": path.name,
        "path": str(path),
        "type": "image",
        "width": w,
        "height": h,
        "orientation": "landscape" if w > h else ("portrait" if h > w else "square"),
        "color_profile": _sample_color_profile([bgr]),
    }


def analyze_directory(input_dir: Path, output_json: Path | None = None) -> dict[str, Any]:
    """Analyze all reference videos, images, and music tracks in input_dir."""
    ensure_dirs()
    if input_dir.is_file():
        files = [input_dir]
    else:
        files = sorted(p for p in input_dir.rglob("*") if p.is_file())

    videos: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    audio_tracks: list[dict[str, Any]] = []

    for path in files:
        ext = path.suffix.lower()
        if ext in VIDEO_EXTENSIONS:
            videos.append(analyze_reference_video(path))
        elif ext in IMAGE_EXTENSIONS:
            images.append(analyze_reference_image(path))
        elif ext in AUDIO_EXTENSIONS:
            beat_info = analyze_audio_beats(path)
            beat_info["filename"] = path.name
            beat_info["path"] = str(path)
            audio_tracks.append(beat_info)
            save_json(CACHE_DIR / f"beats_{path.stem}.json", beat_info)

    profile = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": str(input_dir),
        "counts": {
            "videos": len(videos),
            "images": len(images),
            "audio_tracks": len(audio_tracks),
        },
        "videos": videos,
        "images": images,
        "audio_tracks": audio_tracks,
    }
    target = output_json or (CACHE_DIR / "style_profile.json")
    save_json(target, profile)
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze style-reference videos, photos, and music tracks.")
    parser.add_argument("--input", type=Path, default=STYLE_REF_DIR, help="File or directory to analyze.")
    parser.add_argument("--output", type=Path, default=CACHE_DIR / "style_profile.json")
    args = parser.parse_args()

    profile = analyze_directory(args.input, args.output)
    c = profile["counts"]
    print(
        f"Analyzed {c['videos']} reference video(s), {c['images']} image(s), "
        f"{c['audio_tracks']} audio track(s) -> {args.output}"
    )
    for v in profile["videos"]:
        p = v["pacing"]
        bpm = v["audio_profile"].get("bpm", "N/A")
        print(
            f"  [Video] {v['filename']}: {v['width']}x{v['height']} @ {v['fps']}fps, "
            f"{v['duration']}s, {p['shot_count']} shots (avg {p['avg_shot_sec']}s), BPM={bpm}"
        )
    for a in profile["audio_tracks"]:
        print(
            f"  [Audio] {a['filename']}: {a.get('duration', 0)}s, BPM={a.get('bpm', 'N/A')}, "
            f"beats={a.get('beat_count', 0)}"
        )


if __name__ == "__main__":
    main()
