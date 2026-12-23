"""Self-test, face-protection/validation rule checks, and end-to-end synthetic smoke test."""

from __future__ import annotations

import math
import shutil
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analyze_style import analyze_directory
from common import (
    CACHE_DIR,
    TIMELINES_DIR,
    detect_best_h264_encoder,
    ensure_dirs,
    find_ffmpeg,
    find_ffprobe,
    list_ffmpeg_filters,
    load_json,
    run_cmd,
    save_json,
    test_h264_encoder,
)
from probe_media import build_catalog
from render_engine import (
    PROTECTED_ASSETS,
    QUALITY_PROFILES,
    _hdr_tonemap_filters,
    render_timeline,
    resolve_clip_policy,
    validate_timeline,
)
from sfx import build_all_sfx


def _make_test_wav(path: Path, duration: float = 4.0, sr: int = 22050, bpm: float = 120.0) -> None:
    """Synthesize a clean rhythmic click+pad WAV file for beat-detection verification."""
    n_samples = int(duration * sr)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    signal = 0.15 * np.sin(2 * math.pi * 220.0 * t)
    beat_interval = 60.0 / bpm
    for idx in range(int(duration / beat_interval) + 1):
        start = int(idx * beat_interval * sr)
        burst_len = min(int(0.05 * sr), n_samples - start)
        if burst_len > 0:
            bt = np.linspace(0, 0.05, burst_len, endpoint=False)
            signal[start : start + burst_len] += 0.65 * np.exp(-40 * bt) * np.sin(2 * math.pi * 880.0 * bt)
    pcm = np.clip(signal * 32767, -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _expect_validation_error(spec: dict, label: str) -> None:
    """Assert that validate_timeline raises ValueError for conflicting visual rules."""
    try:
        validate_timeline(spec)
    except ValueError:
        return
    raise AssertionError(f"Expected validate_timeline to reject conflicting case: {label}")


def run_rule_and_hdr_checks() -> None:
    """Verify face-protection policy, HDR tone mapping retention, and timeline validation."""
    print("=== Checking Face Protection, HDR Retention & Timeline Rules ===")

    # 1. Face policy clamping (defense-in-depth inside resolve_clip_policy)
    p_default = resolve_clip_policy({"src": "face.mp4", "preserve_face": True}, global_grade={"contrast": 1.2})
    assert p_default["fit"] == "contain", f"Expected default fit='contain', got {p_default['fit']}"
    assert p_default["stabilize"] is False
    assert p_default["speed"] == 1.0
    assert p_default["grade"] == {}
    assert p_default["ken_burns"] == "none"

    p_clamped = resolve_clip_policy(
        {"src": "face.mp4", "preserve_face": True, "fit": "cover", "stabilize": True, "speed": 2.0, "grade": {"saturation": 1.5}},
        global_grade={"contrast": 1.2},
    )
    assert p_clamped["fit"] == "contain" and not p_clamped["stabilize"] and p_clamped["speed"] == 1.0 and p_clamped["grade"] == {}

    p_blur = resolve_clip_policy({"src": "face.jpg", "preserve_face": True, "fit": "blur_bg"})
    assert p_blur["fit"] == "blur_bg"

    # 1b. Central PROTECTED_ASSETS enforcement even when preserve_face is omitted
    assert "20261219_120217.mp4" in PROTECTED_ASSETS
    assert "20261219_152534.jpg" in PROTECTED_ASSETS
    assert "comp_person_polaroids.mp4" in PROTECTED_ASSETS
    p_auto = resolve_clip_policy({"src": "20261219_120217.mp4", "fit": "cover", "stabilize": True, "speed": 1.8}, global_grade={"contrast": 1.2})
    assert p_auto["preserve_face"] is True and p_auto["fit"] == "contain" and p_auto["stabilize"] is False and p_auto["speed"] == 1.0 and p_auto["grade"] == {}

    assert set(QUALITY_PROFILES.keys()) == {"1080p", "2k", "4k"}
    for q in QUALITY_PROFILES.values():
        assert q["fps"] == 60

    sfx_bank = build_all_sfx()
    assert {"whoosh", "whip", "shutter", "impact", "campfire"}.issubset(sfx_bank.keys())

    # 2. HDR conversion retention (HLG & PQ -> zscale linear + gbrpf32le + Hable + bt709)
    for transfer in ("arib-std-b67", "smpte2084"):
        filters = _hdr_tonemap_filters(transfer)
        joined = ",".join(filters)
        assert "zscale=t=linear" in joined and "gbrpf32le" in joined and "tonemap=tonemap=hable" in joined and "bt709" in joined
    assert _hdr_tonemap_filters("bt709") == []

    # 3. Validation rejects conflicting transition / fit / speed / stabilize / grade on face clips
    _expect_validation_error(
        {"clips": [{"src": "a.mp4"}, {"src": "f.mp4", "preserve_face": True, "transition_in": {"type": "whip_left", "duration": 0.25}}]},
        "whip_left into preserve_face clip",
    )
    _expect_validation_error(
        {"clips": [{"src": "f.mp4", "preserve_face": True}, {"src": "b.mp4", "transition_in": {"type": "whip_up", "duration": 0.25}}]},
        "whip_up blurring tail of preserve_face clip",
    )
    _expect_validation_error(
        {"clips": [{"src": "f.mp4", "preserve_face": True, "fit": "cover"}]},
        "cover fit on preserve_face clip",
    )
    _expect_validation_error(
        {"clips": [{"src": "f.mp4", "preserve_face": True, "stabilize": True}]},
        "stabilize on preserve_face clip",
    )
    _expect_validation_error(
        {"clips": [{"src": "f.mp4", "preserve_face": True, "speed": 1.5}]},
        "speed != 1.0 on preserve_face clip",
    )
    _expect_validation_error(
        {"clips": [{"src": "f.mp4", "preserve_face": True, "grade": {"contrast": 1.1}}]},
        "grade on preserve_face clip",
    )

    # 4. All project timelines validate cleanly
    for name in ("example.timeline.json", "kheerganga_reel.json", "kheerganga_reel_v2.json"):
        tl_path = TIMELINES_DIR / name
        if tl_path.is_file():
            roles = validate_timeline(load_json(tl_path))
            print(f"Validated {name} ({len(roles)} clips OK)")


def main() -> None:
    ensure_dirs()
    run_rule_and_hdr_checks()

    print("\n=== Checking FFmpeg & Codecs ===")
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    print(f"ffmpeg : {ffmpeg}")
    print(f"ffprobe: {ffprobe}")

    encoders = {enc: test_h264_encoder(enc) for enc in ("h264_qsv", "h264_nvenc", "libx264")}
    print(f"H.264 encoders: {encoders}")
    print(f"Selected best encoder: {detect_best_h264_encoder(prefer_hw=True)}")

    available_filters = list_ffmpeg_filters()
    required_filters = {
        "xfade", "acrossfade", "vidstabdetect", "vidstabtransform",
        "lut3d", "loudnorm", "sidechaincompress", "zoompan", "zscale", "tonemap", "avgblur",
    }
    missing = sorted(required_filters - available_filters)
    if missing:
        raise RuntimeError(f"Missing required FFmpeg filters: {missing}")
    print(f"All required FFmpeg filters available: {sorted(required_filters)}")

    print("\n=== Running Synthetic End-to-End Smoke Test ===")
    smoke_dir = CACHE_DIR / "smoke_test"
    shutil.rmtree(smoke_dir, ignore_errors=True)
    smoke_dir.mkdir(parents=True, exist_ok=True)

    clip1 = smoke_dir / "clip1.mp4"
    clip2 = smoke_dir / "clip2.mp4"
    photo = smoke_dir / "photo.jpg"
    music = smoke_dir / "beat.wav"
    timeline_json = smoke_dir / "smoke_timeline.json"
    out_mp4 = smoke_dir / "smoke_output.mp4"

    run_cmd([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=2.0",
        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip1),
    ])
    run_cmd([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "smptebars=size=720x1280:rate=30:duration=2.0",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.0",
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip2),
    ])

    img = Image.new("RGB", (1600, 1200), (24, 58, 92))
    draw = ImageDraw.Draw(img)
    draw.rectangle([200, 200, 1400, 1000], outline=(255, 200, 90), width=12)
    img.save(photo, quality=92)
    _make_test_wav(music, duration=5.0, bpm=120.0)

    cat = build_catalog(
        input_dir=smoke_dir,
        thumbnails=True,
        proxies=False,
        analyze_quality=True,
        output_json=smoke_dir / "catalog.json",
    )
    assert cat["summary"]["videos"] == 2 and cat["summary"]["images"] == 1

    style = analyze_directory(smoke_dir, output_json=smoke_dir / "style.json")
    assert style["counts"]["videos"] == 2 and style["counts"]["audio_tracks"] == 1
    assert style["audio_tracks"][0]["beat_count"] > 0

    save_json(
        timeline_json,
        {
            "preset": "draft",
            "global_grade": {"contrast": 1.05, "saturation": 1.08},
            "clips": [
                {"src": str(clip1), "in": 0.0, "out": 1.5, "keep_audio": False},
                {
                    "src": str(photo),
                    "type": "image",
                    "duration": 1.5,
                    "fit": "blur_bg",
                    "ken_burns": "zoom_in",
                    "transition_in": {"type": "fade", "duration": 0.3},
                },
                {
                    "src": str(clip2),
                    "fit": "blur_bg",
                    "preserve_face": True,
                    "in": 0.0,
                    "out": 1.5,
                    "keep_audio": True,
                    "audio_gain": 0.6,
                },
            ],
            "overlays": [
                {"style": "center_title", "text": "Kheerganga Test", "subtitle": "Engine Ready", "start": 0.2, "duration": 1.4},
                {"style": "lower_third", "text": "2,960m", "subtitle": "Audio Ducking Check", "start": 2.0, "duration": 1.4},
            ],
            "audio_tracks": [
                {"src": str(music), "volume": 0.4, "fade_in": 0.3, "fade_out": 0.4, "duck_on_clip_audio": True}
            ],
        },
    )

    result = render_timeline(timeline_json, output_override=out_mp4)
    print(f"Smoke render OK: {result}")
    assert result["width"] == 1280 and result["height"] == 720
    assert result["has_audio"] and result["duration_sec"] > 3.0

    shutil.rmtree(smoke_dir, ignore_errors=True)
    for pattern in ("clip1_sheet.jpg", "clip2_sheet.jpg", "photo_sheet.jpg"):
        (CACHE_DIR / "thumbnails" / pattern).unlink(missing_ok=True)
    print("=== ALL ENGINE CHECKS PASSED ===")


if __name__ == "__main__":
    main()
