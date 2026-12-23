"""Synthesize crisp free cinematic transition SFX (whooshes, whips, risers) locally."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from common import CACHE_DIR


def _save_stereo_wav(path: Path, left: np.ndarray, right: np.ndarray, sr: int = 48000) -> Path:
    """Normalize safely and write 16-bit stereo PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-8
    if peak > 0.92:
        stereo = stereo * (0.92 / peak)
    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _time_varying_bandpass_noise(duration: float, f_curve: np.ndarray, sr: int = 48000, seed: int = 42) -> np.ndarray:
    """Generate smooth noise swept across center frequencies via overlapping filtered chunks."""
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    noise = rng.normal(0.0, 1.0, n)
    # Soften harsh white hiss into warm pink-like air texture
    b_low = butter(2, 3200.0 / (0.5 * sr), btype="low", output="sos")
    noise = sosfilt(b_low, noise)

    out = np.zeros(n, dtype=np.float64)
    hop = 512
    win = np.hanning(hop * 2)
    for start in range(0, n - hop * 2, hop):
        mid = min(n - 1, start + hop)
        fc = float(np.clip(f_curve[mid], 120.0, 6000.0))
        bw_low = max(70.0, fc * 0.55) / (0.5 * sr)
        bw_high = min(0.95, (fc * 1.65) / (0.5 * sr))
        if bw_high <= bw_low + 0.01:
            continue
        sos = butter(2, [bw_low, bw_high], btype="band", output="sos")
        chunk = sosfilt(sos, noise[start : start + hop * 2])
        out[start : start + hop * 2] += chunk * win
    return out


def build_all_sfx() -> dict[str, Path]:
    """Generate standard transition SFX files in .cache/sfx/ and return their paths."""
    sfx_dir = CACHE_DIR / "sfx"
    sr = 48000
    results: dict[str, Path] = {}

    # 1. Cinematic whoosh sweep (0.50s)
    whoosh_path = sfx_dir / "whoosh_sweep.wav"
    if not whoosh_path.is_file():
        dur = 0.50
        n = int(dur * sr)
        t = np.linspace(0.0, 1.0, n)
        f_curve = 240.0 + 2100.0 * np.exp(-((t - 0.52) ** 2) / 0.045)
        body = _time_varying_bandpass_noise(dur, f_curve, sr=sr, seed=101)
        env = np.sin(np.pi * t) ** 1.6
        sub = 0.25 * np.exp(-((t - 0.52) ** 2) / 0.008) * np.sin(2 * np.pi * 68.0 * t * dur)
        pan_l = np.sqrt(1.0 - 0.45 * t)
        pan_r = np.sqrt(0.55 + 0.45 * t)
        sig = body * env * 1.8 + sub
        _save_stereo_wav(whoosh_path, sig * pan_l, sig * pan_r, sr=sr)
    results["whoosh"] = whoosh_path

    # 2. Fast whip swish (0.32s)
    whip_path = sfx_dir / "whip_fast.wav"
    if not whip_path.is_file():
        dur = 0.32
        n = int(dur * sr)
        t = np.linspace(0.0, 1.0, n)
        f_curve = 350.0 + 2800.0 * np.exp(-((t - 0.48) ** 2) / 0.03)
        body = _time_varying_bandpass_noise(dur, f_curve, sr=sr, seed=202)
        env = np.sin(np.pi * t) ** 1.4
        sig = body * env * 2.0
        pan_l = np.sqrt(1.0 - 0.6 * t)
        pan_r = np.sqrt(0.4 + 0.6 * t)
        _save_stereo_wav(whip_path, sig * pan_l, sig * pan_r, sr=sr)
    results["whip"] = whip_path

    # 3. Subtle Polaroid card drop thump (0.18s)
    snap_path = sfx_dir / "polaroid_snap.wav"
    if not snap_path.is_file():
        dur = 0.18
        n = int(dur * sr)
        t = np.linspace(0.0, dur, n)
        thump = 0.55 * np.exp(-32.0 * t) * np.sin(2 * np.pi * (120.0 - 55.0 * (t / dur)) * t)
        air = 0.20 * np.exp(-45.0 * t) * _time_varying_bandpass_noise(dur, np.full(n, 1600.0), sr=sr, seed=303)
        sig = thump + air
        _save_stereo_wav(snap_path, sig, sig, sr=sr)
    results["snap"] = snap_path

    return results


if __name__ == "__main__":
    print(build_all_sfx())
