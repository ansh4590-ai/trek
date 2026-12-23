"""Synthesize crisp free procedural transition and ambient SFX locally."""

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
    b_low = butter(2, 3400.0 / (0.5 * sr), btype="low", output="sos")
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
    """Generate all procedural SFX files in .cache/sfx/ and return their paths."""
    sfx_dir = CACHE_DIR / "sfx"
    sr = 48000
    results: dict[str, Path] = {}

    # 1. Airy stereo whoosh sweep (0.50s)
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

    # 3. Subtle shutter click / Polaroid drop (0.16s)
    shutter_path = sfx_dir / "shutter_click.wav"
    if not shutter_path.is_file():
        dur = 0.16
        n = int(dur * sr)
        t = np.linspace(0.0, dur, n)
        rng = np.random.default_rng(303)
        click_env = np.exp(-160.0 * t) + 0.55 * np.exp(-140.0 * np.maximum(0.0, t - 0.032)) * (t >= 0.032)
        b_hp = butter(2, 1400.0 / (0.5 * sr), btype="high", output="sos")
        mech = sosfilt(b_hp, rng.normal(0.0, 1.0, n)) * click_env
        thump = 0.40 * np.exp(-42.0 * t) * np.sin(2 * np.pi * 110.0 * t)
        sig = mech * 0.75 + thump
        _save_stereo_wav(shutter_path, sig, sig * 0.96, sr=sr)
    results["shutter"] = shutter_path
    results["snap"] = shutter_path

    # 4. Soft sub-bass impact thump (0.65s) for teaser hook slam
    impact_path = sfx_dir / "impact_thump.wav"
    if not impact_path.is_file():
        dur = 0.65
        n = int(dur * sr)
        t = np.linspace(0.0, dur, n)
        freq_inst = 38.0 + 74.0 * np.exp(-16.0 * t)
        phase = 2.0 * np.pi * np.cumsum(freq_inst) / sr
        sub = np.sin(phase) * np.exp(-5.2 * t)
        punch = 0.45 * _time_varying_bandpass_noise(dur, np.full(n, 480.0), sr=sr, seed=404) * np.exp(-18.0 * t)
        sig = sub + punch
        _save_stereo_wav(impact_path, sig, sig, sr=sr)
    results["impact"] = impact_path

    # 5. Soft procedural campfire crackle (4.5s) for Night Camp
    fire_path = sfx_dir / "campfire_crackle.wav"
    if not fire_path.is_file():
        dur = 4.5
        n = int(dur * sr)
        rng = np.random.default_rng(505)
        # Warm low ember roar
        b_lp = butter(2, 260.0 / (0.5 * sr), btype="low", output="sos")
        rumble_l = sosfilt(b_lp, rng.normal(0.0, 0.28, n))
        rumble_r = sosfilt(b_lp, rng.normal(0.0, 0.28, n))
        # Crisp random wood pops & crackles
        b_bp = butter(2, [1600.0 / (0.5 * sr), 6500.0 / (0.5 * sr)], btype="band", output="sos")
        pop_l = np.zeros(n)
        pop_r = np.zeros(n)
        for _ in range(95):
            pos = int(rng.integers(0, n - 1200))
            plen = int(rng.integers(180, 900))
            amp = float(rng.uniform(0.15, 0.85))
            pan = float(rng.uniform(0.2, 0.8))
            pt = np.linspace(0.0, 1.0, plen)
            burst = sosfilt(b_bp, rng.normal(0.0, amp, plen)) * np.exp(-8.5 * pt)
            pop_l[pos : pos + plen] += burst * (1.0 - pan)
            pop_r[pos : pos + plen] += burst * pan
        fade = np.ones(n)
        fl = int(0.3 * sr)
        fade[:fl] = np.linspace(0.0, 1.0, fl)
        fade[-fl:] = np.linspace(1.0, 0.0, fl)
        _save_stereo_wav(fire_path, (rumble_l + pop_l) * fade, (rumble_r + pop_r) * fade, sr=sr)
    results["campfire"] = fire_path

    return results


if __name__ == "__main__":
    print(build_all_sfx())
