"""Declarative two-stage FFmpeg + Pillow timeline compiler and renderer."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps

from common import (
    CACHE_DIR,
    EXPORT_DIR,
    IMAGE_EXTENSIONS,
    detect_best_h264_encoder,
    ensure_dirs,
    ffprobe_json,
    find_ffmpeg,
    load_json,
    resolve_media_path,
    run_cmd,
    stable_hash,
)
from motion_overlays import KINETIC_RENDERERS, render_kinetic_overlay_mov
from overlays import render_overlay_png
from sfx import build_all_sfx

PRESETS: dict[str, dict[str, Any]] = {
    "draft": {"width": 1280, "height": 720, "fps": 30, "crf": 25, "x264_preset": "ultrafast", "audio_bitrate": "128k"},
    "draft_vertical": {"width": 720, "height": 1280, "fps": 30, "crf": 25, "x264_preset": "ultrafast", "audio_bitrate": "128k"},
    "landscape_1080p": {"width": 1920, "height": 1080, "fps": 30, "crf": 18, "x264_preset": "medium", "audio_bitrate": "192k"},
    "vertical_1080p": {"width": 1080, "height": 1920, "fps": 30, "crf": 18, "x264_preset": "medium", "audio_bitrate": "192k"},
    "landscape_4k": {"width": 3840, "height": 2160, "fps": 30, "crf": 17, "x264_preset": "medium", "audio_bitrate": "256k"},
}


def _atempo_chain(speed: float) -> list[str]:
    """Build chained atempo filters (FFmpeg restricts each atempo stage to [0.5, 2.0])."""
    if abs(speed - 1.0) < 1e-4:
        return []
    filters: list[str] = []
    remaining = float(speed)
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.5f}")
    return filters


def _build_grade_filters(grade: dict[str, Any] | None) -> list[str]:
    """Translate declarative color grading properties into FFmpeg filter expressions."""
    if not grade:
        return []
    filters: list[str] = []
    eq_parts: list[str] = []
    for key in ("brightness", "contrast", "saturation", "gamma"):
        if key in grade:
            eq_parts.append(f"{key}={float(grade[key]):.3f}")
    if eq_parts:
        filters.append("eq=" + ":".join(eq_parts))

    warmth = float(grade.get("warmth", 0.0))
    if abs(warmth) > 1e-4:
        w = max(-0.5, min(0.5, warmth))
        filters.append(f"colorbalance=rs={w:.3f}:gs={w * 0.2:.3f}:bs={-w:.3f}")

    if grade.get("vignette"):
        angle = float(grade["vignette"]) if isinstance(grade["vignette"], (int, float)) else 0.35
        filters.append(f"vignette=angle={angle:.3f}")

    lut_path = grade.get("lut")
    if lut_path:
        resolved_lut = resolve_media_path(str(lut_path)).as_posix().replace(":", r"\:")
        filters.append(f"lut3d=file='{resolved_lut}'")
    return filters


def _fit_filter(fit_mode: str, width: int, height: int) -> str:
    """Return FFmpeg video filter chain to fit source frames to target canvas."""
    if fit_mode == "contain":
        return (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black"
        )
    if fit_mode == "blur_bg":
        return (
            f"split[fit_bg][fit_fg];"
            f"[fit_bg]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},gblur=sigma=24,eq=brightness=-0.08[fit_bg_blur];"
            f"[fit_fg]scale={width}:{height}:force_original_aspect_ratio=decrease[fit_fg_s];"
            f"[fit_bg_blur][fit_fg_s]overlay=(W-w)/2:(H-h)/2"
        )
    # Default: "cover"
    return f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"


def _prepare_image_canvas(src: Path, fit_mode: str, width: int, height: int, ken_burns: str) -> Path:
    """Orient and fit a JPEG/PNG image onto an even-sized canvas for jitter-free Ken Burns."""
    scale_mult = 2 if ken_burns != "none" else 1
    tw, th = width * scale_mult, height * scale_mult
    key = stable_hash(
        {
            "src": str(src),
            "mtime": src.stat().st_mtime,
            "fit": fit_mode,
            "tw": tw,
            "th": th,
        }
    )
    out = CACHE_DIR / "segments" / f"imgprep_{key}.png"
    if out.is_file():
        return out

    with Image.open(src) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")

    iw, ih = img.size
    if fit_mode == "contain":
        fitted = ImageOps.contain(img, (tw, th), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (tw, th), (0, 0, 0))
        canvas.paste(fitted, ((tw - fitted.width) // 2, (th - fitted.height) // 2))
    elif fit_mode == "blur_bg":
        bg = ImageOps.fit(img, (tw, th), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=28 * scale_mult))
        fg = ImageOps.contain(img, (tw, th), Image.Resampling.LANCZOS)
        bg.paste(fg, ((tw - fg.width) // 2, (th - fg.height) // 2))
        canvas = bg
    else:  # cover
        canvas = ImageOps.fit(img, (tw, th), Image.Resampling.LANCZOS)

    canvas.save(out, format="PNG")
    return out


SUPPORTED_TRANSITIONS = {
    "cut",
    "fade",
    "fadeblack",
    "dissolve",
    "smoothleft",
    "smoothright",
    "slideleft",
    "slideright",
    "slideup",
    "slidedown",
    "wipeleft",
    "wiperight",
    "zoomin",
    "whip_left",
    "whip_right",
    "whip_up",
    "whip_down",
    "zoom_blur",
}

ASSET_RULES: dict[str, dict[str, Any]] = {
    "face": {
        "allowed_fits": {"contain", "blur_bg"},
        "default_fit": "contain",
        "allow_stabilize": False,
        "allow_speed_change": False,
        "allow_grade": False,
        "allow_ken_burns": False,
        "allowed_transitions_in": {"cut"},
        "allowed_transitions_out": {"cut"},
    },
    "composite": {
        "allowed_fits": {"contain", "blur_bg", "cover"},
        "default_fit": "cover",
        "allow_stabilize": False,
        "allow_speed_change": False,
        "allow_grade": False,
        "allow_ken_burns": False,
        "allowed_transitions_in": SUPPORTED_TRANSITIONS,
        "allowed_transitions_out": SUPPORTED_TRANSITIONS,
    },
    "scenic": {
        "allowed_fits": {"cover", "contain", "blur_bg"},
        "default_fit": "cover",
        "allow_stabilize": True,
        "allow_speed_change": True,
        "allow_grade": True,
        "allow_ken_burns": True,
        "allowed_transitions_in": SUPPORTED_TRANSITIONS,
        "allowed_transitions_out": SUPPORTED_TRANSITIONS,
    },
}


def resolve_asset_role(clip: dict[str, Any]) -> str:
    """Resolve the explicit asset rule profile ('face', 'composite', or 'scenic') for a clip."""
    if clip.get("preserve_face", False):
        return "face"
    role = str(clip.get("asset_role", "")).strip().lower()
    if role in ASSET_RULES:
        return role
    src_str = str(clip.get("src", "")).replace("\\", "/")
    if "/composites/" in src_str or src_str.startswith(".cache/composites/"):
        return "composite"
    return "scenic"


def resolve_clip_policy(clip: dict[str, Any], global_grade: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute effective clip parameters enforcing face protection and asset-specific limits."""
    role = resolve_asset_role(clip)
    rules = ASSET_RULES[role]
    preserve_face = role == "face"

    raw_fit = clip.get("fit")
    if raw_fit in rules["allowed_fits"]:
        fit_mode = str(raw_fit)
    else:
        fit_mode = rules["default_fit"]

    stabilize = bool(clip.get("stabilize", False)) if rules["allow_stabilize"] else False
    speed = float(clip.get("speed", 1.0)) if rules["allow_speed_change"] else 1.0
    ken_burns = str(clip.get("ken_burns", "zoom_in")) if rules["allow_ken_burns"] else "none"
    merged_grade = {**(global_grade or {}), **(clip.get("grade") or {})} if rules["allow_grade"] else {}

    return {
        "role": role,
        "preserve_face": preserve_face,
        "fit": fit_mode,
        "stabilize": stabilize,
        "speed": speed,
        "ken_burns": ken_burns,
        "grade": merged_grade,
    }


def validate_timeline(spec: dict[str, Any]) -> list[str]:
    """Validate clip parameters, asset-specific rules, and transitions; raise ValueError on conflicts."""
    clips = spec.get("clips") or []
    if not clips:
        raise ValueError("Timeline has no clips.")

    errors: list[str] = []
    roles: list[str] = []

    for idx, clip in enumerate(clips):
        src = str(clip.get("src", "")).strip()
        if not src:
            errors.append(f"Clip {idx}: missing 'src'.")
            roles.append("scenic")
            continue

        role = resolve_asset_role(clip)
        roles.append(role)
        rules = ASSET_RULES[role]

        if "fit" in clip and clip["fit"] not in rules["allowed_fits"]:
            errors.append(
                f"Clip {idx} ({src}, role={role}): fit='{clip['fit']}' is not allowed; "
                f"expected one of {sorted(rules['allowed_fits'])}."
            )

        if clip.get("stabilize") and not rules["allow_stabilize"]:
            errors.append(f"Clip {idx} ({src}, role={role}): stabilize=true is forbidden for '{role}' assets.")

        speed = float(clip.get("speed", 1.0))
        if speed <= 0:
            errors.append(f"Clip {idx} ({src}): speed must be > 0 (got {speed}).")
        elif not rules["allow_speed_change"] and abs(speed - 1.0) > 1e-4:
            errors.append(
                f"Clip {idx} ({src}, role={role}): speed={speed} is forbidden for '{role}' assets (must be 1.0)."
            )
        elif speed < 0.25 or speed > 8.0:
            errors.append(f"Clip {idx} ({src}): speed={speed} outside safe range [0.25, 8.0].")

        if clip.get("grade") and not rules["allow_grade"]:
            errors.append(f"Clip {idx} ({src}, role={role}): custom 'grade' is forbidden for '{role}' assets.")

        if "ken_burns" in clip and clip["ken_burns"] != "none" and not rules["allow_ken_burns"]:
            errors.append(
                f"Clip {idx} ({src}, role={role}): ken_burns='{clip['ken_burns']}' is forbidden for '{role}' assets."
            )

        if "in" in clip and "out" in clip and float(clip["out"]) <= float(clip["in"]):
            errors.append(f"Clip {idx} ({src}): out ({clip['out']}) must be greater than in ({clip['in']}).")

        tr = clip.get("transition_in") or {}
        tr_type = str(tr.get("type", "cut"))
        tr_dur = float(tr.get("duration", 0.35 if tr_type != "cut" else 0.0))
        if tr_type not in SUPPORTED_TRANSITIONS:
            errors.append(f"Clip {idx} ({src}): unsupported transition_in '{tr_type}'.")
        if tr_type != "cut":
            if idx == 0:
                errors.append(f"Clip 0 ({src}): first clip cannot have transition_in '{tr_type}'.")
            if tr_dur <= 0:
                errors.append(f"Clip {idx} ({src}): transition_in '{tr_type}' duration must be > 0.")
            if tr_type not in rules["allowed_transitions_in"]:
                errors.append(
                    f"Clip {idx} ({src}, role={role}): transition_in '{tr_type}' conflicts with '{role}' protection "
                    f"(allowed: {sorted(rules['allowed_transitions_in'])})."
                )
            if idx > 0:
                prev_role = roles[idx - 1]
                prev_rules = ASSET_RULES[prev_role]
                if tr_type not in prev_rules["allowed_transitions_out"]:
                    prev_src = clips[idx - 1].get("src", "")
                    errors.append(
                        f"Clip {idx} ({src}): transition_in '{tr_type}' blurs/overlaps protected "
                        f"preceding clip {idx - 1} ({prev_src}, role={prev_role}; "
                        f"allowed out: {sorted(prev_rules['allowed_transitions_out'])})."
                    )

    if errors:
        raise ValueError("Timeline validation failed:\n  - " + "\n  - ".join(errors))
    return roles


def _probe_video_info(path: Path) -> tuple[float, bool, str | None]:
    """Return (duration_sec, has_audio, color_transfer) for a video file."""
    info = ffprobe_json(path)
    fmt = info.get("format") or {}
    streams = info.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    color_transfer = v_stream.get("color_transfer")
    return dur, a_stream is not None, color_transfer


def _hdr_tonemap_filters(color_transfer: str | None) -> list[str]:
    """Convert HLG/PQ 10-bit HDR camera footage to natural Rec.709 SDR without clipping."""
    if color_transfer in {"arib-std-b67", "smpte2084"}:
        return [
            "zscale=t=linear:npl=100",
            "format=gbrpf32le",
            "zscale=p=bt709",
            "tonemap=tonemap=hable:desat=0",
            "zscale=t=bt709:m=bt709:r=tv",
        ]
    return []


def _compute_vidstab_trf(src: Path, start: float, raw_dur: float, key: str) -> Path:
    """Run pass-1 vidstabdetect and return .trf vector file path."""
    trf_path = CACHE_DIR / "vidstab" / f"{key}.trf"
    if trf_path.is_file():
        return trf_path
    ffmpeg = find_ffmpeg()
    trf_escaped = trf_path.as_posix().replace(":", r"\:")
    run_cmd(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start:.4f}",
            "-t",
            f"{raw_dur:.4f}",
            "-i",
            str(src),
            "-vf",
            f"vidstabdetect=shakiness=5:accuracy=12:result='{trf_escaped}'",
            "-f",
            "null",
            "-",
        ]
    )
    return trf_path


def render_segment(
    clip: dict[str, Any],
    width: int,
    height: int,
    fps: int,
    global_grade: dict[str, Any] | None,
    segment_encoder: str,
) -> tuple[Path, float, bool]:
    """Render (or reuse cached) normalized Stage-1 segment MP4 and return (path, duration, has_real_audio)."""
    src = resolve_media_path(str(clip["src"]))
    clip_type = clip.get("type") or ("image" if src.suffix.lower() in IMAGE_EXTENSIONS else "video")
    policy = resolve_clip_policy(clip, global_grade)
    fit_mode = policy["fit"]
    preserve_face = policy["preserve_face"]
    merged_grade = policy["grade"]

    if clip_type == "image":
        seg_dur = float(clip.get("duration", 3.0))
        ken_burns = policy["ken_burns"]
        has_real_audio = False
        color_transfer = None
        cache_payload = {
            "src": str(src),
            "mtime": src.stat().st_mtime,
            "type": "image",
            "dur": seg_dur,
            "kb": ken_burns,
            "fit": fit_mode,
            "grade": merged_grade,
            "preserve_face": preserve_face,
            "w": width,
            "h": height,
            "fps": fps,
        }
    else:
        src_dur, src_has_audio, color_transfer = _probe_video_info(src)
        t_in = float(clip.get("in", clip.get("start", 0.0)))
        t_out = float(clip.get("out", clip.get("end", src_dur)))
        raw_dur = max(0.05, min(src_dur - t_in, t_out - t_in))
        speed = policy["speed"]
        seg_dur = round(raw_dur / speed, 4)
        keep_audio = bool(clip.get("keep_audio", False)) and src_has_audio
        has_real_audio = keep_audio
        stabilize = policy["stabilize"]
        audio_gain = float(clip.get("audio_gain", 1.0))
        audio_fade = float(clip.get("audio_fade", 0.05))
        cache_payload = {
            "src": str(src),
            "mtime": src.stat().st_mtime,
            "type": "video",
            "in": t_in,
            "raw_dur": raw_dur,
            "speed": speed,
            "fit": fit_mode,
            "grade": merged_grade,
            "preserve_face": preserve_face,
            "color_transfer": color_transfer,
            "keep_audio": keep_audio,
            "audio_gain": audio_gain,
            "audio_fade": audio_fade,
            "stabilize": stabilize,
            "w": width,
            "h": height,
            "fps": fps,
        }

    seg_key = stable_hash(cache_payload)
    seg_path = CACHE_DIR / "segments" / f"seg_{seg_key}.mp4"
    if seg_path.is_file():
        actual_dur, _, _ = _probe_video_info(seg_path)
        return seg_path, actual_dur, has_real_audio

    ffmpeg = find_ffmpeg()
    grade_filters = _build_grade_filters(merged_grade)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]

    if clip_type == "image":
        prep_img = _prepare_image_canvas(src, fit_mode, width, height, ken_burns)
        n_frames = max(1, int(round(seg_dur * fps)))
        denom = max(1, n_frames - 1)
        if ken_burns == "zoom_in":
            zp_expr = f"z='1+0.14*on/{denom}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        elif ken_burns == "zoom_out":
            zp_expr = f"z='1.14-0.14*on/{denom}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        elif ken_burns == "pan_right":
            zp_expr = f"z='1.12':x='(iw-iw/zoom)*on/{denom}':y='ih/2-(ih/zoom/2)'"
        elif ken_burns == "pan_left":
            zp_expr = f"z='1.12':x='(iw-iw/zoom)*(1-on/{denom})':y='ih/2-(ih/zoom/2)'"
        else:
            zp_expr = "z='1':x='0':y='0'"

        if ken_burns == "none":
            v_chain = [f"fps={fps}", *grade_filters, "setsar=1", "format=yuv420p"]
        else:
            v_chain = [f"zoompan={zp_expr}:d={n_frames}:s={width}x{height}:fps={fps}", *grade_filters, "setsar=1", "format=yuv420p"]
        cmd.extend(
            [
                "-loop",
                "1",
                "-i",
                str(prep_img),
                "-f",
                "lavfi",
                "-t",
                f"{seg_dur:.6f}",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-vf",
                ",".join(v_chain),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-t",
                f"{seg_dur:.6f}",
            ]
        )
    else:
        cmd.extend(["-ss", f"{t_in:.4f}", "-t", f"{raw_dur:.4f}", "-i", str(src)])
        chain_steps: list[str] = []
        if stabilize:
            trf = _compute_vidstab_trf(src, t_in, raw_dur, seg_key)
            trf_esc = trf.as_posix().replace(":", r"\:")
            chain_steps.append(f"vidstabtransform=input='{trf_esc}':smoothing=12:zoom=4")
        if abs(speed - 1.0) > 1e-4:
            chain_steps.append(f"setpts=PTS/{speed:.6f}")

        fit_str = _fit_filter(fit_mode, width, height)
        v_prefix = (",".join(chain_steps) + ",") if chain_steps else ""
        tonemap_steps = _hdr_tonemap_filters(color_transfer)
        tail_steps = [*tonemap_steps, *grade_filters, f"fps={fps}", "setsar=1", "format=yuv420p"]
        tail_str = "," + ",".join(tail_steps)

        if fit_mode == "blur_bg":
            v_graph = f"[0:v]{v_prefix}{fit_str}[v_fitted];[v_fitted]{','.join(tail_steps)}[vout]"
        else:
            v_graph = f"[0:v]{v_prefix}{fit_str}{tail_str}[vout]"

        if has_real_audio:
            a_steps = [*_atempo_chain(speed), f"volume={audio_gain:.3f}"]
            if audio_fade > 0 and seg_dur > audio_fade * 2.5:
                a_steps.append(f"afade=t=in:st=0:d={audio_fade:.3f}")
                a_steps.append(f"afade=t=out:st={max(0.0, seg_dur - audio_fade):.3f}:d={audio_fade:.3f}")
            a_steps.extend(["aresample=48000", "aformat=channel_layouts=stereo", "apad"])
            a_graph = f"[0:a]{','.join(a_steps)}[aout]"
            cmd.extend(["-filter_complex", f"{v_graph};{a_graph}", "-map", "[vout]", "-map", "[aout]"])
        else:
            cmd.extend(
                [
                    "-f",
                    "lavfi",
                    "-t",
                    f"{seg_dur:.6f}",
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-filter_complex",
                    v_graph,
                    "-map",
                    "[vout]",
                    "-map",
                    "1:a",
                ]
            )
        cmd.extend(["-t", f"{seg_dur:.6f}"])

    cmd.extend(["-c:v", segment_encoder])
    if segment_encoder == "libx264":
        cmd.extend(["-preset", "veryfast", "-crf", "16"])
    else:
        cmd.extend(["-global_quality", "18"] if "qsv" in segment_encoder else ["-cq", "18"])
    cmd.extend(["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(seg_path)])

    run_cmd(cmd)
    actual_dur, _, _ = _probe_video_info(seg_path)
    return seg_path, actual_dur, has_real_audio


def render_timeline(
    timeline_path: Path,
    preset_name: str | None = None,
    output_override: Path | None = None,
    prefer_hw: bool = True,
) -> dict[str, Any]:
    """Compile and render a JSON timeline into export/."""
    ensure_dirs()
    t0 = time.perf_counter()
    spec = load_json(timeline_path)
    validate_timeline(spec)

    chosen_preset = preset_name or spec.get("preset", "landscape_1080p")
    preset = PRESETS.get(chosen_preset, PRESETS["landscape_1080p"])
    width = int(spec.get("width", preset["width"]))
    height = int(spec.get("height", preset["height"]))
    fps = int(spec.get("fps", preset["fps"]))

    # Ensure even dimensions
    width += width % 2
    height += height % 2

    out_name = spec.get("output", f"{timeline_path.stem}_{chosen_preset}.mp4")
    out_path = output_override or (EXPORT_DIR / out_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    encoder = detect_best_h264_encoder(prefer_hw=prefer_hw)
    global_grade = spec.get("global_grade")

    clips = spec.get("clips") or []
    if not clips:
        raise ValueError("Timeline has no clips.")

    rendered_segments: list[tuple[Path, float, dict[str, Any], bool]] = []
    any_clip_audio = False
    for clip in clips:
        seg_path, seg_dur, has_real_audio = render_segment(
            clip=clip,
            width=width,
            height=height,
            fps=fps,
            global_grade=global_grade,
            segment_encoder="libx264",
        )
        any_clip_audio = any_clip_audio or has_real_audio
        rendered_segments.append((seg_path, seg_dur, clip, has_real_audio))

    ffmpeg = find_ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for seg_path, _, _, _ in rendered_segments:
        cmd.extend(["-i", str(seg_path)])

    filter_lines: list[str] = []
    n_segs = len(rendered_segments)
    whip_windows: list[tuple[float, float, str]] = []

    if n_segs == 1:
        filter_lines.append("[0:v]null[v_seq]")
        filter_lines.append("[0:a]anull[a_seq]")
        total_dur = rendered_segments[0][1]
    else:
        # Group consecutive hard-cut clips into concat blocks, then bridge blocks with xfade/acrossfade.
        groups: list[tuple[list[int], dict[str, Any]]] = []
        cur_group: list[int] = [0]
        cur_tr: dict[str, Any] = {}
        for idx in range(1, n_segs):
            tr = rendered_segments[idx][2].get("transition_in") or {}
            tr_type = tr.get("type", "cut")
            tr_dur = float(tr.get("duration", 0.35))
            if tr_type != "cut" and tr_dur > 0:
                groups.append((cur_group, cur_tr))
                cur_group = [idx]
                cur_tr = {"type": tr_type, "duration": tr_dur}
            else:
                cur_group.append(idx)
        groups.append((cur_group, cur_tr))

        block_labels: list[tuple[str, str, float, dict[str, Any]]] = []
        for g_idx, (indices, g_tr) in enumerate(groups):
            g_dur = sum(rendered_segments[i][1] for i in indices)
            v_lbl, a_lbl = f"[blk_v{g_idx}]", f"[blk_a{g_idx}]"
            if len(indices) == 1:
                i0 = indices[0]
                filter_lines.append(f"[{i0}:v]settb=AVTB{v_lbl}")
                filter_lines.append(f"[{i0}:a]anull{a_lbl}")
            else:
                concat_in = "".join(f"[{i}:v][{i}:a]" for i in indices)
                filter_lines.append(f"{concat_in}concat=n={len(indices)}:v=1:a=1[blk_vr{g_idx}]{a_lbl}")
                filter_lines.append(f"[blk_vr{g_idx}]settb=AVTB{v_lbl}")
            block_labels.append((v_lbl, a_lbl, g_dur, g_tr))

        if len(block_labels) == 1:
            filter_lines.append(f"{block_labels[0][0]}null[v_seq]")
            filter_lines.append(f"{block_labels[0][1]}anull[a_seq]")
            total_dur = block_labels[0][2]
            whip_windows: list[tuple[float, float, str]] = []
        else:
            whip_map = {
                "whip_left": ("slideleft", "h"),
                "whip_right": ("slideright", "h"),
                "whip_up": ("slideup", "v"),
                "whip_down": ("slidedown", "v"),
                "zoom_blur": ("zoomin", "both"),
            }
            whip_windows = []
            cur_v, cur_a, cur_dur, _ = block_labels[0]
            for b_idx in range(1, len(block_labels)):
                b_v, b_a, b_dur, tr = block_labels[b_idx]
                raw_type = tr.get("type", "fade")
                xf_type, blur_axis = whip_map.get(raw_type, (raw_type, ""))
                max_safe = min(cur_dur, b_dur) * 0.45
                tr_dur = max(0.05, min(float(tr.get("duration", 0.35)), max_safe))
                offset = max(0.0, cur_dur - tr_dur)

                v_out = f"[v_x{b_idx}]" if b_idx < len(block_labels) - 1 else "[v_seq_raw]"
                a_out = f"[a_x{b_idx}]" if b_idx < len(block_labels) - 1 else "[a_seq]"
                filter_lines.append(
                    f"{cur_v}{b_v}xfade=transition={xf_type}:duration={tr_dur:.4f}:offset={offset:.4f}{v_out}"
                )
                filter_lines.append(
                    f"{cur_a}{b_a}acrossfade=d={tr_dur:.4f}:c1=tri:c2=tri{a_out}"
                )
                if blur_axis:
                    whip_windows.append((offset, offset + tr_dur, blur_axis))
                cur_v, cur_a = v_out, a_out
                cur_dur = offset + b_dur
            total_dur = cur_dur

            if whip_windows:
                blur_steps = []
                for w_st, w_en, axis in whip_windows:
                    sx = 38 if axis in ("h", "both") else 2
                    sy = 38 if axis in ("v", "both") else 2
                    blur_steps.append(f"avgblur=sizeX={sx}:sizeY={sy}:enable='between(t,{w_st:.4f},{w_en:.4f})'")
                filter_lines.append(f"[v_seq_raw]{','.join(blur_steps)}[v_seq]")
            else:
                filter_lines.append("[v_seq_raw]null[v_seq]")

    # Overlays (static RGBA PNG or 30fps kinetic RGBA MOV)
    overlays = spec.get("overlays") or []
    next_input_idx = n_segs
    cur_v_label = "[v_seq]"
    for idx, ov in enumerate(overlays):
        ov_style = ov.get("style", "lower_third")
        ov_start = max(0.0, float(ov.get("start", 0.0)))
        ov_dur = max(0.2, float(ov.get("duration", 3.0)))
        ov_end = min(total_dur, ov_start + ov_dur)
        if ov_end <= ov_start:
            continue

        ov_lbl = f"[ov_{idx}]"
        out_v = f"[v_ov{idx}]"
        if ov_style in KINETIC_RENDERERS:
            ov_mov = render_kinetic_overlay_mov(
                {**ov, "duration": ov_end - ov_start}, width=width, height=height, fps=fps
            )
            cmd.extend(["-i", str(ov_mov)])
            filter_lines.append(f"[{next_input_idx}:v]format=rgba,settb=AVTB,setpts=PTS+{ov_start:.4f}/TB{ov_lbl}")
        else:
            ov_png = render_overlay_png(ov, width, height)
            fade = min(float(ov.get("fade", 0.35)), (ov_end - ov_start) * 0.4)
            cmd.extend(["-loop", "1", "-t", f"{ov_end - ov_start:.4f}", "-i", str(ov_png)])
            ov_filters = ["format=rgba", "settb=AVTB"]
            if fade > 0.01:
                ov_filters.append(f"fade=t=in:st=0:d={fade:.3f}:alpha=1")
                ov_filters.append(f"fade=t=out:st={max(0.0, (ov_end - ov_start) - fade):.3f}:d={fade:.3f}:alpha=1")
            ov_filters.append(f"setpts=PTS+{ov_start:.4f}/TB")
            filter_lines.append(f"[{next_input_idx}:v]{','.join(ov_filters)}{ov_lbl}")

        filter_lines.append(
            f"{cur_v_label}{ov_lbl}overlay=0:0:enable='between(t,{ov_start:.4f},{ov_end:.4f})':eof_action=pass{out_v}"
        )
        cur_v_label = out_v
        next_input_idx += 1

    filter_lines.append(f"{cur_v_label}format=yuv420p[v_final]")

    # Audio mixing (background music + timed transition SFX + optional sidechain ducking + loudnorm)
    audio_tracks = spec.get("audio_tracks") or []
    sfx_events = list(spec.get("sfx") or [])
    if n_segs > 1:
        for w_st, w_en, _ in whip_windows:
            sfx_events.append({"type": "whip", "at": max(0.0, w_st - 0.05), "volume": 0.24})

    sfx_labels: list[str] = []
    if sfx_events:
        sfx_bank = build_all_sfx()
        for s_idx, ev in enumerate(sfx_events):
            sfx_type = ev.get("type", "whoosh")
            sfx_path = sfx_bank.get(sfx_type) or resolve_media_path(str(ev.get("src", "")))
            at_ms = max(0, int(round(float(ev.get("at", 0.0)) * 1000)))
            vol = float(ev.get("volume", 0.45))
            cmd.extend(["-i", str(sfx_path)])
            s_lbl = f"[sfx_{s_idx}]"
            filter_lines.append(
                f"[{next_input_idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={vol:.3f},adelay={at_ms}|{at_ms}{s_lbl}"
            )
            sfx_labels.append(s_lbl)
            next_input_idx += 1

    if not audio_tracks and not sfx_labels:
        if any_clip_audio:
            filter_lines.append("[a_seq]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[a_final]")
        else:
            filter_lines.append("[a_seq]anull[a_final]")
    else:
        music_labels: list[str] = []
        duck_requested = False
        for idx, track in enumerate(audio_tracks):
            m_src = resolve_media_path(str(track["src"]))
            m_in = float(track.get("in", 0.0))
            m_vol = float(track.get("volume", 0.35))
            m_fade_in = float(track.get("fade_in", 1.0))
            m_fade_out = float(track.get("fade_out", 2.0))
            loop_track = bool(track.get("loop", True))
            duck_requested = duck_requested or bool(track.get("duck_on_clip_audio", True))

            if loop_track:
                cmd.extend(["-stream_loop", "-1", "-ss", f"{m_in:.3f}", "-i", str(m_src)])
            else:
                cmd.extend(["-ss", f"{m_in:.3f}", "-i", str(m_src)])

            m_steps = [
                f"atrim=0:{total_dur:.4f}",
                "asetpts=PTS-STARTPTS",
                "aresample=48000",
                "aformat=channel_layouts=stereo",
                f"volume={m_vol:.3f}",
            ]
            if m_fade_in > 0:
                m_steps.append(f"afade=t=in:st=0:d={min(m_fade_in, total_dur * 0.4):.3f}")
            if m_fade_out > 0 and total_dur > m_fade_out:
                m_steps.append(f"afade=t=out:st={max(0.0, total_dur - m_fade_out):.3f}:d={m_fade_out:.3f}")
            m_lbl = f"[m_{idx}]"
            filter_lines.append(f"[{next_input_idx}:a]{','.join(m_steps)}{m_lbl}")
            music_labels.append(m_lbl)
            next_input_idx += 1

        if len(music_labels) == 1:
            music_bus = music_labels[0]
        elif len(music_labels) > 1:
            music_bus = "[m_bus]"
            filter_lines.append(
                f"{''.join(music_labels)}amix=inputs={len(music_labels)}:duration=longest:normalize=0{music_bus}"
            )
        else:
            music_bus = ""

        mix_inputs: list[str] = []
        if music_bus:
            if any_clip_audio and duck_requested:
                filter_lines.append("[a_seq]asplit=2[a_clip_sc][a_clip_mix]")
                filter_lines.append(
                    f"{music_bus}[a_clip_sc]sidechaincompress=threshold=0.02:ratio=6:attack=50:release=400[m_ducked]"
                )
                mix_inputs.extend(["[m_ducked]", "[a_clip_mix]"])
            else:
                mix_inputs.append(music_bus)
                if any_clip_audio:
                    mix_inputs.append("[a_seq]")
        elif any_clip_audio:
            mix_inputs.append("[a_seq]")

        mix_inputs.extend(sfx_labels)
        if len(mix_inputs) == 1:
            filter_lines.append(f"{mix_inputs[0]}loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[a_final]")
        else:
            filter_lines.append(
                f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:normalize=0,"
                "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[a_final]"
            )

    filter_script_path = CACHE_DIR / f"filter_{timeline_path.stem}_{chosen_preset}.txt"
    filter_script_path.write_text(";\n".join(filter_lines), encoding="utf-8")

    cmd.extend(
        [
            "-/filter_complex",
            str(filter_script_path),
            "-map",
            "[v_final]",
            "-map",
            "[a_final]",
            "-c:v",
            encoder,
        ]
    )
    if encoder == "libx264":
        cmd.extend(["-preset", str(preset["x264_preset"]), "-crf", str(preset["crf"])])
    elif "qsv" in encoder:
        cmd.extend(["-global_quality", str(preset["crf"])])
    else:
        cmd.extend(["-cq", str(preset["crf"])])

    cmd.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            str(preset["audio_bitrate"]),
            "-movflags",
            "+faststart",
            str(out_path),
        ]
    )

    run_cmd(cmd)
    elapsed = round(time.perf_counter() - t0, 2)

    out_info = ffprobe_json(out_path)
    out_fmt = out_info.get("format") or {}
    out_v = next((s for s in out_info.get("streams") or [] if s.get("codec_type") == "video"), {})
    out_a = next((s for s in out_info.get("streams") or [] if s.get("codec_type") == "audio"), None)

    return {
        "output": str(out_path),
        "preset": chosen_preset,
        "encoder": encoder,
        "width": int(out_v.get("width", 0)),
        "height": int(out_v.get("height", 0)),
        "duration_sec": round(float(out_fmt.get("duration") or 0.0), 3),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "has_audio": out_a is not None,
        "render_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile and render a JSON timeline to export/.")
    parser.add_argument("timeline", type=Path, help="Path to timeline JSON file.")
    parser.add_argument("--preset", choices=sorted(PRESETS), default=None, help="Override render preset.")
    parser.add_argument("--output", type=Path, default=None, help="Override output file path.")
    parser.add_argument("--cpu-only", action="store_true", help="Force libx264 software encoding.")
    parser.add_argument("--validate-only", action="store_true", help="Validate timeline rules without rendering.")
    args = parser.parse_args()

    if args.validate_only:
        spec = load_json(args.timeline)
        roles = validate_timeline(spec)
        print(f"Timeline valid ({len(roles)} clips): roles={roles}")
        return

    result = render_timeline(
        timeline_path=args.timeline,
        preset_name=args.preset,
        output_override=args.output,
        prefer_hw=not args.cpu_only,
    )
    print(
        f"Rendered {result['output']} | {result['width']}x{result['height']} | "
        f"{result['duration_sec']}s | {result['size_mb']} MB | "
        f"encoder={result['encoder']} in {result['render_seconds']}s"
    )


if __name__ == "__main__":
    main()
