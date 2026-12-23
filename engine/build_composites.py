"""Build 60fps resolution-aware composites (protected person Polaroids, waterfall diptych, night camp)."""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from common import CACHE_DIR, RAW_MEDIA_DIR, ffprobe_json, find_ffmpeg, run_cmd, save_json, stable_hash
from motion_overlays import _draw_shadow_rgba, _ease_out_back, _ease_out_cubic
from overlays import load_font

QUALITY_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1080p": (1080, 1920),
    "2k": (1440, 2560),
    "4k": (2160, 3840),
}


def _paste_alpha_cropped(base: Image.Image, overlay: Image.Image, x: int, y: int) -> None:
    """Alpha-composite overlay onto base in-place using only the intersecting bounding box."""
    bw, bh = base.size
    ow, oh = overlay.size
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(bw, x + ow)
    y1 = min(bh, y + oh)
    if x1 <= x0 or y1 <= y0:
        return
    crop_ov = overlay.crop((x0 - x, y0 - y, x1 - x, y1 - y))
    crop_bg = base.crop((x0, y0, x1, y1))
    base.paste(Image.alpha_composite(crop_bg, crop_ov), (x0, y0))


def _make_archival_card(
    img_path: Path,
    card_w: int,
    card_h: int,
    scale: float,
    preserve_exact: bool = False,
    brightness_mult: float = 1.0,
    contrast_mult: float = 1.0,
    caption: str = "",
) -> Image.Image:
    """Create a tilted-ready RGBA archival Polaroid card; uses ImageOps.contain when preserve_exact=True."""
    border = max(14, int(24 * scale))
    bottom_pad = max(42, int(68 * scale))

    with Image.open(img_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")

    if not preserve_exact:
        if abs(brightness_mult - 1.0) > 1e-3:
            im = ImageEnhance.Brightness(im).enhance(brightness_mult)
        if abs(contrast_mult - 1.0) > 1e-3:
            im = ImageEnhance.Contrast(im).enhance(contrast_mult)

    inner_w = card_w - border * 2
    inner_h = card_h - border - bottom_pad

    if preserve_exact:
        # Never crop or alter pixels of protected person photographs
        photo = ImageOps.contain(im, (inner_w, inner_h), Image.Resampling.LANCZOS)
        bg_mat = Image.new("RGB", (inner_w, inner_h), (28, 30, 34))
        bg_mat.paste(photo, ((inner_w - photo.width) // 2, (inner_h - photo.height) // 2))
        photo_final = bg_mat
    else:
        photo_final = ImageOps.fit(im, (inner_w, inner_h), Image.Resampling.LANCZOS)

    card = Image.new("RGBA", (card_w, card_h), (247, 245, 240, 255))
    card.paste(photo_final, (border, border))
    draw = ImageDraw.Draw(card)
    draw.rectangle([0, 0, card_w - 1, card_h - 1], outline=(218, 214, 206, 255), width=max(2, int(2 * scale)))

    if caption:
        font = load_font("mono", max(14, int(22 * scale)))
        bb = draw.textbbox((0, 0), caption, font=font)
        tw = bb[2] - bb[0]
        draw.text(
            ((card_w - tw) // 2, card_h - bottom_pad + int(18 * scale)),
            caption,
            font=font,
            fill=(36, 40, 46, 245),
        )

    pad = max(32, int(48 * scale))
    padded = Image.new("RGBA", (card_w + pad * 2, card_h + pad * 2), (0, 0, 0, 0))
    shadow = Image.new("RGBA", padded.size, (0, 0, 0, 0))
    sh_dx, sh_dy = int(6 * scale), int(14 * scale)
    ImageDraw.Draw(shadow).rectangle(
        [pad + sh_dx, pad + sh_dy, pad + card_w + sh_dx, pad + card_h + sh_dy],
        fill=(0, 0, 0, 150),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(10, int(18 * scale))))
    card_layer = Image.new("RGBA", padded.size, (0, 0, 0, 0))
    card_layer.paste(card, (pad, pad))
    return Image.alpha_composite(shadow, card_layer)


def _draw_bg_snow(bg_frame: Image.Image, t: float, width: int, height: int, scale: float, particles: list[tuple[float, float, float, float, int]]) -> Image.Image:
    """Draw soft ambient snow particles strictly onto the background canvas before pasting cards."""
    snow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(snow_layer)
    for x0, y0, speed_y, phase, r_base in particles:
        px = int((x0 + 0.025 * math.sin(t * 1.8 + phase)) * width) % width
        py = int((y0 + speed_y * t) * height) % height
        r = max(2, int(r_base * scale))
        draw.ellipse([px - r, py - r, px + r, py + r], fill=(235, 244, 255, 115))
    return Image.alpha_composite(bg_frame, snow_layer)


def _encode_lossless_mp4(raw_gen_fn: Any, out_path: Path, width: int, height: int, fps: int, duration: float) -> Path:
    """Pipe RGBA frames from raw_gen_fn into a lossless mezzanine MP4 with silent 48kHz audio."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    n_frames = max(1, int(round(duration * fps)))
    tmp_video = out_path.with_suffix(".tmp_v.mp4")

    proc = subprocess.Popen(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-qp",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(tmp_video),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            frame = raw_gen_fn(i, i / fps, duration)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except Exception:
        proc.kill()
        raise
    ret = proc.wait()
    if ret != 0:
        err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
        raise RuntimeError(f"Composite video encode failed for {out_path.name}: {err}")

    run_cmd([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(tmp_video),
        "-f", "lavfi", "-t", f"{duration:.4f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_path),
    ])
    tmp_video.unlink(missing_ok=True)
    return out_path


def _render_card_sequence(
    out_path: Path,
    bg_path: Path,
    cards_spec: list[dict[str, Any]],
    footer_title: str,
    accent: tuple[int, int, int, int],
    width: int,
    height: int,
    fps: int,
    duration: float,
    snow_bg: bool = False,
) -> Path:
    """Animate rotating archival/Polaroid cards over a LANCZOS-scaled blurred ambient background."""
    scale = min(width, height) / 1080.0
    with Image.open(bg_path) as raw_bg:
        bg_base = ImageOps.exif_transpose(raw_bg).convert("RGB")
    bg_fitted = ImageOps.fit(bg_base, (int(width * 1.12), int(height * 1.12)), Image.Resampling.LANCZOS)
    bg_fitted = bg_fitted.filter(ImageFilter.GaussianBlur(radius=max(20, int(38 * scale))))
    bg_fitted = ImageEnhance.Brightness(bg_fitted).enhance(0.40).convert("RGBA")

    prepared_cards = []
    for cs in cards_spec:
        card_rgba = _make_archival_card(
            cs["src"],
            int(cs["w"] * scale),
            int(cs["h"] * scale),
            scale=scale,
            preserve_exact=bool(cs.get("preserve_exact", False)),
            brightness_mult=cs.get("brightness", 1.0),
            contrast_mult=cs.get("contrast", 1.0),
            caption=cs.get("caption", ""),
        )
        prepared_cards.append((card_rgba, cs))

    rng = np.random.default_rng(77)
    snow_particles = [
        (float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.08, 0.22)), float(rng.uniform(0.0, 6.28)), int(rng.integers(2, 6)))
        for _ in range(36)
    ] if snow_bg else []

    t_font = load_font("display", max(40, int(68 * scale)))
    tmp_probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    ft_bb = tmp_probe.textbbox((0, 0), footer_title, font=t_font)
    ft_w = ft_bb[2] - ft_bb[0]

    def make_frame(_idx: int, t: float, dur: float) -> Image.Image:
        zoom = 1.0 + 0.06 * (t / dur)
        cw = int(width / zoom)
        ch = int(height / zoom)
        ox = (bg_fitted.width - cw) // 2
        oy = (bg_fitted.height - ch) // 2
        # High-quality LANCZOS interpolation for background Ken Burns resize
        frame = bg_fitted.crop((ox, oy, ox + cw, oy + ch)).resize((width, height), Image.Resampling.LANCZOS)

        if snow_particles:
            frame = _draw_bg_snow(frame, t, width, height, scale, snow_particles)

        for card_rgba, cs in prepared_cards:
            drop_t = t - cs["appear_at"]
            if drop_t <= 0:
                continue
            p = _ease_out_back(drop_t / 0.52, s=1.15)
            cx = int((cs["from_x"] + (cs["to_x"] - cs["from_x"]) * p) * scale)
            cy = int((cs["from_y"] + (cs["to_y"] - cs["from_y"]) * p) * scale)
            angle = cs["from_angle"] + (cs["to_angle"] - cs["from_angle"]) * _ease_out_cubic(drop_t / 0.52)
            rotated = card_rgba.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
            _paste_alpha_cropped(frame, rotated, cx - rotated.width // 2, cy - rotated.height // 2)

        lp = _ease_out_cubic((t - 0.70) / 0.42)
        if lp > 0.01:
            dy = int((1.0 - lp) * 32 * scale)
            frame = _draw_shadow_rgba(
                frame,
                ((width - ft_w) // 2, int(1665 * scale) + dy),
                footer_title,
                t_font,
                (255, 255, 255, int(250 * lp)),
                shadow_alpha=int(180 * lp),
                blur_r=max(4, int(8 * scale)),
            )
            bar_w = int(120 * scale * lp)
            bl_w = max(8, bar_w * 2)
            bl_h = max(6, int(8 * scale))
            bl = Image.new("RGBA", (bl_w, bl_h), (0, 0, 0, 0))
            ImageDraw.Draw(bl).rounded_rectangle(
                [0, 0, bl_w, bl_h],
                radius=bl_h // 2,
                fill=(accent[0], accent[1], accent[2], int(255 * lp)),
            )
            _paste_alpha_cropped(frame, bl, width // 2 - bar_w, int(1642 * scale))
        return frame

    return _encode_lossless_mp4(make_frame, out_path, width, height, fps, duration)


def build_person_polaroids(width: int, height: int, fps: int, duration: float = 4.80) -> Path:
    """Build protected full-frame rotating archival cards for the 3 person photos (no crop, no color edits)."""
    out = CACHE_DIR / "composites" / "comp_person_polaroids.mp4"
    return _render_card_sequence(
        out_path=out,
        bg_path=RAW_MEDIA_DIR / "20261219_142400.mp4" if False else RAW_MEDIA_DIR / "20261219_135324.jpg",
        cards_spec=[
            {
                "src": RAW_MEDIA_DIR / "20261219_152534.jpg",
                "w": 560,
                "h": 720,
                "appear_at": 0.04,
                "from_x": -380,
                "to_x": 360,
                "from_y": 540,
                "to_y": 560,
                "from_angle": -14.0,
                "to_angle": 4.2,
                "preserve_exact": True,
                "caption": "15:25  •  BASE CAMP",
            },
            {
                "src": RAW_MEDIA_DIR / "20261220_083032.jpg",
                "w": 560,
                "h": 720,
                "appear_at": 1.10,
                "from_x": 1460,
                "to_x": 730,
                "from_y": 640,
                "to_y": 690,
                "from_angle": 14.0,
                "to_angle": -3.8,
                "preserve_exact": True,
                "caption": "08:30  •  SNOW VALLEY",
            },
            {
                "src": RAW_MEDIA_DIR / "20261220_090534.jpg",
                "w": 580,
                "h": 740,
                "appear_at": 2.15,
                "from_x": 540,
                "to_x": 540,
                "from_y": 2300,
                "to_y": 1190,
                "from_angle": -10.0,
                "to_angle": 2.4,
                "preserve_exact": True,
                "caption": "09:05  •  SUMMIT RIDGE",
            },
        ],
        footer_title="ON THE TRAIL",
        accent=(255, 206, 110, 255),
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        snow_bg=True,
    )


def build_waterfall_diptych(width: int, height: int, fps: int, duration: float = 3.20) -> Path:
    """Build target-resolution animated split-screen waterfall diptych (comp_waterfall_diptych.mp4)."""
    out = CACHE_DIR / "composites" / "comp_waterfall_diptych.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    scale = min(width, height) / 1080.0
    panel_w = int(948 * scale)
    panel_h = int(760 * scale)
    panel_w += panel_w % 2
    panel_h += panel_h % 2
    x0 = (width - panel_w) // 2
    top_y = int(170 * scale)
    bot_y = int(1010 * scale)

    def prep(img_path: Path, bright: float) -> Image.Image:
        with Image.open(img_path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        im = ImageEnhance.Brightness(im).enhance(bright)
        im = ImageEnhance.Contrast(im).enhance(1.08)
        return ImageOps.fit(im, (panel_w * 2, panel_h * 2), Image.Resampling.LANCZOS)

    img_top = prep(RAW_MEDIA_DIR / "20261219_142846.jpg", 1.22)
    img_bot = prep(RAW_MEDIA_DIR / "20261219_142937.jpg", 1.18)

    # Create mask frame with rounded cutouts
    frame_overlay = Image.new("RGBA", (width, height), (12, 16, 22, 244))
    mask_cut = Image.new("L", (width, height), 255)
    m_draw = ImageDraw.Draw(mask_cut)
    boxes = [(x0, top_y, x0 + panel_w, top_y + panel_h), (x0, bot_y, x0 + panel_w, bot_y + panel_h)]
    rad = max(16, int(24 * scale))
    for bx0, by0, bx1, by1 in boxes:
        m_draw.rounded_rectangle([bx0, by0, bx1, by1], radius=rad, fill=0)
    frame_overlay.putalpha(mask_cut)

    border_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    b_draw = ImageDraw.Draw(border_layer)
    for bx0, by0, bx1, by1 in boxes:
        b_draw.rounded_rectangle([bx0, by0, bx1, by1], radius=rad, outline=(255, 255, 255, 70), width=max(2, int(2 * scale)))
    lbl = "14:28  •  MOUNTAIN CASCADE  •  PINE GORGE"
    font = load_font("mono", max(14, int(22 * scale)))
    bb = b_draw.textbbox((0, 0), lbl, font=font)
    cy = (boxes[0][3] + boxes[1][1]) // 2
    b_draw.text(((width - (bb[2] - bb[0])) // 2, cy - (bb[3] - bb[1]) // 2 - bb[1]), lbl, font=font, fill=(140, 224, 255, 245))
    mask_png = CACHE_DIR / "composites" / f"_diptych_mask_{width}x{height}.png"
    Image.alpha_composite(frame_overlay, border_layer).save(mask_png, format="PNG")

    top_png = CACHE_DIR / "composites" / f"_wtop_{width}x{height}.png"
    bot_png = CACHE_DIR / "composites" / f"_wbot_{width}x{height}.png"
    img_top.save(top_png, format="PNG")
    img_bot.save(bot_png, format="PNG")

    n_frames = max(1, int(round(duration * fps)))
    denom = max(1, n_frames - 1)
    ffmpeg = find_ffmpeg()
    filter_graph = (
        f"[0:v]zoompan=z='1+0.14*on/{denom}':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*0.35':d={n_frames}:s={panel_w}x{panel_h}:fps={fps}[top];"
        f"[1:v]zoompan=z='1.14-0.14*on/{denom}':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*0.65':d={n_frames}:s={panel_w}x{panel_h}:fps={fps}[bot];"
        f"color=c=#0D1218:s={width}x{height}:r={fps}:d={duration:.4f}[bg];"
        f"[bg][top]overlay={x0}:{top_y}:shortest=1[c1];"
        f"[c1][bot]overlay={x0}:{bot_y}:shortest=1[c2];"
        f"[c2][2:v]overlay=0:0:shortest=1,format=yuv420p[vout]"
    )
    run_cmd([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-loop", "1", "-i", str(top_png),
        "-loop", "1", "-i", str(bot_png),
        "-loop", "1", "-t", f"{duration:.4f}", "-i", str(mask_png),
        "-f", "lavfi", "-t", f"{duration:.4f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-filter_complex", filter_graph,
        "-map", "[vout]", "-map", "3:a", "-t", f"{duration:.4f}",
        "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-c:a", "aac", "-b:a", "192k", str(out),
    ])
    return out


def build_night_camp(width: int, height: int, fps: int, duration: float = 4.20) -> Path:
    """Build target-resolution animated night-camp Polaroid sequence (comp_night_camp.mp4)."""
    out = CACHE_DIR / "composites" / "comp_night_camp.mp4"
    return _render_card_sequence(
        out_path=out,
        bg_path=RAW_MEDIA_DIR / "20261219_211238.jpg",
        cards_spec=[
            {
                "src": RAW_MEDIA_DIR / "20261219_211238.jpg",
                "w": 680,
                "h": 700,
                "appear_at": 0.05,
                "from_x": -520,
                "to_x": 495,
                "from_y": 540,
                "to_y": 590,
                "from_angle": -15.0,
                "to_angle": 4.8,
                "brightness": 1.32,
                "contrast": 1.10,
                "caption": "21:12  •  SNOW THALI",
            },
            {
                "src": RAW_MEDIA_DIR / "20261219_214654.jpg",
                "w": 680,
                "h": 700,
                "appear_at": 0.85,
                "from_x": 1600,
                "to_x": 585,
                "from_y": 1220,
                "to_y": 1165,
                "from_angle": 14.0,
                "to_angle": -4.2,
                "brightness": 2.30,
                "contrast": 1.12,
                "caption": "21:46  •  BUKHARI HEAT",
            },
        ],
        footer_title="NIGHT CAMP LIFE",
        accent=(255, 168, 88, 255),
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        snow_bg=False,
    )


def validate_generated_composites(paths: list[Path], expected_w: int, expected_h: int) -> None:
    """Validate that every composite exists, is non-empty, and matches target dimensions."""
    for p in paths:
        if not p.is_file() or p.stat().st_size < 1024:
            raise RuntimeError(f"Generated composite missing or empty: {p}")
        info = ffprobe_json(p)
        vs = next((s for s in info.get("streams") or [] if s.get("codec_type") == "video"), None)
        if not vs:
            raise RuntimeError(f"Composite has no video stream: {p}")
        vw, vh = int(vs.get("width", 0)), int(vs.get("height", 0))
        if (vw, vh) != (expected_w, expected_h):
            raise RuntimeError(f"Composite {p.name} has {vw}x{vh}, expected {expected_w}x{expected_h}")


def build_all_composites(quality: str = "1080p", fps: int = 60, force: bool = False) -> list[Path]:
    """Build and validate all three composite MP4s for the requested quality and FPS."""
    w, h = QUALITY_RESOLUTIONS[quality]
    comp_dir = CACHE_DIR / "composites"
    meta_file = comp_dir / "composites_meta.json"
    expected_paths = [
        comp_dir / "comp_person_polaroids.mp4",
        comp_dir / "comp_waterfall_diptych.mp4",
        comp_dir / "comp_night_camp.mp4",
    ]
    if not force and meta_file.is_file() and all(p.is_file() for p in expected_paths):
        try:
            import json
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.get("quality") == quality and meta.get("fps") == fps:
                validate_generated_composites(expected_paths, w, h)
                return expected_paths
        except Exception:
            pass

    p1 = build_person_polaroids(w, h, fps)
    p2 = build_waterfall_diptych(w, h, fps)
    p3 = build_night_camp(w, h, fps)
    validate_generated_composites([p1, p2, p3], w, h)
    save_json(meta_file, {"quality": quality, "fps": fps, "width": w, "height": h, "files": [str(p) for p in (p1, p2, p3)]})
    return [p1, p2, p3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 60fps resolution-aware composites.")
    parser.add_argument("--quality", choices=sorted(QUALITY_RESOLUTIONS), default="1080p")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    paths = build_all_composites(quality=args.quality, fps=args.fps, force=args.force)
    print(f"Built & validated ({args.quality} @ {args.fps}fps):", [str(p) for p in paths])


if __name__ == "__main__":
    main()
