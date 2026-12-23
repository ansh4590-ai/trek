"""Build bespoke 30fps animated Polaroid drop-in sequences from non-face scenic/story photos."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from common import CACHE_DIR, RAW_MEDIA_DIR, find_ffmpeg
from motion_overlays import _draw_shadow_rgba, _ease_out_back, _ease_out_cubic
from overlays import load_font


def _make_polaroid_card(
    img_path: Path,
    card_w: int,
    card_h: int,
    border: int = 24,
    bottom_pad: int = 62,
    brightness_mult: float = 1.0,
    contrast_mult: float = 1.0,
    caption: str = "",
) -> Image.Image:
    """Create a tilted-ready RGBA Polaroid card with soft drop shadow."""
    with Image.open(img_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    if abs(brightness_mult - 1.0) > 1e-3:
        im = ImageEnhance.Brightness(im).enhance(brightness_mult)
    if abs(contrast_mult - 1.0) > 1e-3:
        im = ImageEnhance.Contrast(im).enhance(contrast_mult)

    inner_w = card_w - border * 2
    inner_h = card_h - border - bottom_pad
    photo = ImageOps.fit(im, (inner_w, inner_h), Image.Resampling.LANCZOS)

    card = Image.new("RGBA", (card_w, card_h), (248, 247, 242, 255))
    card.paste(photo, (border, border))
    draw = ImageDraw.Draw(card)
    draw.rectangle([0, 0, card_w - 1, card_h - 1], outline=(220, 218, 212, 255), width=2)
    if caption:
        font = load_font("mono", 22)
        bb = draw.textbbox((0, 0), caption, font=font)
        tw = bb[2] - bb[0]
        draw.text(((card_w - tw) // 2, card_h - bottom_pad + 16), caption, font=font, fill=(38, 42, 48, 245))

    # Add transparent margin so rotation + soft shadow never clip
    pad = 48
    padded = Image.new("RGBA", (card_w + pad * 2, card_h + pad * 2), (0, 0, 0, 0))
    shadow = Image.new("RGBA", padded.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rectangle(
        [pad + 6, pad + 14, pad + card_w + 6, pad + card_h + 14],
        fill=(0, 0, 0, 145),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))
    padded.paste(card, (pad, pad))
    return Image.alpha_composite(shadow, padded)


def _render_polaroid_sequence(
    out_path: Path,
    bg_path: Path,
    cards_spec: list[dict[str, Any]],
    footer_title: str,
    accent: tuple[int, int, int, int],
    duration: float,
    fps: int = 30,
) -> Path:
    """Animate stacked Polaroids flying in with spring physics and shadow over blurred ambient bg."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1080, 1920

    # Prepare atmospheric dark blurred background canvas
    with Image.open(bg_path) as raw_bg:
        bg_base = ImageOps.exif_transpose(raw_bg).convert("RGB")
    bg_fitted = ImageOps.fit(bg_base, (int(w * 1.12), int(h * 1.12)), Image.Resampling.LANCZOS)
    bg_fitted = bg_fitted.filter(ImageFilter.GaussianBlur(radius=38))
    bg_fitted = ImageEnhance.Brightness(bg_fitted).enhance(0.42).convert("RGBA")

    prepared_cards = []
    for cs in cards_spec:
        card_rgba = _make_polaroid_card(
            cs["src"],
            cs["w"],
            cs["h"],
            brightness_mult=cs.get("brightness", 1.0),
            contrast_mult=cs.get("contrast", 1.0),
            caption=cs.get("caption", ""),
        )
        prepared_cards.append((card_rgba, cs))

    t_font = load_font("display", 68)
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
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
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
            t = i / fps
            # Slow breathing zoom on blurred background
            zoom = 1.0 + 0.06 * (t / duration)
            cw = int(w / zoom)
            ch = int(h / zoom)
            ox = (bg_fitted.width - cw) // 2
            oy = (bg_fitted.height - ch) // 2
            frame = bg_fitted.crop((ox, oy, ox + cw, oy + ch)).resize((w, h), Image.Resampling.BILINEAR)

            for card_rgba, cs in prepared_cards:
                drop_t = t - cs["appear_at"]
                if drop_t <= 0:
                    continue
                p = _ease_out_back(drop_t / 0.55, s=1.15)
                cx = int(cs["from_x"] + (cs["to_x"] - cs["from_x"]) * p)
                cy = int(cs["from_y"] + (cs["to_y"] - cs["from_y"]) * p)
                angle = cs["from_angle"] + (cs["to_angle"] - cs["from_angle"]) * _ease_out_cubic(drop_t / 0.55)
                rotated = card_rgba.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

                # Paste centered at (cx, cy)
                px = cx - rotated.width // 2
                py = cy - rotated.height // 2
                layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                layer.paste(rotated, (px, py))
                frame = Image.alpha_composite(frame, layer)

            # Footer kinetic stamp
            lp = _ease_out_cubic((t - 0.85) / 0.45)
            if lp > 0.01:
                tmp_d = ImageDraw.Draw(frame)
                bb = tmp_d.textbbox((0, 0), footer_title, font=t_font)
                tw = bb[2] - bb[0]
                dy = int((1.0 - lp) * 35)
                frame = _draw_shadow_rgba(
                    frame,
                    ((w - tw) // 2, 1650 + dy),
                    footer_title,
                    t_font,
                    (255, 255, 255, int(250 * lp)),
                    shadow_alpha=int(180 * lp),
                    blur_r=8,
                )
                bar_w = int(120 * lp)
                bl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                ImageDraw.Draw(bl).rounded_rectangle(
                    [w // 2 - bar_w, 1630, w // 2 + bar_w, 1636],
                    radius=3,
                    fill=(accent[0], accent[1], accent[2], int(255 * lp)),
                )
                frame = Image.alpha_composite(frame, bl)

            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except Exception:
        proc.kill()
        raise
    ret = proc.wait()
    if ret != 0:
        err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
        raise RuntimeError(f"Polaroid sequence render failed: {err}")

    # Mux clean silent 48kHz audio stream to match engine segment format
    from common import run_cmd
    run_cmd([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(tmp_video),
        "-f", "lavfi", "-t", f"{duration:.4f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_path),
    ])
    tmp_video.unlink(missing_ok=True)
    return out_path


def build_gorge_polaroids(duration: float = 3.24) -> Path:
    """Build animated stacked Polaroid drop-in for the pine gorge waterfalls."""
    return _render_polaroid_sequence(
        out_path=CACHE_DIR / "composites" / "comp_gorge_polaroids.mp4",
        bg_path=RAW_MEDIA_DIR / "20261219_142846.jpg",
        cards_spec=[
            {
                "src": RAW_MEDIA_DIR / "20261219_142846.jpg",
                "w": 660,
                "h": 720,
                "appear_at": 0.05,
                "from_x": 540,
                "to_x": 505,
                "from_y": -500,
                "to_y": 580,
                "from_angle": -14.0,
                "to_angle": 5.5,
                "brightness": 1.24,
                "contrast": 1.08,
                "caption": "14:28  •  UPPER GORGE",
            },
            {
                "src": RAW_MEDIA_DIR / "20261219_142937.jpg",
                "w": 660,
                "h": 720,
                "appear_at": 0.72,
                "from_x": 620,
                "to_x": 575,
                "from_y": 2350,
                "to_y": 1160,
                "from_angle": 12.0,
                "to_angle": -4.5,
                "brightness": 1.20,
                "contrast": 1.08,
                "caption": "14:29  •  ICY RAPIDS",
            },
        ],
        footer_title="CASCADE BREAK",
        accent=(120, 224, 255, 255),
        duration=duration,
    )


def build_night_polaroids(duration: float = 4.20) -> Path:
    """Build animated stacked Polaroid drop-in for Day 1 night snow dinner & bukhari warmth."""
    return _render_polaroid_sequence(
        out_path=CACHE_DIR / "composites" / "comp_night_polaroids.mp4",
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
        duration=duration,
    )


if __name__ == "__main__":
    p1 = build_gorge_polaroids()
    p2 = build_night_polaroids()
    print("Built animated polaroid sequences:", p1, p2)
