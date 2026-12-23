"""Generate crisp transparent RGBA title, badge, chapter, and telemetry overlays with Pillow."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from common import CACHE_DIR, stable_hash

# Safe-area layout ratios for 9:16 Instagram Reels (clears top notch, bottom captions, right icons & bottom-right PiP)
SAFE_AREA = {
    "left": 0.065,
    "right": 0.84,
    "top": 0.065,
    "bottom": 0.78,
}

WIN_FONTS_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

FONT_CANDIDATES = {
    "bold": [
        WIN_FONTS_DIR / "bahnschrift.ttf",
        WIN_FONTS_DIR / "segoeuib.ttf",
        WIN_FONTS_DIR / "arialbd.ttf",
    ],
    "semibold": [
        WIN_FONTS_DIR / "seguisb.ttf",
        WIN_FONTS_DIR / "bahnschrift.ttf",
        WIN_FONTS_DIR / "arialbd.ttf",
    ],
    "regular": [
        WIN_FONTS_DIR / "segoeui.ttf",
        WIN_FONTS_DIR / "arial.ttf",
    ],
    "serif_bold": [
        WIN_FONTS_DIR / "georgiab.ttf",
        WIN_FONTS_DIR / "timesbd.ttf",
    ],
    "serif_italic": [
        WIN_FONTS_DIR / "georgiai.ttf",
        WIN_FONTS_DIR / "timesi.ttf",
    ],
    "mono": [
        WIN_FONTS_DIR / "JetBrainsMonoNerdFont-Bold.ttf",
        WIN_FONTS_DIR / "consolab.ttf",
    ],
    "display": [
        WIN_FONTS_DIR / "impact.ttf",
        WIN_FONTS_DIR / "bahnschrift.ttf",
        WIN_FONTS_DIR / "segoeuib.ttf",
    ],
}


def load_font(weight: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load an installed Windows font matching the requested weight."""
    for path in FONT_CANDIDATES.get(weight, FONT_CANDIDATES["bold"]):
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    """Word-wrap text to fit inside max_width pixels."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _draw_shadow_text(
    base: Image.Image,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    shadow_alpha: int = 175,
    blur_radius: int = 6,
) -> Image.Image:
    """Composite text with a soft drop shadow onto an RGBA canvas."""
    shadow_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow_layer)
    s_draw.text((xy[0] + 2, xy[1] + 4), text, font=font, fill=(0, 0, 0, shadow_alpha))
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    text_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    t_draw = ImageDraw.Draw(text_layer)
    t_draw.text(xy, text, font=font, fill=fill)

    combined = Image.alpha_composite(base, shadow_layer)
    return Image.alpha_composite(combined, text_layer)


def _draw_tracked_text(
    base: Image.Image,
    center_x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    tracking: int = 6,
) -> Image.Image:
    """Draw centered uppercase tracked text with clean spacing and drop shadow."""
    tmp = ImageDraw.Draw(base)
    widths = [tmp.textbbox((0, 0), ch, font=font)[2] for ch in text]
    total_w = sum(widths) + tracking * max(0, len(text) - 1)
    x = center_x - total_w // 2
    cur = base
    for ch, cw in zip(text, widths):
        cur = _draw_shadow_text(cur, (x, y), ch, font, fill, shadow_alpha=150, blur_radius=4)
        x += cw + tracking
    return cur


def render_overlay_png(spec: dict[str, Any], width: int, height: int) -> Path:
    """Render an overlay spec into a cached transparent RGBA PNG matching target size."""
    style = spec.get("style", "lower_third")
    text = str(spec.get("text", "")).strip()
    subtitle = str(spec.get("subtitle", "")).strip()
    kicker = str(spec.get("kicker", "")).strip()
    accent = tuple(spec.get("accent_rgba", [255, 198, 92, 255]))
    cache_key = stable_hash(
        {
            "style": style,
            "text": text,
            "subtitle": subtitle,
            "kicker": kicker,
            "accent": accent,
            "w": width,
            "h": height,
        }
    )
    out_path = CACHE_DIR / "overlays" / f"{style}_{cache_key}.png"
    if out_path.is_file():
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    scale = min(width, height) / 1080.0

    if style == "hero_title":
        # Subtle dark radial vignette band around upper-center (avoids bottom-right face PiP)
        band = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        b_draw = ImageDraw.Draw(band)
        cy = int(height * 0.30)
        b_draw.ellipse(
            [int(width * -0.15), cy - int(height * 0.16), int(width * 1.15), cy + int(height * 0.18)],
            fill=(8, 12, 18, 130),
        )
        band = band.filter(ImageFilter.GaussianBlur(radius=int(65 * scale)))
        canvas = Image.alpha_composite(canvas, band)

        kicker_font = load_font("semibold", max(16, int(24 * scale)))
        title_font = load_font("bold", max(36, int(92 * scale)))
        sub_font = load_font("serif_italic", max(20, int(34 * scale)))

        if kicker:
            canvas = _draw_tracked_text(
                canvas, width // 2, cy - int(115 * scale), kicker.upper(), kicker_font, accent, tracking=int(6 * scale)
            )

        t_box = draw.textbbox((0, 0), text, font=title_font)
        tw = t_box[2] - t_box[0]
        canvas = _draw_shadow_text(
            canvas,
            ((width - tw) // 2, cy - int(65 * scale)),
            text,
            title_font,
            (255, 255, 255, 252),
            shadow_alpha=190,
            blur_radius=12,
        )

        # Thin editorial divider rule
        rule_y = cy + int(52 * scale)
        rule_half = int(110 * scale)
        r_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        ImageDraw.Draw(r_layer).line(
            [(width // 2 - rule_half, rule_y), (width // 2 + rule_half, rule_y)],
            fill=accent,
            width=max(2, int(3 * scale)),
        )
        canvas = Image.alpha_composite(canvas, r_layer)

        if subtitle:
            s_box = draw.textbbox((0, 0), subtitle, font=sub_font)
            sw = s_box[2] - s_box[0]
            canvas = _draw_shadow_text(
                canvas,
                ((width - sw) // 2, rule_y + int(18 * scale)),
                subtitle,
                sub_font,
                (240, 244, 248, 240),
                shadow_alpha=170,
                blur_radius=8,
            )

    elif style == "chapter_marker":
        # Top-left editorial chapter stamp (safe from IG right UI & bottom-right PiP faces)
        kicker_font = load_font("mono", max(14, int(22 * scale)))
        title_font = load_font("bold", max(26, int(52 * scale)))
        sub_font = load_font("regular", max(16, int(26 * scale)))

        x0 = int(width * 0.07)
        y0 = int(height * 0.13)
        bar_w = max(5, int(6 * scale))

        k_box = draw.textbbox((0, 0), kicker, font=kicker_font) if kicker else (0, 0, 0, 0)
        t_box = draw.textbbox((0, 0), text, font=title_font)
        s_box = draw.textbbox((0, 0), subtitle, font=sub_font) if subtitle else (0, 0, 0, 0)

        content_w = max(k_box[2] - k_box[0], t_box[2] - t_box[0], s_box[2] - s_box[0])
        pad_x = int(24 * scale)
        pad_y = int(18 * scale)
        gap = int(10 * scale)
        total_h = (
            ((k_box[3] - k_box[1]) + gap if kicker else 0)
            + (t_box[3] - t_box[1])
            + ((s_box[3] - s_box[1]) + gap if subtitle else 0)
        )
        box_w = min(int(width * 0.80), content_w + pad_x * 2 + bar_w + int(16 * scale))
        box_h = total_h + pad_y * 2

        card = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        c_draw = ImageDraw.Draw(card)
        c_draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=int(16 * scale),
            fill=(10, 14, 22, 165),
            outline=(255, 255, 255, 45),
            width=max(1, int(1.5 * scale)),
        )
        c_draw.rounded_rectangle(
            [x0 + int(14 * scale), y0 + int(14 * scale), x0 + int(14 * scale) + bar_w, y0 + box_h - int(14 * scale)],
            radius=bar_w // 2,
            fill=accent,
        )
        canvas = Image.alpha_composite(canvas, card)

        tx = x0 + int(14 * scale) + bar_w + int(16 * scale)
        cy = y0 + pad_y
        if kicker:
            canvas = _draw_shadow_text(canvas, (tx, cy - k_box[1]), kicker, kicker_font, accent, blur_radius=4)
            cy += (k_box[3] - k_box[1]) + gap
        canvas = _draw_shadow_text(canvas, (tx, cy - t_box[1]), text, title_font, (255, 255, 255, 250), blur_radius=5)
        cy += (t_box[3] - t_box[1]) + gap
        if subtitle:
            canvas = _draw_shadow_text(canvas, (tx, cy - s_box[1]), subtitle, sub_font, (215, 224, 236, 235), blur_radius=4)

    elif style == "telemetry_pill":
        # Sleek top-left location/time pill (clear of bottom-right PiP & IG buttons)
        pill_font = load_font("mono", max(14, int(23 * scale)))
        bbox = draw.textbbox((0, 0), text, font=pill_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x = int(22 * scale)
        pad_y = int(12 * scale)
        dot_r = max(4, int(6 * scale))
        box_w = tw + pad_x * 2 + dot_r * 2 + int(12 * scale)
        box_h = th + pad_y * 2
        x0 = int(width * 0.07)
        y0 = int(height * 0.09)

        pill = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        p_draw = ImageDraw.Draw(pill)
        p_draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=box_h // 2,
            fill=(10, 14, 22, 168),
            outline=(255, 255, 255, 55),
            width=max(1, int(1.5 * scale)),
        )
        dot_cx = x0 + pad_x + dot_r
        dot_cy = y0 + box_h // 2
        p_draw.ellipse([dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r], fill=accent)
        canvas = Image.alpha_composite(canvas, pill)
        canvas = _draw_shadow_text(
            canvas,
            (dot_cx + dot_r + int(12 * scale), y0 + pad_y - bbox[1]),
            text,
            pill_font,
            (250, 252, 255, 245),
            blur_radius=3,
        )

    elif style == "outro_card":
        # Centered editorial closing memory card
        band = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        b_draw = ImageDraw.Draw(band)
        cy = int(height * 0.45)
        b_draw.rectangle([0, cy - int(190 * scale), width, cy + int(200 * scale)], fill=(8, 11, 16, 150))
        band = band.filter(ImageFilter.GaussianBlur(radius=int(45 * scale)))
        canvas = Image.alpha_composite(canvas, band)

        kicker_font = load_font("mono", max(16, int(24 * scale)))
        title_font = load_font("bold", max(32, int(74 * scale)))
        sub_font = load_font("serif_italic", max(18, int(32 * scale)))

        if kicker:
            canvas = _draw_tracked_text(canvas, width // 2, cy - int(115 * scale), kicker.upper(), kicker_font, accent, tracking=int(5 * scale))
        t_box = draw.textbbox((0, 0), text, font=title_font)
        tw = t_box[2] - t_box[0]
        canvas = _draw_shadow_text(canvas, ((width - tw) // 2, cy - int(55 * scale)), text, title_font, (255, 255, 255, 250), blur_radius=10)
        if subtitle:
            s_box = draw.textbbox((0, 0), subtitle, font=sub_font)
            sw = s_box[2] - s_box[0]
            canvas = _draw_shadow_text(canvas, ((width - sw) // 2, cy + int(48 * scale)), subtitle, sub_font, (225, 232, 242, 240), blur_radius=6)

    elif style == "center_title":
        title_font = load_font("bold", max(28, int(84 * scale)))
        sub_font = load_font("semibold", max(18, int(36 * scale)))
        max_w = int(width * 0.82)
        lines = _wrap_lines(draw, text, title_font, max_w)
        line_h = int(96 * scale)
        total_h = len(lines) * line_h + (int(56 * scale) if subtitle else 0)
        y = (height - total_h) // 2

        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=title_font)
            tw = bbox[2] - bbox[0]
            x = (width - tw) // 2
            canvas = _draw_shadow_text(
                canvas, (x, y), line, title_font, (255, 255, 255, 250), blur_radius=10
            )
            y += line_h

        if subtitle:
            y += int(14 * scale)
            bbox = draw.textbbox((0, 0), subtitle, font=sub_font)
            sw = bbox[2] - bbox[0]
            x = (width - sw) // 2
            canvas = _draw_shadow_text(
                canvas, (x, y), subtitle, sub_font, accent, blur_radius=6
            )

    elif style == "top_badge":
        badge_font = load_font("semibold", max(16, int(28 * scale)))
        bbox = draw.textbbox((0, 0), text, font=badge_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x = int(28 * scale)
        pad_y = int(14 * scale)
        box_w = tw + pad_x * 2
        box_h = th + pad_y * 2
        x0 = (width - box_w) // 2
        y0 = int(height * 0.08)

        pill = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        p_draw = ImageDraw.Draw(pill)
        p_draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=box_h // 2,
            fill=(15, 20, 28, 175),
            outline=accent,
            width=max(2, int(2 * scale)),
        )
        canvas = Image.alpha_composite(canvas, pill)
        t_draw = ImageDraw.Draw(canvas)
        t_draw.text((x0 + pad_x, y0 + pad_y - bbox[1] // 2), text, font=badge_font, fill=(255, 255, 255, 245))

    elif style == "caption":
        cap_font = load_font("bold", max(20, int(40 * scale)))
        max_w = int(width * 0.84)
        lines = _wrap_lines(draw, text, cap_font, max_w)
        line_h = int(50 * scale)
        pad_x = int(24 * scale)
        pad_y = int(14 * scale)
        max_line_w = max((draw.textbbox((0, 0), ln, font=cap_font)[2] for ln in lines), default=100)
        box_w = max_line_w + pad_x * 2
        box_h = len(lines) * line_h + pad_y * 2
        x0 = (width - box_w) // 2
        y0 = int(height * 0.78) - box_h // 2

        box = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        b_draw = ImageDraw.Draw(box)
        b_draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=int(16 * scale),
            fill=(12, 14, 18, 175),
        )
        canvas = Image.alpha_composite(canvas, box)
        y = y0 + pad_y
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=cap_font)
            lw = bbox[2] - bbox[0]
            lx = (width - lw) // 2
            canvas = _draw_shadow_text(
                canvas, (lx, y), line, cap_font, (255, 255, 255, 250), blur_radius=4
            )
            y += line_h

    else:  # lower_third
        title_font = load_font("bold", max(20, int(42 * scale)))
        sub_font = load_font("regular", max(14, int(26 * scale)))
        margin_x = int(width * 0.06)
        bottom_y = int(height * 0.84)
        t_box = draw.textbbox((0, 0), text, font=title_font)
        s_box = draw.textbbox((0, 0), subtitle, font=sub_font) if subtitle else (0, 0, 0, 0)
        content_w = max(t_box[2] - t_box[0], s_box[2] - s_box[0])
        pad_x = int(24 * scale)
        pad_y = int(16 * scale)
        bar_w = max(4, int(6 * scale))
        box_h = (t_box[3] - t_box[1]) + ((s_box[3] - s_box[1]) + int(12 * scale) if subtitle else 0) + pad_y * 2
        box_w = content_w + pad_x * 2 + bar_w + int(14 * scale)
        y0 = bottom_y - box_h

        card = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        c_draw = ImageDraw.Draw(card)
        c_draw.rounded_rectangle(
            [margin_x, y0, margin_x + box_w, y0 + box_h],
            radius=int(12 * scale),
            fill=(14, 18, 24, 185),
        )
        c_draw.rounded_rectangle(
            [margin_x + int(12 * scale), y0 + int(12 * scale), margin_x + int(12 * scale) + bar_w, y0 + box_h - int(12 * scale)],
            radius=bar_w // 2,
            fill=accent,
        )
        canvas = Image.alpha_composite(canvas, card)
        text_x = margin_x + int(12 * scale) + bar_w + int(14 * scale)
        text_y = y0 + pad_y - t_box[1]
        canvas = _draw_shadow_text(
            canvas, (text_x, text_y), text, title_font, (255, 255, 255, 250), blur_radius=4
        )
        if subtitle:
            sub_y = text_y + (t_box[3] - t_box[1]) + int(12 * scale)
            canvas = _draw_shadow_text(
                canvas, (text_x, sub_y), subtitle, sub_font, (220, 226, 235, 235), blur_radius=3
            )

    canvas.save(out_path, format="PNG")
    return out_path
