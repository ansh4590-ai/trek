"""60fps resolution-aware kinetic motion-graphics overlay generator (lossless RGBA MOV via qtrle)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from common import CACHE_DIR, find_ffmpeg, stable_hash
from overlays import SAFE_AREA, load_font


def _ease_out_cubic(p: float) -> float:
    p = max(0.0, min(1.0, p))
    return 1.0 - (1.0 - p) ** 3


def _ease_out_back(p: float, s: float = 1.35) -> float:
    p = max(0.0, min(1.0, p)) - 1.0
    return 1.0 + p * p * ((s + 1.0) * p + s)


def _ease_in_out(p: float) -> float:
    p = max(0.0, min(1.0, p))
    return p * p * (3.0 - 2.0 * p)


def _draw_shadow_rgba(
    canvas: Image.Image,
    xy: tuple[int, int],
    text: str,
    font: Any,
    fill: tuple[int, int, int, int],
    shadow_alpha: int = 165,
    blur_r: int = 6,
) -> Image.Image:
    """Composite anti-aliased text with soft drop shadow onto RGBA canvas."""
    sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((xy[0] + 2, xy[1] + 4), text, font=font, fill=(0, 0, 0, shadow_alpha))
    if blur_r > 0:
        sh = sh.filter(ImageFilter.GaussianBlur(radius=blur_r))
    fg = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(fg).text(xy, text, font=font, fill=fill)
    out = Image.alpha_composite(canvas, sh)
    return Image.alpha_composite(out, fg)


def _overlay_box(style: str, width: int, height: int) -> tuple[int, int, int, int]:
    """Return minimal even-dimensioned (x, y, box_w, box_h) canvas region for fast 4K/60fps rendering."""
    scale = min(width, height) / 1080.0
    if style == "elevation_hud":
        bh = int(170 * scale)
        bh += bh % 2
        return 0, int(height * 0.048), width, bh
    if style == "kinetic_chapter":
        bw = min(width, int(920 * scale))
        bh = int(340 * scale)
        bw += bw % 2
        bh += bh % 2
        return int(width * SAFE_AREA["left"]) - int(16 * scale), int(height * 0.145), bw, bh
    if style == "kinetic_pill":
        bw = min(width, int(780 * scale))
        bh = int(130 * scale)
        bw += bw % 2
        bh += bh % 2
        return int(width * SAFE_AREA["left"]) - int(12 * scale), int(height * 0.138), bw, bh
    if style == "chalo_caption":
        bw = min(width, int(760 * scale))
        bh = int(240 * scale)
        bw += bw % 2
        bh += bh % 2
        return (width - bw) // 2, int(height * 0.24), bw, bh
    return 0, 0, width, height


def _render_kinetic_hero_frame(spec: dict[str, Any], w: int, h: int, t: float, dur: float) -> Image.Image:
    """Render one frame of kinetic opening hero title (letter reveal + bar wipe + mask exit)."""
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    scale = min(w, h) / 1080.0

    kicker = str(spec.get("kicker", "")).upper()
    text = str(spec.get("text", "")).upper()
    subtitle = str(spec.get("subtitle", "")).upper()
    accent = tuple(spec.get("accent_rgba", [255, 112, 67, 255]))

    exit_start = max(0.45, dur - 0.32)
    exit_p = _ease_in_out((t - exit_start) / 0.32) if t > exit_start else 0.0
    global_alpha = 1.0 - exit_p
    exit_dy = int(-38 * scale * exit_p)

    cy = int(h * 0.36) + exit_dy
    band = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(band).ellipse(
        [int(-0.15 * w), cy - int(0.18 * h), int(1.15 * w), cy + int(0.18 * h)],
        fill=(6, 10, 16, int(130 * global_alpha * _ease_out_cubic(min(1.0, t / 0.28)))),
    )
    band = band.filter(ImageFilter.GaussianBlur(radius=int(56 * scale)))
    canvas = Image.alpha_composite(canvas, band)

    k_font = load_font("semibold", max(18, int(28 * scale)))
    t_font = load_font("display", max(52, int(162 * scale)))
    s_font = load_font("mono", max(16, int(26 * scale)))
    tmp = ImageDraw.Draw(canvas)

    if kicker:
        kp = _ease_out_cubic(t / 0.40)
        tracking = int((2 + 8 * kp) * scale)
        ka = int(245 * kp * global_alpha)
        widths = [tmp.textbbox((0, 0), ch, font=k_font)[2] for ch in kicker]
        tot_w = sum(widths) + tracking * max(0, len(kicker) - 1)
        kx = w // 2 - tot_w // 2
        ky = cy - int((126 - 16 * (1.0 - kp)) * scale)
        for ch, cw in zip(kicker, widths):
            canvas = _draw_shadow_rgba(
                canvas, (kx, ky), ch, k_font, (245, 248, 255, ka), shadow_alpha=int(150 * kp * global_alpha), blur_r=4
            )
            kx += cw + tracking

    if text:
        letter_step = 0.03
        char_widths = []
        letter_track = int(6 * scale)
        for ch in text:
            bb = tmp.textbbox((0, 0), ch, font=t_font)
            char_widths.append(bb[2] - bb[0] + letter_track)
        total_tw = sum(char_widths) - letter_track
        base_x = (w - total_tw) // 2
        base_y = cy - int(72 * scale)
        mask_top = base_y - int(10 * scale)
        mask_bot = base_y + int(178 * scale)

        text_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        cur_x = base_x
        for idx, (ch, cw) in enumerate(zip(text, char_widths)):
            cp = _ease_out_cubic((t - (0.04 + idx * letter_step)) / 0.34)
            if cp > 0.01:
                dy = int((1.0 - cp) * 90 * scale)
                ca = int(255 * cp * global_alpha)
                text_layer = _draw_shadow_rgba(
                    text_layer,
                    (cur_x, base_y + dy),
                    ch,
                    t_font,
                    (255, 255, 255, ca),
                    shadow_alpha=int(180 * cp * global_alpha),
                    blur_r=10,
                )
            cur_x += cw

        alpha_arr = np.array(text_layer.split()[3])
        alpha_arr[: max(0, mask_top), :] = 0
        alpha_arr[min(h, mask_bot) :, :] = 0
        text_layer.putalpha(Image.fromarray(alpha_arr))
        canvas = Image.alpha_composite(canvas, text_layer)

    bp = _ease_out_cubic((t - 0.32) / 0.40)
    if bp > 0.01:
        bar_half = int(145 * scale * bp)
        bar_y = cy + int(112 * scale)
        bar_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(bar_layer).rounded_rectangle(
            [w // 2 - bar_half, bar_y, w // 2 + bar_half, bar_y + max(4, int(6 * scale))],
            radius=3,
            fill=(accent[0], accent[1], accent[2], int(255 * global_alpha)),
        )
        canvas = Image.alpha_composite(canvas, bar_layer)

    if subtitle:
        sp = _ease_out_cubic((t - 0.42) / 0.38)
        if sp > 0.01:
            sb = tmp.textbbox((0, 0), subtitle, font=s_font)
            sw = sb[2] - sb[0]
            sx = (w - sw) // 2
            sy = cy + int((134 + 24 * (1.0 - sp)) * scale)
            sa = int(242 * sp * global_alpha)
            canvas = _draw_shadow_rgba(
                canvas, (sx, sy), subtitle, s_font, (235, 242, 250, sa), shadow_alpha=int(150 * sp * global_alpha), blur_r=4
            )

    return canvas


def _render_kinetic_chapter_frame(spec: dict[str, Any], bw: int, bh: int, t: float, dur: float, scale: float) -> Image.Image:
    """Render one frame of animated chapter banner inside compact bounding box."""
    canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    kicker = str(spec.get("kicker", "")).upper()
    text = str(spec.get("text", "")).upper()
    subtitle = str(spec.get("subtitle", ""))
    accent = tuple(spec.get("accent_rgba", [255, 112, 67, 255]))

    x0 = int(16 * scale)
    y0 = int(14 * scale)

    exit_start = max(0.55, dur - 0.35)
    in_bar = _ease_out_cubic(t / 0.22)
    in_text = _ease_out_cubic((t - 0.08) / 0.38)
    out_p = _ease_in_out((t - exit_start) / 0.35) if t > exit_start else 0.0
    vis = max(0.0, 1.0 - out_p)

    k_font = load_font("mono", max(14, int(23 * scale)))
    t_font = load_font("display", max(42, int(92 * scale)))
    s_font = load_font("semibold", max(18, int(28 * scale)))
    tmp = ImageDraw.Draw(canvas)

    k_bb = tmp.textbbox((0, 0), kicker, font=k_font) if kicker else (0, 0, 0, 0)
    k_h = ((k_bb[3] - k_bb[1]) + int(12 * scale)) if kicker else 0
    t_bb = tmp.textbbox((0, 0), text, font=t_font)
    t_h = t_bb[3] - t_bb[1]
    s_bb = tmp.textbbox((0, 0), subtitle, font=s_font) if subtitle else (0, 0, 0, 0)
    s_h = (s_bb[3] - s_bb[1] + int(12 * scale)) if subtitle else 0
    total_h = k_h + t_h + s_h + int(28 * scale)

    bar_w = max(7, int(9 * scale))
    bar_h = int(total_h * in_bar * vis)
    if bar_h > 2:
        bar_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        bar_cy = y0 + total_h // 2
        ImageDraw.Draw(bar_layer).rounded_rectangle(
            [x0, bar_cy - bar_h // 2, x0 + bar_w, bar_cy + bar_h // 2],
            radius=bar_w // 2,
            fill=(accent[0], accent[1], accent[2], int(255 * vis)),
        )
        canvas = Image.alpha_composite(canvas, bar_layer)

    slide_prog = in_text * (1.0 - 0.9 * out_p)
    if slide_prog > 0.01:
        text_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        tx_target = x0 + bar_w + int(20 * scale)
        slide_offset = int((1.0 - slide_prog) * -320 * scale)
        tx = tx_target + slide_offset
        cy = y0 + int(10 * scale)
        ta = int(252 * slide_prog * vis)

        max_w = max(k_bb[2] - k_bb[0], t_bb[2] - t_bb[0], s_bb[2] - s_bb[0])
        bg = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        ImageDraw.Draw(bg).rounded_rectangle(
            [x0 + bar_w + int(8 * scale), y0 - int(4 * scale), min(bw - 4, x0 + bar_w + int(56 * scale) + int(max_w * slide_prog)), y0 + total_h + int(8 * scale)],
            radius=int(16 * scale),
            fill=(10, 14, 20, int(152 * slide_prog * vis)),
        )
        canvas = Image.alpha_composite(canvas, bg)

        if kicker:
            text_layer = _draw_shadow_rgba(text_layer, (tx, cy - k_bb[1]), kicker, k_font, (accent[0], accent[1], accent[2], ta), shadow_alpha=int(150 * vis), blur_r=4)
            cy += k_h
        text_layer = _draw_shadow_rgba(text_layer, (tx, cy - t_bb[1]), text, t_font, (255, 255, 255, ta), shadow_alpha=int(180 * vis), blur_r=7)
        cy += t_h + int(12 * scale)
        if subtitle:
            text_layer = _draw_shadow_rgba(text_layer, (tx, cy - s_bb[1]), subtitle, s_font, (226, 234, 244, int(235 * slide_prog * vis)), shadow_alpha=int(150 * vis), blur_r=4)

        alpha_arr = np.array(text_layer.split()[3])
        alpha_arr[:, : x0 + bar_w + int(6 * scale)] = 0
        text_layer.putalpha(Image.fromarray(alpha_arr))
        canvas = Image.alpha_composite(canvas, text_layer)

    return canvas


def _render_kinetic_pill_frame(spec: dict[str, Any], bw: int, bh: int, t: float, dur: float, scale: float) -> Image.Image:
    """Render one frame of an animated telemetry/location pill inside compact bounding box."""
    canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    text = str(spec.get("text", "")).upper()
    accent = tuple(spec.get("accent_rgba", [110, 232, 205, 255]))

    exit_start = max(0.45, dur - 0.25)
    in_p = _ease_out_cubic(t / 0.28)
    out_p = _ease_in_out((t - exit_start) / 0.25) if t > exit_start else 0.0
    vis = in_p * (1.0 - out_p)
    if vis <= 0.01:
        return canvas

    font = load_font("mono", max(14, int(22 * scale)))
    tmp = ImageDraw.Draw(canvas)
    bb = tmp.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x = int(20 * scale)
    pad_y = int(12 * scale)
    dot_r = max(4, int(6 * scale))
    full_w = min(bw - 16, tw + pad_x * 2 + dot_r * 2 + int(12 * scale))
    box_h = th + pad_y * 2
    x0 = int(12 * scale)
    y0 = int(10 * scale)

    cur_w = max(box_h, int(full_w * _ease_out_cubic(t / 0.32)))
    pill = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    p_draw = ImageDraw.Draw(pill)
    p_draw.rounded_rectangle(
        [x0, y0, x0 + cur_w, y0 + box_h],
        radius=box_h // 2,
        fill=(10, 14, 22, int(172 * vis)),
        outline=(255, 255, 255, int(65 * vis)),
        width=max(1, int(1.5 * scale)),
    )
    dot_pulse = 1.0 + 0.25 * float(np.sin(t * 7.5))
    dr = max(3, int(dot_r * dot_pulse))
    dcx, dcy = x0 + pad_x + dot_r, y0 + box_h // 2
    p_draw.ellipse([dcx - dr, dcy - dr, dcx + dr, dcy + dr], fill=(accent[0], accent[1], accent[2], int(255 * vis)))
    canvas = Image.alpha_composite(canvas, pill)

    text_p = _ease_out_cubic((t - 0.10) / 0.24) * (1.0 - out_p)
    if text_p > 0.01:
        canvas = _draw_shadow_rgba(
            canvas,
            (dcx + dot_r + int(12 * scale), y0 + pad_y - bb[1]),
            text,
            font,
            (250, 252, 255, int(245 * text_p)),
            shadow_alpha=int(140 * text_p),
            blur_r=3,
        )
    return canvas


def _render_elevation_hud_frame(spec: dict[str, Any], bw: int, bh: int, t: float, dur: float, scale: float) -> Image.Image:
    """Render continuous animated elevation counter & vector-style trek progress line."""
    canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    accent = tuple(spec.get("accent_rgba", [110, 232, 205, 255]))
    waypoints = spec.get("waypoints") or [
        [0.0, 2200, "BARSHAINI"],
        [15.0, 2550, "PINE FOREST"],
        [30.0, 2960, "KHEERGANGA CAMP"],
        [52.0, 2960, "SUMMIT RIDGE"],
        [62.0, 2200, "VALLEY RETURN"],
    ]

    in_p = _ease_out_cubic(t / 0.35)
    exit_start = max(0.8, dur - 0.35)
    out_p = _ease_in_out((t - exit_start) / 0.35) if t > exit_start else 0.0
    vis = in_p * (1.0 - out_p)
    if vis <= 0.01:
        return canvas

    # Interpolate altitude & active waypoint label
    alt_val = float(waypoints[0][1])
    active_lbl = str(waypoints[0][2])
    for i in range(len(waypoints) - 1):
        t0, a0, lbl0 = float(waypoints[i][0]), float(waypoints[i][1]), str(waypoints[i][2])
        t1, a1, lbl1 = float(waypoints[i + 1][0]), float(waypoints[i + 1][1]), str(waypoints[i + 1][2])
        if t <= t0:
            alt_val, active_lbl = a0, lbl0
            break
        if t0 < t <= t1 and t1 > t0:
            frac = _ease_in_out((t - t0) / (t1 - t0))
            alt_val = a0 + (a1 - a0) * frac
            active_lbl = lbl1 if frac > 0.45 else lbl0
            break
    else:
        alt_val = float(waypoints[-1][1])
        active_lbl = str(waypoints[-1][2])

    x0 = int(bw * SAFE_AREA["left"])
    x1 = int(bw * SAFE_AREA["right"])
    y_line = int(102 * scale)

    hud_font = load_font("mono", max(14, int(22 * scale)))
    sub_font = load_font("semibold", max(13, int(20 * scale)))
    alt_text = f"ELEV {int(round(alt_val)):,}M"
    stage_text = active_lbl.upper()

    # Sleek translucent HUD bar behind counter + progress track
    pill = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    pd = ImageDraw.Draw(pill)
    pd.rounded_rectangle(
        [x0 - int(14 * scale), int(14 * scale), x1 + int(14 * scale), int(124 * scale)],
        radius=int(18 * scale),
        fill=(10, 14, 22, int(138 * vis)),
        outline=(255, 255, 255, int(42 * vis)),
        width=max(1, int(1.5 * scale)),
    )

    # Progress track
    track_w = x1 - x0
    prog = max(0.0, min(1.0, t / max(0.1, dur)))
    fill_x = x0 + int(track_w * prog)
    pd.rounded_rectangle(
        [x0, y_line, x1, y_line + max(3, int(4 * scale))],
        radius=2,
        fill=(255, 255, 255, int(65 * vis)),
    )
    if fill_x > x0 + 2:
        pd.rounded_rectangle(
            [x0, y_line, fill_x, y_line + max(3, int(4 * scale))],
            radius=2,
            fill=(accent[0], accent[1], accent[2], int(240 * vis)),
        )

    # Waypoint ticks + glowing head dot
    for wp in waypoints:
        wt = float(wp[0])
        wx = x0 + int(track_w * max(0.0, min(1.0, wt / max(0.1, dur))))
        r_wp = max(3, int(4 * scale))
        col_wp = (accent[0], accent[1], accent[2], int(220 * vis)) if t >= wt else (210, 220, 230, int(120 * vis))
        pd.ellipse([wx - r_wp, y_line - r_wp + 2, wx + r_wp, y_line + r_wp + 2], fill=col_wp)

    r_head = max(5, int(7 * scale))
    pd.ellipse(
        [fill_x - r_head, y_line - r_head + 2, fill_x + r_head, y_line + r_head + 2],
        fill=(255, 255, 255, int(255 * vis)),
        outline=(accent[0], accent[1], accent[2], int(255 * vis)),
        width=max(2, int(2 * scale)),
    )
    canvas = Image.alpha_composite(canvas, pill)

    canvas = _draw_shadow_rgba(
        canvas, (x0, int(34 * scale)), alt_text, hud_font, (accent[0], accent[1], accent[2], int(250 * vis)), shadow_alpha=int(150 * vis), blur_r=3
    )
    sb = ImageDraw.Draw(canvas).textbbox((0, 0), stage_text, font=sub_font)
    canvas = _draw_shadow_rgba(
        canvas, (x1 - (sb[2] - sb[0]), int(36 * scale)), stage_text, sub_font, (240, 245, 252, int(240 * vis)), shadow_alpha=int(150 * vis), blur_r=3
    )
    return canvas


def _render_chalo_caption_frame(spec: dict[str, Any], bw: int, bh: int, t: float, dur: float, scale: float) -> Image.Image:
    """Render kinetic voice-led CHALO! caption safely clear of bottom-right PiP."""
    canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    text = str(spec.get("text", "CHALO!")).upper()
    subtitle = str(spec.get("subtitle", "")).upper()
    accent = tuple(spec.get("accent_rgba", [255, 198, 86, 255]))

    exit_start = max(0.45, dur - 0.25)
    pop_p = _ease_out_back(t / 0.28, s=1.55)
    out_p = _ease_in_out((t - exit_start) / 0.25) if t > exit_start else 0.0
    vis = max(0.0, min(1.0, pop_p)) * (1.0 - out_p)
    if vis <= 0.01:
        return canvas

    font_size = max(44, int(96 * scale * (0.78 + 0.22 * pop_p)))
    t_font = load_font("display", font_size)
    s_font = load_font("mono", max(14, int(22 * scale)))
    tmp = ImageDraw.Draw(canvas)
    tb = tmp.textbbox((0, 0), text, font=t_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = int(34 * scale), int(18 * scale)
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2 + (int(34 * scale) if subtitle else 0)
    x0 = (bw - box_w) // 2
    y0 = (bh - box_h) // 2

    pill = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    ImageDraw.Draw(pill).rounded_rectangle(
        [x0, y0, x0 + box_w, y0 + box_h],
        radius=int(24 * scale),
        fill=(12, 16, 24, int(175 * (1.0 - out_p))),
        outline=(accent[0], accent[1], accent[2], int(230 * (1.0 - out_p))),
        width=max(2, int(3 * scale)),
    )
    canvas = Image.alpha_composite(canvas, pill)
    canvas = _draw_shadow_rgba(
        canvas, ((bw - tw) // 2, y0 + pad_y - tb[1]), text, t_font, (255, 255, 255, int(252 * (1.0 - out_p))), shadow_alpha=int(180 * (1.0 - out_p)), blur_r=6
    )
    if subtitle:
        sb = tmp.textbbox((0, 0), subtitle, font=s_font)
        canvas = _draw_shadow_rgba(
            canvas,
            ((bw - (sb[2] - sb[0])) // 2, y0 + pad_y + th + int(12 * scale)),
            subtitle,
            s_font,
            (accent[0], accent[1], accent[2], int(245 * (1.0 - out_p))),
            shadow_alpha=int(140 * (1.0 - out_p)),
            blur_r=3,
        )
    return canvas


def _render_kinetic_outro_frame(spec: dict[str, Any], w: int, h: int, t: float, dur: float) -> Image.Image:
    """Render one frame of kinetic outro title card."""
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    scale = min(w, h) / 1080.0
    text = str(spec.get("text", "UNTIL NEXT TIME")).upper()
    subtitle = str(spec.get("subtitle", "")).upper()
    accent = tuple(spec.get("accent_rgba", [255, 112, 67, 255]))

    in_p = _ease_out_cubic(t / 0.50)
    exit_start = max(0.8, dur - 0.45)
    out_p = _ease_in_out((t - exit_start) / 0.45) if t > exit_start else 0.0
    vis = 1.0 - out_p

    band = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cy = int(h * 0.46)
    ImageDraw.Draw(band).rectangle(
        [0, cy - int(220 * scale), w, cy + int(220 * scale)],
        fill=(6, 10, 15, int(145 * in_p * vis)),
    )
    band = band.filter(ImageFilter.GaussianBlur(radius=int(48 * scale)))
    canvas = Image.alpha_composite(canvas, band)

    t_font = load_font("display", max(44, int(108 * scale)))
    s_font = load_font("mono", max(16, int(24 * scale)))
    tmp = ImageDraw.Draw(canvas)

    lines = [ln.strip() for ln in text.split("|") if ln.strip()]
    line_h = int(110 * scale)
    y_start = cy - (len(lines) * line_h) // 2 - int(20 * scale)

    for idx, line in enumerate(lines):
        lp = _ease_out_cubic((t - idx * 0.12) / 0.42)
        if lp > 0.01:
            bb = tmp.textbbox((0, 0), line, font=t_font)
            lw = bb[2] - bb[0]
            dy = int((1.0 - lp) * 48 * scale)
            canvas = _draw_shadow_rgba(
                canvas,
                ((w - lw) // 2, y_start + idx * line_h + dy),
                line,
                t_font,
                (255, 255, 255, int(252 * lp * vis)),
                shadow_alpha=int(180 * lp * vis),
                blur_r=10,
            )

    bp = _ease_out_cubic((t - 0.25) / 0.42)
    if bp > 0.01:
        bar_y = y_start + len(lines) * line_h + int(16 * scale)
        bh = int(125 * scale * bp)
        bl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(bl).rounded_rectangle(
            [w // 2 - bh, bar_y, w // 2 + bh, bar_y + max(4, int(6 * scale))],
            radius=3,
            fill=(accent[0], accent[1], accent[2], int(255 * vis)),
        )
        canvas = Image.alpha_composite(canvas, bl)

    if subtitle:
        sp = _ease_out_cubic((t - 0.38) / 0.42)
        if sp > 0.01:
            sb = tmp.textbbox((0, 0), subtitle, font=s_font)
            sw = sb[2] - sb[0]
            sy = y_start + len(lines) * line_h + int(42 * scale + 20 * (1.0 - sp) * scale)
            canvas = _draw_shadow_rgba(
                canvas,
                ((w - sw) // 2, sy),
                subtitle,
                s_font,
                (230, 238, 248, int(240 * sp * vis)),
                shadow_alpha=int(150 * sp * vis),
                blur_r=4,
            )

    return canvas


KINETIC_RENDERERS = {
    "kinetic_hero": _render_kinetic_hero_frame,
    "kinetic_chapter": _render_kinetic_chapter_frame,
    "kinetic_pill": _render_kinetic_pill_frame,
    "kinetic_outro": _render_kinetic_outro_frame,
    "elevation_hud": _render_elevation_hud_frame,
    "chalo_caption": _render_chalo_caption_frame,
}


def render_kinetic_overlay_mov(spec: dict[str, Any], width: int, height: int, fps: int = 60) -> tuple[Path, int, int]:
    """Render an animated transparent RGBA overlay MOV (qtrle) cached by spec hash; returns (path, x, y)."""
    style = str(spec["style"])
    dur = max(0.3, float(spec.get("duration", 2.5)))
    ox, oy, bw, bh = _overlay_box(style, width, height)
    cache_key = stable_hash({**spec, "w": width, "h": height, "fps": fps, "dur": dur, "box": (ox, oy, bw, bh)})
    out_path = CACHE_DIR / "overlays" / f"kin_{style}_{cache_key}.mov"
    if out_path.is_file():
        return out_path, ox, oy

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(dur * fps)))
    ffmpeg = find_ffmpeg()
    scale = min(width, height) / 1080.0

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
            f"{bw}x{bh}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "qtrle",
            "-pix_fmt",
            "argb",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            t = i / fps
            if style in {"kinetic_chapter", "kinetic_pill", "elevation_hud", "chalo_caption"}:
                frame = KINETIC_RENDERERS[style](spec, bw, bh, t, dur, scale)
            else:
                frame = KINETIC_RENDERERS[style](spec, bw, bh, t, dur)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except Exception:
        proc.kill()
        raise
    ret = proc.wait()
    if ret != 0:
        err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
        raise RuntimeError(f"Failed rendering kinetic overlay {out_path.name}: {err}")
    return out_path, ox, oy
