"""30fps kinetic motion-graphics overlay generator (lossless RGBA MOV via qtrle)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from common import CACHE_DIR, find_ffmpeg, stable_hash
from overlays import load_font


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


def _render_kinetic_hero_frame(spec: dict[str, Any], w: int, h: int, t: float, dur: float) -> Image.Image:
    """Render one frame of kinetic opening hero title (letter reveal + bar wipe + mask exit)."""
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    scale = min(w, h) / 1080.0

    kicker = str(spec.get("kicker", "")).upper()
    text = str(spec.get("text", "")).upper()
    subtitle = str(spec.get("subtitle", "")).upper()
    accent = tuple(spec.get("accent_rgba", [255, 112, 67, 255]))

    # Exit alpha & gentle drift out in last 0.42s
    exit_start = max(0.5, dur - 0.42)
    exit_p = _ease_in_out((t - exit_start) / 0.42) if t > exit_start else 0.0
    global_alpha = 1.0 - exit_p
    exit_dy = int(-38 * scale * exit_p)

    # Subtle radial readability vignette in upper-center
    cy = int(h * 0.34) + exit_dy
    band = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(band).ellipse(
        [int(-0.15 * w), cy - int(0.18 * h), int(1.15 * w), cy + int(0.18 * h)],
        fill=(6, 10, 16, int(125 * global_alpha * _ease_out_cubic(min(1.0, t / 0.35)))),
    )
    band = band.filter(ImageFilter.GaussianBlur(radius=int(64 * scale)))
    canvas = Image.alpha_composite(canvas, band)

    k_font = load_font("semibold", max(18, int(28 * scale)))
    t_font = load_font("display", max(52, int(172 * scale)))
    s_font = load_font("mono", max(16, int(25 * scale)))
    tmp = ImageDraw.Draw(canvas)

    # 1. Kicker (tracks open & slides down 0.0s -> 0.55s)
    if kicker:
        kp = _ease_out_cubic(t / 0.55)
        tracking = int((2 + 8 * kp) * scale)
        ka = int(245 * kp * global_alpha)
        widths = [tmp.textbbox((0, 0), ch, font=k_font)[2] for ch in kicker]
        tot_w = sum(widths) + tracking * max(0, len(kicker) - 1)
        kx = w // 2 - tot_w // 2
        ky = cy - int((128 - 18 * (1.0 - kp)) * scale)
        for ch, cw in zip(kicker, widths):
            canvas = _draw_shadow_rgba(canvas, (kx, ky), ch, k_font, (245, 248, 255, ka), shadow_alpha=int(150 * kp * global_alpha), blur_r=4)
            kx += cw + tracking

    # 2. Main headline: staggered letter-by-letter spring rise inside horizontal clip mask!
    if text:
        letter_step = 0.04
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
            cp = _ease_out_cubic((t - (0.08 + idx * letter_step)) / 0.42)
            if cp > 0.01:
                dy = int((1.0 - cp) * 95 * scale)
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

        # Clip text_layer strictly to [mask_top, mask_bot] so letters emerge cleanly from an invisible baseline!
        clip_alpha = text_layer.split()[3]
        alpha_arr = np.array(clip_alpha)
        alpha_arr[: max(0, mask_top), :] = 0
        alpha_arr[min(h, mask_bot) :, :] = 0
        text_layer.putalpha(Image.fromarray(alpha_arr))
        canvas = Image.alpha_composite(canvas, text_layer)

    # 3. Animated coral-amber accent bar wiping from center (0.45s -> 0.95s)
    bp = _ease_out_cubic((t - 0.45) / 0.50)
    if bp > 0.01:
        bar_half = int(145 * scale * bp)
        bar_y = cy + int(112 * scale)
        bar_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        bar_col = (accent[0], accent[1], accent[2], int(255 * global_alpha))
        ImageDraw.Draw(bar_layer).rounded_rectangle(
            [w // 2 - bar_half, bar_y, w // 2 + bar_half, bar_y + max(4, int(6 * scale))],
            radius=3,
            fill=bar_col,
        )
        canvas = Image.alpha_composite(canvas, bar_layer)

    # 4. Subtitle gliding up beneath bar (0.60s -> 1.10s)
    if subtitle:
        sp = _ease_out_cubic((t - 0.60) / 0.48)
        if sp > 0.01:
            sb = tmp.textbbox((0, 0), subtitle, font=s_font)
            sw = sb[2] - sb[0]
            sx = (w - sw) // 2
            sy = cy + int((134 + 26 * (1.0 - sp)) * scale)
            sa = int(242 * sp * global_alpha)
            canvas = _draw_shadow_rgba(canvas, (sx, sy), subtitle, s_font, (235, 242, 250, sa), shadow_alpha=int(150 * sp * global_alpha), blur_r=4)

    return canvas


def _render_kinetic_chapter_frame(spec: dict[str, Any], w: int, h: int, t: float, dur: float) -> Image.Image:
    """Render one frame of animated chapter banner (bar grow + horizontal mask slide-out)."""
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    scale = min(w, h) / 1080.0

    kicker = str(spec.get("kicker", "")).upper()
    text = str(spec.get("text", "")).upper()
    subtitle = str(spec.get("subtitle", ""))
    accent = tuple(spec.get("accent_rgba", [255, 112, 67, 255]))

    x0 = int(w * 0.065)
    y0 = int(h * 0.13)

    # Intro 0.55s, hold, exit last 0.38s
    exit_start = max(0.6, dur - 0.38)
    in_bar = _ease_out_cubic(t / 0.24)
    in_text = _ease_out_cubic((t - 0.10) / 0.42)
    out_p = _ease_in_out((t - exit_start) / 0.38) if t > exit_start else 0.0
    vis = max(0.0, 1.0 - out_p)

    k_font = load_font("mono", max(14, int(23 * scale)))
    t_font = load_font("display", max(42, int(92 * scale)))
    s_font = load_font("semibold", max(18, int(28 * scale)))
    tmp = ImageDraw.Draw(canvas)

    k_h = (tmp.textbbox((0, 0), kicker, font=k_font)[3] + int(10 * scale)) if kicker else 0
    t_bb = tmp.textbbox((0, 0), text, font=t_font)
    t_h = t_bb[3] - t_bb[1]
    s_bb = tmp.textbbox((0, 0), subtitle, font=s_font) if subtitle else (0, 0, 0, 0)
    s_h = (s_bb[3] - s_bb[1] + int(12 * scale)) if subtitle else 0
    total_h = k_h + t_h + s_h + int(26 * scale)

    bar_w = max(7, int(9 * scale))
    bar_h = int(total_h * in_bar * vis)
    if bar_h > 2:
        bar_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        bar_cy = y0 + total_h // 2
        ImageDraw.Draw(bar_layer).rounded_rectangle(
            [x0, bar_cy - bar_h // 2, x0 + bar_w, bar_cy + bar_h // 2],
            radius=bar_w // 2,
            fill=(accent[0], accent[1], accent[2], int(255 * vis)),
        )
        canvas = Image.alpha_composite(canvas, bar_layer)

    # Slide text out from behind the bar (clip everything left of bar right-edge!)
    slide_prog = in_text * (1.0 - 0.9 * out_p)
    if slide_prog > 0.01:
        text_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        tx_target = x0 + bar_w + int(20 * scale)
        slide_offset = int((1.0 - slide_prog) * -320 * scale)
        tx = tx_target + slide_offset
        cy = y0 + int(8 * scale)
        ta = int(252 * slide_prog * vis)

        # Subtle dark backdrop pill behind chapter text with generous right padding
        k_bb = tmp.textbbox((0, 0), kicker, font=k_font) if kicker else (0, 0, 0, 0)
        max_w = max(
            k_bb[2] - k_bb[0],
            t_bb[2] - t_bb[0],
            s_bb[2] - s_bb[0],
        )
        bg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(bg).rounded_rectangle(
            [x0 + bar_w + int(8 * scale), y0 - int(6 * scale), x0 + bar_w + int(56 * scale) + int(max_w * slide_prog), y0 + total_h + int(8 * scale)],
            radius=int(16 * scale),
            fill=(10, 14, 20, int(148 * slide_prog * vis)),
        )
        canvas = Image.alpha_composite(canvas, bg)

        if kicker:
            text_layer = _draw_shadow_rgba(text_layer, (tx, cy), kicker, k_font, (accent[0], accent[1], accent[2], ta), shadow_alpha=int(150 * vis), blur_r=4)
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


def _render_kinetic_pill_frame(spec: dict[str, Any], w: int, h: int, t: float, dur: float) -> Image.Image:
    """Render one frame of an animated telemetry/location pill (top-left Instagram-safe)."""
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    scale = min(w, h) / 1080.0
    text = str(spec.get("text", "")).upper()
    accent = tuple(spec.get("accent_rgba", [110, 232, 205, 255]))

    exit_start = max(0.5, dur - 0.28)
    in_p = _ease_out_cubic(t / 0.30)
    out_p = _ease_in_out((t - exit_start) / 0.28) if t > exit_start else 0.0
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
    full_w = tw + pad_x * 2 + dot_r * 2 + int(12 * scale)
    box_h = th + pad_y * 2
    x0 = int(w * 0.065)
    y0 = int(h * 0.085)

    cur_w = max(box_h, int(full_w * _ease_out_cubic(t / 0.35)))
    pill = Image.new("RGBA", (w, h), (0, 0, 0, 0))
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

    text_p = _ease_out_cubic((t - 0.12) / 0.25) * (1.0 - out_p)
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


def _render_kinetic_outro_frame(spec: dict[str, Any], w: int, h: int, t: float, dur: float) -> Image.Image:
    """Render one frame of kinetic outro title card (inspired by UNTIL NEXT TIME)."""
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    scale = min(w, h) / 1080.0
    text = str(spec.get("text", "UNTIL NEXT TIME")).upper()
    subtitle = str(spec.get("subtitle", "")).upper()
    accent = tuple(spec.get("accent_rgba", [255, 112, 67, 255]))

    in_p = _ease_out_cubic(t / 0.55)
    exit_start = max(0.8, dur - 0.45)
    out_p = _ease_in_out((t - exit_start) / 0.45) if t > exit_start else 0.0
    vis = 1.0 - out_p

    # Dark soft backdrop band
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

    # Support 2-line outro cleanly on "|"
    lines = [ln.strip() for ln in text.split("|") if ln.strip()]
    line_h = int(110 * scale)
    y_start = cy - (len(lines) * line_h) // 2 - int(20 * scale)

    for idx, line in enumerate(lines):
        lp = _ease_out_cubic((t - idx * 0.12) / 0.45)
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

    bp = _ease_out_cubic((t - 0.25) / 0.45)
    if bp > 0.01:
        bar_y = y_start + len(lines) * line_h + int(16 * scale)
        bh = int(115 * scale * bp)
        bl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(bl).rounded_rectangle(
            [w // 2 - bh, bar_y, w // 2 + bh, bar_y + max(4, int(6 * scale))],
            radius=3,
            fill=(accent[0], accent[1], accent[2], int(255 * vis)),
        )
        canvas = Image.alpha_composite(canvas, bl)

    if subtitle:
        sp = _ease_out_cubic((t - 0.40) / 0.45)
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
}


def render_kinetic_overlay_mov(spec: dict[str, Any], width: int, height: int, fps: int = 30) -> Path:
    """Render an animated transparent RGBA overlay MOV (qtrle) cached by spec hash."""
    dur = max(0.3, float(spec.get("duration", 2.5)))
    cache_key = stable_hash({**spec, "w": width, "h": height, "fps": fps, "dur": dur})
    out_path = CACHE_DIR / "overlays" / f"kin_{spec.get('style', 'ov')}_{cache_key}.mov"
    if out_path.is_file():
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    renderer = KINETIC_RENDERERS[spec["style"]]
    n_frames = max(1, int(round(dur * fps)))
    ffmpeg = find_ffmpeg()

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
            frame = renderer(spec, width, height, t, dur)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except Exception:
        proc.kill()
        raise
    ret = proc.wait()
    if ret != 0:
        err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
        raise RuntimeError(f"Failed rendering kinetic overlay {out_path.name}: {err}")
    return out_path
