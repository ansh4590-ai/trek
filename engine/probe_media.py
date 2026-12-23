"""Catalog raw media (videos + images), generate contact sheets, and optionally build fast proxies."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageOps
from tqdm import tqdm

from common import (
    CACHE_DIR,
    IMAGE_EXTENSIONS,
    RAW_MEDIA_DIR,
    VIDEO_EXTENSIONS,
    detect_best_h264_encoder,
    ensure_dirs,
    extract_filename_timestamp,
    ffprobe_json,
    find_ffmpeg,
    get_video_rotation,
    parse_fraction,
    run_cmd,
    save_json,
)


def _extract_exif_timestamp(img: Image.Image) -> tuple[str | None, dict[str, Any]]:
    """Extract EXIF capture timestamp and camera details from an image."""
    extra: dict[str, Any] = {}
    try:
        exif = img.getexif()
    except Exception:
        return None, extra
    if not exif:
        return None, extra

    tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
    dt = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
    iso_dt = None
    if isinstance(dt, str):
        # Convert 'YYYY:MM:DD HH:MM:SS' -> 'YYYY-MM-DDTHH:MM:SS'
        parts = dt.strip().split(" ")
        if len(parts) == 2:
            iso_dt = parts[0].replace(":", "-") + "T" + parts[1]
    if "Model" in tag_map:
        extra["camera_model"] = str(tag_map["Model"]).strip()
    return iso_dt, extra


def _score_frame(frame_bgr: np.ndarray) -> dict[str, float]:
    """Compute basic quality metrics (sharpness, brightness, saturation) for a BGR frame."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    saturation = float(np.mean(hsv[:, :, 1])) / 255.0
    brightness = float(np.mean(hsv[:, :, 2])) / 255.0
    return {
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 3),
        "saturation": round(saturation, 3),
    }


def probe_image(path: Path, analyze_quality: bool = False) -> dict[str, Any]:
    """Inspect an image file using Pillow."""
    with Image.open(path) as img:
        exif_dt, extra = _extract_exif_timestamp(img)
        transposed = ImageOps.exif_transpose(img)
        w, h = transposed.size
        orientation = "landscape" if w > h else ("portrait" if h > w else "square")
        quality: dict[str, float] = {}
        if analyze_quality:
            rgb = np.array(transposed.convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            quality = _score_frame(bgr)

    mtime_iso = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    captured_at = exif_dt or extract_filename_timestamp(path.name) or mtime_iso
    return {
        "filename": path.name,
        "rel_path": path.relative_to(RAW_MEDIA_DIR).as_posix()
        if path.is_relative_to(RAW_MEDIA_DIR)
        else str(path),
        "abs_path": str(path),
        "type": "image",
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "captured_at": captured_at,
        "width": w,
        "height": h,
        "orientation": orientation,
        "duration": None,
        "fps": None,
        "has_audio": False,
        **extra,
        **({"quality": quality} if quality else {}),
    }


def probe_video(path: Path, analyze_quality: bool = False) -> dict[str, Any]:
    """Inspect a video file using ffprobe and optional OpenCV sampling."""
    info = ffprobe_json(path)
    fmt = info.get("format") or {}
    streams = info.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v_stream:
        raise ValueError(f"No video stream found in {path}")

    raw_w = int(v_stream.get("width", 0))
    raw_h = int(v_stream.get("height", 0))
    rotation = get_video_rotation(v_stream)
    w, h = (raw_h, raw_w) if rotation in (90, 270) else (raw_w, raw_h)
    orientation = "landscape" if w > h else ("portrait" if h > w else "square")

    duration = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    fps = round(parse_fraction(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate")), 3)

    tags = fmt.get("tags") or {}
    creation = tags.get("creation_time")
    if isinstance(creation, str):
        creation = creation.replace("Z", "").split(".")[0]
    mtime_iso = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    captured_at = extract_filename_timestamp(path.name) or creation or mtime_iso

    quality: dict[str, float] = {}
    if analyze_quality and duration > 0:
        cap = cv2.VideoCapture(str(path))
        samples: list[dict[str, float]] = []
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for frac in (0.15, 0.5, 0.85):
            if frame_count > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_count * frac))
            ok, frame = cap.read()
            if ok and frame is not None:
                samples.append(_score_frame(frame))
        cap.release()
        if samples:
            quality = {
                key: round(float(np.mean([s[key] for s in samples])), 3)
                for key in samples[0]
            }

    return {
        "filename": path.name,
        "rel_path": path.relative_to(RAW_MEDIA_DIR).as_posix()
        if path.is_relative_to(RAW_MEDIA_DIR)
        else str(path),
        "abs_path": str(path),
        "type": "video",
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "captured_at": captured_at,
        "width": w,
        "height": h,
        "raw_width": raw_w,
        "raw_height": raw_h,
        "rotation": rotation,
        "orientation": orientation,
        "duration": round(duration, 3),
        "fps": fps,
        "video_codec": v_stream.get("codec_name"),
        "pix_fmt": v_stream.get("pix_fmt"),
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "audio_sample_rate": int(a_stream["sample_rate"]) if a_stream and a_stream.get("sample_rate") else None,
        **({"quality": quality} if quality else {}),
    }


def make_contact_sheet(item: dict[str, Any], thumb_dir: Path) -> str | None:
    """Create a 3-frame horizontal thumbnail strip for videos or thumbnail for images."""
    src = Path(item["abs_path"])
    out_file = thumb_dir / f"{src.stem}_sheet.jpg"
    if out_file.is_file():
        return str(out_file)

    if item["type"] == "image":
        with Image.open(src) as img:
            fixed = ImageOps.exif_transpose(img).convert("RGB")
            fixed.thumbnail((480, 480))
            fixed.save(out_file, quality=85)
        return str(out_file)

    duration = item.get("duration") or 0.0
    if duration <= 0:
        return None

    ffmpeg = find_ffmpeg()
    frames: list[Image.Image] = []
    for idx, frac in enumerate((0.12, 0.50, 0.88)):
        ts = max(0.0, duration * frac)
        tmp_jpg = thumb_dir / f".tmp_{src.stem}_{idx}.jpg"
        run_cmd(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(src),
                "-frames:v",
                "1",
                "-vf",
                "scale=360:-2",
                str(tmp_jpg),
            ],
            check=False,
        )
        if tmp_jpg.is_file():
            with Image.open(tmp_jpg) as frame_img:
                frames.append(frame_img.convert("RGB"))
            tmp_jpg.unlink(missing_ok=True)

    if not frames:
        return None

    w = sum(f.width for f in frames) + 8 * (len(frames) - 1)
    h = max(f.height for f in frames)
    sheet = Image.new("RGB", (w, h), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    x = 0
    for idx, frame in enumerate(frames):
        sheet.paste(frame, (x, 0))
        label = f"{int(duration * (0.12, 0.50, 0.88)[idx])}s"
        draw.rectangle([x + 4, 4, x + 44, 22], fill=(0, 0, 0))
        draw.text((x + 8, 6), label, fill=(255, 255, 255))
        x += frame.width + 8
    sheet.save(out_file, quality=85)
    return str(out_file)


def make_proxy(item: dict[str, Any], proxy_dir: Path, encoder: str) -> str | None:
    """Create a fast 720p-max proxy video for rapid draft previews."""
    if item["type"] != "video":
        return None
    src = Path(item["abs_path"])
    out_file = proxy_dir / f"{src.stem}_proxy.mp4"
    if out_file.is_file():
        return str(out_file)

    ffmpeg = find_ffmpeg()
    scale_expr = "scale='min(1280,iw)':-2" if item["width"] >= item["height"] else "scale=-2:'min(1280,ih)'"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        f"{scale_expr},format=yuv420p",
        "-c:v",
        encoder,
    ]
    if encoder == "libx264":
        cmd.extend(["-preset", "ultrafast", "-crf", "26"])
    cmd.extend(["-c:a", "aac", "-b:a", "128k", str(out_file)])
    run_cmd(cmd)
    return str(out_file)


def build_catalog(
    input_dir: Path,
    thumbnails: bool = False,
    proxies: bool = False,
    analyze_quality: bool = False,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Scan input_dir and generate a chronological media catalog."""
    ensure_dirs()
    files = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (VIDEO_EXTENSIONS | IMAGE_EXTENSIONS)
    )
    items: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for path in tqdm(files, desc="Probing raw media", unit="file"):
        try:
            ext = path.suffix.lower()
            item = (
                probe_video(path, analyze_quality=analyze_quality)
                if ext in VIDEO_EXTENSIONS
                else probe_image(path, analyze_quality=analyze_quality)
            )
            items.append(item)
        except Exception as exc:
            errors.append({"file": str(path), "error": str(exc)})

    items.sort(key=lambda x: (x.get("captured_at") or "", x["filename"]))

    if thumbnails:
        thumb_dir = CACHE_DIR / "thumbnails"
        for item in tqdm(items, desc="Generating contact sheets", unit="file"):
            item["thumbnail"] = make_contact_sheet(item, thumb_dir)

    if proxies:
        proxy_dir = CACHE_DIR / "proxies"
        encoder = detect_best_h264_encoder(prefer_hw=True)
        for item in tqdm(items, desc=f"Building proxies ({encoder})", unit="file"):
            if item["type"] == "video":
                item["proxy"] = make_proxy(item, proxy_dir, encoder)

    total_video_sec = round(sum(float(i["duration"] or 0.0) for i in items if i["type"] == "video"), 2)
    catalog = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_dir": str(input_dir),
        "summary": {
            "total_files": len(items),
            "videos": sum(1 for i in items if i["type"] == "video"),
            "images": sum(1 for i in items if i["type"] == "image"),
            "total_video_duration_sec": total_video_sec,
            "orientations": {
                "landscape": sum(1 for i in items if i["orientation"] == "landscape"),
                "portrait": sum(1 for i in items if i["orientation"] == "portrait"),
                "square": sum(1 for i in items if i["orientation"] == "square"),
            },
            "errors": len(errors),
        },
        "items": items,
        "errors": errors,
    }
    target = output_json or (CACHE_DIR / "media_catalog.json")
    save_json(target, catalog)
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Catalog raw video & image media.")
    parser.add_argument("--input", type=Path, default=RAW_MEDIA_DIR, help="Directory of raw media.")
    parser.add_argument("--output", type=Path, default=CACHE_DIR / "media_catalog.json")
    parser.add_argument("--thumbnails", action="store_true", help="Generate thumbnail/contact sheets.")
    parser.add_argument("--proxies", action="store_true", help="Generate fast 720p draft proxies.")
    parser.add_argument("--quality", action="store_true", help="Compute sharpness/exposure/saturation scores.")
    args = parser.parse_args()

    catalog = build_catalog(
        input_dir=args.input,
        thumbnails=args.thumbnails,
        proxies=args.proxies,
        analyze_quality=args.quality,
        output_json=args.output,
    )
    s = catalog["summary"]
    print(
        f"Cataloged {s['total_files']} files ({s['videos']} videos = {s['total_video_duration_sec']}s, "
        f"{s['images']} images) -> {args.output}"
    )
    print(f"Orientations: {s['orientations']} | Errors: {s['errors']}")


if __name__ == "__main__":
    main()
