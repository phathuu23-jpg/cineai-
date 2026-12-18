"""Công cụ xử lý ảnh/video cho CINEAI: thumbnail tự động, chọn khung hình đẹp, dựng video review, ghép phim.

Cần: Pillow (có trong requirements) và ffmpeg trên máy chủ.
Render: thêm file apt.txt chứa dòng `ffmpeg`, hoặc dùng Dockerfile kèm theo (đã có sẵn).
"""
from __future__ import annotations

import io
import json
import logging
import os
import shutil
import subprocess
import tempfile
import textwrap
import wave
from typing import Iterable

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps, ImageStat

log = logging.getLogger("cineai.media")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FONT_BOLD = os.path.join(BASE_DIR, "fonts", "DejaVuSans-Bold.ttf")
FONT_REG = os.path.join(BASE_DIR, "fonts", "DejaVuSans.ttf")
GENERATED_DIR = os.path.join(BASE_DIR, "static", "generated")

# Bảng màu cho 3 phong cách thumbnail
THEMES = {
    "gold": {"accent": (245, 180, 0), "badge_bg": (245, 180, 0), "badge_fg": (17, 17, 17)},
    "fire": {"accent": (255, 94, 58), "badge_bg": (255, 94, 58), "badge_fg": (255, 255, 255)},
    "neon": {"accent": (64, 224, 208), "badge_bg": (64, 224, 208), "badge_fg": (8, 16, 24)},
}


def ffmpeg_ok() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def _run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg chạy quá {timeout}s (máy chủ yếu hoặc file quá nặng).") from exc
    if res.returncode != 0:
        tail = res.stderr.decode("utf-8", "ignore")[-600:]
        raise RuntimeError(f"ffmpeg lỗi: {tail}")
    return res


# --------------------------------------------------------------------------- #
# Tải ảnh / lấy khung hình
# --------------------------------------------------------------------------- #
def fetch_image(url: str, timeout: int = 15) -> Image.Image | None:
    if url and url.startswith("/static/generated/"):  # ảnh do chính server tạo (khi chưa dùng Cloudinary)
        local = os.path.join(GENERATED_DIR, os.path.basename(url))
        try:
            return Image.open(local).convert("RGB")
        except Exception:
            return None
    if not url or not url.lower().startswith(("http://", "https://")):
        return None
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "CineAI/1.0"})
        r.raise_for_status()
        if len(r.content) > 15 * 1024 * 1024:
            return None
        return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        log.warning("Không tải được ảnh: %s", url[:120])
        return None


def probe_duration(src: str) -> float:
    try:
        out = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", src], timeout=40)
        return float(json.loads(out.stdout)["format"]["duration"])
    except Exception:
        return 0.0


def has_audio(path: str) -> bool:
    try:
        out = _run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "json", path], timeout=30)
        return bool(json.loads(out.stdout).get("streams"))
    except Exception:
        return False


def _frame_score(img: Image.Image) -> float:
    """Điểm khung hình: nét + sáng vừa phải + nhiều màu. Càng cao càng đẹp."""
    small = img.copy()
    small.thumbnail((320, 320))
    gray = small.convert("L")
    mean = ImageStat.Stat(gray).mean[0]
    sharp = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).stddev[0]
    sat = ImageStat.Stat(small.convert("HSV")).mean[1]
    light_penalty = abs(mean - 125) / 125  # 0 = sáng lý tưởng
    return sharp * 1.0 + sat * 0.25 - light_penalty * 25


def extract_best_frame(video_url: str, samples: int = 6) -> Image.Image | None:
    """Lấy `samples` khung hình rải đều trong video rồi chọn khung đẹp nhất."""
    if not ffmpeg_ok() or not video_url:
        return None
    dur = probe_duration(video_url)
    if dur <= 1:
        return None
    best, best_score = None, -1e9
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(samples):
            t = dur * (0.08 + 0.84 * i / max(1, samples - 1))
            out = os.path.join(tmp, f"f{i}.jpg")
            try:
                _run(["ffmpeg", "-y", "-ss", f"{t:.2f}", "-i", video_url, "-frames:v", "1", "-q:v", "3", out], timeout=45)
                img = Image.open(out).convert("RGB")
            except Exception:
                continue
            score = _frame_score(img)
            if score > best_score:
                best, best_score = img.copy(), score
    return best


# --------------------------------------------------------------------------- #
# Thumbnail
# --------------------------------------------------------------------------- #
def _cover(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(img, size, method=Image.LANCZOS, centering=(0.5, 0.4))


def blur_fit(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Nền mờ phủ kín + ảnh gốc nằm trọn giữa khung (không bị cắt chữ/mặt) - dùng cho video dọc từ poster ngang/dọc."""
    w, h = size
    bg = _cover(img, size).filter(ImageFilter.GaussianBlur(26))
    bg = Image.blend(bg, Image.new("RGB", size, (5, 8, 14)), 0.45)
    scale = min(w * 0.92 / img.width, h * 0.52 / img.height)
    fg = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    bg.paste(fg, ((w - fg.width) // 2, int(h * 0.36 - fg.height / 2)))
    return bg


def _gradient_bg(size: tuple[int, int], accent: tuple[int, int, int]) -> Image.Image:
    w, h = size
    base = Image.new("RGB", size, (10, 14, 24))
    glow = Image.new("RGB", size, accent)
    mask = Image.radial_gradient("L").resize(size)
    mask = ImageOps.invert(mask).point(lambda p: int(p * 0.45))
    return Image.composite(glow, base, mask)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int, max_lines: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(" .,") + "…"
    return lines


def make_thumbnail(
    title: str,
    base: Image.Image | None = None,
    size: tuple[int, int] = (1280, 720),
    badge: str = "",
    subtitle: str = "",
    theme: str = "gold",
) -> Image.Image:
    """Dựng thumbnail: ảnh nền + lớp tối + tiêu đề lớn có viền + huy hiệu + logo."""
    th = THEMES.get(theme, THEMES["gold"])
    w, h = size
    portrait = h > w
    img = _cover(base, size) if base else _gradient_bg(size, th["accent"])
    img = ImageEnhance_contrast(img)

    # lớp tối dần từ dưới lên để chữ luôn đọc được
    shade = Image.new("RGBA", size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shade)
    start = int(h * 0.30)
    for y in range(start, h):
        a = int(235 * ((y - start) / (h - start)) ** 1.4)
        sd.line([(0, y), (w, y)], fill=(5, 8, 14, a))
    img = Image.alpha_composite(img.convert("RGBA"), shade)
    draw = ImageDraw.Draw(img)

    pad = int(w * 0.05)
    title_size = int(h * (0.075 if portrait else 0.12))
    font_t = _font(FONT_BOLD, title_size)
    lines = _wrap(draw, title.upper(), font_t, w - pad * 2, 3)
    line_h = int(title_size * 1.16)
    y = h - pad - len(lines) * line_h - (int(h * 0.05) if subtitle else 0)
    for ln in lines:
        draw.text((pad, y), ln, font=font_t, fill=(255, 255, 255, 255), stroke_width=max(3, title_size // 14), stroke_fill=(0, 0, 0, 255))
        y += line_h
    if subtitle:
        font_s = _font(FONT_BOLD, int(h * (0.035 if portrait else 0.05)))
        draw.text((pad, y + 4), subtitle, font=font_s, fill=th["accent"] + (255,), stroke_width=2, stroke_fill=(0, 0, 0, 255))

    if badge:
        font_b = _font(FONT_BOLD, int(h * (0.032 if portrait else 0.045)))
        tw = draw.textlength(badge, font=font_b)
        bh = int(font_b.size * 1.9)
        draw.rounded_rectangle([pad, pad, pad + tw + 36, pad + bh], radius=bh // 2, fill=th["badge_bg"] + (255,))
        draw.text((pad + 18, pad + bh * 0.2), badge, font=font_b, fill=th["badge_fg"] + (255,))

    font_l = _font(FONT_BOLD, int(h * 0.04))
    logo = "CINEAI"
    lw = draw.textlength(logo, font=font_l)
    draw.text((w - pad - lw, pad), logo, font=font_l, fill=th["accent"] + (255,), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    return img.convert("RGB")


def ImageEnhance_contrast(img: Image.Image, factor: float = 1.12) -> Image.Image:
    from PIL import ImageEnhance

    img = ImageEnhance.Contrast(img).enhance(factor)
    return ImageEnhance.Color(img).enhance(1.1)


def image_to_bytes(img: Image.Image, fmt: str = "JPEG", quality: int = 88) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, quality=quality, optimize=True)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Video: caption overlay + clip từng cảnh + ghép
# --------------------------------------------------------------------------- #
def caption_overlay(text: str, size: tuple[int, int], theme: str = "gold") -> Image.Image:
    """PNG trong suốt có chữ chú thích ở 1/3 dưới màn hình (dùng đè lên clip/ảnh)."""
    th = THEMES.get(theme, THEMES["gold"])
    w, h = size
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    if not text.strip():
        return layer
    d = ImageDraw.Draw(layer)
    font = _font(FONT_BOLD, int(w * 0.075))
    lines = _wrap(d, text, font, int(w * 0.84), 4)
    lh = int(font.size * 1.25)
    block_h = lh * len(lines)
    y = int(h * 0.66) - block_h // 2
    d.rounded_rectangle([int(w * 0.05), y - 22, int(w * 0.95), y + block_h + 14], radius=26, fill=(0, 0, 0, 150))
    for ln in lines:
        tw = d.textlength(ln, font=font)
        d.text(((w - tw) / 2, y), ln, font=font, fill=(255, 255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0, 255))
        y += lh
    d.rectangle([int(w * 0.05), y + 20, int(w * 0.05) + int(w * 0.18), y + 26], fill=th["accent"] + (255,))
    return layer


def wav_duration(path: str | None) -> float:
    if not path:
        return 0.0
    try:
        with wave.open(path, "rb") as wf:
            return wf.getnframes() / float(wf.getframerate())
    except Exception:
        return 0.0


def build_scene_clip(
    bg: str,
    overlay_png: str | None,
    out_path: str,
    duration: float,
    size: tuple[int, int] = (720, 1280),
    audio: str | None = None,
    fps: int = 25,
    kenburns: bool = True,
) -> str:
    """Tạo 1 clip chuẩn hóa (h264 + aac 24kHz mono) từ nền ảnh (zoom nhẹ) hoặc nền video + lớp chữ + tiếng."""
    w, h = size
    duration = max(2.0, float(duration))
    is_video = bg.lower().endswith((".mp4", ".mov", ".webm", ".mkv"))
    cmd = ["ffmpeg", "-y"]
    if is_video:
        cmd += ["-stream_loop", "-1", "-i", bg]
        vf = f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},setsar=1[bgv]"
    elif not kenburns:  # chế độ an toàn: ảnh tĩnh, không zoompan (nhẹ RAM, hầu như không thể lỗi)
        cmd += ["-loop", "1", "-framerate", str(fps), "-i", bg]
        vf = f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},setsar=1[bgv]"
    else:
        cmd += ["-loop", "1", "-i", bg]
        frames = int(duration * fps) + 1
        vf = (
            f"[0:v]scale={w*2}:{h*2}:force_original_aspect_ratio=increase,crop={w*2}:{h*2},"
            f"zoompan=z='min(zoom+0.0007,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps},setsar=1[bgv]"
        )
    n_in = 1
    if overlay_png:
        cmd += ["-i", overlay_png]
        vf += f";[bgv][{n_in}:v]overlay=0:0:format=auto,format=yuv420p[outv]"
        n_in += 1
    else:
        vf += ";[bgv]format=yuv420p[outv]"
    if audio:
        cmd += ["-i", audio]
        a_idx = n_in
        af = f"[{a_idx}:a]aresample=24000,aformat=channel_layouts=mono,apad[outa]"
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono"]
        af = f"[{n_in}:a]aformat=channel_layouts=mono[outa]"
    cmd += [
        "-filter_complex", f"{vf};{af}", "-map", "[outv]", "-map", "[outa]",
        "-t", f"{duration:.2f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "24000", "-ac", "1", "-movflags", "+faststart", out_path,
    ]
    _run(cmd, timeout=240)
    return out_path


def normalize_clip(src: str, out_path: str, size: tuple[int, int] = (1280, 720), fps: int = 25) -> str:
    """Chuẩn hóa clip Veo (có/không có tiếng) về cùng định dạng để ghép không lỗi."""
    w, h = size
    audio_ok = has_audio(src)
    cmd = ["ffmpeg", "-y", "-i", src]
    if not audio_ok:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono"]
    cmd += [
        "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},setsar=1,format=yuv420p",
        "-map", "0:v:0", "-map", "0:a:0" if audio_ok else "1:a:0", "-shortest",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-ar", "24000", "-ac", "1",
        "-movflags", "+faststart", out_path,
    ]
    _run(cmd, timeout=240)
    return out_path


def concat_clips(clips: Iterable[str], out_path: str) -> str:
    clips = list(clips)
    if len(clips) == 1:
        shutil.copyfile(clips[0], out_path)
        return out_path
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        for c in clips:
            fh.write(f"file '{os.path.abspath(c)}'\n")
        list_path = fh.name
    try:
        try:
            _run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy", "-movflags", "+faststart", out_path], timeout=300)
        except Exception:  # thông số các clip lệch nhau -> mã hóa lại cho chắc chắn ghép được
            log.warning("concat copy lỗi, mã hóa lại toàn bộ")
            _run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                  "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "24000", "-ac", "1", "-movflags", "+faststart", out_path], timeout=900)
    finally:
        os.unlink(list_path)
    return out_path


def save_generated(data: bytes, name: str) -> str:
    """Lưu file vào static/generated và trả về đường dẫn URL tương đối (dự phòng khi không có Cloudinary)."""
    os.makedirs(GENERATED_DIR, exist_ok=True)
    safe = "".join(c for c in name if c.isalnum() or c in "-_.")
    with open(os.path.join(GENERATED_DIR, safe), "wb") as fh:
        fh.write(data)
    return f"/static/generated/{safe}"
