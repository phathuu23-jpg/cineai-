"""Lớp gọi AI (Gemini / Imagen / Veo / TTS) cho CINEAI.

Mọi hàm đều có chế độ dự phòng (không cần API key) để trang không bao giờ sập:
  - Viết kịch bản: không có key -> dùng khung kịch bản mẫu.
  - Ảnh: không có key -> thumbnail dựng bằng Pillow (xem media_tools.py).
  - Video: không có key -> dựng slideshow bằng ffmpeg (xem media_tools.py).

Biến môi trường (Render -> Environment):
  GEMINI_API_KEY        khóa Google AI Studio (bắt buộc để dùng AI thật)
  GEMINI_TEXT_MODEL     mặc định gemini-2.5-flash
  GEMINI_IMAGE_MODEL    mặc định imagen-4.0-generate-001
  GEMINI_VIDEO_MODEL    mặc định veo-3.0-fast-generate-001
  GEMINI_TTS_MODEL      mặc định gemini-2.5-flash-preview-tts
Tên model đổi theo thời gian: nếu báo lỗi 404/NOT_FOUND, vào Google AI Studio xem tên mới rồi đổi biến môi trường, không cần sửa code.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import wave

log = logging.getLogger("cineai.ai")

TEXT_MODEL = lambda: os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash").strip()
IMAGE_MODEL = lambda: os.getenv("GEMINI_IMAGE_MODEL", "imagen-4.0-generate-001").strip()
VIDEO_MODEL = lambda: os.getenv("GEMINI_VIDEO_MODEL", "veo-3.0-fast-generate-001").strip()
TTS_MODEL = lambda: os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts").strip()

MAX_SCENES = 6          # trần số cảnh / phim để khỏi tốn tiền ngoài ý muốn
VIDEO_POLL_SECONDS = 10
VIDEO_TIMEOUT = 600     # tối đa 10 phút / clip


class AIUnavailable(RuntimeError):
    """Chưa cấu hình GEMINI_API_KEY."""


def _api_key() -> str:
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def ai_available() -> bool:
    return bool(_api_key())


def _client():
    key = _api_key()
    if not key:
        raise AIUnavailable("Chưa đặt GEMINI_API_KEY nên chưa dùng được AI thật.")
    from google import genai  # import muộn: app vẫn chạy nếu thiếu thư viện

    return genai.Client(api_key=key)


def _parse_json(raw: str) -> dict:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise ValueError("AI trả về dữ liệu không đọc được. Hãy thử lại.")


def gen_json(prompt: str) -> dict:
    from google.genai import types

    resp = _client().models.generate_content(
        model=TEXT_MODEL(),
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.8),
    )
    return _parse_json(resp.text)


# --------------------------------------------------------------------------- #
# 1) Kịch bản video review
# --------------------------------------------------------------------------- #
def write_review_script(title: str, genre: str = "", description: str = "", tone: str = "hào hứng", seconds: int = 45) -> dict:
    """Trả về {hook, scenes:[{caption, narration, visual_prompt}], cta, hashtags}."""
    seconds = max(15, min(int(seconds or 45), 90))
    n_scenes = max(3, min(MAX_SCENES, seconds // 8))
    if ai_available():
        prompt = f"""Bạn là biên tập viên video review phim ngắn (TikTok/Reels/Shorts) bằng tiếng Việt.
Phim: "{title}". Thể loại: {genre or "không rõ"}. Mô tả: {description or "không có"}.
Giọng điệu: {tone}. Tổng thời lượng khoảng {seconds} giây, chia đúng {n_scenes} cảnh.
TUYỆT ĐỐI không bịa tình tiết/diễn viên/giải thưởng không có trong mô tả; nếu thiếu thông tin hãy review chung về cảm xúc và thể loại.
Trả về JSON đúng dạng:
{{"hook":"câu mở đầu giật gân <=12 từ",
 "scenes":[{{"caption":"chữ hiện trên màn hình <=8 từ","narration":"lời đọc 1-2 câu","visual_prompt":"mô tả cảnh quay bằng tiếng Anh, điện ảnh"}}],
 "cta":"câu kêu gọi xem phim tại CINEAI",
 "hashtags":["#..."]}}"""
        data = gen_json(prompt)
    else:
        data = _fallback_review(title, genre, description, n_scenes)
    return _normalize_script(data, n_scenes)


def _fallback_review(title, genre, description, n):
    desc = (description or "").strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?。])\s+", desc) if s.strip()]
    base = [
        {"caption": f"{title}", "narration": f"Hôm nay mình review nhanh phim {title}.", "visual_prompt": f"cinematic title shot, {genre or 'movie'}"},
        {"caption": genre or "Phim hay", "narration": f"Đây là phim thuộc thể loại {genre or 'giải trí'}.", "visual_prompt": f"{genre or 'drama'} atmosphere, moody light"},
    ]
    for s in sentences[:max(0, n - 3)]:
        base.append({"caption": s[:40], "narration": s[:160], "visual_prompt": s[:120]})
    base.append({"caption": "Xem ngay tại CINEAI", "narration": "Xem full tại CINEAI nhé.", "visual_prompt": "glowing play button, dark cinema"})
    return {"hook": f"{title} - có đáng xem?", "scenes": base[:n], "cta": "Xem full tại CINEAI", "hashtags": ["#review", "#phimhay", "#cineai"]}


def _normalize_script(data: dict, n: int) -> dict:
    scenes = []
    for s in (data.get("scenes") or [])[:MAX_SCENES]:
        if isinstance(s, dict):
            scenes.append({
                "caption": str(s.get("caption", ""))[:80],
                "narration": str(s.get("narration", ""))[:400],
                "visual_prompt": str(s.get("visual_prompt", ""))[:500],
            })
    if not scenes:
        raise ValueError("AI không tạo được cảnh nào. Hãy thử lại với mô tả rõ hơn.")
    return {
        "hook": str(data.get("hook", ""))[:120],
        "scenes": scenes,
        "cta": str(data.get("cta", "Xem full tại CINEAI"))[:120],
        "hashtags": [str(h)[:30] for h in (data.get("hashtags") or [])[:10]],
    }


# --------------------------------------------------------------------------- #
# 2) Kịch bản phim AI
# --------------------------------------------------------------------------- #
def write_movie_script(idea: str, genre: str = "", scenes: int = 4, language: str = "tiếng Việt") -> dict:
    """Trả về {title, logline, description, scenes:[{narration, visual_prompt}]}."""
    scenes = max(1, min(int(scenes or 4), MAX_SCENES))
    if not ai_available():
        raise AIUnavailable("Tạo phim AI cần GEMINI_API_KEY. Hãy đặt biến môi trường này trên Render.")
    prompt = f"""Bạn là đạo diễn kiêm biên kịch phim ngắn. Ý tưởng: "{idea}". Thể loại: {genre or "tự chọn"}.
Viết phim ngắn gồm đúng {scenes} cảnh, lời thoại/dẫn bằng {language}. Mỗi cảnh quay ~8 giây, liền mạch cốt truyện, nhân vật nhất quán
(lặp lại mô tả ngoại hình nhân vật trong mỗi visual_prompt để video giữ được nhân vật).
Trả về JSON:
{{"title":"tên phim","logline":"1 câu","description":"mô tả 2-3 câu để đăng lên web",
 "scenes":[{{"narration":"lời dẫn/thoại cảnh này","visual_prompt":"mô tả cảnh quay chi tiết bằng tiếng Anh: nhân vật, bối cảnh, ánh sáng, chuyển động camera"}}]}}"""
    data = gen_json(prompt)
    out = _normalize_script({"scenes": data.get("scenes")}, scenes)
    out.update({
        "title": str(data.get("title") or idea)[:200],
        "logline": str(data.get("logline", ""))[:300],
        "description": str(data.get("description", ""))[:1500],
    })
    return out


# --------------------------------------------------------------------------- #
# 3) Ảnh (thumbnail / poster) bằng AI
# --------------------------------------------------------------------------- #
def generate_image_bytes(prompt: str, aspect: str = "16:9") -> bytes:
    from google.genai import types

    resp = _client().models.generate_images(
        model=IMAGE_MODEL(),
        prompt=prompt[:900],
        config=types.GenerateImagesConfig(number_of_images=1, aspect_ratio=aspect),
    )
    imgs = getattr(resp, "generated_images", None) or []
    if not imgs:
        raise RuntimeError("AI không trả về ảnh (prompt có thể bị chặn bởi bộ lọc an toàn).")
    return imgs[0].image.image_bytes


# --------------------------------------------------------------------------- #
# 4) Video bằng Veo
# --------------------------------------------------------------------------- #
def generate_video_clip(prompt: str, out_path: str, aspect: str = "16:9") -> str:
    """Tạo 1 clip ~8s, lưu ra out_path (.mp4). Chạy lâu (1-5 phút) -> chỉ gọi trong job nền."""
    from google.genai import types

    client = _client()
    op = client.models.generate_videos(
        model=VIDEO_MODEL(),
        prompt=prompt[:1400],
        config=types.GenerateVideosConfig(aspect_ratio=aspect),
    )
    waited = 0
    while not op.done:
        if waited > VIDEO_TIMEOUT:
            raise TimeoutError("Veo xử lý quá lâu (>10 phút). Thử lại sau.")
        time.sleep(VIDEO_POLL_SECONDS)
        waited += VIDEO_POLL_SECONDS
        op = client.operations.get(op)
    if getattr(op, "error", None):
        raise RuntimeError(f"Veo báo lỗi: {op.error}")
    vids = getattr(getattr(op, "response", None), "generated_videos", None) or []
    if not vids:
        raise RuntimeError("Veo không trả về video (prompt có thể bị chặn bởi bộ lọc an toàn).")
    video = vids[0].video
    client.files.download(file=video)
    video.save(out_path)
    return out_path


# --------------------------------------------------------------------------- #
# 5) Giọng đọc (TTS) - tùy chọn
# --------------------------------------------------------------------------- #
def synthesize_speech(text: str, out_wav: str, voice: str = "Kore") -> str | None:
    """Trả về đường dẫn wav, hoặc None nếu không có AI/TTS lỗi (video vẫn dựng được, chỉ không có tiếng)."""
    if not ai_available() or not text.strip():
        return None
    try:
        from google.genai import types

        resp = _client().models.generate_content(
            model=TTS_MODEL(),
            contents=text[:1500],
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                    )
                ),
            ),
        )
        pcm = resp.candidates[0].content.parts[0].inline_data.data
        with wave.open(out_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(pcm)
        return out_wav
    except Exception:
        log.exception("TTS lỗi, bỏ qua giọng đọc")
        return None


# --------------------------------------------------------------------------- #
# 6) Tự viết mô tả / tag cho phim (dùng ở admin)
# --------------------------------------------------------------------------- #
def suggest_metadata(title: str, genre: str = "", description: str = "") -> dict:
    if not ai_available():
        raise AIUnavailable("Cần GEMINI_API_KEY để AI gợi ý mô tả.")
    data = gen_json(
        f"""Phim "{title}", thể loại "{genre}", mô tả hiện có: "{description}".
Viết lại mô tả hấp dẫn 2-3 câu bằng tiếng Việt (không bịa chi tiết không có), và gợi ý tối đa 5 thể loại ngắn.
JSON: {{"description":"...","genres":["..."]}}"""
    )
    return {
        "description": str(data.get("description", ""))[:1500],
        "genres": [str(g)[:40] for g in (data.get("genres") or [])[:5]],
    }
