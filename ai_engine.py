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
  GEMINI_IMAGE_FALLBACK_MODEL  mặc định gemini-2.5-flash-image (dùng khi Imagen không gọi được)
Tên model đổi theo thời gian: nếu báo lỗi 404/NOT_FOUND, vào Google AI Studio xem tên mới rồi đổi biến môi trường, không cần sửa code.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import wave

log = logging.getLogger("cineai.ai")

TEXT_MODEL = lambda: os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash").strip()
IMAGE_MODEL = lambda: os.getenv("GEMINI_IMAGE_MODEL", "imagen-4.0-generate-001").strip()
VIDEO_MODEL = lambda: os.getenv("GEMINI_VIDEO_MODEL", "veo-3.0-fast-generate-001").strip()
IMAGE_FALLBACK_MODEL = lambda: os.getenv("GEMINI_IMAGE_FALLBACK_MODEL", "gemini-2.5-flash-image").strip()
TTS_MODEL = lambda: os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts").strip()

MAX_SCENES = 6          # trần số cảnh / phim để khỏi tốn tiền ngoài ý muốn
VIDEO_POLL_SECONDS = 10
VIDEO_TIMEOUT = 600     # tối đa 10 phút / clip
REQUEST_TIMEOUT_MS = 180_000  # 3 phút / request thường


class AIUnavailable(RuntimeError):
    """Chưa cấu hình GEMINI_API_KEY."""


class AIError(RuntimeError):
    """Lỗi AI đã được dịch sang tiếng Việt dễ hiểu.

    kind: quota | auth | model | sdk | safety | timeout | network | other
    fatal: True nếu thử lại / thử cảnh khác cũng vô ích (hết quota, sai key, sai tên model).
    """

    def __init__(self, message: str, kind: str = "other"):
        super().__init__(message)
        self.kind = kind
        self.fatal = kind in ("quota", "auth", "model", "sdk")


def _api_key() -> str:
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def ai_available() -> bool:
    return bool(_api_key())


# --------------------------------------------------------------------------- #
# Client dùng chung (SỬA LỖI "Cannot send a request, as the client has been closed")
#
# Lỗi cũ: mỗi lần gọi đều tạo genai.Client() mới rồi bỏ đi ngay (`_client().models...`).
# Python dọn rác Client -> __del__ đóng luôn kết nối httpx -> request đang chạy báo "client has been closed".
# Cách sửa: giữ MỘT client toàn cục (có khóa luồng), tự tạo lại khi bị đóng, và giữ tham chiếu client cũ
# cho tới khi chắc chắn không còn luồng nào dùng.
# --------------------------------------------------------------------------- #
_lock = threading.RLock()
_state: dict = {"client": None, "key": None, "old": []}


def _client(fresh: bool = False):
    key = _api_key()
    if not key:
        raise AIUnavailable("Chưa đặt GEMINI_API_KEY nên chưa dùng được AI thật.")
    with _lock:
        if fresh or _state["client"] is None or _state["key"] != key:
            from google import genai  # import muộn: app vẫn chạy nếu thiếu thư viện
            from google.genai import types

            if _state["client"] is not None:  # giữ ref để không bị GC đóng giữa chừng
                _state["old"] = (_state["old"] + [_state["client"]])[-4:]
            try:
                _state["client"] = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
            except Exception:  # phiên bản thư viện không nhận http_options
                _state["client"] = genai.Client(api_key=key)
            _state["key"] = key
        return _state["client"]


def _status_code(exc: Exception):
    for attr in ("code", "status_code", "status"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    return None


def _is_closed(exc: Exception) -> bool:
    t = str(exc).lower()
    return "client has been closed" in t or ("closed" in t and "client" in t)


def _classify(exc: Exception) -> str:
    t = str(exc).lower()
    code = _status_code(exc)
    if _is_closed(exc):
        return "network"
    if "only supported in" in t and "mode" in t:
        return "sdk"  # SDK google-genai quá mới (>=2) không còn hỗ trợ Veo/Imagen ở chế độ Developer API
    if any(k in t for k in ("safety", "blocked", "prohibited", "responsible ai", "filtered", "recitation")):
        return "safety"
    if code == 429 or "resource_exhausted" in t or "quota" in t:
        return "quota"
    if "api key" in t or "api_key_invalid" in t or code == 401 or (code == 400 and "key" in t):
        return "auth"
    if code == 403 or "permission_denied" in t or "billing" in t:
        return "auth"
    if code == 404 or "not_found" in t or "is not found" in t or "not supported for" in t:
        return "model"
    if "timeout" in t or "timed out" in t or "deadline" in t or isinstance(exc, TimeoutError):
        return "timeout"
    if any(k in t for k in ("connection", "unavailable", "overloaded", "502", "503", "504", "reset by peer", "remote protocol", "temporarily", "name or service", "getaddrinfo", "errno", "ssl", "eof occurred")) or code in (500, 502, 503, 504):
        return "network"
    return "other"


def _is_daily_quota(exc: Exception) -> bool:
    t = str(exc).lower()
    return "perday" in t.replace(" ", "").replace("_", "") or "per day" in t or "limit: 0" in t or "billing" in t


def friendly_error(exc: Exception, what: str = "Gemini") -> "AIError":
    if isinstance(exc, AIError):
        return exc
    kind = _classify(exc)
    raw = str(exc).strip().replace("\n", " ")
    short = raw[:220]
    msgs = {
        "sdk": f"{what}: thư viện google-genai trên máy chủ quá mới, không còn hỗ trợ hàm này với API key thường. Ghim `google-genai>=1.30,<2` trong requirements.txt rồi deploy lại.",
        "quota": f"{what}: hết hạn mức/quota API (429). Đợi một lúc, giảm số cảnh hoặc bật thanh toán cho key Google AI Studio.",
        "auth": f"{what}: GEMINI_API_KEY sai hoặc chưa có quyền dùng chức năng này (Veo/Imagen thường cần bật thanh toán). Chi tiết: {short}",
        "model": f"{what}: tên model không tồn tại/không hỗ trợ. Vào Google AI Studio xem tên model hiện hành rồi đặt lại biến GEMINI_*_MODEL. Chi tiết: {short}",
        "safety": f"{what}: nội dung bị bộ lọc an toàn của Google chặn. Hãy đổi mô tả/ý tưởng nhẹ nhàng hơn.",
        "timeout": f"{what}: quá thời gian chờ phản hồi từ Google. Thử lại sau ít phút.",
        "network": f"{what}: mất kết nối hoặc Google đang quá tải. Thử lại sau ít phút.",
        "other": f"{what}: {short}",
    }
    err = AIError(msgs.get(kind, msgs["other"]), kind)
    if kind == "quota" and not _is_daily_quota(exc):
        err.fatal = False  # quota theo phút -> thử lại được
    return err


def _call(fn, what: str = "Gemini", tries: int = 4):
    """Chạy fn(client) với tự thử lại: client bị đóng -> tạo client mới; Google quá tải/429 theo phút -> chờ rồi thử lại."""
    last: Exception | None = None
    fresh = False
    for attempt in range(tries):
        try:
            return fn(_client(fresh=fresh))
        except AIUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            if _is_closed(exc):
                log.warning("%s: client bị đóng, tạo client mới (lần %s)", what, attempt + 1)
                fresh = True
                continue
            fresh = False
            kind = _classify(exc)
            if kind in ("auth", "model", "safety") or (kind == "quota" and _is_daily_quota(exc)):
                break
            if attempt < tries - 1 and kind in ("network", "timeout", "quota"):
                wait = min(3 * (2 ** attempt), 30)
                log.warning("%s: %s - thử lại sau %ss (%s)", what, kind, wait, str(exc)[:120])
                time.sleep(wait)
                continue
            break
    raise friendly_error(last, what) from last


def _parse_json(raw: str) -> dict:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    data = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                data = json.loads(m.group(0))
            except json.JSONDecodeError:
                data = None
    if isinstance(data, list):  # đôi khi model trả mảng cảnh thay vì object
        data = {"scenes": [x for x in data if isinstance(x, dict)]}
    if not isinstance(data, dict):
        raise ValueError("AI trả về dữ liệu không đọc được. Hãy thử lại.")
    return data


def gen_json(prompt: str) -> dict:
    from google.genai import types

    last: Exception | None = None
    for _ in range(2):  # lần 2 khi JSON hỏng/bị cắt
        resp = _call(
            lambda c: c.models.generate_content(
                model=TEXT_MODEL(),
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.8),
            ),
            "Viết kịch bản",
        )
        try:
            return _parse_json(getattr(resp, "text", "") or "")
        except ValueError as exc:
            last = exc
    raise AIError(str(last), "other")


# --------------------------------------------------------------------------- #
# 1) Kịch bản video review
# --------------------------------------------------------------------------- #
def write_review_script(title: str, genre: str = "", description: str = "", tone: str = "hào hứng", seconds: int = 45) -> dict:
    """Trả về {hook, scenes:[{caption, narration, visual_prompt}], cta, hashtags, source, note}.

    LUÔN trả về được kịch bản: AI lỗi (quota/mạng/JSON hỏng) -> tự dùng kịch bản mẫu và ghi lý do vào `note`,
    nên job video review không bao giờ chết ở bước đầu.
    """
    seconds = max(15, min(int(seconds or 45), 90))
    n_scenes = max(3, min(MAX_SCENES, seconds // 8))
    note, source, data = "", "template", None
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
        try:
            data = gen_json(prompt)
            if len([s for s in (data.get("scenes") or []) if isinstance(s, dict)]) < 2:
                raise ValueError("AI trả về quá ít cảnh.")
            source = "ai"
        except Exception as exc:  # noqa: BLE001
            log.warning("AI viết kịch bản lỗi, dùng kịch bản mẫu: %s", exc)
            note = f"AI viết kịch bản lỗi ({str(exc)[:160]}) - đã dùng kịch bản mẫu."
            data = None
    if data is None:
        data = _fallback_review(title, genre, description, n_scenes)
    out = _normalize_script(data, n_scenes)
    out["source"], out["note"] = source, note
    return out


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
    return {"hook": f"{title} - có đáng xem?", "scenes": base[:max(3, n)], "cta": "Xem full tại CINEAI", "hashtags": ["#review", "#phimhay", "#cineai"]}


def _normalize_script(data: dict, n: int) -> dict:
    scenes = []
    for s in (data.get("scenes") or [])[:MAX_SCENES]:
        if isinstance(s, dict):
            sc = {
                "caption": str(s.get("caption", "") or "")[:80],
                "narration": str(s.get("narration", "") or "")[:400],
                "visual_prompt": str(s.get("visual_prompt", "") or "")[:500],
            }
            if sc["caption"].strip() or sc["narration"].strip() or sc["visual_prompt"].strip():
                scenes.append(sc)
    if not scenes:
        raise ValueError("AI không tạo được cảnh nào. Hãy thử lại với mô tả rõ hơn.")
    return {
        "hook": str(data.get("hook", "") or "")[:120],
        "scenes": scenes,
        "cta": str(data.get("cta") or "Xem full tại CINEAI")[:120],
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
        "logline": str(data.get("logline", "") or "")[:300],
        "description": str(data.get("description", "") or "")[:1500],
    })
    return out


# --------------------------------------------------------------------------- #
# 3) Ảnh (thumbnail / poster) bằng AI
# --------------------------------------------------------------------------- #
def _gemini_image_bytes(prompt: str, aspect: str) -> bytes:
    """Đường dự phòng: tạo ảnh bằng model Gemini (generate_content) - chạy được cả khi SDK mới không còn generate_images."""
    from google.genai import types

    def _go(c):
        try:
            cfg = types.GenerateContentConfig(response_modalities=["IMAGE"], image_config=types.ImageConfig(aspect_ratio=aspect))
        except Exception:  # SDK cũ chưa có image_config
            cfg = types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"])
        return c.models.generate_content(model=IMAGE_FALLBACK_MODEL(), contents=prompt[:900], config=cfg)

    resp = _call(_go, "Tạo ảnh AI (Gemini)", tries=3)
    for cand in getattr(resp, "candidates", None) or []:
        for part in getattr(getattr(cand, "content", None), "parts", None) or []:
            data = getattr(getattr(part, "inline_data", None), "data", None)
            if data:
                return data
    raise AIError("Tạo ảnh AI: không có ảnh trả về (prompt có thể bị bộ lọc an toàn chặn).", "safety")


def generate_image_bytes(prompt: str, aspect: str = "16:9") -> bytes:
    from google.genai import types

    try:
        resp = _call(
            lambda c: c.models.generate_images(
                model=IMAGE_MODEL(),
                prompt=prompt[:900],
                config=types.GenerateImagesConfig(number_of_images=1, aspect_ratio=aspect),
            ),
            "Tạo ảnh AI",
            tries=3,
        )
    except AIError as exc:
        if exc.kind in ("sdk", "model"):  # Imagen không dùng được -> thử model ảnh của Gemini
            log.warning("Imagen không dùng được (%s), chuyển sang %s", exc.kind, IMAGE_FALLBACK_MODEL())
            return _gemini_image_bytes(prompt, aspect)
        raise
    imgs = getattr(resp, "generated_images", None) or []
    if not imgs or not getattr(imgs[0], "image", None) or not imgs[0].image.image_bytes:
        raise AIError("Tạo ảnh AI: không có ảnh trả về (prompt có thể bị bộ lọc an toàn chặn).", "safety")
    return imgs[0].image.image_bytes


# --------------------------------------------------------------------------- #
# 4) Video bằng Veo
# --------------------------------------------------------------------------- #
def generate_video_clip(prompt: str, out_path: str, aspect: str = "16:9", on_tick=None) -> str:
    """Tạo 1 clip ~8s, lưu ra out_path (.mp4). Chạy lâu (1-5 phút) -> chỉ gọi trong job nền.

    on_tick(giây_đã_chờ) được gọi mỗi lần hỏi trạng thái - pipeline dùng để cập nhật tiến độ và cho phép hủy job.
    """
    from google.genai import types

    def _start(asp):
        return _call(
            lambda c: c.models.generate_videos(
                model=VIDEO_MODEL(), prompt=prompt[:1400], config=types.GenerateVideosConfig(aspect_ratio=asp)
            ),
            "Veo",
            tries=3,
        )

    try:
        op = _start(aspect)
    except AIError as exc:
        if aspect != "16:9" and not exc.fatal and exc.kind != "safety":  # một số model Veo chưa hỗ trợ 9:16 -> quay 16:9 rồi cắt dọc bằng ffmpeg
            log.warning("Veo không nhận tỉ lệ %s, thử 16:9: %s", aspect, exc)
            op = _start("16:9")
        else:
            raise

    waited, poll_errors = 0, 0
    while not op.done:
        if waited > VIDEO_TIMEOUT:
            raise AIError("Veo xử lý quá lâu (>10 phút). Thử lại sau.", "timeout")
        time.sleep(VIDEO_POLL_SECONDS)
        waited += VIDEO_POLL_SECONDS
        if on_tick:
            on_tick(waited)
        try:
            op = _client().operations.get(op)
            poll_errors = 0
        except Exception as exc:  # noqa: BLE001 - lỗi mạng thoáng qua khi hỏi trạng thái không được làm hỏng cả cảnh
            if _is_closed(exc):
                _client(fresh=True)
            poll_errors += 1
            log.warning("Hỏi trạng thái Veo lỗi (%s/6): %s", poll_errors, str(exc)[:120])
            if poll_errors >= 6:
                raise friendly_error(exc, "Veo") from exc

    if getattr(op, "error", None):
        raise friendly_error(RuntimeError(f"{op.error}"), "Veo")
    vids = getattr(getattr(op, "response", None), "generated_videos", None) or []
    if not vids:
        raise AIError("Veo không trả về video (prompt có thể bị bộ lọc an toàn chặn). Hãy đổi mô tả.", "safety")
    video = vids[0].video

    def _download(c):
        if not getattr(video, "video_bytes", None):
            c.files.download(file=video)
        video.save(out_path)

    _call(_download, "Tải video Veo", tries=3)
    if not os.path.exists(out_path) or os.path.getsize(out_path) < 2000:
        raise AIError("Veo trả về file video rỗng/hỏng. Hãy thử lại.", "other")
    return out_path


# --------------------------------------------------------------------------- #
# 5) Giọng đọc (TTS) - tùy chọn
# --------------------------------------------------------------------------- #
def speak(text: str, out_wav: str, voice: str = "Kore") -> str:
    """Tạo giọng đọc, lỗi thì raise AIError (pipeline tự quyết định bỏ tiếng)."""
    from google.genai import types

    resp = _call(
        lambda c: c.models.generate_content(
            model=TTS_MODEL(),
            contents=text[:1500],
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))
                ),
            ),
        ),
        "Giọng đọc",
        tries=3,
    )
    try:
        pcm = resp.candidates[0].content.parts[0].inline_data.data
    except Exception as exc:  # noqa: BLE001
        raise AIError("Giọng đọc: Google không trả về âm thanh.", "other") from exc
    if not pcm:
        raise AIError("Giọng đọc: âm thanh rỗng.", "other")
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm)
    return out_wav


def synthesize_speech(text: str, out_wav: str, voice: str = "Kore") -> str | None:
    """Như speak() nhưng nuốt lỗi và trả None (video vẫn dựng được, chỉ không có tiếng)."""
    if not ai_available() or not text.strip():
        return None
    try:
        return speak(text, out_wav, voice)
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
        "description": str(data.get("description", "") or "")[:1500],
        "genres": [str(g)[:40] for g in (data.get("genres") or [])[:5]],
    }


# --------------------------------------------------------------------------- #
# 7) Chẩn đoán nhanh (nút "Kiểm tra AI" ở admin)
# --------------------------------------------------------------------------- #
def diagnose() -> dict:
    """Kiểm tra key + từng tên model có tồn tại không. Không tốn phí tạo ảnh/video."""
    out = {"has_key": ai_available(), "text": {}, "models": {}, "library": ""}
    try:
        import google.genai as g

        out["library"] = getattr(g, "__version__", "")
        try:
            if int(out["library"].split(".")[0]) >= 2:
                out["library_warning"] = "SDK google-genai >= 2 không gọi được Veo/Imagen bằng API key thường. Hãy ghim google-genai>=1.30,<2 trong requirements.txt."
        except Exception:
            pass
    except Exception as exc:  # noqa: BLE001
        out["text"] = {"ok": False, "error": f"Chưa cài thư viện google-genai: {exc}"}
        return out
    if not out["has_key"]:
        out["text"] = {"ok": False, "error": "Chưa đặt GEMINI_API_KEY."}
        return out
    t0 = time.time()
    try:
        resp = _call(lambda c: c.models.generate_content(model=TEXT_MODEL(), contents="Trả lời đúng 1 từ: OK"), "Kiểm tra", tries=2)
        out["text"] = {"ok": True, "ms": int((time.time() - t0) * 1000), "reply": (getattr(resp, "text", "") or "").strip()[:40]}
    except Exception as exc:  # noqa: BLE001
        out["text"] = {"ok": False, "error": str(exc)[:300]}
    wanted = {"Văn bản": TEXT_MODEL(), "Ảnh": IMAGE_MODEL(), "Video (Veo)": VIDEO_MODEL(), "Giọng đọc": TTS_MODEL()}
    try:
        names = set()
        for m in _client().models.list():
            names.add((getattr(m, "name", "") or "").replace("models/", ""))
        for label, name in wanted.items():
            out["models"][label] = {"name": name, "exists": name in names}
    except Exception as exc:  # noqa: BLE001
        for label, name in wanted.items():
            out["models"][label] = {"name": name, "exists": None}
        out["models_error"] = str(exc)[:200]
    return out
