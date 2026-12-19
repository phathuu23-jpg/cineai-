"""Lớp gọi AI (Gemini / Nano Banana / Omni / TTS) cho CINEAI.

Mọi hàm đều có chế độ dự phòng (không cần API key) để trang không bao giờ sập:
  - Viết kịch bản: không có key -> dùng khung kịch bản mẫu.
  - Ảnh: không có key -> thumbnail dựng bằng Pillow (xem media_tools.py).
  - Video: không có key -> dựng slideshow bằng ffmpeg (xem media_tools.py).

TỰ CHỌN MODEL (v4): Google đổi/ngừng model rất nhanh (Veo 2/3, Imagen 3/4, gemini-2.5-pro... đều đã bị gỡ).
Nên code không còn phụ thuộc cứng vào một tên model:
  1. Hỏi Google danh sách model đang có cho key của bạn (models.list), xếp hạng theo phiên bản mới nhất.
  2. Biến môi trường GEMINI_*_MODEL (nếu có) được thử ĐẦU TIÊN; nếu Google báo 404/"no longer available"
     thì tự chuyển sang model kế tiếp và nhớ model chạy được. => Không cần vào Render sửa tên model nữa.
  3. Video dùng Gemini Omni qua Interactions API (REST), tự dự phòng Veo nếu tài khoản còn Veo.

Biến môi trường (tùy chọn, để trống = tự động):
  GEMINI_API_KEY, GEMINI_TEXT_MODEL, GEMINI_IMAGE_MODEL, GEMINI_VIDEO_MODEL, GEMINI_TTS_MODEL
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

_ENV = {
    "text": "GEMINI_TEXT_MODEL",
    "image": "GEMINI_IMAGE_MODEL",
    "video": "GEMINI_VIDEO_MODEL",
    "tts": "GEMINI_TTS_MODEL",
}
# Danh sách dự phòng khi không hỏi được Google (mới nhất trước). Chỉ là gợi ý; danh sách thật lấy từ models.list.
_STATIC = {
    "text": ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3-flash-preview", "gemini-2.5-flash"],
    "image": ["gemini-3.1-flash-image", "gemini-3-pro-image", "gemini-2.5-flash-image"],
    "video": ["gemini-omni-1.2-flash", "gemini-omni-1.1-flash", "veo-3.1-fast-generate-001", "veo-3.1-generate-001"],
    "tts": ["gemini-3.8-flash-tts", "gemini-3.1-flash-tts-preview", "gemini-2.5-flash-preview-tts"],
}
API_BASE = "https://generativelanguage.googleapis.com/v1beta"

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
    if code == 404 or "not_found" in t or "is not found" in t or "not supported for" in t or "no longer available" in t or "deprecated" in t:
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
        "model": f"{what}: model không còn/không hỗ trợ (hệ thống sẽ tự thử model khác). Chi tiết: {short}",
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


# --------------------------------------------------------------------------- #
# Tự tìm model đang dùng được (hỏi Google + xếp hạng + nhớ model chạy được)
# --------------------------------------------------------------------------- #
_models_cache: dict = {"t": 0.0, "key": "", "names": [], "methods": {}, "error": ""}
_good: dict = {}        # kind -> model đã chạy thành công
_bad: set = set()       # model bị Google từ chối (404/no longer available)


def _configured(kind: str) -> str:
    return (os.getenv(_ENV[kind], "") or "").strip().replace("models/", "")


def list_models(force: bool = False) -> list:
    """Danh sách tên model Google cho key này (cache 30 phút). Lỗi -> [] (dùng danh sách dự phòng)."""
    import requests

    key = _api_key()
    now = time.time()
    c = _models_cache
    if not force and c["names"] and c["key"] == key and now - c["t"] < 1800:
        return c["names"]
    if not key:
        return []
    names, methods, token, err = [], {}, "", ""
    try:
        for _ in range(6):
            params = {"pageSize": 1000}
            if token:
                params["pageToken"] = token
            r = requests.get(f"{API_BASE}/models", params=params, headers={"x-goog-api-key": key}, timeout=20)
            if r.status_code != 200:
                err = f"HTTP {r.status_code}: {r.text[:160]}"
                break
            data = r.json()
            for m in data.get("models", []):
                n = (m.get("name") or "").replace("models/", "")
                if n:
                    names.append(n)
                    methods[n] = m.get("supportedGenerationMethods") or []
            token = data.get("nextPageToken") or ""
            if not token:
                break
    except Exception as exc:  # noqa: BLE001
        err = str(exc)[:160]
    c.update({"t": now, "key": key, "error": err})
    if names:
        c.update({"names": names, "methods": methods})
    return c["names"]


def _ver(name: str) -> tuple:
    m = re.search(r"(\d+(?:\.\d+)*)", name)
    return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)


def _rank(kind: str, names: list) -> list:
    out = []
    for n in names:
        low = n.lower()
        if kind == "text":
            if not re.match(r"^gemini-\d+(\.\d+)?-flash(-lite)?(-preview[\w.-]*)?$", low):
                continue
            if any(x in low for x in ("image", "tts", "live", "audio", "omni")):
                continue
            key = ("lite" in low, tuple(-x for x in _ver(low)), "preview" in low)
        elif kind == "image":
            if not (low.startswith("gemini-") and "image" in low) or any(x in low for x in ("live", "tts", "audio")):
                continue
            key = ("lite" in low, tuple(-x for x in _ver(low)), "preview" in low)
        elif kind == "tts":
            if not (low.startswith("gemini-") and "tts" in low):
                continue
            key = ("lite" in low, tuple(-x for x in _ver(low)), "preview" in low)
        else:  # video
            if "omni" in low and "flash" in low:
                key = (0, tuple(-x for x in _ver(low)), "preview" in low)
            elif low.startswith("veo-"):
                key = (1, tuple(-x for x in _ver(low)), "preview" in low)
            else:
                continue
        out.append((key, n))
    out.sort(key=lambda t: t[0])
    return [n for _, n in out]


def model_candidates(kind: str, limit: int = 5) -> list:
    """Thứ tự thử: model đã chạy được -> biến môi trường -> danh sách xếp hạng từ Google -> danh sách dự phòng.

    Nếu hỏi được Google và biến môi trường trỏ tới model KHÔNG có trong danh sách (đã bị gỡ, vd veo-2.0, imagen-3.0)
    thì bỏ qua biến đó luôn. Riêng video: Omni có thể không nằm trong models.list nên danh sách dự phòng không bị lọc.
    """
    try:
        names = list_models()
    except Exception:  # noqa: BLE001
        names = []
    cfg = _configured(kind)
    cands = []
    if _good.get(kind):
        cands.append(_good[kind])
    if cfg and cfg not in _bad and (not names or cfg in names or (kind == "video" and "omni" in cfg.lower())):
        cands.append(cfg)
    cands += [n for n in _rank(kind, names) if n not in _bad]
    for n in _STATIC[kind]:
        if n in _bad:
            continue
        if kind == "video" or not names or n in names:
            cands.append(n)
    seen, uniq = set(), []
    for n in cands:
        if n and n not in seen:
            seen.add(n)
            uniq.append(n)
    if not uniq:  # mọi thứ đều bị loại -> cho thử lại từ đầu thay vì kẹt vĩnh viễn
        _bad.clear()
        uniq = list(_STATIC[kind])
    return uniq[:limit]


def _try_models(kind: str, fn, what: str, tries: int = 3):
    """Chạy fn(client, model) lần lượt với từng model ứng viên; 404/hết quota riêng của model -> thử model kế tiếp."""
    last: AIError | None = None
    tried = []
    for model in model_candidates(kind):
        try:
            res = _call(lambda c, m=model: fn(c, m), what, tries=tries)
            if _good.get(kind) != model:
                log.info("%s: dùng model %s", what, model)
            _good[kind] = model
            return res
        except AIError as exc:
            last = exc
            tried.append(model)
            if exc.kind == "model":
                _bad.add(model)
                if _good.get(kind) == model:
                    _good.pop(kind, None)
                continue
            if exc.kind == "quota" and len(tried) < 3:
                continue
            raise
    msg = f"{what}: đã thử các model {', '.join(tried) or '(không có)'} nhưng đều không dùng được. " \
          "Kiểm tra GEMINI_API_KEY còn hiệu lực và tài khoản có quyền dùng model này (bấm 🩺 Kiểm tra AI)."
    raise AIError(msg, "model") from last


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
        resp = _try_models(
            "text",
            lambda c, m: c.models.generate_content(
                model=m,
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
def _extract_image(resp):
    for cand in getattr(resp, "candidates", None) or []:
        for part in getattr(getattr(cand, "content", None), "parts", None) or []:
            data = getattr(getattr(part, "inline_data", None), "data", None)
            if data:
                return data
    return None


def generate_image_bytes(prompt: str, aspect: str = "16:9") -> bytes:
    """Ảnh AI: model ảnh Gemini (Nano Banana) mới nhất; Imagen chỉ còn là đường dự phòng cuối."""
    from google.genai import types

    def _go(c, model):
        try:
            cfg = types.GenerateContentConfig(response_modalities=["IMAGE"], image_config=types.ImageConfig(aspect_ratio=aspect))
        except Exception:  # SDK cũ chưa có image_config
            cfg = types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"])
        return c.models.generate_content(model=model, contents=prompt[:900], config=cfg)

    try:
        resp = _try_models("image", _go, "Tạo ảnh AI", tries=3)
        data = _extract_image(resp)
        if data:
            return data
        raise AIError("Tạo ảnh AI: không có ảnh trả về (prompt có thể bị bộ lọc an toàn chặn).", "safety")
    except AIError as exc:
        if exc.kind not in ("model", "sdk"):
            raise
        imagen = [n for n in list_models() if n.startswith("imagen-")]
        if not imagen:
            raise
        log.warning("Model ảnh Gemini không dùng được (%s), thử %s", exc, imagen[0])
        resp = _call(
            lambda c: c.models.generate_images(
                model=imagen[0], prompt=prompt[:900], config=types.GenerateImagesConfig(number_of_images=1, aspect_ratio=aspect)
            ),
            "Tạo ảnh AI (Imagen)",
            tries=2,
        )
        imgs = getattr(resp, "generated_images", None) or []
        if not imgs or not getattr(imgs[0], "image", None) or not imgs[0].image.image_bytes:
            raise AIError("Tạo ảnh AI: không có ảnh trả về.", "safety") from exc
        return imgs[0].image.image_bytes


# --------------------------------------------------------------------------- #
# 4) Video bằng Veo
# --------------------------------------------------------------------------- #
class _HttpErr(Exception):
    """Lỗi HTTP từ REST - có .code để _classify nhận ra 404/429/403."""

    def __init__(self, code: int, body: str):
        super().__init__(f"{code}: {body[:400]}")
        self.code = code


def _find_video(node):
    """Tìm khối video (data base64 hoặc uri) ở bất kỳ chỗ nào trong JSON trả về của Interactions API."""
    if isinstance(node, dict):
        if node.get("type") == "video" and (node.get("data") or node.get("uri")):
            return node
        ov = node.get("output_video")
        if isinstance(ov, dict) and (ov.get("data") or ov.get("uri")):
            return ov
        for v in node.values():
            r = _find_video(v)
            if r:
                return r
    elif isinstance(node, list):
        for v in node:
            r = _find_video(v)
            if r:
                return r
    return None


def _omni_request(model: str, prompt: str, aspect: str, duration: int, image_b64: str | None = None) -> bytes:
    """Gọi Gemini Omni (Interactions API) bằng REST - không phụ thuộc phiên bản SDK. Trả về bytes mp4."""
    import base64
    import requests

    key = _api_key()
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    fmt = {"type": "video", "aspect_ratio": aspect if aspect in ("9:16", "16:9") else "16:9", "duration": f"{max(3, min(int(duration), 15))}s"}
    inp = prompt[:1800]
    if image_b64:
        inp = [{"type": "image", "data": image_b64, "mime_type": "image/jpeg"}, {"type": "text", "text": prompt[:1800]}]
    body = {"model": model, "input": inp, "response_format": fmt}
    r = requests.post(f"{API_BASE}/interactions", headers=headers, json=body, timeout=(15, 600))
    if r.status_code >= 400 and "duration" in r.text.lower() and "duration" in fmt:
        fmt.pop("duration")  # model không nhận duration -> để mặc định
        r = requests.post(f"{API_BASE}/interactions", headers=headers, json=body, timeout=(15, 600))
    if r.status_code >= 400:
        raise _HttpErr(r.status_code, r.text)
    data = r.json()
    # có thể trả về trạng thái đang chạy -> hỏi lại tới khi xong
    waited = 0
    while not _find_video(data) and str(data.get("status", "")).lower() in ("in_progress", "queued", "running", "pending") and data.get("id"):
        if waited > VIDEO_TIMEOUT:
            raise AIError("Omni xử lý quá lâu (>10 phút). Thử lại sau.", "timeout")
        time.sleep(VIDEO_POLL_SECONDS)
        waited += VIDEO_POLL_SECONDS
        g = requests.get(f"{API_BASE}/interactions/{data['id']}", headers=headers, timeout=60)
        if g.status_code >= 400:
            raise _HttpErr(g.status_code, g.text)
        data = g.json()
    if str(data.get("status", "")).lower() in ("failed", "cancelled", "error"):
        raise _HttpErr(400, f"{data.get('error') or data}")
    vid = _find_video(data)
    if not vid:
        raise AIError("Omni không trả về video (prompt có thể bị bộ lọc an toàn chặn). Hãy đổi mô tả.", "safety")
    if vid.get("data"):
        return base64.b64decode(vid["data"])
    uri = vid["uri"]
    d = requests.get(uri, headers={"x-goog-api-key": key}, timeout=300, allow_redirects=True)
    if d.status_code >= 400:
        raise _HttpErr(d.status_code, d.text)
    return d.content


def _run_with_ticks(work, on_tick):
    """Chạy work() ở luồng riêng, gọi on_tick(giây) mỗi ~10s để cập nhật tiến độ/cho phép hủy job."""
    box: dict = {}

    def _t():
        try:
            box["v"] = work()
        except BaseException as exc:  # noqa: BLE001
            box["e"] = exc

    th = threading.Thread(target=_t, daemon=True)
    th.start()
    waited = 0
    while th.is_alive():
        th.join(VIDEO_POLL_SECONDS)
        if th.is_alive():
            waited += VIDEO_POLL_SECONDS
            if on_tick:
                on_tick(waited)  # có thể raise JobCancelled -> bỏ luồng nền
            if waited > VIDEO_TIMEOUT + 60:
                raise AIError("Xử lý video quá lâu (>10 phút). Thử lại sau.", "timeout")
    if "e" in box:
        raise box["e"]
    return box["v"]


def _veo_clip(model: str, prompt: str, out_path: str, aspect: str, on_tick=None) -> str:
    """Dự phòng: Veo qua SDK (chỉ dùng nếu tài khoản vẫn còn Veo)."""
    from google.genai import types

    op = _call(
        lambda c: c.models.generate_videos(model=model, prompt=prompt[:1400], config=types.GenerateVideosConfig(aspect_ratio=aspect)),
        "Veo", tries=2,
    )
    waited = 0
    while not op.done:
        if waited > VIDEO_TIMEOUT:
            raise AIError("Veo xử lý quá lâu (>10 phút). Thử lại sau.", "timeout")
        time.sleep(VIDEO_POLL_SECONDS)
        waited += VIDEO_POLL_SECONDS
        if on_tick:
            on_tick(waited)
        op = _client().operations.get(op)
    if getattr(op, "error", None):
        raise friendly_error(RuntimeError(f"{op.error}"), "Veo")
    vids = getattr(getattr(op, "response", None), "generated_videos", None) or []
    if not vids:
        raise AIError("Veo không trả về video (prompt có thể bị bộ lọc an toàn chặn).", "safety")
    video = vids[0].video

    def _download(c):
        if not getattr(video, "video_bytes", None):
            c.files.download(file=video)
        video.save(out_path)

    _call(_download, "Tải video Veo", tries=3)
    return out_path


def generate_video_clip(prompt: str, out_path: str, aspect: str = "16:9", on_tick=None, duration: int = 8) -> str:
    """Tạo 1 clip (mặc định ~8s) lưu ra out_path (.mp4). Chạy lâu (1-5 phút) -> chỉ gọi trong job nền.

    Dùng Gemini Omni (model video hiện hành); nếu model bị gỡ sẽ tự thử model khác, cuối cùng mới tới Veo.
    on_tick(giây_đã_chờ) được gọi định kỳ để pipeline cập nhật tiến độ và cho phép hủy job.
    """
    if not ai_available():
        raise AIUnavailable("Chưa đặt GEMINI_API_KEY nên chưa tạo được video AI.")
    full_prompt = (prompt.strip() + ". Single continuous cinematic shot, no scene cuts, no on-screen text, no dialogue, no subtitles.")[:1800]
    last: AIError | None = None
    tried = []
    for model in model_candidates("video", limit=5):
        try:
            if model.startswith("veo-"):
                data = None
                _run_with_ticks(lambda m=model: _veo_clip(m, prompt, out_path, aspect, None), on_tick)
            else:
                data = _run_with_ticks(lambda m=model: _omni_request(m, full_prompt, aspect, duration), on_tick)
                with open(out_path, "wb") as f:
                    f.write(data)
            if not os.path.exists(out_path) or os.path.getsize(out_path) < 2000:
                raise AIError("AI trả về file video rỗng/hỏng. Hãy thử lại.", "other")
            _good["video"] = model
            return out_path
        except AIError as exc:
            last = exc
        except Exception as exc:  # noqa: BLE001
            if exc.__class__.__name__ == "JobCancelled":
                raise
            last = friendly_error(exc, "Tạo video AI")
            if last.kind == "network" and not _is_closed(exc):
                # lỗi mạng thoáng qua: thử lại đúng model này 1 lần
                try:
                    time.sleep(5)
                    data = _run_with_ticks(lambda m=model: _omni_request(m, full_prompt, aspect, duration), on_tick) if not model.startswith("veo-") else None
                    if data:
                        with open(out_path, "wb") as f:
                            f.write(data)
                        _good["video"] = model
                        return out_path
                except Exception as exc2:  # noqa: BLE001
                    if exc2.__class__.__name__ == "JobCancelled":
                        raise
                    last = friendly_error(exc2, "Tạo video AI")
        tried.append(model)
        if last and last.kind in ("model", "sdk"):
            _bad.add(model)
            if _good.get("video") == model:
                _good.pop("video", None)
            continue
        if last and last.kind == "quota" and len(tried) < 2 and not last.fatal:
            continue
        raise last
    raise AIError(
        f"Tạo video AI: đã thử {', '.join(tried) or 'các model video'} nhưng tài khoản/key chưa dùng được. "
        "Video AI cần API key có bật thanh toán (Gemini Omni). Bấm 🩺 Kiểm tra AI để xem chi tiết; "
        "trong lúc chờ, hệ thống vẫn dựng video bằng ảnh + giọng đọc.", "model") from last


# --------------------------------------------------------------------------- #
# 5) Giọng đọc (TTS) - tùy chọn
# --------------------------------------------------------------------------- #
def speak(text: str, out_wav: str, voice: str = "Kore") -> str:
    """Tạo giọng đọc, lỗi thì raise AIError (pipeline tự quyết định bỏ tiếng)."""
    from google.genai import types

    resp = _try_models(
        "tts",
        lambda c, m: c.models.generate_content(
            model=m,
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
    """Kiểm tra key + tự dò model hiện hành. Không tốn phí tạo ảnh/video."""
    out = {"has_key": ai_available(), "text": {}, "models": {}, "library": ""}
    try:
        import google.genai as g

        out["library"] = getattr(g, "__version__", "")
    except Exception as exc:  # noqa: BLE001
        out["text"] = {"ok": False, "error": f"Chưa cài thư viện google-genai: {exc}"}
        return out
    if not out["has_key"]:
        out["text"] = {"ok": False, "error": "Chưa đặt GEMINI_API_KEY."}
        return out
    _bad.clear()  # cho phép dò lại mọi model khi người quản trị bấm kiểm tra
    names = list_models(force=True)
    out["models_error"] = _models_cache.get("error", "") if not names else ""
    out["model_count"] = len(names)
    t0 = time.time()
    try:
        resp = _try_models("text", lambda c, m: c.models.generate_content(model=m, contents="Trả lời đúng 1 từ: OK"), "Kiểm tra", tries=2)
        out["text"] = {"ok": True, "ms": int((time.time() - t0) * 1000), "reply": (getattr(resp, "text", "") or "").strip()[:40], "model": _good.get("text", "")}
    except Exception as exc:  # noqa: BLE001
        out["text"] = {"ok": False, "error": str(exc)[:300]}
    labels = {"text": "Văn bản", "image": "Ảnh", "video": "Video", "tts": "Giọng đọc"}
    for kind, label in labels.items():
        cands = model_candidates(kind)
        cfg = _configured(kind)
        use = _good.get(kind) or (cands[0] if cands else "")
        out["models"][label] = {
            "name": use,
            "configured": cfg,
            "replaced": bool(cfg and cfg != use),
            "exists": (True if use in names else (None if use.startswith("gemini-omni") else False)) if names else None,
            "candidates": cands[:4],
        }
    return out
