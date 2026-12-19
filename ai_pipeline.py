"""Các job nền (chạy trong thread) cho: video review AI, phim AI, thumbnail tự động.

Trạng thái job lưu ở bảng ai_jobs -> giao diện hỏi /admin/ai/jobs mỗi vài giây để hiện tiến độ.
Chỉ chạy 1 job tại một thời điểm (max_workers=1) để không quá tải RAM/CPU gói miễn phí.

Nguyên tắc chống lỗi (video "không bao giờ chết vì một chi tiết nhỏ"):
  * Mỗi cảnh có chuỗi dự phòng:  Veo -> ảnh AI -> poster/ảnh nền -> nền gradient.  Giọng đọc lỗi -> dựng không tiếng.
  * Một dịch vụ lỗi nặng (hết quota, sai key, sai model) -> tự tắt dịch vụ đó cho các cảnh còn lại, khỏi chờ vô ích.
  * ffmpeg lỗi ở một cảnh -> dựng lại bằng chế độ an toàn (ảnh tĩnh); nếu Cloudinary lỗi -> lưu cục bộ.
  * Mọi sự cố nhỏ được ghi vào `warnings` và hiện ở giao diện, không nuốt im lặng.
  * Job có thể HỦY giữa chừng (kể cả lúc đang chờ Veo) và CHẠY LẠI bằng 1 nút.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace

from PIL import Image

import ai_engine as ai
import media_tools as mt
from storage import is_cloudinary_ready, upload_path_to_cloudinary

log = logging.getLogger("cineai.pipeline")
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-job")
_pending: set[int] = set()  # job đã gửi vào hàng đợi / đang chạy trong tiến trình này
_pending_lock = threading.Lock()


class JobCancelled(Exception):
    pass


def submit(ctx: SimpleNamespace, job_id: int) -> None:
    with _pending_lock:
        _pending.add(job_id)
    _executor.submit(_run, ctx, job_id)


def is_pending(job_id: int) -> bool:
    with _pending_lock:
        return job_id in _pending


# --------------------------------------------------------------------------- #
# Khung chạy job
# --------------------------------------------------------------------------- #
def _error_text(exc: Exception) -> str:
    if isinstance(exc, (ai.AIError, ai.AIUnavailable, ValueError)):
        return str(exc)
    if isinstance(exc, RuntimeError):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


def _run(ctx, job_id: int) -> None:
    try:
        with ctx.app.app_context():
            job = ctx.db.session.get(ctx.AIJob, job_id)
            if not job or job.status == "cancelled":
                return
            t0 = time.time()
            warns: list[str] = []
            job.status, job.progress, job.message = "running", 3, "Đang bắt đầu..."
            job.updated_at = datetime.utcnow()
            ctx.db.session.commit()
            try:
                params = json.loads(job.params or "{}")
                runner = {"review": _review, "movie": _movie, "thumbnail": _thumbnail, "thumbnail_batch": _thumbnail_batch}[job.kind]
                result = runner(ctx, job, params, warns) or {}
                result["warnings"] = warns[:20]
                result["elapsed"] = int(time.time() - t0)
                ctx.db.session.refresh(job)
                job.status, job.progress = "done", 100
                job.message = "Hoàn tất!" if not warns else f"Hoàn tất (có {len(warns)} cảnh báo, xem chi tiết)."
                job.result = json.dumps(result, ensure_ascii=False)
            except JobCancelled:
                ctx.db.session.rollback()
                job = ctx.db.session.get(ctx.AIJob, job_id)
                job.status, job.message = "cancelled", "Đã hủy theo yêu cầu."
            except Exception as exc:  # noqa: BLE001 - mọi lỗi đều phải hiện cho admin
                ctx.db.session.rollback()
                log.exception("Job %s lỗi", job_id)
                job = ctx.db.session.get(ctx.AIJob, job_id)
                job.status, job.message = "error", _error_text(exc)[:550]
                job.result = json.dumps({"warnings": warns[:20], "elapsed": int(time.time() - t0)}, ensure_ascii=False)
            job.updated_at = datetime.utcnow()
            ctx.db.session.commit()
    except Exception:  # noqa: BLE001 - tuyệt đối không để thread chết im lặng
        log.exception("Khung chạy job %s gặp lỗi nghiêm trọng", job_id)
    finally:
        with _pending_lock:
            _pending.discard(job_id)


def _alive(ctx, job) -> None:
    """Đọc lại trạng thái từ DB: nếu admin bấm Hủy thì dừng ngay."""
    ctx.db.session.refresh(job)
    if job.status == "cancelled":
        raise JobCancelled()


def _step(ctx, job, pct: int, msg: str) -> None:
    _alive(ctx, job)
    job.progress, job.message, job.updated_at = int(pct), msg[:580], datetime.utcnow()
    ctx.db.session.commit()


def _warn(warns: list[str], msg: str) -> None:
    log.warning(msg)
    if msg not in warns:
        warns.append(msg[:300])


# --------------------------------------------------------------------------- #
# Lưu file: Cloudinary nếu có (thử lại 3 lần), không thì static/generated
# --------------------------------------------------------------------------- #
def _publish_file(path: str, kind: str, warns: list[str] | None = None) -> str:
    if is_cloudinary_ready():
        last = None
        for attempt in range(3):
            try:
                return upload_path_to_cloudinary(path, resource_type="video" if kind == "video" else "image")
            except Exception as exc:  # noqa: BLE001
                last = exc
                log.warning("Upload Cloudinary lỗi (lần %s): %s", attempt + 1, exc)
                time.sleep(2 * (attempt + 1))
        if warns is not None:
            _warn(warns, f"Cloudinary lỗi ({str(last)[:120]}) - đã lưu tạm trên server (có thể mất khi Render khởi động lại).")
    with open(path, "rb") as fh:
        data = fh.read()
    ext = os.path.splitext(path)[1] or (".mp4" if kind == "video" else ".jpg")
    return mt.save_generated(data, f"{uuid.uuid4().hex}{ext}")


def _youtube_thumb(url: str) -> Image.Image | None:
    m = re.search(r"(?:youtu\.be/|v=|/embed/|/shorts/)([A-Za-z0-9_-]{11})", url or "")
    if not m:
        return None
    for q in ("maxresdefault", "hqdefault"):
        img = mt.fetch_image(f"https://img.youtube.com/vi/{m.group(1)}/{q}.jpg")
        if img and img.size[0] > 480:
            return img
    return None


def _movie_prompt(m) -> str:
    return (
        f"Cinematic movie key art for a film titled '{m.title}', genre {m.genre or 'drama'}. "
        f"{(m.description or '')[:300]} Dramatic lighting, high detail, no text, no watermark."
    )


# --------------------------------------------------------------------------- #
# Thumbnail
# --------------------------------------------------------------------------- #
def _pick_base(m, source: str, warns: list[str] | None = None, samples: int = 6) -> tuple[Image.Image | None, str]:
    """Trả về (ảnh nền, nguồn thực tế dùng)."""
    order = {"auto": ["poster", "youtube", "frame", "ai"], "poster": ["poster"], "frame": ["youtube", "frame"], "ai": ["ai"]}.get(source, ["poster"])
    for src in order:
        if src == "poster":
            img = mt.fetch_image(m.banner_url or m.poster_url or "")
            if img:
                return img, "ảnh gốc"
        elif src == "youtube":
            img = _youtube_thumb(m.video_url or "")
            if img:
                return img, "khung hình YouTube"
        elif src == "frame":
            img = mt.extract_best_frame(m.video_url or "", samples=samples)
            if img:
                return img, "khung hình đẹp nhất trong video"
        elif src == "ai" and ai.ai_available():
            try:
                return Image.open(io.BytesIO(ai.generate_image_bytes(_movie_prompt(m), "16:9"))).convert("RGB"), "ảnh AI"
            except Exception as exc:  # noqa: BLE001
                log.warning("Tạo ảnh AI lỗi, dùng nền mặc định: %s", exc)
                if warns is not None:
                    _warn(warns, f"Ảnh AI lỗi: {str(exc)[:160]}")
    return None, "nền gradient"


def make_thumbnails_for_movie(m, source: str = "auto", theme: str = "auto", warns: list[str] | None = None, samples: int = 6) -> dict:
    base, used = _pick_base(m, source, warns, samples)
    if theme == "auto":
        theme = ["gold", "fire", "neon"][(m.id or 0) % 3]
    badge = m.badge_text or ""
    sub = " • ".join(x for x in [m.genre, str(m.release_year or "")] if x)
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for key, size in (("banner", (1280, 720)), ("poster", (720, 1080))):
            img = mt.make_thumbnail(m.title, base, size, badge=badge, subtitle=sub, theme=theme)
            path = os.path.join(tmp, f"{key}.jpg")
            img.save(path, "JPEG", quality=88, optimize=True)
            out[key] = _publish_file(path, "image", warns)
    out.update({"source": used, "theme": theme})
    return out


def _thumbnail(ctx, job, p, warns) -> dict:
    m = ctx.db.session.get(ctx.Movie, int(p["movie_id"]))
    if not m:
        raise ValueError("Không tìm thấy phim.")
    _step(ctx, job, 15, f"Đang chọn ảnh nền cho '{m.title}'...")
    res = make_thumbnails_for_movie(m, p.get("source", "auto"), p.get("theme", "auto"), warns)
    if p.get("apply"):
        m.poster_url, m.banner_url, m.updated_at = res["poster"], res["banner"], datetime.utcnow()
        ctx.db.session.commit()
        res["applied"] = True
    job.movie_id = m.id
    ctx.db.session.commit()
    res["movie_id"] = m.id
    return res


def _thumbnail_batch(ctx, job, p, warns) -> dict:
    """Tạo thumbnail cho tất cả phim đang thiếu poster. Lỗi từng phim được ghi lại, không nuốt im lặng."""
    q = ctx.Movie.query.filter(ctx.db.or_(ctx.Movie.poster_url.is_(None), ctx.Movie.poster_url == ""))
    movies = q.order_by(ctx.Movie.id.desc()).limit(int(p.get("limit", 30))).all()
    if not movies:
        return {"count": 0, "total": 0}
    done, errors = 0, []
    for i, m in enumerate(movies):
        _step(ctx, job, 5 + int(90 * i / len(movies)), f"({i + 1}/{len(movies)}) {m.title}")
        try:
            res = make_thumbnails_for_movie(m, "auto", "auto", warns, samples=3)
            m.poster_url, m.banner_url, m.updated_at = res["poster"], res["banner"], datetime.utcnow()
            ctx.db.session.commit()
            done += 1
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            ctx.db.session.rollback()
            log.exception("Thumbnail lỗi cho phim %s", m.id)
            errors.append(f"{m.title[:40]}: {_error_text(exc)[:140]}")
            job = ctx.db.session.get(ctx.AIJob, job.id)
    if done == 0:
        raise RuntimeError(f"Không tạo được thumbnail nào. Lỗi đầu tiên: {errors[0] if errors else 'không rõ'}")
    for e in errors[:8]:
        _warn(warns, e)
    return {"count": done, "total": len(movies)}


# --------------------------------------------------------------------------- #
# Dựng cảnh an toàn: thử hiệu ứng zoom -> ảnh tĩnh -> nền gradient
# --------------------------------------------------------------------------- #
def _fallback_bg(base_img, size, theme: str, path: str) -> str:
    img = mt.blur_fit(base_img, size) if base_img is not None else mt._gradient_bg(size, mt.THEMES[theme]["accent"])
    img.save(path, quality=90)
    return path


def _build_scene_safe(bg, ov_path, out_path, dur, size, wav, tmp, base_img, theme, idx, warns) -> str:
    attempts = [dict(kenburns=True), dict(kenburns=False)]
    for n, opts in enumerate(attempts):
        try:
            return mt.build_scene_clip(bg, ov_path, out_path, dur, size, audio=wav, **opts)
        except Exception as exc:  # noqa: BLE001
            _warn(warns, f"Cảnh {idx + 1}: dựng lỗi ({str(exc)[-120:]}), thử chế độ an toàn.")
    # lần cuối: bỏ nền cũ (có thể hỏng), dùng nền gradient + bỏ tiếng nếu cần
    safe_bg = _fallback_bg(None, size, theme, os.path.join(tmp, f"safe{idx}.jpg"))
    return mt.build_scene_clip(safe_bg, ov_path, out_path, dur, size, audio=wav, kenburns=False)


# --------------------------------------------------------------------------- #
# Video review (9:16)
# --------------------------------------------------------------------------- #
def _auto_poster(final_video: str, title: str, tmp: str, warns) -> tuple[str, str]:
    """Review không có poster -> tự tạo poster/banner từ khung hình đẹp nhất của chính video."""
    try:
        frame = mt.extract_best_frame(final_video, samples=4)
        if frame is None:
            return "", ""
        urls = {}
        for key, size in (("banner", (1280, 720)), ("poster", (720, 1080))):
            pth = os.path.join(tmp, f"auto_{key}.jpg")
            mt.make_thumbnail(title, frame, size, badge="Review AI", theme="gold").save(pth, quality=88)
            urls[key] = _publish_file(pth, "image", warns)
        return urls["poster"], urls["banner"]
    except Exception as exc:  # noqa: BLE001
        _warn(warns, f"Không tự tạo được poster: {str(exc)[:120]}")
        return "", ""


def _review(ctx, job, p, warns) -> dict:
    if p.get("movie_id"):
        m = ctx.db.session.get(ctx.Movie, int(p["movie_id"]))
        if not m:
            raise ValueError("Không tìm thấy phim.")
        title, genre, desc, base_url = m.title, m.genre or "", m.description or "", (m.poster_url or m.banner_url or "")
    else:
        m = None
        title = (p.get("title") or "").strip()
        if not title:
            raise ValueError("Thiếu tên phim cần review.")
        genre, desc, base_url = p.get("genre", ""), p.get("description", ""), ""

    if not mt.ffmpeg_ok():
        raise RuntimeError("Máy chủ chưa cài ffmpeg nên chưa dựng được video (cần deploy bằng Docker - xem README_NANGCAP.md).")

    ai_on = ai.ai_available()
    use_veo = bool(p.get("use_veo")) and ai_on
    want_voice = bool(p.get("voice", True)) and ai_on
    theme = p.get("theme", "gold") if p.get("theme") in mt.THEMES else "gold"
    size = (720, 1280)
    dead = {"veo": False, "img": False, "tts": False}  # dịch vụ nào lỗi nặng thì tắt cho các cảnh sau
    fails = {"veo": 0, "img": 0, "tts": 0}  # lỗi liên tiếp: >= 2 lần thì tắt dịch vụ đó, khỏi chờ thử lại vô ích ở các cảnh sau
    used = {"veo": 0, "img": 0, "tts": 0}  # số cảnh thực sự dùng được từng dịch vụ (để báo đúng chế độ dựng)

    _step(ctx, job, 8, "Đang viết kịch bản review...")
    script = ai.write_review_script(title, genre, desc, p.get("tone", "hào hứng"), int(p.get("seconds", 45)))
    if script.get("note"):
        _warn(warns, script["note"])
    scenes = script["scenes"]
    scenes[0]["caption"] = scenes[0].get("caption") or script["hook"]

    base_img = mt.fetch_image(base_url) if base_url else None
    if base_img is None and m is not None:
        base_img = _youtube_thumb(m.video_url or "")

    clips: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, sc in enumerate(scenes):
            pct = 12 + int(70 * i / len(scenes))
            _step(ctx, job, pct, f"Dựng cảnh {i + 1}/{len(scenes)}...")
            bg = None

            if use_veo and not dead["veo"]:
                try:
                    _step(ctx, job, pct, f"AI đang quay cảnh {i + 1}/{len(scenes)} (1-5 phút)...")
                    bg = ai.generate_video_clip(
                        sc["visual_prompt"] or title, os.path.join(tmp, f"v{i}.mp4"), aspect="9:16",
                        on_tick=lambda w, i=i, pct=pct: _step(ctx, job, pct, f"AI đang quay cảnh {i + 1}/{len(scenes)}... đã chờ {w // 60}p{w % 60:02d}s"),
                    )
                    used["veo"] += 1
                except JobCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    _warn(warns, f"Cảnh {i + 1}: Video AI lỗi - {str(exc)[:160]}; dùng ảnh thay thế.")
                    fails["veo"] += 1
                    dead["veo"] = bool(getattr(exc, "fatal", False)) or fails["veo"] >= 2

            if bg is None and ai_on and not dead["img"] and sc["visual_prompt"]:
                try:
                    data = ai.generate_image_bytes(sc["visual_prompt"], "9:16")
                    bg = os.path.join(tmp, f"i{i}.jpg")
                    Image.open(io.BytesIO(data)).convert("RGB").save(bg, quality=92)  # chuẩn hóa JPEG thật
                    used["img"] += 1
                except JobCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    bg = None
                    _warn(warns, f"Cảnh {i + 1}: ảnh AI lỗi - {str(exc)[:140]}; dùng poster/nền mặc định.")
                    fails["img"] += 1
                    dead["img"] = bool(getattr(exc, "fatal", False)) or fails["img"] >= 2

            if bg is None:
                bg = _fallback_bg(base_img, size, theme, os.path.join(tmp, f"b{i}.jpg"))

            wav = None
            if want_voice and not dead["tts"] and sc["narration"].strip():
                try:
                    wav = ai.speak(sc["narration"], os.path.join(tmp, f"a{i}.wav"))
                    used["tts"] += 1
                except Exception as exc:  # noqa: BLE001
                    _warn(warns, f"Cảnh {i + 1}: giọng đọc lỗi - {str(exc)[:140]}; dựng không tiếng.")
                    fails["tts"] += 1
                    dead["tts"] = bool(getattr(exc, "fatal", False)) or fails["tts"] >= 2
                    wav = None
            dur = max(4.0, mt.wav_duration(wav) + 0.4) if wav else max(4.0, min(8.0, len(sc["narration"]) / 14 + 2))

            ov_path = os.path.join(tmp, f"o{i}.png")
            mt.caption_overlay(sc["caption"] or sc["narration"], size, theme).save(ov_path)
            clips.append(_build_scene_safe(bg, ov_path, os.path.join(tmp, f"c{i}.mp4"), dur, size, wav, tmp, base_img, theme, i, warns))

        # cảnh kết: CTA
        _step(ctx, job, 85, "Ghép video...")
        end_bg = _fallback_bg(base_img, size, theme, os.path.join(tmp, "end.jpg"))
        end_ov = os.path.join(tmp, "end.png")
        mt.caption_overlay(script["cta"], size, theme).save(end_ov)
        clips.append(_build_scene_safe(end_bg, end_ov, os.path.join(tmp, "cend.mp4"), 3.5, size, None, tmp, base_img, theme, len(scenes), warns))

        final = os.path.join(tmp, "review.mp4")
        mt.concat_clips(clips, final)
        _step(ctx, job, 92, "Đang lưu video...")
        duration = mt.probe_duration(final)
        size_mb = round(os.path.getsize(final) / 1_048_576, 1)
        video_url = _publish_file(final, "video", warns)

        poster, banner = (m.poster_url if m else "") or "", (m.banner_url if m else "") or ""
        if p.get("publish") and not poster:
            _step(ctx, job, 96, "Đang tạo poster tự động...")
            poster, banner = _auto_poster(final, f"Review: {title}", tmp, warns)

    mode = "Veo" if used["veo"] else ("ảnh AI" if used["img"] else "slideshow từ poster")
    if used["tts"]:
        mode += " + giọng đọc AI"
    result = {"video_url": video_url, "script": script, "mode": mode, "duration": round(duration, 1), "size_mb": size_mb, "scenes": len(scenes) + 1}
    if p.get("publish"):
        movie = ctx.create_movie(
            title=f"Review: {title}"[:200], genre="Review AI", description=" ".join(s["narration"] for s in scenes)[:1500],
            video_url=video_url, poster_url=poster or "", banner_url=banner or "",
        )
        result["movie_id"] = movie.id
        job.movie_id = movie.id
        ctx.db.session.commit()
    return result


# --------------------------------------------------------------------------- #
# Phim AI (16:9, ghép nhiều cảnh Veo)
# --------------------------------------------------------------------------- #
def _movie(ctx, job, p, warns) -> dict:
    if not ai.ai_available():
        raise ai.AIUnavailable("Tạo phim AI cần GEMINI_API_KEY (video AI). Hãy đặt biến môi trường trên Render.")
    if not mt.ffmpeg_ok():
        raise RuntimeError("Máy chủ chưa cài ffmpeg nên chưa ghép được phim (cần deploy bằng Docker).")
    _step(ctx, job, 5, "AI đang viết kịch bản phim...")
    script = ai.write_movie_script(p["idea"], p.get("genre", ""), int(p.get("scenes", 4)))
    scenes = script["scenes"]
    norm: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, sc in enumerate(scenes):
            pct = 10 + int(70 * i / len(scenes))
            raw, last_exc = None, None
            for attempt in range(2):  # mỗi cảnh thử tối đa 2 lần (lỗi tạm thời của Veo khá hay gặp)
                _step(ctx, job, pct, f"AI đang quay cảnh {i + 1}/{len(scenes)} (mỗi cảnh 1-5 phút)" + (" - thử lại lần 2..." if attempt else "..."))
                try:
                    raw = ai.generate_video_clip(
                        sc["visual_prompt"], os.path.join(tmp, f"raw{i}_{attempt}.mp4"), aspect="16:9",
                        on_tick=lambda w, i=i, pct=pct: _step(ctx, job, pct, f"AI đang quay cảnh {i + 1}/{len(scenes)}... đã chờ {w // 60}p{w % 60:02d}s"),
                    )
                    break
                except JobCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    log.warning("Veo cảnh %s lần %s lỗi: %s", i + 1, attempt + 1, exc)
                    if getattr(exc, "fatal", False):
                        break
            if raw is None:
                _warn(warns, f"Cảnh {i + 1} bị bỏ qua: {str(last_exc)[:160]}")
                if getattr(last_exc, "fatal", False):
                    break  # hết quota/sai key -> không quay tiếp cảnh sau
                continue
            try:
                norm.append(mt.normalize_clip(raw, os.path.join(tmp, f"n{i}.mp4")))
            except Exception as exc:  # noqa: BLE001
                _warn(warns, f"Cảnh {i + 1} không xử lý được: {str(exc)[-140:]}")
        if not norm:
            raise RuntimeError("Không quay được cảnh nào. " + (warns[-1] if warns else "Hãy kiểm tra GEMINI_API_KEY/model video."))

        _step(ctx, job, 85, "Đang ghép phim...")
        final = os.path.join(tmp, "film.mp4")
        mt.concat_clips(norm, final)
        _step(ctx, job, 90, "Đang lưu phim & tạo poster...")
        thumb_base = mt.extract_best_frame(final, samples=4)
        duration = mt.probe_duration(final)
        video_url = _publish_file(final, "video", warns)
        poster_url = banner_url = ""
        if thumb_base is not None:
            for key, size in (("banner", (1280, 720)), ("poster", (720, 1080))):
                try:
                    pth = os.path.join(tmp, f"{key}.jpg")
                    mt.make_thumbnail(script["title"], thumb_base, size, badge="Phim AI", subtitle=p.get("genre", ""), theme="neon").save(pth, quality=88)
                    url = _publish_file(pth, "image", warns)
                    if key == "banner":
                        banner_url = url
                    else:
                        poster_url = url
                except Exception as exc:  # noqa: BLE001
                    _warn(warns, f"Không tạo được {key}: {str(exc)[:120]}")
    result = {"video_url": video_url, "script": script, "poster_url": poster_url, "duration": round(duration, 1), "scenes": len(norm), "mode": "Veo"}
    movie = ctx.create_movie(
        title=script["title"], genre=p.get("genre") or "Phim AI",
        description=(script["description"] or script["logline"]), video_url=video_url,
        poster_url=poster_url, banner_url=banner_url,
    )
    result["movie_id"] = movie.id
    job.movie_id = movie.id
    ctx.db.session.commit()
    return result
