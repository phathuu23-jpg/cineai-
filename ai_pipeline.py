"""Các job nền (chạy trong thread) cho: video review AI, phim AI, thumbnail tự động.

Trạng thái job lưu ở bảng ai_jobs -> giao diện hỏi /admin/ai/job/<id> mỗi 3 giây để hiện tiến độ.
Chỉ chạy 1 job tại một thời điểm (max_workers=1) để không quá tải RAM/CPU gói miễn phí.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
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


class JobCancelled(Exception):
    pass


def submit(ctx: SimpleNamespace, job_id: int) -> None:
    _executor.submit(_run, ctx, job_id)


def _run(ctx, job_id: int) -> None:
    with ctx.app.app_context():
        job = ctx.db.session.get(ctx.AIJob, job_id)
        if not job:
            return
        job.status, job.progress, job.message = "running", 3, "Đang bắt đầu..."
        ctx.db.session.commit()
        try:
            params = json.loads(job.params or "{}")
            runner = {
                "review": _review,
                "movie": _movie,
                "thumbnail": _thumbnail,
                "thumbnail_batch": _thumbnail_batch,
            }[job.kind]
            result = runner(ctx, job, params)
            job.status, job.progress, job.message = "done", 100, "Hoàn tất!"
            job.result = json.dumps(result or {}, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001 - mọi lỗi đều phải hiện cho admin
            ctx.db.session.rollback()
            log.exception("Job %s lỗi", job_id)
            job = ctx.db.session.get(ctx.AIJob, job_id)
            job.status, job.message = "error", str(exc)[:500]
        job.updated_at = datetime.utcnow()
        ctx.db.session.commit()


def _step(ctx, job, pct: int, msg: str) -> None:
    job.progress, job.message, job.updated_at = pct, msg, datetime.utcnow()
    ctx.db.session.commit()


# --------------------------------------------------------------------------- #
# Lưu file: Cloudinary nếu có, không thì static/generated
# --------------------------------------------------------------------------- #
def _publish_file(path: str, kind: str) -> str:
    if is_cloudinary_ready():
        return upload_path_to_cloudinary(path, resource_type="video" if kind == "video" else "image")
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
def _pick_base(m, source: str) -> tuple[Image.Image | None, str]:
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
            img = mt.extract_best_frame(m.video_url or "")
            if img:
                return img, "khung hình đẹp nhất trong video"
        elif src == "ai" and ai.ai_available():
            try:
                return Image.open(__import__("io").BytesIO(ai.generate_image_bytes(_movie_prompt(m), "16:9"))).convert("RGB"), "ảnh AI"
            except Exception:
                log.exception("Tạo ảnh AI lỗi, dùng nền mặc định")
    return None, "nền gradient"


def make_thumbnails_for_movie(m, source: str = "auto", theme: str = "auto") -> dict:
    base, used = _pick_base(m, source)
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
            out[key] = _publish_file(path, "image")
    out.update({"source": used, "theme": theme})
    return out


def _thumbnail(ctx, job, p) -> dict:
    m = ctx.db.session.get(ctx.Movie, int(p["movie_id"]))
    if not m:
        raise ValueError("Không tìm thấy phim.")
    _step(ctx, job, 15, f"Đang chọn ảnh nền cho '{m.title}'...")
    res = make_thumbnails_for_movie(m, p.get("source", "auto"), p.get("theme", "auto"))
    if p.get("apply"):
        m.poster_url, m.banner_url, m.updated_at = res["poster"], res["banner"], datetime.utcnow()
        ctx.db.session.commit()
        res["applied"] = True
    job.movie_id = m.id
    res["movie_id"] = m.id
    return res


def _thumbnail_batch(ctx, job, p) -> dict:
    """Tạo thumbnail cho tất cả phim đang thiếu poster."""
    q = ctx.Movie.query.filter(ctx.db.or_(ctx.Movie.poster_url.is_(None), ctx.Movie.poster_url == ""))
    movies = q.order_by(ctx.Movie.id.desc()).limit(int(p.get("limit", 30))).all()
    if not movies:
        return {"count": 0}
    done = 0
    for i, m in enumerate(movies):
        _step(ctx, job, 5 + int(90 * i / len(movies)), f"({i + 1}/{len(movies)}) {m.title}")
        try:
            res = make_thumbnails_for_movie(m, "auto", "auto")
            m.poster_url, m.banner_url = res["poster"], res["banner"]
            ctx.db.session.commit()
            done += 1
        except Exception:
            ctx.db.session.rollback()
            log.exception("Thumbnail lỗi cho phim %s", m.id)
    return {"count": done, "total": len(movies)}


# --------------------------------------------------------------------------- #
# Video review (9:16)
# --------------------------------------------------------------------------- #
def _review(ctx, job, p) -> dict:
    if p.get("movie_id"):
        m = ctx.db.session.get(ctx.Movie, int(p["movie_id"]))
        if not m:
            raise ValueError("Không tìm thấy phim.")
        title, genre, desc, base_url = m.title, m.genre or "", m.description or "", (m.poster_url or m.banner_url or "")
    else:
        m = None
        title, genre, desc, base_url = p["title"], p.get("genre", ""), p.get("description", ""), ""

    if not mt.ffmpeg_ok():
        raise RuntimeError("Máy chủ chưa cài ffmpeg nên chưa dựng được video (xem README_NANGCAP.md).")

    use_veo = bool(p.get("use_veo")) and ai.ai_available()
    want_voice = bool(p.get("voice", True)) and ai.ai_available()
    theme = p.get("theme", "gold")
    size = (720, 1280)

    _step(ctx, job, 8, "AI đang viết kịch bản review...")
    script = ai.write_review_script(title, genre, desc, p.get("tone", "hào hứng"), int(p.get("seconds", 45)))
    scenes = script["scenes"]
    scenes[0]["caption"] = scenes[0].get("caption") or script["hook"]

    base_img = mt.fetch_image(base_url) if base_url else None
    if base_img is None and m is not None:
        base_img = _youtube_thumb(m.video_url or "")

    clips = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, sc in enumerate(scenes):
            pct = 12 + int(70 * i / len(scenes))
            _step(ctx, job, pct, f"Dựng cảnh {i + 1}/{len(scenes)}...")
            bg = None
            if use_veo:
                try:
                    bg = ai.generate_video_clip(sc["visual_prompt"] or title, os.path.join(tmp, f"v{i}.mp4"), aspect="9:16")
                except Exception:
                    log.exception("Veo lỗi ở cảnh %s, dùng ảnh thay thế", i)
            if bg is None and ai.ai_available() and sc["visual_prompt"]:
                try:
                    data = ai.generate_image_bytes(sc["visual_prompt"], "9:16")
                    bg = os.path.join(tmp, f"i{i}.jpg")
                    with open(bg, "wb") as fh:
                        fh.write(data)
                except Exception:
                    log.exception("Imagen lỗi ở cảnh %s", i)
            if bg is None:
                bg = os.path.join(tmp, f"b{i}.jpg")
                (mt.blur_fit(base_img, size) if base_img else mt._gradient_bg(size, mt.THEMES[theme]["accent"])).save(bg, quality=90)

            wav = ai.synthesize_speech(sc["narration"], os.path.join(tmp, f"a{i}.wav")) if want_voice else None
            dur = max(4.0, mt.wav_duration(wav) + 0.4) if wav else max(4.0, min(8.0, len(sc["narration"]) / 14 + 2))
            ov_path = os.path.join(tmp, f"o{i}.png")
            mt.caption_overlay(sc["caption"] or sc["narration"], size, theme).save(ov_path)
            clips.append(mt.build_scene_clip(bg, ov_path, os.path.join(tmp, f"c{i}.mp4"), dur, size, audio=wav))

        # cảnh kết: CTA
        _step(ctx, job, 85, "Ghép video...")
        end_bg = os.path.join(tmp, "end.jpg")
        (mt.blur_fit(base_img, size) if base_img else mt._gradient_bg(size, mt.THEMES[theme]["accent"])).save(end_bg, quality=90)
        end_ov = os.path.join(tmp, "end.png")
        mt.caption_overlay(script["cta"], size, theme).save(end_ov)
        clips.append(mt.build_scene_clip(end_bg, end_ov, os.path.join(tmp, "cend.mp4"), 3.5, size))

        final = os.path.join(tmp, "review.mp4")
        mt.concat_clips(clips, final)
        _step(ctx, job, 92, "Đang lưu video...")
        video_url = _publish_file(final, "video")

    result = {"video_url": video_url, "script": script, "mode": "veo" if use_veo else ("ảnh AI" if ai.ai_available() else "slideshow từ poster")}
    if p.get("publish"):
        poster = m.poster_url if m else ""
        movie = ctx.create_movie(
            title=f"Review: {title}"[:200], genre="Review AI", description=" ".join(s["narration"] for s in scenes)[:1500],
            video_url=video_url, poster_url=poster or "",
        )
        result["movie_id"] = movie.id
        job.movie_id = movie.id
    return result


# --------------------------------------------------------------------------- #
# Phim AI (16:9, ghép nhiều cảnh Veo)
# --------------------------------------------------------------------------- #
def _movie(ctx, job, p) -> dict:
    if not ai.ai_available():
        raise ai.AIUnavailable("Tạo phim AI cần GEMINI_API_KEY (Veo). Hãy đặt biến môi trường trên Render.")
    if not mt.ffmpeg_ok():
        raise RuntimeError("Máy chủ chưa cài ffmpeg nên chưa ghép được phim.")
    _step(ctx, job, 5, "AI đang viết kịch bản phim...")
    script = ai.write_movie_script(p["idea"], p.get("genre", ""), int(p.get("scenes", 4)))
    scenes = script["scenes"]
    norm = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, sc in enumerate(scenes):
            _step(ctx, job, 10 + int(70 * i / len(scenes)), f"Veo đang quay cảnh {i + 1}/{len(scenes)} (mỗi cảnh 1-5 phút)...")
            raw = ai.generate_video_clip(sc["visual_prompt"], os.path.join(tmp, f"raw{i}.mp4"), aspect="16:9")
            norm.append(mt.normalize_clip(raw, os.path.join(tmp, f"n{i}.mp4")))
        _step(ctx, job, 85, "Đang ghép phim...")
        final = os.path.join(tmp, "film.mp4")
        mt.concat_clips(norm, final)
        thumb_base = mt.extract_best_frame(final)
        video_url = _publish_file(final, "video")
        poster_url = banner_url = ""
        if thumb_base is not None:
            for key, size in (("banner", (1280, 720)), ("poster", (720, 1080))):
                pth = os.path.join(tmp, f"{key}.jpg")
                mt.make_thumbnail(script["title"], thumb_base, size, badge="Phim AI", subtitle=p.get("genre", ""), theme="neon").save(pth, quality=88)
                url = _publish_file(pth, "image")
                if key == "banner":
                    banner_url = url
                else:
                    poster_url = url
    result = {"video_url": video_url, "script": script, "poster_url": poster_url}
    movie = ctx.create_movie(
        title=script["title"], genre=p.get("genre") or "Phim AI",
        description=(script["description"] or script["logline"]), video_url=video_url,
        poster_url=poster_url, banner_url=banner_url,
    )
    result["movie_id"] = movie.id
    job.movie_id = movie.id
    return result
