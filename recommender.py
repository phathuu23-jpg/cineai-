"""Hệ thống đề xuất phim thông minh (không cần API, chạy thuần Python).

Kết hợp 4 tín hiệu:
  1. Nội dung   : TF-IDF + cosine trên tên/thể loại/mô tả (đã bỏ dấu tiếng Việt)
  2. Cộng tác   : người xem phim A cũng xem/yêu thích phim B (đếm đồng xuất hiện)
  3. Sở thích   : hồ sơ người dùng từ yêu thích + lịch sử xem (yêu thích nặng hơn)
  4. Phổ biến   : lượt xem gần đây, điểm đánh giá, độ mới (làm tiebreaker / lấp chỗ trống)
Kết quả có kèm "lý do" để hiện lên giao diện (vd: "Cùng thể loại Tình cảm").
"""
from __future__ import annotations

import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timedelta

_STOP = set("va la cua cho mot nhung cac trong khi nay do duoc voi co khong the den tu ra vao the nao ma thi se da dang".split())
_CACHE: dict = {"ts": 0.0, "data": None}
CACHE_SECONDS = 300


def _fold(value: str) -> str:
    value = unicodedata.normalize("NFD", (value or "").lower().replace("đ", "d"))
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def _tokens(m) -> list[str]:
    genre = _fold(m.genre or "")
    text = f"{_fold(m.title)} {genre} {genre} {genre} {_fold(m.description or '')}"  # thể loại nặng gấp 3
    return [t for t in re.findall(r"[a-z0-9]{2,}", text) if t not in _STOP]


def _build(models) -> dict:
    """Dựng chỉ mục TF-IDF + ma trận đồng xuất hiện. Cache 5 phút để nhẹ DB."""
    Movie, Favorite, WatchHistory, ViewLog = models.Movie, models.Favorite, models.WatchHistory, models.ViewLog
    movies = Movie.query.all()
    docs = {m.id: Counter(_tokens(m)) for m in movies}
    n = max(1, len(movies))
    df = Counter()
    for c in docs.values():
        df.update(c.keys())
    idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
    vecs = {}
    for mid, c in docs.items():
        v = {t: (1 + math.log(f)) * idf[t] for t, f in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs[mid] = {t: x / norm for t, x in v.items()}

    # đồng xuất hiện: mỗi user -> tập phim đã tương tác
    per_user: dict[int, dict[int, float]] = defaultdict(dict)
    for uid, mid in Favorite.query.with_entities(Favorite.user_id, Favorite.movie_id).all():
        per_user[uid][mid] = max(per_user[uid].get(mid, 0), 3.0)
    for uid, mid in WatchHistory.query.with_entities(WatchHistory.user_id, WatchHistory.movie_id).all():
        per_user[uid][mid] = max(per_user[uid].get(mid, 0), 1.5)
    co: dict[int, Counter] = defaultdict(Counter)
    for items in per_user.values():
        ids = list(items)[:40]
        for a in ids:
            for b in ids:
                if a != b:
                    co[a][b] += min(items[a], items[b])

    # độ hot 14 ngày gần nhất
    since = datetime.utcnow() - timedelta(days=14)
    recent = Counter(
        mid for (mid,) in ViewLog.query.with_entities(ViewLog.movie_id).filter(ViewLog.created_at >= since).all()
    )
    max_recent = max(recent.values(), default=1)
    max_views = max([m.views or 0 for m in movies] + [1])
    pop = {}
    now = datetime.utcnow()
    for m in movies:
        age_days = max(0.0, (now - (m.updated_at or now)).total_seconds() / 86400)
        fresh = math.exp(-age_days / 30)
        pop[m.id] = (
            0.45 * (recent.get(m.id, 0) / max_recent)
            + 0.25 * ((m.views or 0) / max_views)
            + 0.15 * ((m.rating or 3) / 5)
            + 0.15 * fresh
        )
    return {"movies": {m.id: m for m in movies}, "vecs": vecs, "co": co, "pop": pop}


def _index(models) -> dict:
    now = time.time()
    if _CACHE["data"] is None or now - _CACHE["ts"] > CACHE_SECONDS:
        _CACHE["data"], _CACHE["ts"] = _build(models), now
    return _CACHE["data"]


def invalidate() -> None:
    _CACHE["data"] = None


def _cos(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())


def related(models, movie, limit: int = 8) -> list[dict]:
    """Phim tương tự một phim (trang xem phim)."""
    idx = _index(models)
    base = idx["vecs"].get(movie.id)
    if base is None:
        return []
    co_max = max(idx["co"].get(movie.id, Counter()).values(), default=1)
    scored = []
    for mid, m in idx["movies"].items():
        if mid == movie.id:
            continue
        content = _cos(base, idx["vecs"][mid])
        collab = idx["co"].get(movie.id, Counter()).get(mid, 0) / co_max
        score = 0.55 * content + 0.30 * collab + 0.15 * idx["pop"][mid]
        if (m.genre or "").lower() == (movie.genre or "").lower() and m.genre:
            score += 0.08
        reason = "Cùng thể loại " + m.genre if (m.genre or "").lower() == (movie.genre or "").lower() and m.genre else "Nội dung tương tự"
        if collab > 0.4:
            reason = "Người xem phim này cũng xem"
        scored.append((score, m, reason))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"movie": m, "reason": r, "score": round(s, 3)} for s, m, r in scored[:limit]]


def for_user(models, user_id: int | None, limit: int = 12, exclude_ids: set[int] | None = None) -> list[dict]:
    """Đề xuất 'Dành cho bạn'. Chưa đăng nhập hoặc chưa có dữ liệu -> trả về xu hướng."""
    idx = _index(models)
    exclude = set(exclude_ids or ())
    taste: Counter = Counter()
    seen: set[int] = set()
    if user_id:
        for mid, in models.Favorite.query.with_entities(models.Favorite.movie_id).filter_by(user_id=user_id).all():
            taste[mid] += 3.0
            seen.add(mid)
        for mid, in models.WatchHistory.query.with_entities(models.WatchHistory.movie_id).filter_by(user_id=user_id).all():
            taste[mid] += 1.5
            seen.add(mid)
    if not taste:
        return trending(models, limit, exclude)

    profile: dict[str, float] = defaultdict(float)
    for mid, w in taste.items():
        for t, x in idx["vecs"].get(mid, {}).items():
            profile[t] += w * x
    norm = math.sqrt(sum(v * v for v in profile.values())) or 1.0
    profile = {t: v / norm for t, v in profile.items()}

    collab_scores: Counter = Counter()
    for mid, w in taste.items():
        for other, c in idx["co"].get(mid, {}).items():
            collab_scores[other] += w * c
    collab_max = max(collab_scores.values(), default=1)

    out = []
    for mid, m in idx["movies"].items():
        if mid in exclude:
            continue
        content = _cos(profile, idx["vecs"][mid])
        collab = collab_scores.get(mid, 0) / collab_max
        score = 0.50 * content + 0.28 * collab + 0.22 * idx["pop"][mid]
        if mid in seen:
            score *= 0.35  # vẫn có thể hiện (xem lại / xem tiếp) nhưng xếp thấp
        reason = "Hợp gu của bạn"
        if collab > 0.5:
            reason = "Người cùng gu đang xem"
        elif m.genre:
            reason = f"Bạn hay xem {m.genre}"
        out.append((score, m, reason))
    out.sort(key=lambda x: x[0], reverse=True)
    return [{"movie": m, "reason": r, "score": round(s, 3)} for s, m, r in out[:limit]]


def trending(models, limit: int = 12, exclude_ids: set[int] | None = None) -> list[dict]:
    idx = _index(models)
    exclude = set(exclude_ids or ())
    ranked = sorted(idx["movies"].values(), key=lambda m: idx["pop"][m.id], reverse=True)
    return [
        {"movie": m, "reason": "Đang được xem nhiều", "score": round(idx["pop"][m.id], 3)}
        for m in ranked
        if m.id not in exclude
    ][:limit]
