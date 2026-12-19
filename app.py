import hmac
import json
import logging
import math
import os
import re
import secrets
import time
import unicodedata
from collections import defaultdict, deque
from datetime import datetime, timedelta
from types import SimpleNamespace
from urllib.parse import urlparse

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
    Response,
    jsonify,
    send_from_directory,
)
from sqlalchemy import case, func, inspect, text
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash

from ai_video import (
    RECOMMENDED_HF_REPOS,
    generate_video_with_ai,
    list_videos_with_descriptions,
)
import ai_engine
import ai_pipeline
import media_tools
import recommender
from storage import db, init_storage, is_cloudinary_ready, upload_file_to_cloudinary

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("cineai")

app = Flask(__name__)
# Render/Heroku... đứng sau proxy: lấy đúng IP + https thật
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

IS_PROD = (
    os.getenv("FLASK_ENV", "").strip().lower() == "production"
    or bool((os.getenv("RENDER") or "").strip())
)


def _load_secret_key() -> str:
    """SECRET_KEY lấy từ biến môi trường. Nếu thiếu: tạo ngẫu nhiên và lưu vào
    instance/secret_key để mọi worker gunicorn dùng chung (không còn key mặc định lộ trong code)."""
    env_key = (os.getenv("SECRET_KEY") or "").strip()
    if env_key:
        return env_key
    os.makedirs(app.instance_path, exist_ok=True)
    key_file = os.path.join(app.instance_path, "secret_key")
    try:
        with open(key_file, "r", encoding="utf-8") as fh:
            saved = fh.read().strip()
            if saved:
                return saved
    except FileNotFoundError:
        pass
    new_key = secrets.token_hex(32)
    try:
        with open(key_file, "w", encoding="utf-8") as fh:
            fh.write(new_key)
    except OSError:
        log.warning("Không ghi được instance/secret_key; hãy đặt biến môi trường SECRET_KEY.")
    log.warning("Chưa đặt SECRET_KEY. Nên đặt biến môi trường SECRET_KEY trên hosting.")
    return new_key


app.config["SECRET_KEY"] = _load_secret_key()
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = IS_PROD
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=14)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # giới hạn upload 512MB

database_url = (os.getenv("DATABASE_URL") or "sqlite:///cineai.db").strip()
if database_url.startswith("postgres://"):
    database_url = database_url.replace("postgres://", "postgresql://", 1)
app.config["SQLALCHEMY_DATABASE_URI"] = database_url
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"pool_pre_ping": True}

init_storage(app)

PER_PAGE_HOME = 16
PER_PAGE_ADMIN = 20
PER_PAGE_USERS = 30


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class Movie(db.Model):
    __tablename__ = "movies"

    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    slug = db.Column(db.String(220), unique=True, nullable=True)
    genre = db.Column(db.String(100), nullable=True, default="Tổng hợp")
    description = db.Column(db.Text, nullable=True, default="")
    video_url = db.Column(db.String(1000), nullable=False)
    poster_url = db.Column(db.String(1000), nullable=True, default="")
    banner_url = db.Column(db.String(1000), nullable=True, default="")
    current_ep = db.Column(db.Integer, nullable=False, default=1)
    total_ep = db.Column(db.Integer, nullable=False, default=0)
    is_completed = db.Column(db.Boolean, nullable=False, default=False)
    audio_tags = db.Column(db.String(120), nullable=False, default="Vietsub")
    release_year = db.Column(db.Integer, nullable=False, default=2026)
    rating = db.Column(db.Integer, nullable=False, default=5)
    is_recommended = db.Column(db.Boolean, nullable=False, default=False)
    rank_order = db.Column(db.Integer, nullable=False, default=999)
    views = db.Column(db.Integer, nullable=False, default=0)
    updated_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    episodes = db.relationship(
        "Episode",
        backref="movie",
        cascade="all, delete-orphan",
        order_by="Episode.ep_number.asc()",
    )
    favorites = db.relationship("Favorite", cascade="all, delete-orphan", lazy="dynamic")
    history = db.relationship("WatchHistory", cascade="all, delete-orphan", lazy="dynamic")
    view_logs = db.relationship("ViewLog", cascade="all, delete-orphan", lazy="dynamic")

    @property
    def badge_text(self) -> str:
        ep_num = self.current_ep or 1
        if self.is_completed:
            total = self.total_ep or ep_num
            ep_part = f"Hoàn Tất ({total}/{total})"
        else:
            ep_part = f"Tập {ep_num}"
        audio = (self.audio_tags or "").strip()
        return f"{ep_part} {audio}".strip()


class Episode(db.Model):
    __tablename__ = "episodes"

    id = db.Column(db.Integer, primary_key=True)
    movie_id = db.Column(db.Integer, db.ForeignKey("movies.id"), nullable=False)
    ep_number = db.Column(db.Integer, nullable=False)
    title = db.Column(db.String(150), nullable=True, default="")
    stream_url = db.Column(db.String(1000), nullable=False)


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    display_name = db.Column(db.String(120), nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, nullable=True, default=datetime.utcnow)
    is_banned = db.Column(db.Boolean, nullable=False, default=False)


class ViewLog(db.Model):
    """Mỗi lượt xem được tính (đã chống đếm lặp) -> dùng cho biểu đồ dashboard."""

    __tablename__ = "view_logs"

    id = db.Column(db.Integer, primary_key=True)
    movie_id = db.Column(db.Integer, db.ForeignKey("movies.id"), nullable=False, index=True)
    user_id = db.Column(db.Integer, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)


class Favorite(db.Model):
    __tablename__ = "favorites"
    __table_args__ = (db.UniqueConstraint("user_id", "movie_id", name="uq_fav_user_movie"),)

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    movie_id = db.Column(db.Integer, db.ForeignKey("movies.id"), nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    movie = db.relationship("Movie", viewonly=True)


class WatchHistory(db.Model):
    __tablename__ = "watch_history"
    __table_args__ = (db.UniqueConstraint("user_id", "movie_id", name="uq_hist_user_movie"),)

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    movie_id = db.Column(db.Integer, db.ForeignKey("movies.id"), nullable=False)
    ep_number = db.Column(db.Integer, nullable=True)
    position = db.Column(db.Integer, nullable=True, default=0)  # giây đã xem (xem tiếp đúng chỗ)
    updated_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    movie = db.relationship("Movie", viewonly=True)


class AIJob(db.Model):
    """Công việc AI chạy nền: video review, phim AI, thumbnail."""

    __tablename__ = "ai_jobs"

    id = db.Column(db.Integer, primary_key=True)
    kind = db.Column(db.String(30), nullable=False)
    status = db.Column(db.String(20), nullable=False, default="queued")  # queued/running/done/error
    progress = db.Column(db.Integer, nullable=False, default=0)
    message = db.Column(db.String(600), nullable=True, default="")
    params = db.Column(db.Text, nullable=True, default="{}")
    result = db.Column(db.Text, nullable=True, default="{}")
    cost = db.Column(db.Integer, nullable=False, default=0)  # số clip Veo dự kiến (để chặn vượt hạn mức/ngày)
    movie_id = db.Column(db.Integer, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)


class LinkReport(db.Model):
    """Khách báo link phim lỗi."""

    __tablename__ = "link_reports"

    id = db.Column(db.Integer, primary_key=True)
    movie_id = db.Column(db.Integer, db.ForeignKey("movies.id"), nullable=False, index=True)
    ep_number = db.Column(db.Integer, nullable=True)
    user_id = db.Column(db.Integer, nullable=True)
    note = db.Column(db.String(300), nullable=True, default="")
    resolved = db.Column(db.Boolean, nullable=False, default=False)
    created_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow, index=True)
    movie = db.relationship("Movie", viewonly=True)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _slugify(text_value: str) -> str:
    folded = _fold(text_value)
    slug = re.sub(r"[^a-z0-9]+", "-", folded.strip()).strip("-")
    return slug or f"phim-{int(datetime.utcnow().timestamp())}"


def _fold(value: str) -> str:
    """Bỏ dấu tiếng Việt + lower để tìm kiếm 'nu tong tai' ra 'Nữ tổng tài'."""
    value = unicodedata.normalize("NFD", (value or "").lower().replace("đ", "d"))
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


def _unique_slug(base: str, exclude_id=None) -> str:
    base = _slugify(base)
    candidate, idx = base, 2
    while True:
        q = Movie.query.filter(Movie.slug == candidate)
        if exclude_id:
            q = q.filter(Movie.id != exclude_id)
        if not q.first():
            return candidate
        candidate = f"{base}-{idx}"
        idx += 1


def _paginate(query, page: int, per_page: int):
    total = query.count()
    pages = max(1, math.ceil(total / per_page))
    page = min(max(1, page), pages)
    items = query.offset((page - 1) * per_page).limit(per_page).all()
    return items, total, page, pages


def _add_missing_columns(table: str, statements: dict) -> None:
    inspector = inspect(db.engine)
    if not inspector.has_table(table):
        return
    existing = {col["name"] for col in inspector.get_columns(table)}
    with db.engine.begin() as conn:
        for col_name, ddl in statements.items():
            if col_name not in existing:
                conn.execute(text(ddl))


def _ensure_schema() -> None:
    db.create_all()  # tạo bảng mới (view_logs, favorites, watch_history...)
    try:
        bool_default = "FALSE" if db.engine.dialect.name == "postgresql" else "0"
        _add_missing_columns(
            "movies",
            {
                "slug": "ALTER TABLE movies ADD COLUMN slug VARCHAR(220)",
                "banner_url": "ALTER TABLE movies ADD COLUMN banner_url VARCHAR(1000) DEFAULT ''",
                "current_ep": "ALTER TABLE movies ADD COLUMN current_ep INTEGER NOT NULL DEFAULT 1",
                "total_ep": "ALTER TABLE movies ADD COLUMN total_ep INTEGER NOT NULL DEFAULT 0",
                "is_completed": f"ALTER TABLE movies ADD COLUMN is_completed BOOLEAN NOT NULL DEFAULT {bool_default}",
                "audio_tags": "ALTER TABLE movies ADD COLUMN audio_tags VARCHAR(120) NOT NULL DEFAULT 'Vietsub'",
                "release_year": "ALTER TABLE movies ADD COLUMN release_year INTEGER NOT NULL DEFAULT 2026",
                "rating": "ALTER TABLE movies ADD COLUMN rating INTEGER NOT NULL DEFAULT 5",
                "is_recommended": f"ALTER TABLE movies ADD COLUMN is_recommended BOOLEAN NOT NULL DEFAULT {bool_default}",
                "rank_order": "ALTER TABLE movies ADD COLUMN rank_order INTEGER NOT NULL DEFAULT 999",
                "views": "ALTER TABLE movies ADD COLUMN views INTEGER NOT NULL DEFAULT 0",
                "updated_at": "ALTER TABLE movies ADD COLUMN updated_at TIMESTAMP",
            },
        )
        _add_missing_columns(
            "users",
            {
                "created_at": "ALTER TABLE users ADD COLUMN created_at TIMESTAMP",
                "is_banned": f"ALTER TABLE users ADD COLUMN is_banned BOOLEAN NOT NULL DEFAULT {bool_default}",
            },
        )

        _add_missing_columns(
            "watch_history",
            {"position": "ALTER TABLE watch_history ADD COLUMN position INTEGER DEFAULT 0"},
        )
        # job đang chạy dở khi server khởi động lại -> đánh dấu lỗi để khỏi treo mãi
        for j in AIJob.query.filter(AIJob.status.in_(["queued", "running"])).all():
            j.status, j.message = "error", "Máy chủ khởi động lại khi đang xử lý. Hãy chạy lại."
        changed = True
        for m in Movie.query.filter(db.or_(Movie.slug.is_(None), Movie.slug == "")).all():
            m.slug = _unique_slug(m.title, exclude_id=m.id)
            changed = True
        for m in Movie.query.filter(Movie.updated_at.is_(None)).all():
            m.updated_at = datetime.utcnow()
            changed = True
        if changed:
            db.session.commit()
    except Exception:
        db.session.rollback()
        raise


with app.app_context():
    _ensure_schema()


# --------------------------------------------------------------------------- #
# Bảo mật: CSRF, rate limit, header
# --------------------------------------------------------------------------- #
def csrf_token() -> str:
    token = session.get("_csrf")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf"] = token
    return token


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def _csrf_protect():
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token") or ""
        expected = session.get("_csrf") or ""
        if not expected or not hmac.compare_digest(sent, expected):
            abort(400, description="Phiên làm việc đã hết hạn hoặc không hợp lệ. Hãy tải lại trang rồi thử lại.")


_attempts = defaultdict(deque)


def _rate_key(bucket: str):
    return (bucket, request.remote_addr or "?")


def _too_many(bucket: str, limit: int = 8, window: int = 600) -> bool:
    now = time.time()
    dq = _attempts[_rate_key(bucket)]
    while dq and now - dq[0] > window:
        dq.popleft()
    return len(dq) >= limit


def _record_attempt(bucket: str) -> None:
    _attempts[_rate_key(bucket)].append(time.time())


def _clear_attempts(bucket: str) -> None:
    _attempts.pop(_rate_key(bucket), None)


@app.after_request
def _security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    if IS_PROD:
        resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
    return resp


# --------------------------------------------------------------------------- #
# Auth helpers
# --------------------------------------------------------------------------- #
def _get_admin_credentials():
    admin_user = (os.getenv("ADMIN_USERNAME") or "admin").strip()
    admin_pass = (os.getenv("ADMIN_PASSWORD") or "").strip()
    admin_hash = (os.getenv("ADMIN_PASSWORD_HASH") or "").strip()
    return admin_user, admin_pass, admin_hash


def _is_admin() -> bool:
    return bool(session.get("is_admin"))


def _current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    user = db.session.get(User, uid)
    if not user or user.is_banned:
        session.pop("user_id", None)
        session.pop("user_name", None)
        session.pop("user_role", None)
        return None
    return user


def _require_admin():
    if not _is_admin():
        return redirect(url_for("login"))
    return None


@app.context_processor
def inject_auth_context():
    u = _current_user()
    return {
        "is_admin": _is_admin(),
        "current_user": u,
        "user_name": u.display_name if u else session.get("user_name"),
    }


def _is_valid_media_url(url: str) -> bool:
    if not url:
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _extract_youtube_id(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if "youtu.be" in host:
        return parsed.path.lstrip("/").split("/")[0]
    if "youtube.com" in host:
        if parsed.path == "/watch":
            params = dict(
                pair.split("=", 1) for pair in parsed.query.split("&") if "=" in pair
            )
            return params.get("v", "")
        if parsed.path.startswith("/embed/") or parsed.path.startswith("/shorts/"):
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2:
                return parts[1]
    return ""


app.jinja_env.globals["extract_youtube_id"] = _extract_youtube_id


def _normalize_username(raw_value: str) -> str:
    return re.sub(r"\s+", "", (raw_value or "").strip().lower())


def _set_customer_session(user: User) -> None:
    session.clear()
    session.permanent = True
    session["user_id"] = user.id
    session["user_name"] = (user.display_name or user.username or "").strip()
    session["user_role"] = "customer"


# --------------------------------------------------------------------------- #
# Episodes / form helpers
# --------------------------------------------------------------------------- #
def _build_audio_tags(form) -> str:
    selected = [t.strip() for t in form.getlist("audio_tags") if t.strip()]
    custom = (form.get("audio_custom") or "").strip()
    if custom and custom not in selected:
        selected.append(custom)
    if selected:
        return " + ".join(selected)
    existing = (form.get("audio_tags_text") or "").strip()
    return existing or "Vietsub"


def _sync_episodes_from_form(movie: Movie, form) -> None:
    if movie.video_url and not movie.episodes:
        db.session.add(
            Episode(
                movie_id=movie.id,
                ep_number=max(1, movie.current_ep or 1),
                title=f"Tập {max(1, movie.current_ep or 1)}",
                stream_url=movie.video_url,
            )
        )

    new_ep_num = form.get("new_ep_number", type=int)
    new_ep_url = (form.get("new_ep_url") or "").strip()
    new_ep_title = (form.get("new_ep_title") or "").strip()
    if new_ep_num and _is_valid_media_url(new_ep_url):
        ep_item = Episode.query.filter_by(movie_id=movie.id, ep_number=new_ep_num).first()
        if ep_item:
            ep_item.stream_url = new_ep_url
            ep_item.title = new_ep_title or f"Tập {new_ep_num}"
        else:
            db.session.add(
                Episode(
                    movie_id=movie.id,
                    ep_number=new_ep_num,
                    title=new_ep_title or f"Tập {new_ep_num}",
                    stream_url=new_ep_url,
                )
            )
        movie.current_ep = max(movie.current_ep or 1, new_ep_num)
        movie.video_url = new_ep_url

    for line in (form.get("bulk_episodes") or "").strip().splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 2 and parts[0].isdigit() and _is_valid_media_url(parts[-1]):
            ep_n = int(parts[0])
            ep_t = parts[1] if len(parts) >= 3 and parts[1] else f"Tập {ep_n}"
            ep_u = parts[-1]
            ep_obj = Episode.query.filter_by(movie_id=movie.id, ep_number=ep_n).first()
            if ep_obj:
                ep_obj.title = ep_t
                ep_obj.stream_url = ep_u
            else:
                db.session.add(
                    Episode(movie_id=movie.id, ep_number=ep_n, title=ep_t, stream_url=ep_u)
                )
            if ep_n >= (movie.current_ep or 1):
                movie.current_ep = ep_n
                movie.video_url = ep_u


# --------------------------------------------------------------------------- #
# Trang chủ
# --------------------------------------------------------------------------- #

def _genre_tags(raw: str) -> list:
    """'Hành động, báo thù.' -> ['Hành động', 'Báo thù'] (tách theo , ; / | và bỏ dấu chấm cuối)."""
    out, seen = [], set()
    for part in re.split(r"[,;/|]", raw or ""):
        t = re.sub(r"\s+", " ", part).strip(" .\t")
        if len(t) < 2:
            continue
        k = _fold(t)
        if k not in seen:
            seen.add(k)
            out.append(t[:1].upper() + t[1:])
    return out


GENRE_TOP_N = 8  # số thể loại hiện sẵn trên trang chủ; còn lại nằm trong nút "Thêm"

def _build_home_context():
    selected_genre = (request.args.get("genre") or "").strip()
    section = (request.args.get("section") or "all").strip().lower()
    search_q = (request.args.get("q") or "").strip()
    year = request.args.get("year", type=int)
    audio = (request.args.get("audio") or "").strip()
    page = request.args.get("page", 1, type=int) or 1

    genre_rows = db.session.query(Movie.id, Movie.genre).all()
    tag_count, tag_name, movie_tags = {}, {}, {}
    for mid, g in genre_rows:
        tags = _genre_tags(g)
        movie_tags[mid] = {_fold(t) for t in tags}
        for t in tags:
            k = _fold(t)
            tag_count[k] = tag_count.get(k, 0) + 1
            tag_name.setdefault(k, t)
    ordered = sorted(tag_count, key=lambda k: (-tag_count[k], k))
    genres_all = [tag_name[k] for k in ordered]
    top_genres = genres_all[:GENRE_TOP_N]
    more_genres = sorted(genres_all[GENRE_TOP_N:], key=lambda x: _fold(x))
    # đang chọn một thể loại ít xem -> vẫn hiện nó ở hàng chính để người dùng thấy mình đang lọc gì
    if selected_genre and _fold(selected_genre) in tag_name and tag_name[_fold(selected_genre)] not in top_genres:
        top_genres = top_genres + [tag_name[_fold(selected_genre)]]
        more_genres = [g for g in more_genres if _fold(g) != _fold(selected_genre)]
    genres = genres_all

    years = [
        y for (y,) in db.session.query(Movie.release_year).distinct().order_by(Movie.release_year.desc()).all() if y
    ]

    recommended_movies = (
        Movie.query.filter(Movie.is_recommended.is_(True))
        .order_by(Movie.updated_at.desc())
        .limit(12)
        .all()
    )
    if not recommended_movies:
        recommended_movies = (
            Movie.query.order_by(Movie.views.desc(), Movie.id.desc()).limit(8).all()
        )

    rank_key = case((Movie.rank_order < 999, Movie.rank_order), else_=999999)
    ranked_movies = (
        Movie.query.order_by(rank_key, Movie.rating.desc(), Movie.views.desc(), Movie.id.desc())
        .limit(8)
        .all()
    )

    q = Movie.query
    if selected_genre and selected_genre.lower() != "all":
        gk = _fold(selected_genre)
        q = q.filter(Movie.id.in_([mid for mid, ks in movie_tags.items() if gk in ks] or [0]))
    if year:
        q = q.filter(Movie.release_year == year)
    if audio:
        q = q.filter(Movie.audio_tags.ilike(f"%{audio}%"))

    if section == "hot":
        q = q.order_by(Movie.views.desc(), Movie.id.desc())
    else:
        q = q.order_by(Movie.updated_at.desc(), Movie.id.desc())

    if search_q:
        needle = _fold(search_q)
        matched = [
            m
            for m in q.all()
            if needle in _fold(m.title)
            or needle in _fold(m.genre)
            or needle in _fold(m.description)
            or needle in _fold(m.audio_tags)
        ]
        total = len(matched)
        pages = max(1, math.ceil(total / PER_PAGE_HOME))
        page = min(max(1, page), pages)
        latest = matched[(page - 1) * PER_PAGE_HOME : page * PER_PAGE_HOME]
    else:
        latest, total, page, pages = _paginate(q, page, PER_PAGE_HOME)

    continue_items = []
    user = _current_user()
    if user:
        continue_items = (
            WatchHistory.query.filter_by(user_id=user.id)
            .order_by(WatchHistory.updated_at.desc())
            .limit(6)
            .all()
        )

    shown_ids = {m.id for m in recommended_movies}
    try:
        for_you = recommender.for_user(MODELS, user.id if user else None, limit=10, exclude_ids=shown_ids if not user else None)
    except Exception:
        log.exception("Recommender lỗi")
        for_you = []

    return {
        "for_you": for_you,
        "for_you_title": "DÀNH CHO BẠN" if user else "ĐANG THỊNH HÀNH",
        "movies": latest,
        "latest_movies": latest,
        "recommended_movies": recommended_movies,
        "hot_movies": recommended_movies,
        "ranked_movies": ranked_movies,
        "genres": genres,
        "top_genres": top_genres,
        "more_genres": more_genres,
        "genre_counts": {tag_name[k]: c for k, c in tag_count.items()},
        "years": years,
        "selected_genre": selected_genre,
        "selected_year": year,
        "selected_audio": audio,
        "section": section,
        "search_q": search_q,
        "page": page,
        "pages": pages,
        "total_results": total,
        "continue_items": continue_items,
    }


def _page_url(page_number: int) -> str:
    args = request.args.to_dict()
    args["page"] = page_number
    return url_for("index", **args)


app.jinja_env.globals["page_url"] = _page_url


@app.route("/")
def index():
    ctx = _build_home_context()
    return render_template("index.html", **ctx)


@app.route("/ai-studio")
def ai_studio():
    guard = _require_admin()
    if guard:
        return guard
    ctx = _build_home_context()
    return render_template("ai_studio.html", **ctx)


# --------------------------------------------------------------------------- #
# Xem phim
# --------------------------------------------------------------------------- #
def _count_view(movie: Movie, user) -> None:
    """Chỉ cộng 1 lượt xem / phim / 30 phút cho mỗi trình duyệt (chống F5 spam)."""
    viewed = session.get("viewed") or {}
    now = time.time()
    key = str(movie.id)
    if now - float(viewed.get(key, 0)) < 1800:
        return
    viewed[key] = now
    if len(viewed) > 30:
        for old_key in sorted(viewed, key=viewed.get)[: len(viewed) - 30]:
            viewed.pop(old_key, None)
    session["viewed"] = viewed
    movie.views = (movie.views or 0) + 1
    db.session.add(ViewLog(movie_id=movie.id, user_id=user.id if user else None))
    db.session.commit()


def _render_watch(movie: Movie):
    user = _current_user()
    _count_view(movie, user)

    requested_ep = request.args.get("ep", type=int)
    episodes = list(movie.episodes)
    active_episode = None
    if episodes:
        if requested_ep:
            active_episode = next((e for e in episodes if e.ep_number == requested_ep), None)
        if not active_episode and user:
            hist = WatchHistory.query.filter_by(user_id=user.id, movie_id=movie.id).first()
            if hist and hist.ep_number:
                active_episode = next((e for e in episodes if e.ep_number == hist.ep_number), None)
        if not active_episode:
            active_episode = episodes[-1]

    is_fav = False
    if user:
        is_fav = Favorite.query.filter_by(user_id=user.id, movie_id=movie.id).first() is not None
        hist = WatchHistory.query.filter_by(user_id=user.id, movie_id=movie.id).first()
        ep_no = active_episode.ep_number if active_episode else None
        if hist:
            hist.ep_number = ep_no
            hist.updated_at = datetime.utcnow()
        else:
            db.session.add(WatchHistory(user_id=user.id, movie_id=movie.id, ep_number=ep_no))
        db.session.commit()

    prev_ep = next_ep = None
    if active_episode:
        idx = episodes.index(active_episode)
        prev_ep = episodes[idx - 1] if idx > 0 else None
        next_ep = episodes[idx + 1] if idx < len(episodes) - 1 else None

    try:
        related_movies = recommender.related(MODELS, movie, limit=10)
    except Exception:
        log.exception("Recommender lỗi")
        related_movies = []
    resume_at = 0
    if user:
        h = WatchHistory.query.filter_by(user_id=user.id, movie_id=movie.id).first()
        if h and h.position and (not requested_ep or h.ep_number == (active_episode.ep_number if active_episode else None)):
            resume_at = int(h.position)
    return render_template(
        "watch.html",
        movie=movie,
        active_episode=active_episode,
        related_movies=related_movies,
        is_fav=is_fav,
        prev_ep=prev_ep,
        next_ep=next_ep,
        resume_at=resume_at,
    )


@app.route("/watch/<slug>")
def watch_slug(slug: str):
    movie = Movie.query.filter_by(slug=slug).first()
    if not movie and slug.isdigit():
        movie = db.get_or_404(Movie, int(slug))
    if not movie:
        return redirect(url_for("index"))
    return _render_watch(movie)


@app.route("/watch/<int:movie_id>")
def watch(movie_id: int):
    movie = db.get_or_404(Movie, movie_id)
    if movie.slug:
        target = url_for("watch_slug", slug=movie.slug)
        ep = request.args.get("ep")
        if ep:
            target = f"{target}?ep={ep}"
        return redirect(target)
    return _render_watch(movie)


# --------------------------------------------------------------------------- #
# Tài khoản khách: đăng ký / đăng nhập / hồ sơ / yêu thích / lịch sử
# --------------------------------------------------------------------------- #
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = _normalize_username(request.form.get("username"))
        display_name = (
            " ".join((request.form.get("display_name") or "").strip().split()) or username
        )
        password = request.form.get("password") or ""

        error = None
        if _too_many("register", limit=5, window=3600):
            error = "Bạn đăng ký quá nhiều lần. Vui lòng thử lại sau."
        elif not username or len(username) < 3:
            error = "Tên đăng nhập phải có ít nhất 3 ký tự."
        elif not re.fullmatch(r"[a-z0-9_.-]+", username):
            error = "Tên đăng nhập chỉ dùng chữ cái không dấu, số và ký tự _ . -"
        elif len(password) < 6:
            error = "Mật khẩu phải có ít nhất 6 ký tự."
        elif User.query.filter_by(username=username).first() is not None:
            error = "Tên đăng nhập này đã tồn tại."

        if error:
            return render_template(
                "user_auth.html",
                mode="register",
                error=error,
                username=username,
                display_name=display_name,
            )

        try:
            new_user = User(
                username=username,
                display_name=display_name[:120],
                password_hash=generate_password_hash(password),
            )
            db.session.add(new_user)
            db.session.commit()
            _record_attempt("register")
            _set_customer_session(new_user)
            return redirect(url_for("index"))
        except Exception:
            db.session.rollback()
            log.exception("Lỗi tạo tài khoản")
            return render_template(
                "user_auth.html",
                mode="register",
                error="Không thể tạo tài khoản lúc này. Vui lòng thử lại.",
                username=username,
                display_name=display_name,
            )

    return render_template(
        "user_auth.html", mode="register", error=None, username="", display_name=""
    )


@app.route("/user-login", methods=["GET", "POST"])
def user_login():
    if request.method == "POST":
        username = _normalize_username(request.form.get("username"))
        password = request.form.get("password") or ""

        if _too_many("user_login"):
            return render_template(
                "user_auth.html",
                mode="login",
                error="Đăng nhập sai quá nhiều lần. Hãy thử lại sau ít phút.",
                username=username,
            )
        if not username or not password:
            return render_template(
                "user_auth.html",
                mode="login",
                error="Vui lòng nhập đầy đủ tên đăng nhập và mật khẩu.",
                username=username,
            )

        user = User.query.filter_by(username=username).first()
        is_valid = False
        if user and user.password_hash:
            try:
                is_valid = check_password_hash(user.password_hash, password)
            except Exception:
                is_valid = False

        if is_valid and user.is_banned:
            return render_template(
                "user_auth.html",
                mode="login",
                error="Tài khoản này đã bị khóa. Liên hệ quản trị viên.",
                username=username,
            )
        if is_valid:
            _clear_attempts("user_login")
            _set_customer_session(user)
            return redirect(url_for("index"))

        _record_attempt("user_login")
        return render_template(
            "user_auth.html",
            mode="login",
            error="Tên đăng nhập hoặc mật khẩu khách hàng không đúng.",
            username=username,
        )

    return render_template("user_auth.html", mode="login", error=None, username="")


@app.route("/user-logout")
def user_logout():
    session.pop("user_id", None)
    session.pop("user_name", None)
    session.pop("user_role", None)
    return redirect(url_for("index"))


def _require_user():
    user = _current_user()
    if not user:
        return None, redirect(url_for("user_login"))
    return user, None


@app.route("/favorite/<int:movie_id>", methods=["POST"])
def toggle_favorite(movie_id: int):
    user, guard = _require_user()
    if guard:
        return guard
    movie = db.get_or_404(Movie, movie_id)
    fav = Favorite.query.filter_by(user_id=user.id, movie_id=movie.id).first()
    if fav:
        db.session.delete(fav)
    else:
        db.session.add(Favorite(user_id=user.id, movie_id=movie.id))
    db.session.commit()
    next_url = request.form.get("next_url") or ""
    if not (next_url.startswith("/") and not next_url.startswith("//")):
        next_url = url_for("watch_slug", slug=movie.slug or movie.id)
    return redirect(next_url)


@app.route("/account", methods=["GET", "POST"])
def account():
    user, guard = _require_user()
    if guard:
        return guard

    error = success = None
    if request.method == "POST":
        action = request.form.get("action")
        if action == "update_profile":
            name = " ".join((request.form.get("display_name") or "").split())
            if len(name) < 2:
                error = "Tên hiển thị phải có ít nhất 2 ký tự."
            else:
                user.display_name = name[:120]
                db.session.commit()
                session["user_name"] = user.display_name
                success = "Đã cập nhật tên hiển thị."
        elif action == "change_password":
            current = request.form.get("current_password") or ""
            new_pw = request.form.get("new_password") or ""
            confirm = request.form.get("confirm_password") or ""
            if _too_many("change_pw", limit=6, window=900):
                error = "Bạn thử quá nhiều lần. Vui lòng thử lại sau."
            elif not check_password_hash(user.password_hash, current):
                _record_attempt("change_pw")
                error = "Mật khẩu hiện tại không đúng."
            elif len(new_pw) < 6:
                error = "Mật khẩu mới phải có ít nhất 6 ký tự."
            elif new_pw != confirm:
                error = "Mật khẩu nhập lại không khớp."
            else:
                user.password_hash = generate_password_hash(new_pw)
                db.session.commit()
                success = "Đã đổi mật khẩu."
    return render_template("account.html", mode="profile", error=error, success=success, items=[])


@app.route("/favorites")
def favorites():
    user, guard = _require_user()
    if guard:
        return guard
    items = (
        Favorite.query.filter_by(user_id=user.id).order_by(Favorite.created_at.desc()).all()
    )
    return render_template("account.html", mode="favorites", error=None, success=None, items=items)


@app.route("/history", methods=["GET", "POST"])
def history():
    user, guard = _require_user()
    if guard:
        return guard
    if request.method == "POST" and request.form.get("action") == "clear_history":
        WatchHistory.query.filter_by(user_id=user.id).delete()
        db.session.commit()
        flash("Đã xóa lịch sử xem.", "info")
        return redirect(url_for("history"))
    items = (
        WatchHistory.query.filter_by(user_id=user.id)
        .order_by(WatchHistory.updated_at.desc())
        .limit(60)
        .all()
    )
    return render_template("account.html", mode="history", error=None, success=None, items=items)


# --------------------------------------------------------------------------- #
# Admin: đăng nhập
# --------------------------------------------------------------------------- #
@app.route("/login", methods=["GET", "POST"])
def login():
    if _is_admin():
        return redirect(url_for("admin"))
    error = None
    submitted_user = ""
    admin_user, admin_pass, admin_hash = _get_admin_credentials()

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        submitted_user = username

        if not admin_pass and not admin_hash:
            error = (
                "Chưa cấu hình tài khoản quản trị. Hãy đặt biến môi trường "
                "ADMIN_USERNAME và ADMIN_PASSWORD (hoặc ADMIN_PASSWORD_HASH) trên hosting."
            )
        elif _too_many("admin_login", limit=6, window=900):
            error = "Đăng nhập sai quá nhiều lần. Hãy thử lại sau 15 phút."
        else:
            if admin_hash:
                try:
                    password_ok = check_password_hash(admin_hash, password)
                except Exception:
                    password_ok = False
            else:
                password_ok = hmac.compare_digest(password.encode(), admin_pass.encode())
            user_ok = hmac.compare_digest(username.encode(), admin_user.encode())

            if user_ok and password_ok:
                _clear_attempts("admin_login")
                session.clear()
                session.permanent = True
                session["is_admin"] = True
                session["admin_user"] = username
                log.info("Admin đăng nhập từ %s", request.remote_addr)
                return redirect(url_for("admin"))
            _record_attempt("admin_login")
            log.warning("Đăng nhập admin sai từ %s", request.remote_addr)
            error = "Tên đăng nhập hoặc mật khẩu quản trị không đúng."
    return render_template("login.html", error=error, username=submitted_user)


@app.route("/logout")
def logout():
    session.pop("is_admin", None)
    session.pop("admin_user", None)
    return redirect(url_for("index"))


# --------------------------------------------------------------------------- #
# Admin: quản lý phim
# --------------------------------------------------------------------------- #
def _render_admin_page(
    error=None,
    success=None,
    hf_items=None,
    hf_repo="",
    refined_ai_prompt="",
    editing_movie=None,
):
    admin_q = (request.args.get("aq") or "").strip()
    page = request.args.get("page", 1, type=int) or 1
    q = Movie.query
    if admin_q:
        like = f"%{admin_q}%"
        q = q.filter(db.or_(Movie.title.ilike(like), Movie.genre.ilike(like)))
    q = q.order_by(Movie.updated_at.desc(), Movie.id.desc())
    movies, total, page, pages = _paginate(q, page, PER_PAGE_ADMIN)
    return render_template(
        "admin_movies.html",
        movies=movies,
        total_movies=total,
        page=page,
        pages=pages,
        admin_q=admin_q,
        editing_movie=editing_movie,
        error=error,
        success=success,
        hf_items=hf_items or [],
        hf_repo=hf_repo,
        recommended_repos=RECOMMENDED_HF_REPOS,
        refined_ai_prompt=refined_ai_prompt,
        is_cloud_ready=is_cloudinary_ready(),
    )


def _admin_page_url(page_number: int) -> str:
    args = request.args.to_dict()
    args["page"] = page_number
    return url_for("admin", **args)


app.jinja_env.globals["admin_page_url"] = _admin_page_url


def _create_simple_movie(title, genre, description, video_url, poster_url, banner_url=""):
    new_movie = Movie(
        title=title,
        slug=_unique_slug(title),
        genre=genre,
        description=description,
        video_url=video_url,
        poster_url=poster_url,
        banner_url=banner_url or poster_url,
        updated_at=datetime.utcnow(),
    )
    db.session.add(new_movie)
    db.session.flush()
    db.session.add(
        Episode(movie_id=new_movie.id, ep_number=1, title="Tập 1", stream_url=video_url)
    )
    db.session.commit()
    recommender.invalidate()
    return new_movie


def _create_movie_for_ai(title, genre, description, video_url, poster_url="", banner_url=""):
    return _create_simple_movie(title, genre, description, video_url, poster_url, banner_url)


MODELS = SimpleNamespace(Movie=Movie, Favorite=Favorite, WatchHistory=WatchHistory, ViewLog=ViewLog)
AI_CTX = SimpleNamespace(
    app=app, db=db, AIJob=AIJob, Movie=Movie, Episode=Episode, create_movie=_create_movie_for_ai
)


def _enqueue_job(kind: str, params: dict, cost: int = 0) -> AIJob:
    job = AIJob(kind=kind, params=json.dumps(params, ensure_ascii=False), cost=cost)
    db.session.add(job)
    db.session.commit()
    ai_pipeline.submit(AI_CTX, job.id)
    return job


@app.route("/admin", methods=["GET", "POST"])
@app.route("/admin/movies", methods=["GET", "POST"])
def admin():
    guard = _require_admin()
    if guard:
        return guard

    error = None
    success = None
    hf_items = []
    hf_repo = (request.form.get("hf_repo") or request.args.get("hf_repo") or "").strip()
    refined_ai_prompt = ""
    edit_id = request.args.get("edit", type=int)
    editing_movie = db.session.get(Movie, edit_id) if edit_id else None

    if request.method == "POST":
        action = (request.form.get("action") or "save_movie").strip()
        movie_id = request.form.get("movie_id", type=int)

        if action == "quick_inc":
            movie = db.get_or_404(Movie, movie_id)
            movie.current_ep = (movie.current_ep or 0) + 1
            if movie.total_ep and movie.current_ep >= movie.total_ep:
                movie.current_ep = movie.total_ep
                movie.is_completed = True
            movie.updated_at = datetime.utcnow()
            db.session.commit()
            flash(f"Đã cập nhật {movie.title} -> {movie.badge_text}", "success")
            return redirect(request.referrer or url_for("admin"))

        if action == "quick_set_ep":
            movie = db.get_or_404(Movie, movie_id)
            ep_val = max(1, request.form.get("current_ep", type=int) or 1)
            movie.current_ep = ep_val
            if request.form.get("mark_completed") == "1":
                movie.is_completed = True
                movie.total_ep = max(movie.total_ep or 0, ep_val)
            movie.updated_at = datetime.utcnow()
            db.session.commit()
            flash(f"Đã lưu tiến độ {movie.title}: {movie.badge_text}", "success")
            return redirect(request.referrer or url_for("admin"))

        if action == "toggle_recommended":
            movie = db.get_or_404(Movie, movie_id)
            movie.is_recommended = not movie.is_recommended
            db.session.commit()
            flash(
                f"'{movie.title}' {'đã vào' if movie.is_recommended else 'đã bỏ khỏi'} mục ĐỀ XUẤT.",
                "success",
            )
            return redirect(request.referrer or url_for("admin"))

        if action == "delete_episode":
            ep = db.get_or_404(Episode, request.form.get("episode_id", type=int))
            movie = ep.movie
            db.session.delete(ep)
            db.session.flush()
            remaining = Episode.query.filter_by(movie_id=movie.id).order_by(Episode.ep_number).all()
            if remaining:
                movie.current_ep = remaining[-1].ep_number
                movie.video_url = remaining[-1].stream_url
            movie.updated_at = datetime.utcnow()
            db.session.commit()
            flash(f"Đã xóa tập khỏi '{movie.title}'.", "info")
            return redirect(url_for("admin", edit=movie.id))

        if action == "delete_movie":
            movie = db.get_or_404(Movie, movie_id)
            title = movie.title
            db.session.delete(movie)
            db.session.commit()
            flash(f"Đã xóa phim '{title}'.", "info")
            return redirect(url_for("admin"))

        if action in ("save_movie", "create_movie"):
            title = (request.form.get("title") or "").strip()
            genre = (request.form.get("genre") or "Tổng hợp").strip() or "Tổng hợp"
            description = (request.form.get("description") or "").strip()
            video_url = (request.form.get("video_url") or "").strip()
            poster_url = (request.form.get("poster_url") or "").strip()
            banner_url = (request.form.get("banner_url") or "").strip()
            video_file = request.files.get("video_file")
            poster_file = request.files.get("poster_file")

            try:
                if video_file and video_file.filename:
                    video_url = upload_file_to_cloudinary(video_file, resource_type="video")
                if poster_file and poster_file.filename:
                    poster_url = upload_file_to_cloudinary(poster_file, resource_type="image")
                if not title:
                    raise ValueError("Vui lòng nhập tên phim.")

                movie = db.session.get(Movie, movie_id) if movie_id else Movie()
                if movie is None:
                    raise ValueError("Không tìm thấy phim cần sửa.")
                new_ep_url = (request.form.get("new_ep_url") or "").strip()
                has_bulk = bool((request.form.get("bulk_episodes") or "").strip())

                chosen_video = (
                    video_url
                    or (new_ep_url if _is_valid_media_url(new_ep_url) else "")
                    or (movie.video_url if movie.id else "")
                )
                if not chosen_video and not has_bulk:
                    raise ValueError(
                        "Vui lòng nhập link video hợp lệ (http/https), tải file video hoặc thêm tập."
                    )
                if chosen_video and not _is_valid_media_url(chosen_video):
                    raise ValueError("Link video không hợp lệ (cần bắt đầu bằng http/https).")
                if poster_url and not _is_valid_media_url(poster_url):
                    raise ValueError("Link ảnh poster không hợp lệ.")
                if banner_url and not _is_valid_media_url(banner_url):
                    raise ValueError("Link ảnh banner không hợp lệ.")

                movie.title = title[:200]
                if not movie.slug:
                    movie.slug = _unique_slug(request.form.get("slug") or title)
                movie.genre = genre[:100]
                movie.description = description
                if chosen_video:
                    movie.video_url = chosen_video
                movie.poster_url = poster_url or movie.poster_url or ""
                movie.banner_url = banner_url or movie.poster_url or ""
                movie.current_ep = max(1, request.form.get("current_ep", type=int) or 1)
                movie.total_ep = max(0, request.form.get("total_ep", type=int) or 0)
                movie.is_completed = request.form.get("is_completed") == "on"
                movie.audio_tags = _build_audio_tags(request.form)[:120]
                movie.release_year = request.form.get("release_year", type=int) or 2026
                movie.rating = min(5, max(1, request.form.get("rating", type=int) or 5))
                movie.is_recommended = request.form.get("is_recommended") == "on"
                movie.rank_order = request.form.get("rank_order", type=int) or 999
                movie.updated_at = datetime.utcnow()

                if not movie.id:
                    db.session.add(movie)
                db.session.flush()
                _sync_episodes_from_form(movie, request.form)
                db.session.commit()
                success = f"Đã lưu phim '{title}' ({movie.badge_text}) thành công!"
                recommender.invalidate()
                if not (movie.poster_url or "").strip():
                    _enqueue_job("thumbnail", {"movie_id": movie.id, "apply": True, "source": "auto"})
                    success += " Phim chưa có poster nên AI đang tự tạo thumbnail (xem tiến độ ở mục AI Studio)."
                editing_movie = None
            except Exception as exc:
                db.session.rollback()
                log.exception("Lỗi lưu phim")
                error = str(exc)

        elif action == "generate_ai":
            title = (request.form.get("title") or "").strip()
            genre = (request.form.get("genre") or "AI Video").strip() or "AI Video"
            description = (request.form.get("description") or "").strip()
            prompt = (request.form.get("prompt") or "").strip()
            try:
                if not title or not prompt:
                    raise ValueError("Vui lòng nhập đầy đủ Tên phim/clip AI và Prompt mô tả.")
                if not ai_engine.ai_available():
                    raise RuntimeError("Chưa đặt GEMINI_API_KEY nên chưa tạo được video AI.")
                job = _enqueue_job("movie", {"idea": f"{title}: {prompt}", "genre": genre, "scenes": 1}, cost=1)
                flash("Đã đưa vào hàng đợi tạo video AI. Theo dõi tiến độ ở trang AI Studio.", "success")
                return redirect(url_for("admin_ai", job=job.id))
            except Exception as exc:
                db.session.rollback()
                error = str(exc)

        elif action == "fetch_hf":
            try:
                hf_items = list_videos_with_descriptions(hf_repo, limit=24)
                success = (
                    f"Đã lấy {len(hf_items)} video từ dataset '{hf_repo}'. "
                    "Chọn từng mục bên dưới để thêm nhanh vào kho."
                )
            except Exception as exc:
                error = str(exc)

        elif action == "import_hf":
            title = (request.form.get("title") or "").strip()
            genre = (request.form.get("genre") or "Hugging Face AI").strip() or "Hugging Face AI"
            description = (request.form.get("description") or "").strip()
            video_url = (request.form.get("video_url") or "").strip()
            poster_url = (request.form.get("poster_url") or "").strip()
            try:
                if not title or not _is_valid_media_url(video_url):
                    raise ValueError("Thiếu tên phim hoặc link video hợp lệ khi nhập từ Hugging Face.")
                _create_simple_movie(title, genre, description, video_url, poster_url)
                success = f"Đã thêm phim '{title}' vào kho phim!"
            except Exception as exc:
                db.session.rollback()
                error = str(exc)

    return _render_admin_page(
        error=error,
        success=success,
        hf_items=hf_items,
        hf_repo=hf_repo,
        refined_ai_prompt=refined_ai_prompt,
        editing_movie=editing_movie,
    )


@app.route("/delete/<int:movie_id>", methods=["POST"])
def delete_movie(movie_id: int):
    guard = _require_admin()
    if guard:
        return guard
    movie = db.get_or_404(Movie, movie_id)
    title = movie.title
    db.session.delete(movie)
    db.session.commit()
    flash(f"Đã xóa phim '{title}'.", "info")
    return redirect(url_for("admin"))


# --------------------------------------------------------------------------- #
# Admin: dashboard + quản lý người dùng
# --------------------------------------------------------------------------- #
@app.route("/admin/tools/normalize-genres", methods=["POST"])
def admin_normalize_genres():
    """Làm sạch thể loại: 'Hành động, báo thù.' -> 'Hành động, Báo thù' (tối đa 3 thể loại/phim, bỏ trùng)."""
    guard = _require_admin()
    if guard:
        return guard
    changed = 0
    for m in Movie.query.all():
        tags = _genre_tags(m.genre)[:3]
        new = ", ".join(tags) if tags else "Tổng hợp"
        if new != (m.genre or ""):
            m.genre = new
            changed += 1
    db.session.commit()
    flash(f"Đã chuẩn hóa thể loại cho {changed} phim.", "success")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/tools/refresh-ai-models", methods=["POST"])
def admin_refresh_ai_models():
    """Xóa bộ nhớ đệm model AI: lần gọi sau hệ thống dò lại danh sách model mới nhất từ Google."""
    guard = _require_admin()
    if guard:
        return guard
    ai_engine._good.clear()
    ai_engine._bad.clear()
    ai_engine._models_cache.update({"t": 0.0, "names": []})
    flash("Đã làm mới danh sách model AI. Lần tạo AI tiếp theo sẽ tự chọn model mới nhất.", "success")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/dashboard")
def admin_dashboard():
    guard = _require_admin()
    if guard:
        return guard

    now = datetime.utcnow()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    start_14 = today_start - timedelta(days=13)

    rows = (
        db.session.query(func.date(ViewLog.created_at), func.count(ViewLog.id))
        .filter(ViewLog.created_at >= start_14)
        .group_by(func.date(ViewLog.created_at))
        .all()
    )
    by_day = {str(d)[:10]: c for d, c in rows}
    chart = []
    for i in range(14):
        day = (start_14 + timedelta(days=i)).date()
        chart.append({"label": day.strftime("%d/%m"), "count": by_day.get(day.isoformat(), 0)})
    max_count = max([c["count"] for c in chart] + [1])

    stats = {
        "movies": Movie.query.count(),
        "episodes": Episode.query.count(),
        "users": User.query.count(),
        "total_views": db.session.query(func.coalesce(func.sum(Movie.views), 0)).scalar() or 0,
        "views_today": ViewLog.query.filter(ViewLog.created_at >= today_start).count(),
        "views_7d": ViewLog.query.filter(ViewLog.created_at >= today_start - timedelta(days=6)).count(),
        "new_users_7d": User.query.filter(User.created_at >= now - timedelta(days=7)).count(),
        "favorites": Favorite.query.count(),
    }
    top_movies = Movie.query.order_by(Movie.views.desc(), Movie.id.desc()).limit(10).all()
    recent_users = User.query.order_by(User.id.desc()).limit(8).all()
    no_poster = (
        Movie.query.filter(db.or_(Movie.poster_url.is_(None), Movie.poster_url == ""))
        .order_by(Movie.id.desc())
        .limit(10)
        .all()
    )
    no_episode = [m for m in Movie.query.order_by(Movie.id.desc()).limit(200).all() if not m.episodes][:10]

    open_reports = LinkReport.query.filter_by(resolved=False).order_by(LinkReport.id.desc()).limit(15).all()
    try:
        day_ago = now - timedelta(hours=24)
        ai_status = {
            "key": ai_engine.ai_available(),
            "ffmpeg": media_tools.ffmpeg_ok(),
            "cloudinary": is_cloudinary_ready(),
            "jobs_24h": AIJob.query.filter(AIJob.created_at >= day_ago).count(),
            "errors_24h": AIJob.query.filter(AIJob.created_at >= day_ago, AIJob.status == "error").count(),
            "running": AIJob.query.filter(AIJob.status.in_(["queued", "running"])).count(),
        }
    except Exception:
        log.exception("Không đọc được trạng thái AI")
        ai_status = None
    genre_dirty = sum(1 for (g,) in db.session.query(Movie.genre).all() if g and (g.strip() != ", ".join(_genre_tags(g)[:3])))
    return render_template(
        "admin_dashboard.html",
        ai_status=ai_status,
        genre_dirty=genre_dirty,
        open_reports=open_reports,
        stats=stats,
        chart=chart,
        max_count=max_count,
        top_movies=top_movies,
        recent_users=recent_users,
        no_poster=no_poster,
        no_episode=no_episode,
    )


@app.route("/admin/users", methods=["GET", "POST"])
def admin_users():
    guard = _require_admin()
    if guard:
        return guard

    if request.method == "POST":
        action = request.form.get("action")
        user = db.session.get(User, request.form.get("user_id", type=int) or 0)
        if not user:
            flash("Không tìm thấy người dùng.", "error")
        elif action == "toggle_ban":
            user.is_banned = not user.is_banned
            db.session.commit()
            flash(
                f"Đã {'khóa' if user.is_banned else 'mở khóa'} tài khoản {user.username}.",
                "success",
            )
        elif action == "reset_password":
            temp = secrets.token_urlsafe(8)
            user.password_hash = generate_password_hash(temp)
            db.session.commit()
            flash(
                f"Mật khẩu tạm của {user.username}: {temp} (chỉ hiện 1 lần, hãy gửi cho người dùng).",
                "success",
            )
        elif action == "delete_user":
            Favorite.query.filter_by(user_id=user.id).delete()
            WatchHistory.query.filter_by(user_id=user.id).delete()
            name = user.username
            db.session.delete(user)
            db.session.commit()
            flash(f"Đã xóa tài khoản {name}.", "info")
        return redirect(request.referrer or url_for("admin_users"))

    uq = (request.args.get("uq") or "").strip()
    page = request.args.get("page", 1, type=int) or 1
    q = User.query
    if uq:
        like = f"%{uq}%"
        q = q.filter(db.or_(User.username.ilike(like), User.display_name.ilike(like)))
    q = q.order_by(User.id.desc())
    users, total, page, pages = _paginate(q, page, PER_PAGE_USERS)
    return render_template(
        "admin_users.html", users=users, total=total, page=page, pages=pages, uq=uq
    )


# --------------------------------------------------------------------------- #
# AI Studio (admin): video review, phim AI, thumbnail
# --------------------------------------------------------------------------- #
DAILY_VEO_LIMIT = int(os.getenv("AI_DAILY_VEO_CLIPS", "12"))
DAILY_JOB_LIMIT = int(os.getenv("AI_DAILY_JOBS", "40"))


def _job_dict(job: AIJob) -> dict:
    try:
        result = json.loads(job.result or "{}")
    except ValueError:
        result = {}
    try:
        params = json.loads(job.params or "{}")
    except ValueError:
        params = {}
    label = params.get("title") or params.get("idea") or ""
    if not label and params.get("movie_id"):
        mv = db.session.get(Movie, int(params["movie_id"]))
        label = mv.title if mv else ""
    now = datetime.utcnow()
    end = job.updated_at if job.status in ("done", "error", "cancelled") else now
    elapsed = int((end - job.created_at).total_seconds()) if job.created_at and end else 0
    return {
        "id": job.id,
        "kind": job.kind,
        "status": job.status,
        "progress": job.progress,
        "message": job.message or "",
        "result": result,
        "label": str(label)[:80],
        "elapsed": max(0, elapsed),
        "created_at": job.created_at.strftime("%d/%m %H:%M") if job.created_at else "",
    }


def _reap_stale_jobs() -> None:
    """Job đang 'chạy' nhưng thread đã chết (server restart/crash) và không cập nhật > 12 phút -> đánh dấu lỗi để khỏi treo mãi."""
    limit = datetime.utcnow() - timedelta(minutes=12)
    changed = False
    for j in AIJob.query.filter(AIJob.status.in_(["queued", "running"]), AIJob.updated_at < limit).all():
        if not ai_pipeline.is_pending(j.id):
            j.status, j.message, j.updated_at = "error", "Job bị gián đoạn (máy chủ khởi động lại hoặc thread dừng). Bấm 'Chạy lại'.", datetime.utcnow()
            changed = True
    if changed:
        db.session.commit()


def _json_body() -> dict:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _bool(v) -> bool:
    return v in (True, "true", "1", 1, "on")


@app.route("/admin/ai")
def admin_ai():
    guard = _require_admin()
    if guard:
        return guard
    _reap_stale_jobs()
    movies = Movie.query.order_by(Movie.updated_at.desc(), Movie.id.desc()).limit(300).all()
    jobs = AIJob.query.order_by(AIJob.id.desc()).limit(40).all()
    day_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    used = db.session.query(func.coalesce(func.sum(AIJob.cost), 0)).filter(AIJob.created_at >= day_start).scalar() or 0
    return render_template(
        "admin_ai.html",
        movies=movies,
        jobs=[_job_dict(j) for j in jobs],
        ai_ready=ai_engine.ai_available(),
        ffmpeg_ready=media_tools.ffmpeg_ok(),
        cloud_ready=is_cloudinary_ready(),
        veo_used=int(used),
        veo_limit=DAILY_VEO_LIMIT,
        focus_job=request.args.get("job", type=int),
        no_poster_count=Movie.query.filter(db.or_(Movie.poster_url.is_(None), Movie.poster_url == "")).count(),
        themes=list(media_tools.THEMES),
    )


@app.route("/admin/ai/start", methods=["POST"])
def admin_ai_start():
    if not _is_admin():
        return jsonify(error="Cần đăng nhập admin."), 403
    d = _json_body()
    kind = d.get("kind")
    if _too_many("ai_start", limit=30, window=3600):
        return jsonify(error="Bạn bấm quá nhiều lần, thử lại sau."), 429

    day_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    if AIJob.query.filter(AIJob.created_at >= day_start).count() >= DAILY_JOB_LIMIT:
        return jsonify(error=f"Đã đạt giới hạn {DAILY_JOB_LIMIT} job AI/ngày (đổi bằng biến AI_DAILY_JOBS)."), 429
    if AIJob.query.filter(AIJob.status.in_(["queued", "running"])).count() >= 3:
        return jsonify(error="Đang có 3 job chờ/chạy. Hãy đợi xong rồi tạo tiếp."), 429

    cost, params = 0, {}
    if kind == "review":
        movie_id = int(d.get("movie_id") or 0)
        title = (d.get("title") or "").strip()
        if not movie_id and not title:
            return jsonify(error="Chọn một phim hoặc nhập tên phim cần review."), 400
        seconds = max(15, min(int(d.get("seconds") or 45), 90))
        use_veo = _bool(d.get("use_veo")) and ai_engine.ai_available()
        params = {
            "movie_id": movie_id or None, "title": title[:200], "genre": (d.get("genre") or "")[:100],
            "description": (d.get("description") or "")[:1500], "tone": (d.get("tone") or "hào hứng")[:40],
            "seconds": seconds, "use_veo": use_veo, "voice": _bool(d.get("voice", True)),
            "theme": d.get("theme") if d.get("theme") in media_tools.THEMES else "gold",
            "publish": _bool(d.get("publish")),
        }
        cost = max(3, min(ai_engine.MAX_SCENES, seconds // 8)) if use_veo else 0
    elif kind == "movie":
        idea = (d.get("idea") or "").strip()
        if len(idea) < 10:
            return jsonify(error="Hãy mô tả ý tưởng phim ít nhất 10 ký tự."), 400
        if not ai_engine.ai_available():
            return jsonify(error="Tạo phim AI cần GEMINI_API_KEY (Veo)."), 400
        scenes = max(1, min(int(d.get("scenes") or 4), ai_engine.MAX_SCENES))
        params = {"idea": idea[:1200], "genre": (d.get("genre") or "")[:100], "scenes": scenes}
        cost = scenes
    elif kind == "thumbnail":
        movie_id = int(d.get("movie_id") or 0)
        if not db.session.get(Movie, movie_id):
            return jsonify(error="Không tìm thấy phim."), 404
        params = {
            "movie_id": movie_id, "apply": _bool(d.get("apply")),
            "source": d.get("source") if d.get("source") in ("auto", "poster", "frame", "ai") else "auto",
            "theme": d.get("theme") if d.get("theme") in media_tools.THEMES else "auto",
        }
    elif kind == "thumbnail_batch":
        params = {"limit": 30}
    else:
        return jsonify(error="Loại job không hợp lệ."), 400

    if cost and AIJob.query.with_entities(func.coalesce(func.sum(AIJob.cost), 0)).filter(AIJob.created_at >= day_start).scalar() + cost > DAILY_VEO_LIMIT:
        return jsonify(error=f"Vượt hạn mức {DAILY_VEO_LIMIT} clip Veo/ngày (đổi bằng biến AI_DAILY_VEO_CLIPS)."), 429

    _record_attempt("ai_start")
    job = _enqueue_job(kind, params, cost)
    return jsonify(job=_job_dict(job))


@app.route("/admin/ai/job/<int:job_id>")
def admin_ai_job(job_id: int):
    if not _is_admin():
        return jsonify(error="Cần đăng nhập admin."), 403
    job = db.get_or_404(AIJob, job_id)
    return jsonify(job=_job_dict(job))


@app.route("/admin/ai/thumbnail/apply", methods=["POST"])
def admin_ai_thumb_apply():
    if not _is_admin():
        return jsonify(error="Cần đăng nhập admin."), 403
    d = _json_body()
    movie = db.session.get(Movie, int(d.get("movie_id") or 0))
    if not movie:
        return jsonify(error="Không tìm thấy phim."), 404
    for key in ("poster", "banner"):
        url = (d.get(key) or "").strip()
        if url and not (_is_valid_media_url(url) or url.startswith("/static/generated/")):
            return jsonify(error="Đường dẫn ảnh không hợp lệ."), 400
    if d.get("poster"):
        movie.poster_url = d["poster"].strip()
    if d.get("banner"):
        movie.banner_url = d["banner"].strip()
    movie.updated_at = datetime.utcnow()
    db.session.commit()
    return jsonify(ok=True)


@app.route("/admin/ai/suggest-meta", methods=["POST"])
def admin_ai_suggest_meta():
    if not _is_admin():
        return jsonify(error="Cần đăng nhập admin."), 403
    d = _json_body()
    try:
        return jsonify(**ai_engine.suggest_metadata((d.get("title") or "")[:200], (d.get("genre") or "")[:100], (d.get("description") or "")[:1500]))
    except Exception as exc:
        return jsonify(error=str(exc)), 400


@app.route("/admin/ai/jobs")
def admin_ai_jobs():
    """Danh sách job mới nhất (giao diện hỏi định kỳ để cập nhật tiến độ trực tiếp)."""
    if not _is_admin():
        return jsonify(error="Cần đăng nhập admin."), 403
    _reap_stale_jobs()
    jobs = AIJob.query.order_by(AIJob.id.desc()).limit(40).all()
    day_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    used = db.session.query(func.coalesce(func.sum(AIJob.cost), 0)).filter(AIJob.created_at >= day_start).scalar() or 0
    stats = {
        "active": sum(1 for j in jobs if j.status in ("queued", "running")),
        "done": AIJob.query.filter(AIJob.status == "done", AIJob.created_at >= day_start).count(),
        "error": AIJob.query.filter(AIJob.status == "error", AIJob.created_at >= day_start).count(),
        "today": AIJob.query.filter(AIJob.created_at >= day_start).count(),
        "veo_used": int(used), "veo_limit": DAILY_VEO_LIMIT, "job_limit": DAILY_JOB_LIMIT,
    }
    return jsonify(jobs=[_job_dict(j) for j in jobs], stats=stats)


@app.route("/admin/ai/job/<int:job_id>/cancel", methods=["POST"])
def admin_ai_job_cancel(job_id: int):
    if not _is_admin():
        return jsonify(error="Cần đăng nhập admin."), 403
    job = db.get_or_404(AIJob, job_id)
    if job.status in ("queued", "running"):
        job.status, job.message, job.updated_at = "cancelled", "Đã hủy theo yêu cầu.", datetime.utcnow()
        db.session.commit()
    return jsonify(job=_job_dict(job))


@app.route("/admin/ai/job/<int:job_id>/retry", methods=["POST"])
def admin_ai_job_retry(job_id: int):
    if not _is_admin():
        return jsonify(error="Cần đăng nhập admin."), 403
    old = db.get_or_404(AIJob, job_id)
    if old.status in ("queued", "running"):
        return jsonify(error="Job này đang chạy."), 400
    if AIJob.query.filter(AIJob.status.in_(["queued", "running"])).count() >= 3:
        return jsonify(error="Đang có 3 job chờ/chạy. Hãy đợi xong rồi chạy lại."), 429
    day_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    if old.cost and AIJob.query.with_entities(func.coalesce(func.sum(AIJob.cost), 0)).filter(AIJob.created_at >= day_start).scalar() + old.cost > DAILY_VEO_LIMIT:
        return jsonify(error=f"Vượt hạn mức {DAILY_VEO_LIMIT} clip Veo/ngày."), 429
    try:
        params = json.loads(old.params or "{}")
    except ValueError:
        params = {}
    job = _enqueue_job(old.kind, params, old.cost or 0)
    return jsonify(job=_job_dict(job))


@app.route("/admin/ai/job/<int:job_id>/delete", methods=["POST"])
def admin_ai_job_delete(job_id: int):
    if not _is_admin():
        return jsonify(error="Cần đăng nhập admin."), 403
    job = db.get_or_404(AIJob, job_id)
    if job.status in ("queued", "running"):
        return jsonify(error="Hãy hủy job trước khi xóa."), 400
    db.session.delete(job)
    db.session.commit()
    return jsonify(ok=True)


@app.route("/admin/ai/jobs/clear", methods=["POST"])
def admin_ai_jobs_clear():
    if not _is_admin():
        return jsonify(error="Cần đăng nhập admin."), 403
    n = AIJob.query.filter(AIJob.status.in_(["done", "error", "cancelled"])).delete(synchronize_session=False)
    db.session.commit()
    return jsonify(ok=True, deleted=n)


@app.route("/admin/ai/diagnose", methods=["POST"])
def admin_ai_diagnose():
    """Nút 'Kiểm tra AI': thử gọi Gemini thật + kiểm tra tên 4 model, không tốn phí tạo ảnh/video."""
    if not _is_admin():
        return jsonify(error="Cần đăng nhập admin."), 403
    if _too_many("ai_diag", limit=20, window=600):
        return jsonify(error="Bạn bấm quá nhiều lần, thử lại sau."), 429
    _record_attempt("ai_diag")
    data = ai_engine.diagnose()
    data["ffmpeg"] = media_tools.ffmpeg_ok()
    data["cloudinary"] = is_cloudinary_ready()
    return jsonify(data)


@app.route("/admin/reports/<int:report_id>/resolve", methods=["POST"])
def admin_report_resolve(report_id: int):
    guard = _require_admin()
    if guard:
        return guard
    rep_ = db.get_or_404(LinkReport, report_id)
    rep_.resolved = True
    db.session.commit()
    return redirect(request.referrer or url_for("admin_dashboard"))


# --------------------------------------------------------------------------- #
# API công khai: gợi ý tìm kiếm, đề xuất, tiến độ xem, báo lỗi link
# --------------------------------------------------------------------------- #
_suggest_cache = {"ts": 0.0, "rows": []}


def _suggest_rows():
    now = time.time()
    if now - _suggest_cache["ts"] > 60:
        rows = db.session.query(Movie.id, Movie.title, Movie.slug, Movie.poster_url, Movie.banner_url, Movie.genre).limit(3000).all()
        _suggest_cache["rows"] = [(r, _fold(r.title)) for r in rows]
        _suggest_cache["ts"] = now
    return _suggest_cache["rows"]


@app.route("/api/search-suggest")
def api_search_suggest():
    q = _fold((request.args.get("q") or "").strip())
    if len(q) < 2:
        return jsonify(items=[])
    starts, contains = [], []
    for r, folded in _suggest_rows():
        if folded.startswith(q):
            starts.append(r)
        elif q in folded:
            contains.append(r)
    items = [
        {
            "title": r.title,
            "genre": r.genre or "",
            "url": url_for("watch_slug", slug=r.slug or r.id),
            "img": r.poster_url or r.banner_url or "",
        }
        for r in (starts + contains)[:8]
    ]
    return jsonify(items=items)


@app.route("/api/recommend")
def api_recommend():
    user = _current_user()
    movie_id = request.args.get("movie_id", type=int)
    if movie_id:
        movie = db.session.get(Movie, movie_id)
        recs = recommender.related(MODELS, movie, limit=10) if movie else []
    else:
        recs = recommender.for_user(MODELS, user.id if user else None, limit=12)
    return jsonify(items=[
        {
            "title": r["movie"].title,
            "url": url_for("watch_slug", slug=r["movie"].slug or r["movie"].id),
            "img": r["movie"].poster_url or r["movie"].banner_url or "",
            "badge": r["movie"].badge_text,
            "reason": r["reason"],
        }
        for r in recs
    ])


@app.route("/api/progress", methods=["POST"])
def api_progress():
    user = _current_user()
    if not user:
        return jsonify(ok=False), 401
    d = _json_body()
    movie_id = int(d.get("movie_id") or 0)
    pos = max(0, min(int(float(d.get("position") or 0)), 86400))
    hist = WatchHistory.query.filter_by(user_id=user.id, movie_id=movie_id).first()
    if not hist:
        return jsonify(ok=False), 404
    hist.position = pos
    hist.updated_at = datetime.utcnow()
    db.session.commit()
    return jsonify(ok=True)


@app.route("/report/<int:movie_id>", methods=["POST"])
def report_broken(movie_id: int):
    movie = db.get_or_404(Movie, movie_id)
    if _too_many("report", limit=5, window=3600):
        flash("Bạn báo lỗi quá nhiều lần, thử lại sau.", "error")
    else:
        user = _current_user()
        db.session.add(LinkReport(
            movie_id=movie.id, ep_number=request.form.get("ep", type=int),
            user_id=user.id if user else None, note=(request.form.get("note") or "")[:300],
        ))
        db.session.commit()
        _record_attempt("report")
        flash("Cảm ơn bạn! Admin sẽ kiểm tra link phim này sớm.", "success")
    return redirect(url_for("watch_slug", slug=movie.slug or movie.id))


# --------------------------------------------------------------------------- #
# PWA (cài như app trên điện thoại)
# --------------------------------------------------------------------------- #
@app.route("/manifest.webmanifest")
def manifest():
    data = {
        "name": "CINEAI - Xem Phim Online",
        "short_name": "CINEAI",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#07090e",
        "theme_color": "#07090e",
        "lang": "vi",
        "icons": [
            {"src": "/icons/192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
            {"src": "/icons/512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
        ],
    }
    return Response(json.dumps(data), mimetype="application/manifest+json")


@app.route("/icons/<int:size>.png")
def pwa_icon(size: int):
    from PIL import Image, ImageDraw

    size = 192 if size <= 192 else 512
    path = os.path.join(app.static_folder, "icons", f"{size}.png")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        img = Image.new("RGB", (size, size), (7, 9, 14))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([size * 0.14, size * 0.14, size * 0.86, size * 0.86], radius=size * 0.18, fill=(245, 180, 0))
        font = media_tools._font(media_tools.FONT_BOLD, int(size * 0.2))
        tw = d.textlength("CINE", font=font)
        d.text(((size - tw) / 2, size * 0.30), "CINE", font=font, fill=(17, 17, 17))
        tw = d.textlength("AI", font=font)
        d.text(((size - tw) / 2, size * 0.50), "AI", font=font, fill=(17, 17, 17))
        img.save(path)
    return send_from_directory(os.path.join(app.static_folder, "icons"), f"{size}.png", max_age=86400)


@app.route("/sw.js")
def service_worker():
    resp = send_from_directory(app.static_folder, "sw.js", mimetype="application/javascript", max_age=0)
    resp.headers["Service-Worker-Allowed"] = "/"
    return resp


# --------------------------------------------------------------------------- #
# SEO + hệ thống
# --------------------------------------------------------------------------- #
@app.route("/ads.txt")
def ads_txt():
    content = "google.com, pub-6351562966547292, DIRECT, f08c47fec0942fa0\n"
    return content, 200, {"Content-Type": "text/plain; charset=utf-8"}


@app.route("/robots.txt")
def robots_txt():
    body = (
        "User-agent: *\n"
        "Disallow: /admin\n"
        "Disallow: /login\n"
        "Disallow: /user-login\n"
        "Disallow: /account\n"
        "Disallow: /history\n"
        "Disallow: /favorites\n"
        f"Sitemap: {request.url_root.rstrip('/')}/sitemap.xml\n"
    )
    return Response(body, mimetype="text/plain")


@app.route("/sitemap.xml")
def sitemap_xml():
    root = request.url_root.rstrip("/")
    urls = [f"<url><loc>{root}/</loc></url>"]
    for slug, updated in db.session.query(Movie.slug, Movie.updated_at).filter(Movie.slug.isnot(None)).all():
        lastmod = f"<lastmod>{updated.strftime('%Y-%m-%d')}</lastmod>" if updated else ""
        urls.append(f"<url><loc>{root}/watch/{slug}</loc>{lastmod}</url>")
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "\n".join(urls)
        + "\n</urlset>\n"
    )
    return Response(xml, mimetype="application/xml")


@app.route("/health")
def health():
    try:
        db.session.execute(text("SELECT 1"))
        return {"status": "ok"}, 200
    except Exception:
        return {"status": "db_error"}, 503


@app.errorhandler(400)
@app.errorhandler(403)
@app.errorhandler(404)
@app.errorhandler(413)
@app.errorhandler(500)
def handle_error(err):
    code = getattr(err, "code", 500) or 500
    messages = {
        400: getattr(err, "description", None) or "Yêu cầu không hợp lệ.",
        403: "Bạn không có quyền truy cập trang này.",
        404: "Không tìm thấy trang bạn cần.",
        413: "File tải lên quá lớn.",
        500: "Máy chủ gặp lỗi. Vui lòng thử lại sau.",
    }
    if code == 500:
        db.session.rollback()
        log.exception("Lỗi 500")
    return render_template("error.html", code=code, message=messages.get(code, "Đã có lỗi xảy ra.")), code


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
