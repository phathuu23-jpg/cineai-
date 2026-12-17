import os
from typing import Any
from urllib.parse import urlparse

import cloudinary
import cloudinary.uploader
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def is_cloudinary_ready() -> bool:
    cloud_url = (os.getenv("CLOUDINARY_URL") or "").strip()
    if cloud_url:
        return True
    cloud_name = (os.getenv("CLOUDINARY_CLOUD_NAME") or "").strip()
    api_key = (os.getenv("CLOUDINARY_API_KEY") or "").strip()
    api_secret = (os.getenv("CLOUDINARY_API_SECRET") or "").strip()
    return bool(cloud_name and api_key and api_secret)


def init_storage(app: Any) -> None:
    db.init_app(app)

    cloud_url = (os.getenv("CLOUDINARY_URL") or "").strip()
    if cloud_url:
        cloudinary.config(cloudinary_url=cloud_url, secure=True)
        return

    cloud_name = (os.getenv("CLOUDINARY_CLOUD_NAME") or "").strip()
    api_key = (os.getenv("CLOUDINARY_API_KEY") or "").strip()
    api_secret = (os.getenv("CLOUDINARY_API_SECRET") or "").strip()
    if cloud_name and api_key and api_secret:
        cloudinary.config(
            cloud_name=cloud_name,
            api_key=api_key,
            api_secret=api_secret,
            secure=True,
        )


def _is_http_url(val: str) -> bool:
    if not val:
        return False
    parsed = urlparse(val.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def upload_file_to_cloudinary(file_obj: Any, resource_type: str = "auto") -> str:
    if not file_obj or not getattr(file_obj, "filename", ""):
        raise ValueError("Chưa chọn file để tải lên.")

    if not is_cloudinary_ready():
        raise RuntimeError(
            "Chưa cấu hình Cloudinary (cần CLOUDINARY_URL hoặc CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET)."
        )

    upload_res = cloudinary.uploader.upload(
        file_obj,
        resource_type=resource_type or "auto",
        folder="cineai",
    )
    secure_url = (upload_res.get("secure_url") or upload_res.get("url") or "").strip()
    if not _is_http_url(secure_url):
        raise RuntimeError("Tải file lên Cloudinary thành công nhưng không nhận được URL hợp lệ.")
    return secure_url
