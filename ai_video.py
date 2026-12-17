import os
from urllib.parse import quote
import requests

RECOMMENDED_HF_REPOS = [
    "HuggingFaceM4/FineVision",
    "nateraw/kinetics-mini",
    "friedenberg/UCF101",
]

VIDEO_EXTS = (".mp4", ".webm", ".mov", ".m3u8", ".mkv")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def _hf_headers() -> dict:
    token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or "").strip()
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _resolve_hf_url(repo_id: str, path_or_url: str) -> str:
    val = (path_or_url or "").strip()
    if not val:
        return ""
    if val.startswith("http://") or val.startswith("https://"):
        return val
    clean_path = val.lstrip("/")
    if clean_path.startswith("datasets/"):
        return f"https://huggingface.co/{clean_path}"
    encoded_path = quote(clean_path, safe="/")
    return f"https://huggingface.co/datasets/{repo_id}/resolve/main/{encoded_path}"


def list_videos_with_descriptions(repo_id: str, limit: int = 24) -> list[dict]:
    repo = (repo_id or "").strip()
    if not repo:
        raise ValueError("Vui lòng nhập tên dataset Hugging Face (ví dụ: tác-giả/tên-dataset).")

    api_url = f"https://huggingface.co/api/datasets/{repo}/tree/main"
    resp = requests.get(api_url, headers=_hf_headers(), timeout=20)
    if resp.status_code == 401 or resp.status_code == 403:
        raise PermissionError(
            f"Dataset '{repo}' yêu cầu quyền truy cập. Hãy kiểm tra tên repo hoặc cấu hình HF_TOKEN trên Render."
        )
    if resp.status_code == 404:
        raise FileNotFoundError(f"Không tìm thấy dataset '{repo}' trên Hugging Face.")
    resp.raise_for_status()

    entries = resp.json()
    if not isinstance(entries, list):
        raise ValueError("Dữ liệu trả về từ Hugging Face không đúng định dạng danh sách file.")

    items: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        path = (entry.get("path") or "").strip()
        lower_path = path.lower()
        if not lower_path.endswith(VIDEO_EXTS):
            continue

        video_url = _resolve_hf_url(repo, path)
        stem = os.path.splitext(os.path.basename(path))[0]
        title = stem.replace("_", " ").replace("-", " ").strip() or "Video Hugging Face"

        # Tìm ảnh poster trùng tên nếu có trong cùng thư mục
        poster_url = ""
        for img_ext in IMAGE_EXTS:
            candidate_img = f"{os.path.splitext(path)[0]}{img_ext}"
            if any((e.get("path") == candidate_img) for e in entries if isinstance(e, dict)):
                poster_url = _resolve_hf_url(repo, candidate_img)
                break

        items.append(
            {
                "title": title[:180],
                "description": f"Nguồn Hugging Face: {repo} ({path})",
                "video_url": video_url,
                "poster_url": poster_url,
            }
        )
        if len(items) >= limit:
            break

    if not items:
        raise ValueError(
            f"Không tìm thấy file video trực tiếp (.mp4, .webm, .mov...) ở nhánh main của '{repo}'."
        )

    return items


def generate_video_with_ai(prompt: str, title: str = "") -> dict:
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Prompt tạo video AI không được để trống.")
    raise RuntimeError(
        "Chức năng tạo video AI chưa được cấu hình API key/model. Hãy nhập link video trực tiếp hoặc dùng mục Hugging Face."
    )
