# Render: chọn "Docker" khi tạo Web Service để có ffmpeg (bắt buộc cho video review / ghép phim AI).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONUNBUFFERED=1
# 1 worker + nhiều thread: job AI chạy nền trong cùng tiến trình, tiến độ lưu DB nên vẫn xem được từ mọi request
CMD gunicorn app:app --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 8 --timeout 120 --graceful-timeout 60 --access-logfile -
