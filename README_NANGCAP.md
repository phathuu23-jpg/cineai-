# CINEAI – bản nâng cấp

## BẮT BUỘC làm trước khi deploy (Render → Environment)
- `ADMIN_USERNAME`  = tên admin mới
- `ADMIN_PASSWORD`  = mật khẩu MỚI, mạnh (mật khẩu cũ đã nằm trong code → coi như lộ, phải đổi)
- `SECRET_KEY`      = chuỗi ngẫu nhiên dài (vd: chạy `python -c "import secrets;print(secrets.token_hex(32))"`)
Thiếu ADMIN_PASSWORD thì không đăng nhập admin được (đây là chủ ý, không còn mật khẩu mặc định).

## Cấu trúc
app.py, ai_video.py, storage.py, requirements.txt, templates/ (đặt đúng tên, không có " (1)")
File `admin (1).html` cũ không còn được dùng nên không đưa vào.
