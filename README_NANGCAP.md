# CINEAI – bản nâng cấp v2

## BẮT BUỘC trước khi deploy (Render → Environment)
- `ADMIN_USERNAME`, `ADMIN_PASSWORD` (mạnh, mới), `SECRET_KEY` (chuỗi ngẫu nhiên dài) – như bản trước.
- `GEMINI_API_KEY` – lấy ở Google AI Studio, để dùng AI thật (kịch bản, ảnh, giọng đọc, video Veo).
- `CLOUDINARY_URL` – nên có, để video/ảnh AI tạo ra được lưu lâu dài.
  Không có Cloudinary thì file lưu ở `static/generated/` và **mất khi Render restart/redeploy**.

## Deploy: phải dùng Docker (để có ffmpeg)
Render → New Web Service → **Runtime: Docker** (đã có `Dockerfile`). Runtime Python thường không có ffmpeg
nên video review / ghép phim sẽ báo "chưa cài ffmpeg". Dockerfile chạy 1 worker nhiều thread – đừng tăng số worker.

## Tính năng mới
| Hạng mục | Ở đâu | Ghi chú |
|---|---|---|
| Video review AI (9:16) | Admin → AI Studio → 🎬 | Có key: AI viết kịch bản + giọng đọc + ảnh/Veo từng cảnh. Không key: slideshow từ poster + kịch bản mẫu. |
| Phim AI | AI Studio → 🎞️ | AI viết kịch bản → Veo quay từng cảnh (≤6) → ghép → tự đăng kèm poster. Cần `GEMINI_API_KEY`. |
| Thumbnail tự động | AI Studio → 🖼️ và **tự chạy khi đăng phim thiếu poster** | Nguồn: ảnh có sẵn / khung hình đẹp nhất trong video / YouTube / ảnh AI. 3 phong cách. Có nút tạo hàng loạt. |
| Đề xuất thông minh | Trang chủ "Dành cho bạn", trang xem "Đề xuất cho bạn" | TF-IDF nội dung + "người xem A cũng xem B" + gu từ yêu thích/lịch sử + độ hot 14 ngày. Có hiện lý do. Không tốn API. |
| Tích hợp tạo video AI | Form "Tạo video AI" cũ trong Quản trị giờ đẩy vào hàng đợi AI Studio | Job chạy nền, xem tiến độ thời gian thực. |
| Xem tiếp đúng giây, tự chuyển tập | Trang xem phim | Lưu vị trí mỗi 15s cho thành viên. |
| Gợi ý khi gõ tìm kiếm | Thanh tìm kiếm | Bỏ dấu: gõ "tinh yeu" ra "Tình yêu". |
| Báo link lỗi | Trang xem → admin xử lý ở Dashboard | |
| AI viết lại mô tả / gợi ý thể loại | AI Studio → ✍️ | |
| Giao diện điện thoại + PWA | Toàn site | Thanh điều hướng dưới, trình phát dính đầu màn hình, chạm to, chống zoom iOS, tai thỏ; cài lên màn hình chính được. |

## Chặn tốn tiền ngoài ý muốn
`AI_DAILY_VEO_CLIPS` (mặc định 12 clip Veo/ngày), `AI_DAILY_JOBS` (mặc định 40 job/ngày). Tối đa 3 job chờ/chạy cùng lúc, tối đa 6 cảnh/phim.

## Tên model (đổi không cần sửa code)
`GEMINI_TEXT_MODEL`, `GEMINI_IMAGE_MODEL`, `GEMINI_VIDEO_MODEL`, `GEMINI_TTS_MODEL`. Nếu báo lỗi 404/NOT_FOUND hoặc "model không hỗ trợ",
vào Google AI Studio xem tên model hiện hành rồi đặt lại biến môi trường.

## Cấu trúc
`app.py` (routes + models mới `AIJob`, `LinkReport`, cột `watch_history.position` – tự thêm khi khởi động, không cần migrate tay)
· `ai_engine.py` (Gemini/Imagen/Veo/TTS) · `ai_pipeline.py` (job nền) · `media_tools.py` (thumbnail, ffmpeg)
· `recommender.py` · `fonts/` (font có dấu tiếng Việt) · `static/sw.js`, `templates/admin_ai.html`.

## Đã sửa thêm
- Lỗi open-redirect ở nút yêu thích (`next_url` giờ chỉ nhận đường dẫn nội bộ).

## Bản vá v3.1 - sửa triệt để lỗi tạo video
**Nguyên nhân lỗi "Cannot send a request, as the client has been closed":** mỗi lần gọi AI, code tạo một `genai.Client` mới rồi bỏ đi ngay; Python dọn rác Client thì đóng luôn kết nối -> request báo lỗi. Đã sửa bằng **một client dùng chung** (có khóa luồng), tự tạo lại khi bị đóng và tự thử lại.

**Lỗi thứ hai (sẽ gặp ngay sau khi hết lỗi trên):** `requirements.txt` cũ không ghim phiên bản; `google-genai` >= 2 đã bỏ `generate_videos/generate_images` cho API key thường nên Veo/Imagen luôn lỗi. Đã ghim `google-genai>=1.30,<2` và thêm đường dự phòng tạo ảnh bằng model Gemini (`GEMINI_IMAGE_FALLBACK_MODEL`).

**Video không còn chết vì một chi tiết nhỏ:** kịch bản AI lỗi -> kịch bản mẫu; mỗi cảnh Veo -> ảnh AI -> poster -> nền gradient; giọng đọc lỗi -> dựng không tiếng; ffmpeg lỗi -> chế độ an toàn; Cloudinary lỗi -> lưu cục bộ. Dịch vụ lỗi 2 lần liên tiếp tự tắt cho các cảnh sau. Mọi sự cố hiện ở mục "cảnh báo" của job.

**Quản trị AI Studio mới:** theo dõi tiến độ trực tiếp, Hủy / Chạy lại / Xóa job, tải & copy link video, ước tính thời gian, gợi ý cách khắc phục theo từng lỗi, nút **🩺 Kiểm tra AI** (thử gọi Gemini thật + kiểm tra tên 4 model + phiên bản thư viện), tự đăng review kèm poster tự tạo.

## Bản v4 – tự chọn model AI, sửa tạo video, gọn thể loại, dễ quản trị
**Lỗi trong ảnh kiểm tra:** biến môi trường `GEMINI_TEXT_MODEL=gemini-2.5-pro` (Google đã khóa với tài khoản mới), `GEMINI_VIDEO_MODEL=veo-2.0-generate-001`
và `GEMINI_IMAGE_MODEL=imagen-3.0-generate-002` (Google đã gỡ Veo 2/3 và Imagen 3/4).
- **Không cần tự tìm tên model nữa.** `ai_engine.py` hỏi Google danh sách model đang có cho key, xếp hạng theo phiên bản mới nhất,
  thử biến môi trường trước, gặp 404/"no longer available" thì tự chuyển model khác và nhớ model chạy được.
  Khuyến nghị: **xóa 4 biến `GEMINI_*_MODEL` trên Render** (hoặc để nguyên, vẫn tự sửa).
- **Video AI** dùng Gemini Omni (Interactions API, gọi REST nên không phụ thuộc phiên bản SDK), tự dự phòng Veo nếu tài khoản còn.
  Cần API key bật thanh toán; nếu chưa có, video review vẫn dựng từ ảnh + giọng đọc.
- **Ảnh AI** dùng model ảnh Gemini (Nano Banana) mới nhất; Imagen chỉ là dự phòng cuối.
- **Thể loại trang chủ:** tách "Hành động, báo thù" thành từng thể loại riêng, đếm số phim, chỉ hiện 8 thể loại nhiều phim nhất,
  còn lại trong nút "Thêm thể loại" (có ô tìm). Chỉnh số hiện sẵn bằng `GENRE_TOP_N` trong `app.py`.
- **Quản trị:** Dashboard có "Công cụ nhanh": chuẩn hóa thể loại hàng loạt, làm mới model AI, trạng thái AI/ffmpeg/Cloudinary và số job lỗi 24h.
  Nút 🩺 Kiểm tra AI giờ hiện model thực sự đang dùng.
