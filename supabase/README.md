# Đồng bộ QC lên Supabase

Dùng PostgreSQL từ máy quản trị. Không đặt mật khẩu vào mã nguồn hoặc trang web. Dùng PGSERVICE trỏ đúng dự án, cấu hình chứng thư CA và thông tin kết nối trong cấu hình libpq trên máy. Dùng tài khoản chủ bảng khi thử trên dự án riêng. Bảng ở schema egoflow có RLS và không cấp quyền cho trình duyệt.

1. Tạo bảng một lần bằng `psql -X -v ON_ERROR_STOP=1 -f supabase/qc.sql`.
2. Trong Studio, lưu hai mốc của cùng vật thể. Mở QC nội suy và chọn Xuất QC của vật thể.
3. Chạy `python3 supabase/upload.py duong-dan-den-file.json`. Nhập lại cùng nội dung không sinh bản ghi trùng.
4. Đối chiếu bằng `select scene,track,revision,frame,points from egoflow.frame_qc order by recorded_at desc,frame;`

Mỗi lần nhập là ảnh chụp các khung còn là nháp nội suy. Sau khi đặt thêm mốc, xuất lại để tạo bản mới. Số điểm rỗng nghĩa là thiếu cảm biến. Bản này không tải ảnh, LiDAR thô hay toàn bộ tọa độ hộp lên cloud. Không kết nối tài khoản quản trị với ứng dụng công khai.
