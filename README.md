# EgoFlow · G05 / N1-02B

[Thực hành 16 khung](https://egoflow-g05-live.vercel.app/studio.html?example=practice#/scenes/sample-scene-0002) · [Mở ZIP trên máy](https://egoflow-g05-live.vercel.app/studio.html?source=local#/) · [Kết quả ca khó](https://egoflow-g05-live.vercel.app/#cases) · [Đối chiếu Proposal v0.6 và kịch bản demo](ACCEPTANCE_V06.md)

Bản demo có 6 camera mô phỏng. Chế độ ZIP chạy Python trong trình duyệt, hỗ trợ TEAM, Dev-RGB-0916, N1-02B_benchmark và gói EgoFlow-Sensors tạo từ prepare_pilot.py. Tiến độ ZIP nằm trên trình duyệt và được phát lại khi mở cùng tệp. Chưa có đối chứng thời gian với người dùng CVAT.

[Demo](https://egoflow-g05-live.vercel.app/) · [Xe rẽ 90°](https://egoflow-g05-live.vercel.app/studio.html?example=turn#/scenes/sample-scene-0001) · [So sánh mốc](https://egoflow-g05-live.vercel.app/#motion)

MVP gán nhãn hộp 3D dựa trên Studio của nhóm. Mở ca xe rẽ để xem hai mốc F0 và F19 trên dữ liệu mô phỏng. Chọn F9 trong QC, đối chiếu LiDAR, chỉnh hộp nếu cần rồi nhấn K. Kiểm tra hai đoạn mới, hoàn tác hoặc xuất QC theo vật thể. Nhấn K khi chưa chỉnh chỉ xác nhận dự đoán hiện có.

## Chạy bản giống Vercel

Dùng Python 3.12, chạy từ gốc repo. Thư mục đầu ra phải chưa tồn tại.

```sh
python3 -B test_motion.py
python3 -B test_meeting.py
python3 -B hosting/build.py ../egoflow-dist
python3 -B preview.py ../egoflow-dist
```

Mở http://127.0.0.1:8176/ hoặc /studio.html#/. Để kiểm tra trình duyệt, cài Python Playwright và Chromium rồi chạy `python3 test_browser.py` ở terminal khác. Có thể đặt BROWSER_CHANNEL=chrome nếu đã có Chrome. Triển khai **chỉ thư mục đầu ra** lên project egoflow-g05-live bằng Vercel CLI. Bản build thay lớp HTTP cho Studio để phát lại thao tác qua Python WSGI.

## Phạm vi đo và quyết định QC

- Nội suy trong hệ global với ego pose, SLERP cho hướng và Hermite có điều kiện cho XY. Nếu không qua kiểm tra, dùng tuyến tính. Khi hướng trung bình lệch dây cung tối đa 3° và xe rẽ 10–90°, hiệu chỉnh độ dài tiếp tuyến theo cung tròn. Trên 18 khung giữa của ca mô phỏng rẽ đều, sai số tâm trung bình từ 0,4675 m xuống 0,0797 m. Bảy ca chọn sẵn không đổi kết quả tổng hợp ở độ chính xác hiển thị.
- QC đếm điểm trong hộp xoay. Báo thiếu cảm biến riêng với dưới 3 điểm. Ưu tiên kiểm tra mốc giữa nếu hướng thay đổi từ 10°, khoảng cách từ 4 khung và dịch chuyển từ 0,5 m, hoặc tốc độ trung bình hai đoạn liền kề chênh từ 2 m/s. Đây là ngưỡng gợi ý. Hai đầu không cho biết đầy đủ chuyển động giữa đoạn. Không tự duyệt hộp.
- Trên val_113, 6.961/7.399 track có ít nhất một cặp đạt cách ≥2 khung và 4.777/7.399 đạt ≥4. Mức giảm 29,5 điểm phần trăm dùng chung mẫu số, kể cả track ngắn. Không suy ra độ chính xác cho mọi cặp cách 4 khung.
- So sánh mốc giữa dùng nhãn chuẩn lý tưởng, loại mốc thêm khỏi cả hai lượt chấm. Với xe rẽ F8–F23, sai số tâm giảm từ 5,053 m xuống 0,990 m nhưng vẫn 0/13 khung đạt IoU 3D ≥0,95. Các cửa sổ ngắn có chồng lấn. Đường cơ sở LiDAR tuyến tính chỉ mô phỏng cách nội suy, không phải phép đo phần mềm CVAT.
- Tái lập từ file riêng của nhóm bằng cách chạy lần lượt compare_team.py, check_midpoint.py và check_stride.py với đối số là đường dẫn EgoFlow-G05-TEAM.zip. Đầu ra JSON tương ứng với pose, midpoint và stride trong n1_02b/web/home. hosting/keyframes.py nhận CSV FARTHEST_VALID_KEYFRAME_PAIRS_PER_TRACK và tạo keyframes.json.

## Lưu dữ liệu

Studio có ba cảnh mô phỏng. Phiên xe rẽ tách khỏi phiên thường trong sessionStorage. Tối đa 48 thao tác ghi gồm cả mốc mẫu hoặc khoảng 58 KB. Xuất nháp trước khi đóng tab. Trình xem RGB đọc ZIP cục bộ. Không có phiên đăng nhập, đồng bộ cộng tác hay phát hành nhãn chính thức. [Nhập QC vào Supabase](supabase/README.md) dùng kết nối quản trị riêng. Không đưa khóa, CSV, DB hoặc dữ liệu cảm biến vào repo.
