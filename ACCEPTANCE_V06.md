# EgoFlow G05 · Đối chiếu Proposal N1-02B v0.6

**Đủ trình diễn quy trình gán nhãn có người kiểm tra. Chưa hoàn tất đối chứng hiệu suất.** Các vai trò dưới đây là đề xuất bàn giao. Kiểm thử dùng dữ liệu thật để kiểm tra tích hợp và hộp có đáp án biết trước để kiểm tra logic. Kết quả không cho biết người gán nhãn làm nhanh hơn bao nhiêu.

## Kịch bản trình diễn

1. Mở [bài thực hành](https://egoflow-g05-live.vercel.app/studio.html?example=practice#/scenes/sample-scene-0002) trong Chrome trên laptop. Giới thiệu xe trắng và mốc F0. Đến F4, ẩn rồi hiện Preview. Nó giữ nguyên tư thế thế giới, bù chuyển động xe thu, nên xe đang chạy có thể lệch.
2. Dùng C và bấm lên LiDAR hoặc chọn vị trí mẫu, kiểm tra ảnh trước, nhấn K. F1–F3 được nội suy, F5–F8 được ngoại suy. Nhảy F12 để thấy Preview từ F4 mà không sinh hàng loạt. Đến F15, thử vị trí mẫu và nhấn K.
3. Bấm cảnh báo, kiểm tra ảnh và số điểm, tiếp nhận rồi xử lý. Duyệt từng dự đoán sau khi xem. Kiểm tra và xuất JSON. Bài mẫu hoàn thành có 16 hộp cùng ID, 3 mốc và 13 nháp đã duyệt. Cờ ready_for_qa chỉ báo sẵn sàng gửi kiểm tra. Không dùng bản nháp như nhãn phát hành.
4. Nếu có ZIP TEAM, [mở trên máy](https://egoflow-g05-live.vercel.app/studio.html?source=local#/) → Xe vào cua. Ở F15 giữa F8 và F23 có 0 điểm trong hộp và 6 ảnh. Phóng to ảnh trước. Không bấm K trên hộp lệch. Quay về [kết quả](https://egoflow-g05-live.vercel.app/#cases) giải thích giới hạn.
5. Cài đặt và phím tắt → Đặt lại phiên để tập lại sau khi xuất. Đặt lại trong chế độ ZIP xóa tiến độ mọi cảnh của ZIP này. Đóng tab sẽ mất phiên mô phỏng. Mất mạng thì mở Mo-EgoFlow.command trong bản đã đóng gói. Nên mở sẵn bản dự phòng vì trình duyệt lưu riêng từng địa chỉ.

## Bảng nghiệm thu

| Mã | Phụ thuộc | Phần đã kiểm tra và mã nguồn | Trạng thái và việc còn lại | Đầu mối đề xuất |
|---|---|---|---|---|
| T01 | — | hosting/local_scene.py, sensor-worker.js · chọn ZIP, liên kết LiDAR và 6 RGB theo thời gian | Đạt với các gói đã định danh, chưa nhận ZIP tùy ý | Dữ liệu |
| T02 | T01 | store.py, service.py · thêm, sửa, xóa, khôi phục, giữ ID, End Track, chặn xung đột | Đạt các ca TR, lưu trình duyệt theo phiên | Studio |
| T03 | T01–02 | viewer3d.js, studio.js, projections.js · 3D, trên, trước, bên, chỉnh tâm, hướng, kích thước, Q/E chuyển mốc | Đạt luồng Chrome desktop. Điện thoại dùng xem dashboard | Giao diện |
| T04 | T01–03 | service.py, contract.py · Preview mọi ID hợp lệ, không ghi khi nhảy, xác nhận riêng | Đạt TR-01/02/11/12/13. Không tự theo xe | Hình học |
| T04P | T01/03/04 | camera-projection.js, projections.js · pose từng ảnh, chọn, phóng, cắt cạnh, báo thiếu | Đạt CAM-01 đến CAM-05 trong bộ thử. Vật động có thể lệch do thời gian | Camera |
| T05 | T02/04 | propagate.py · nội suy theo thời gian, giới hạn đuôi bằng khoảng hai mốc cuối, tính lại khi thay đổi | Đạt TR-03 đến TR-08. Rẽ và đổi tốc độ cần thêm mốc | Hình học |
| T06 | T02/03/05 | frame_support.py, review.py, review.js · điểm trong hộp, giảm điểm, chuyển đúng frame và ID, tách tiếp nhận và xử lý | Đạt TR-09. Cảnh báo có thể nhầm và bỏ sót | QC |
| T07 | T02–06, T04P | review.py, io_formats.py, benchmark.js · kiểm tra thiếu, trùng, xuất, đồng hồ và nhật ký | Đạt TR-10 phía Studio. Còn kiểm tra quy đổi file xuất CVAT thực tế | QC và tích hợp |
| T08 | T01–07, T04P | test_*.py, evaluate_cases.py, prepare_cvat.py, prepare_pilot.py | Một phần. Chưa nhập vào CVAT tương thích, kiểm chứng tương đương và đo cặp người thật | Nhóm thử nghiệm |

## Bằng chứng và giới hạn

- TR-01…13 chạy trên mô phỏng và hai cảnh cảm biến sạch 0103, 0916. Tổng 39 lượt. Hộp kiểm thử do chương trình đặt. Chrome kiểm thêm 3 track, chỉnh, lưu, tải lại, kết thúc, hủy và xuất.
- CAM-01/02 so với nuScenes devkit trên 81 khung, 486 ảnh, 3.888 đỉnh kiểm tra tĩnh. Sai số tối đa dưới 0,1 pixel. Camera lệch LiDAR từ −45,365 tới +1,204 ms. CAM-03/05 dùng Chrome với ảnh mô phỏng và thật. CAM-04 dùng ca hình học và phản hồi cố ý thiếu ảnh hoặc hiệu chuẩn rồi khôi phục.
- Đã đọc lại 6 gói CVAT, 243 PCD và 1.458 cặp JPEG–hiệu chuẩn. Chưa kiểm tra trong ứng dụng. [CVAT 2.84.0](https://github.com/cvat-ai/cvat/releases/tag/v2.84.0) bổ sung chiếu cuboid trên ảnh đã hiệu chuẩn. [Cấu trúc nhập 3D](https://docs.cvat.ai/docs/workspace/tasks-page/). Dùng bản tương thích, xác minh trục, kênh, ảnh và thứ tự từng khung trước khi đối chứng.
- 84 dòng ca khó tương ứng 81 mục tiêu duy nhất. So trên cùng 58 mục tiêu có đủ dữ liệu. Dùng hai mốc chuẩn lý tưởng ở t±1 hoặc t±2 và chỉ chấm t. Số hộp đạt IoU 3D ≥0,95 lần lượt là **19/58 và 4/58**, IoU trung bình **0,695 và 0,512**, lệch tâm **0,755 và 1,296 m**. Tăng khoảng mốc có thể làm giảm chất lượng. Không suy rộng ra mọi cảnh.
- Với t±1 trên toàn bộ 81 mục tiêu, cảnh báo điểm và chuyển động phát hiện 35/53 lỗi, bỏ sót 18, báo nhầm 20/28 hộp đạt. Giảm điểm không tự chứng minh che khuất. Trên xe rẽ thật, thêm mốc lý tưởng F15 giảm lệch tâm từ 5,053 xuống 0,990 m, vẫn 0/13 hộp đạt. Hai mốc không mô tả được mọi quỹ đạo.
- T08 cần giữ nhãn chuẩn riêng, 7 tình huống, cùng khung, cùng vật thể, cùng tiêu chí chốt trước, hoán đổi thứ tự người thử. Tính cả thời gian chờ, số thao tác và mốc, chỉnh sửa, xem ảnh, độ đầy đủ, tính liên tục ID, IoU 3D/BEV, lệch tâm và yaw, độ trễ QC và cảnh báo sai. Chưa kết luận tiết kiệm thời gian. Smart Jump/3D SOT nằm ngoài phạm vi.

## Chạy lại

Dùng Python 3.12. Thử camera cần Node 22+, numpy, Pillow và nuscenes-devkit. Trình duyệt cần Playwright và Chrome. Đặt TEAM, RGB và BENCH trỏ tới ba ZIP gốc trong máy. Thư mục đầu ra phải mới.

```sh
python3 -B test_meeting.py
python3 -B test_motion.py
python3 -B test_proposal.py "$TEAM"
node --experimental-default-type=module test_camera.mjs
python3 -B test_camera.py "$TEAM"
python3 -B evaluate_cases.py "$BENCH" --out ../results.json
python3 -B prepare_cvat.py "$BENCH" ../CVAT --team "$TEAM"
python3 -B test_cvat.py "$BENCH" ../CVAT --team "$TEAM"
python3 -B prepare_pilot.py "$BENCH" ../pilot
python3 -B hosting/build.py ../release
python3 -B hosting/pack_offline.py ../release ../Offline
BROWSER_CHANNEL=chrome python3 -B test_preview.py ../Offline "$TEAM" "$BENCH" "$RGB" ../pilot/EgoFlow-Sensors.zip
```

Giữ ZIP, CSV, ảnh chụp, kết quả từng người và DB ngoài Git. Chỉ triển khai thư mục release. Bản dựng lần đầu tải Pyodide và SQLite theo mã kiểm tra cố định. Sau đó gói ngoại tuyến tự phục vụ toàn bộ tài nguyên.
