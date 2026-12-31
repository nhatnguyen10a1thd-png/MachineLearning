# PetLens · Sửa trước khi chạy Colab T4

Tiếp tục trên bản hiện có của `notebooks/PetLens_Training.ipynb`. Sửa trực tiếp, kiểm thử, đồng bộ README và `docs/BAO_CAO.md`. Giữ 5 giai đoạn, 14 bước và các yêu cầu của `docs/PROMPT_ANTIGRAVITY_PETLENS.md`. Chỉ đọc source các cell liên quan, tránh in output ảnh, tránh viết lại toàn bộ. Giữ các thay đổi chưa commit và bản demo. Không sửa CSV gốc, không ghi đè mô hình, kết quả, cache hay lần chạy trước. Không commit/push.

## 1. Sửa chia tập trước khi huấn luyện

Bước 3.2 chỉ kiểm tra nhóm khai báo sẵn. Quét độc lập 7.328 ảnh Oxford theo `petlens/evaluate.py::check_similarity` trên mọi cặp tìm thấy 18 cặp có RGB RMSE < 5, trong đó 8 cặp khác tập. Các cặp sau dùng để kiểm thử, không mã hóa cứng vào thuật toán.

| Train | Test | Validation |
| --- | --- | --- |
| Bombay_132 | Bombay_107, Bombay_19 | |
| keeshond_104 | keeshond_170 | |
| keeshond_162 | keeshond_101 | |
| Abyssinian_5 | Abyssinian_87 | |
| japanese_chin_194 | japanese_chin_79 | |
| Bombay_139 | | Bombay_114 |
| Abyssinian_63 | | Abyssinian_40 |

- Trước EDA, kiểm tra trùng nội dung bằng hash và ảnh gần trùng bằng RGB resize bilinear 256×256 rồi average pooling 16×16, RMSE trên 768 giá trị. So từng khối để tiết kiệm RAM. Chỉ dùng cho kiểm tra toàn vẹn. Không dựa vào `similarity.csv` cũ vì phép chia đã đổi.
- Hợp nhất bắc cầu các cặp với `group_id` gốc. Lưu nhóm gốc, nhóm hợp nhất và bảng cặp kèm khoảng cách. Giữ cách chia phân tầng seed 42 ban đầu rồi sửa xung đột trước khi chốt. Với dữ liệu này có thể chuyển 7 ảnh train ở bảng trên về cùng tập với ảnh gần trùng, mỗi ảnh đổi chỗ với một ảnh đơn cùng nguồn, giống, trạng thái nhãn ở tập đích. Chọn ứng viên theo ID đã sắp và seed 42. Không đụng các nhóm khác hay mẫu gate. Nếu không giải được, báo ID và dừng trước khi train.
- Chạy lại từ đầu, assert 0 cặp/nhóm xuyên tập và xuyên vai trò, tái lập đúng ID. Giữ 5.130/1.099/1.099, 285/61/61 ảnh có nhãn, đủ 37 giống, các vai trò Oxford 4.945/185/886/213/1.099, Wikimedia riêng 100/100/150. Kiểm thử phải bắt được trường hợp cố tình tách một nhóm.

## 2. Khóa cấu hình rồi mới chạy test

Chuyển việc đọc ảnh và trích `X_te_r` từ Bước 7 sang Bước 11. Cuối Bước 10 lưu checkpoint, heads, lựa chọn C, ngưỡng và định danh phép chia. Bước 11 kiểm tra và nạp đúng bộ đã khóa trước khi suy luận. Thử thiếu cấu hình thì phải dừng trước khi đọc ảnh test. CPU chạy thử bằng mẫu tách từ dữ liệu phát triển, tránh sử dụng test chính thức. Ghi đúng khởi tạo ngẫu nhiên khi `pretrained=False`. Không chọn tham số theo test.

## 3. Bảo đảm xuất ZIP và kiểm thử Flask độc lập

- `data/petlens-input.zip` có `petlens/app.py` nhưng thiếu `models/appearance/heads.npz` và `results/examples.csv`. Import ứng dụng ở Bước 13 đọc demo cũ trước khi gán cặp mới, có thể dừng trước `files.download`. Tách kiểm thử Flask khỏi phụ thuộc demo. Dùng thư mục tạm chứa mã cần thiết, cặp vừa xuất và dữ liệu tối thiểu cho trang ví dụ, khởi động Flask trong tiến trình riêng. Nếu môi trường thiếu mã Flask, vẫn cho tải ZIP và báo rõ chưa kiểm thử Flask. Thử cả đường nạp ZIP đầu vào trong môi trường sạch.
- So tất cả tensor encoder, thứ tự lớp, trọng số và ngưỡng heads khi nạp lại. Kiểm thử âm tính phải bắt được sai lệch ở cả hai tệp. So Flask với dự đoán notebook trên ảnh thật, giữ nguyên ngưỡng. Báo số accepted, rejected, unclear, kiểm tra tệp lỗi HTTP 400. Nếu phải ép ngưỡng để kiểm tra nhánh, ghi riêng đó là kiểm thử giả lập.
- Dùng thư mục mới cho mỗi lần chạy. Lưu biểu đồ thực tế vào `figures/` trước khi đóng gói, kiểm tra nội dung ZIP và đường dẫn trong tài liệu. Không xóa workspace Colab có sẵn.

## 4. Làm sâu phần nhận xét

Tính lại toàn bộ EDA sau khi đổi nhóm. Dưới từng hình cần có số liệu, mẫu số, so sánh, giới hạn, quyết định và cách kiểm tra. Mục 4.4b cần giải thích riêng từng đường. Ví dụ ở bản trước sửa, chiều dài lông không rõ ở nhóm chủ thể nhỏ nhất là 17/72 so với 5/71 ở nhóm lớn nhất. Kiểm tra xu hướng qua cả bốn nhóm, đối chiếu tai và mảng trắng, xem ảnh train rồi mới đề xuất xử lý. Không quy nguyên nhân cho bối cảnh chụp khi chưa đo. Không gắn cứng số cũ. Bổ sung giải thích đường học, bảng lựa chọn ngưỡng và độ phủ, ảnh minh họa lỗi có nhận xét ở Bước 12 khi có kết quả thật.

Chạy từ kernel sạch và `python -B -m unittest discover -s tests -v`. Báo ngắn số nhóm còn xung đột, số mẫu, kiểm thử đã chạy, vị trí ZIP và phần chưa xác minh. Nếu chỉ có CPU, ghi rõ chưa huấn luyện chính thức trên T4. Không lấy điểm demo cũ hay điểm chạy thử làm kết quả mới.
