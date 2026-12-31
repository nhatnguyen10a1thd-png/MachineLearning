# Kịch bản demo bảo vệ và bộ ảnh phản ví dụ · PetLens V3

Tài liệu này dùng để trình diễn trực tiếp ứng dụng Flask CPU (`python app.py`, mặc định nạp mô hình **V3** từ `models/clean.pt` và `models/appearance/heads.npz`). Toàn bộ 6 ảnh mẫu trên giao diện ([results/examples.csv](../results/examples.csv)) và 14 ca dưới đây đều **nằm ngoài `train_model`** của phép chia 70/15/15 và đã được gọi thực tế qua `POST /predict` ([runs/demo_pack/verified_cases.json](../runs/demo_pack/verified_cases.json)).

---

## 1. Chuẩn bị trước buổi bảo vệ (1 phút)

```powershell
# Kiểm tra trọng số mặc định V3 và chạy web cục bộ
python -X utf8 -B app.py
```

- Mở `http://127.0.0.1:5000` (yêu cầu sẵn tệp trọng số CLIP và SigLIP2 theo hướng dẫn trong [README.md](../README.md)).
- Sẵn sàng mở thư mục `runs/demo_pack/images/` để kéo-thả các ca ngoài 6 ảnh mẫu nhanh.
- Phương án dự phòng khi mất mạng hoặc máy chậm: mở trực tiếp biên bản JSON [verified_cases.json](../runs/demo_pack/verified_cases.json) — mọi phản hồi và thời gian suy luận CPU đã được lưu sẵn.

---

## 2. Kịch bản trình bày trực tiếp (6 phút)

| Thời lượng | Bước thao tác trên UI (`127.0.0.1:5000`) | Điều cần nhấn mạnh với hội đồng |
| --- | --- | --- |
| `0:00–0:45` | Mở trang chủ, giới thiệu 6 nút ảnh mẫu (đều thuộc tập kiểm tra / ngoài huấn luyện). | Nêu 3 bài toán con: (1) 37 giống chó mèo, (2) 3 đặc điểm ngoại hình kèm ngưỡng *"Chưa đủ chắc"*, (3) cổng từ chối OOD phát hiện giống lạ, chó lai và ảnh ngoài chó mèo. |
| `0:45–1:45` | Bấm mẫu **`american_bulldog_104`** (chó chuẩn) và **`Abyssinian_133`** (mèo chuẩn). | Chó đi qua cổng ResNet-50 + CLIP (~494 ms); mèo khi cả ResNet và CLIP đồng thuận sẽ kích hoạt **nhánh mèo V3** có SigLIP2 (~1.318 ms). Hiển thị Top-3 giống + đủ 3 đặc điểm. |
| `1:45–2:30` | Bấm mẫu **`Bengal_149`** (hoặc kéo `Birman_176`). | Minh họa **cảnh báo trung thực**: giống vẫn đúng (`Bengal` 97,94%), dáng tai và độ dài lông rõ, riêng `white_patch` bị gán **“Chưa đủ chắc”** vì xác suất dưới ngưỡng khóa 0,65. |
| `2:30–3:30` | Bấm **`commons_116576661`** (`Lykoi` — mèo lạ chưa học), **`commons_101576343`** (`non_pet`), rồi kéo **`commons_10109216`** (chó lạ) và **`commons_127085654`** (chó lai). | Cổng từ chối trả `status: "rejected"` và **ẩn hoàn toàn** tên giống lẫn đặc điểm ngoại hình. Riêng `Lykoi` không có trong tập học V3 và không có trong `clip_labels.txt` (ca từ chối zero-shot). |
| `3:30–4:45` | Trình bày **ảnh phản ví dụ trung thực**: bấm **`boxer_59`** (nhận sai giống), kéo **`commons_102987755`** (giống lạ lọt cổng) và **`american_pit_bull_terrier_184`** (giống quen bị từ chối nhầm). | Nhấn mạnh tinh thần khoa học: báo cáo cả 3 dạng lỗi (`In-scope Error`, `False Acceptance`, `False Rejection`) thay vì chỉ chọn ca đẹp. |
| `4:45–5:30` | Kéo **`exif_rotated_sample.jpg`** (xoay 90° kèm cờ EXIF 274=6) và minh họa tệp lỗi HTTP 400 (`corrupted_bytes`). | Hệ thống tự sửa hướng ảnh EXIF (vẫn đoán đúng `American Bulldog` 75,36% so với gốc 75,23%) và chặn tệp hỏng ở mức HTTP 400. |
| `5:30–6:00` | Kết luận: nêu các hạn chế thực tế (407 nhãn AI đang chờ duyệt người qua `tools/review_attributes.py`, lệch nguồn Oxford vs ảnh đời thường). | Mời hội đồng đặt câu hỏi phản biện. |

---

## 3. Bảng 14 ca demo và phản ví dụ đã kiểm thử thực tế (Flask V3 CPU)

| # | Nhóm | Mã / Tệp (`runs/demo_pack/images/`) | HTTP | Kết quả Flask V3 | Top-1 / Ghi chú | Thời gian CPU |
| ---: | --- | --- | ---: | --- | --- | ---: |
| 1 | Chuẩn | `american_bulldog_104` | 200 | `accepted` | **American Bulldog** (75,23%) · tai `drooping`, lông `short`, trắng `yes` | 494 ms |
| 2 | Chuẩn | `Abyssinian_133` | 200 | `accepted` | **Abyssinian** (98,15%) · qua nhánh mèo V3 · tai `upright`, lông `short`, trắng `no` | 1.318 ms |
| 3 | Chuẩn | `american_pit_bull_terrier_143` | 200 | `accepted` | **American Pit Bull Terrier** (99,88%) · đủ 3 đặc điểm rõ | 576 ms |
| 4 | Chưa chắc | `Bengal_149` | 200 | `accepted` | **Bengal** (97,94%) · **`white_patch: unclear`** (“Chưa đủ chắc”) | 1.241 ms |
| 5 | Chưa chắc | `Birman_176` | 200 | `accepted` | **Birman** (73,29%) · **`white_patch: unclear`** (“Chưa đủ chắc”) | 1.995 ms |
| 6 | Từ chối đúng | `commons_10109216` (chó lạ) | 200 | `rejected` | Chặn bởi cổng ResNet + CLIP, ẩn giống và ngoại hình | 579 ms |
| 7 | Từ chối đúng | `commons_116576661` (`Lykoi`, mèo lạ chưa gặp) | 200 | `rejected` | Chặn bởi nhánh mèo V3 (giống ngoài tập học & ngoài `clip_labels.txt`) | 1.604 ms |
| 8 | Từ chối đúng | `commons_127085654` (chó lai `mixed`) | 200 | `rejected` | Chặn đúng nhóm lai | 707 ms |
| 9 | Từ chối đúng | `commons_101576343` (`non_pet`) | 200 | `rejected` | Chặn đúng ảnh không có chó mèo | 593 ms |
| 10 | **Phản ví dụ** | `commons_102987755` (giống lạ) | 200 | `accepted` ⚠️ | **False Acceptance**: lọt cổng và bị gán `Boxer` (94,67%) | 489 ms |
| 11 | **Phản ví dụ** | `american_pit_bull_terrier_184` (ảnh quen) | 200 | `rejected` ⚠️ | **False Rejection**: ảnh giống quen sát ngưỡng bị từ chối nhầm | 647 ms |
| 12 | **Phản ví dụ** | `boxer_59` (Boxer) | 200 | `accepted` ⚠️ | **In-scope Misclassification**: nhầm sang `American Bulldog` (99,03%), `white_patch: unclear` | 565 ms |
| 13 | **Phản ví dụ** | `corrupted_bytes` (dữ liệu rác) | 400 | `error` | *"Không đọc được ảnh. Hãy thử JPG, PNG hoặc WebP."* | — |
| 14 | **Phản ví dụ** | `exif_rotated_sample.jpg` (xoay 90°, EXIF 274=6) | 200 | `accepted` | Tự xoay lại đúng hướng: `American Bulldog` (75,36%) — lệch 0,13 điểm % do nén lại JPEG | 645 ms |

*Lưu ý thời gian suy luận:* Ảnh chó không kích hoạt SigLIP2 (~0,5–0,7s trên CPU); ảnh mèo kích hoạt thêm SigLIP2 (~1,2–2,0s trên CPU). Cả 6 ảnh hiển thị trên gallery (`american_bulldog_104`, `Abyssinian_133`, `Bengal_149`, `boxer_59`, `commons_116576661`, `commons_101576343`) đều là tập con của bảng trên.

---

## 4. Bộ 10 câu hỏi phản biện dự kiến từ hội đồng

1. **Vì sao mô hình V3 nhanh hơn hay chậm hơn khi gặp ảnh mèo?**  
   Ảnh được định tuyến động: chỉ khi cả ResNet-50 và CLIP cùng dự đoán mèo thì hệ thống mới gọi thêm SigLIP2. Vì vậy trên CPU, ảnh chó mất khoảng 0,5–0,7 giây còn ảnh mèo mất khoảng 1,2–2,0 giây.
2. **Nhãn thật hoặc mặt nạ trimap có bị dùng khi demo web không?**  
   Không. `POST /predict` chỉ nhận ảnh RGB người dùng tải lên, tự xoay theo EXIF và đệm viền. Mặt nạ trimap chỉ phục vụ EDA ở Chương 3.
3. **Vì sao nói mô hình đạt 98,48% loại giống lạ ở vòng 2 nhưng vẫn phải đánh giá lại trên giống mèo hoàn toàn chưa gặp?**  
   Trong 66 ảnh `external_audit` vòng 2, cả 5 giống lạ (Exotic Shorthair, Munchkin, Scottish Fold, Siberian, Turkish Angora) đều đã có ảnh âm trong `cat_fit`. Do đó cần tách riêng Leave-Breeds-Out CV và 41 ảnh thuộc 10 giống hoàn toàn chưa gặp (gồm 16 ảnh zero-shot không có trong `clip_labels.txt`).
4. **Danh sách `clip_labels.txt` có gây thiên lệch cho kết quả từ chối giống lạ không?**  
   Có thể. Vì vậy đồ án tách riêng Tầng 2 (25 ảnh có tên trong `clip_labels.txt`) và Tầng 3 (16 ảnh không có trong `clip_labels.txt`, ví dụ `Lykoi`, `Don Sphynx`, `German Rex`, `British Longhair`, `European Shorthair`) để đánh giá trung thực khả năng zero-shot.
5. **Phần nào trong PetLens thuộc thuật toán đã học trong môn Học máy?**  
   Softmax Regression (37 giống), Logistic Regression có L2 (3 đặc điểm ngoại hình và cổng từ chối), cùng các mốc đối chiếu Cây quyết định Gini, Bernoulli Naive Bayes và PCA. ResNet-50 là bộ trích đặc trưng đã tinh chỉnh; CLIP và SigLIP2 là bộ trích đặc trưng cố định (zero-shot/frozen).
6. **Vì sao dùng phương án có mất mát thấp hơn thay vì accuracy cao nhất khi chọn checkpoint ResNet-50?**  
   Cross-entropy phạt mạnh các dự đoán sai tự tin — rất quan trọng với bài toán từ chối ảnh ngoài phân phối. Sau epoch 4, accuracy validation tăng nhẹ nhưng loss tăng trở lại (dấu hiệu quá khớp).
7. **Có bằng chứng rằng mỗi thành phần (CLIP, SigLIP2, vector ảnh, trọng số nguồn, tinh chỉnh ResNet) thực sự đóng góp không?**  
   Có — trình bày trực tiếp bảng ablation lũy tiến (`A0..A5`) và bảng loại bỏ đúng 1 yếu tố trên cùng 772 ảnh & 5 fold trong Mục 5.14 của [BAO_CAO.md](BAO_CAO.md).
8. **407 nhãn ngoại hình do AI gán thì có đáng tin không?**  
   Chưa đủ để khẳng định tuyệt đối. Đồ án đã chạy tiền sàng lọc tự động bằng CLIP + SigLIP2 + Logistic (`runs/attribute_audit/triage.csv`) phát hiện các ca nghi lệch/nhãn `unclear`, và xây dựng công cụ duyệt mù cục bộ (`python tools/review_attributes.py`) tính hệ số Cohen's κ giữa người và AI.
9. **Tại sao cùng `boxer_59` lại vừa bị sai giống (`American Bulldog` 99,03%) vừa được cổng chấp nhận?**  
   Boxer và American Bulldog đều nằm trong 37 giống quen và có hình thái rất gần nhau. Cổng từ chối chỉ kiểm tra **trong/ngoài phạm vi 37 giống** (OOD), không thay thế được độ phân biệt giữa hai giống gần nhau bên trong phạm vi.
10. **Những cải tiến ưu tiên tiếp theo để đưa sản phẩm vào sử dụng thực tế?**  
    (a) Hoàn tất kiểm chứng độc lập của người trên 407 nhãn (và mở rộng thêm cá thể biến thiên trong cùng giống), (b) thu thập tập kiểm tra mù chụp bằng điện thoại ngoài đời với nhiều giống lạ chưa từng thấy, (c) tối ưu hóa thời gian suy luận nhánh mèo (chuyển sang ONNX/FP16 hoặc chỉ gọi SigLIP2 khi điểm CLIP vùng biên).
