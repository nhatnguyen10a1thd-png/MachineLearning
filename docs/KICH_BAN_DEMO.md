# Kịch bản demo và bảo vệ PetLens

> Tài liệu đối chiếu 3 chế độ chạy trên cùng `app.py` và bộ trích ResNet-50 đã tinh chỉnh ở lượt huấn luyện GPU gốc: đặt `$env:PETLENS_MODELS='models'` để trình diễn đúng **báo cáo cuối kỳ V3 / bản nộp CSV**; đặt `$env:PETLENS_MODELS='v3.1'` để bật thêm đối chiếu mảng trắng nhãn người V3.1; bỏ biến môi trường để chạy **PetLens 37** gọn nhẹ thuần CPU. Xem thêm [README](../README.md).

Tài liệu trình bày kịch bản demo cho cả bản gọn nhẹ thuần CPU (**Phần A · PetLens 37**) và bản đầy đủ 3 bài toán con có cổng từ chối OOD (**Phần B · V3 với `PETLENS_MODELS=models` hoặc V3.1 với `PETLENS_MODELS=v3.1`**).

## Phần A · Bản gọn nhẹ CPU mặc định (`PetLens 37`, 1–2 phút)

Chạy `python -X utf8 -B app.py` khi chưa đặt `PETLENS_MODELS`. Mở [trang demo](http://127.0.0.1:5000). Phần này dùng bốn ảnh Oxford và [notebook 37 giống](../notebooks/archive/PetLens_Training_37.ipynb).

1. Mở mẫu **American Bulldog**, đọc tên và ba điểm dự đoán. Mỗi ảnh nhận ba lựa chọn trong danh sách đã học. Điểm ba lựa chọn có thể cộng lại dưới 100% vì còn 34 lớp khác.
2. Chuyển sang **Abyssinian** và **Bengal**. Phân biệt nhãn giống thật của ảnh mẫu với ba thuộc tính ngoại hình bổ sung. Mô hình chỉ nhận dữ liệu ảnh.
3. Bấm **Boxer**. So sánh với nhãn thật, mở [các lỗi trong tập kiểm tra](../runs/breed37/demo/errors.csv) và thảo luận một trường hợp nhận nhầm dù điểm cao. Tệp mẫu đã được nén lại nên có thể khác điểm trên ảnh gốc.
4. Mở bước 10 và 11 của notebook. Phân biệt ứng viên (chọn C trên 886 ảnh, khớp T trên 213 ảnh riêng) với bản demo (giữ trọng số V3, tái lập hiệu chỉnh trên 886 ảnh). So sánh log loss và ECE trên cùng 1.099 ảnh. Nhiệt độ dương không đổi thứ hạng.
5. Chạy `python -X utf8 -B -m tools.verify_37` để đối chiếu với tệp gốc, kiểm tra tệp hỏng và giới hạn dung lượng.

---

## Phần B · Bản đầy đủ 3 bài toán con có cổng OOD (`PETLENS_MODELS=v3.1`, kịch bản bảo vệ 6 phút)

Chạy chế độ `PETLENS_MODELS=v3.1` để kích hoạt cổng từ chối OOD (CLIP + SigLIP2) và so sánh hai dự đoán mảng trắng (V3.1 dùng nhãn người đã duyệt vs V3 dùng nhãn AI gốc) trên cùng một ảnh. Giống, bộ lọc, tai và độ dài lông đều dùng V3. Xem [kết quả Flask theo tệp](../runs/v3_1/flask_check.csv) và [phương pháp đánh giá](BAO_CAO.md#v31). Mục 3 giữ kết quả V3 trên ảnh gốc để đối chiếu.

---

## 1. Chuẩn bị trước buổi bảo vệ (1 phút)

```powershell
$env:PETLENS_MODELS = 'v3.1'
try { python -X utf8 -B app.py } finally { Remove-Item Env:PETLENS_MODELS }
```

- Mở `http://127.0.0.1:5000` (yêu cầu sẵn tệp trọng số CLIP và SigLIP2 theo hướng dẫn trong [README.md](../README.md)).
- Sẵn sàng mở thư mục `runs/demo_pack/images/` để kéo-thả các ca ngoài 6 ảnh mẫu nhanh.
- Khi máy chậm, mở [bảng so sánh](../runs/v3_1/flask_check.csv). [Biên bản V3](../runs/demo_pack/verified_cases.json) có thêm thời gian suy luận và đường dẫn ảnh gốc.

---

## 2. Kịch bản trình bày trực tiếp (6 phút)

| Thời lượng | Bước thao tác trên UI (`127.0.0.1:5000`) | Điều cần nhấn mạnh với hội đồng |
| --- | --- | --- |
| `0:00–0:45` | Mở trang chủ, giới thiệu 6 nút ảnh mẫu (đều thuộc tập kiểm tra / ngoài huấn luyện). | Nêu 3 bài toán con: (1) 37 giống chó mèo, (2) 3 đặc điểm ngoại hình kèm ngưỡng *"Chưa đủ chắc"*, (3) cổng từ chối OOD phát hiện giống lạ, chó lai và ảnh ngoài chó mèo. |
| `0:45–1:45` | Bấm **American Bulldog** rồi **Abyssinian**. | Trên ảnh chó, cả hai bản đều báo có mảng trắng. Trên ảnh mèo, V3 báo “Không” và V3.1 báo “Chưa đủ chắc”. Dòng nhãn thật trên giao diện chỉ xác nhận giống. |
| `1:45–2:30` | Bấm **Bengal**, rồi kéo `Birman_176.jpg` từ bộ demo. | Với Bengal cả hai đều chưa đủ chắc. Với Birman, V3 chưa đủ chắc còn V3.1 báo “Có”. Ngưỡng tin cậy mảng trắng lần lượt là 0,65 và 0,70. |
| `2:30–3:30` | Bấm **`commons_116576661`** (`Lykoi` — mèo lạ chưa học), **`commons_101576343`** (`non_pet`), rồi kéo **`commons_10109216`** (chó lạ) và **`commons_127085654`** (chó lai). | Cổng từ chối trả `status: "rejected"` và **ẩn hoàn toàn** tên giống lẫn đặc điểm ngoại hình. Riêng `Lykoi` không có trong tập học V3 và không có trong `clip_labels.txt` (ca từ chối zero-shot). |
| `3:30–4:45` | Bấm **Boxer**, kéo `commons_102987755.jpg` trong bộ demo và **ảnh gốc** `data/oxford-iiit-pet/images/american_pit_bull_terrier_184.jpg`. | Boxer bị nhận sai giống, ảnh giống lạ lọt qua bộ lọc, còn Pit Bull gốc bị từ chối nhầm. Bản Pit Bull nén trong thư mục demo được nhận ở cả hai phiên bản. |
| `4:45–5:30` | Kéo `exif_rotated_sample.jpg` rồi xem ca tệp hỏng trong biên bản. | Hệ thống tự sửa hướng ảnh EXIF và trả HTTP 400 nếu dữ liệu ảnh bị hỏng. |
| `5:30–6:00` | Kéo hai ảnh gốc `pomeranian_173.jpg` và `pomeranian_6.jpg` từ `data/oxford-iiit-pet/images/`. | V3 báo “Không” trên cả hai, V3.1 báo “Có”. Theo [nhãn đã duyệt](../runs/v3_1/predictions.csv), V3.1 sửa đúng ảnh đầu nhưng làm sai ảnh sau. |

---

**Khi trình bày ảnh Boxer**, chỉ vào nhãn thật và giải thích rằng 99,04% là điểm Softmax của American Bulldog trong 37 lựa chọn. Mô hình vẫn chọn sai. [Thử nghiệm hiệu chuẩn](../runs/review_v3/calibration.csv) chưa cải thiện đồng thời log loss và ECE. Khi được hỏi về ảnh ngoài Oxford, phân biệt 144/166 ảnh quen được nhận với 132/166 ảnh được trả đúng giống.

Bảng lịch sử dưới đây dùng tệp gốc ở cột `raw_path` của [biên bản V3](../runs/demo_pack/verified_cases.json). Bản thu nhỏ trong thư viện có thể khác về điểm, quyết định nhận ảnh và đặc điểm.

## 3. Bảng 14 ca demo và phản ví dụ đã kiểm thử thực tế (Flask V3 CPU)

| # | Nhóm | Mã / Tệp gốc | HTTP | Kết quả Flask V3 | Top-1 / Ghi chú | Thời gian CPU |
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
   Người duyệt đã chấm đủ 407 ảnh. Trên 399 ảnh mù, Cohen’s κ giữa AI và người đạt 0,7690 cho tai, 0,7327 cho độ dài lông và 0,3805 cho mảng trắng khi tính cả nhãn khó rõ. Huấn luyện lại bằng nhãn người cải thiện Macro-F1 mảng trắng trên 57 ảnh test rõ và mù, nhưng hai đặc điểm khác giảm. V3.1 chỉ thay nhánh mảng trắng. Trên cùng 57 ảnh, số câu trả lời đúng sau lọc tăng từ 36 lên 44. Chưa có kiểm chứng độc lập trên nguồn ảnh mới.
9. **Tại sao cùng `boxer_59` lại vừa bị sai giống (`American Bulldog` 99,03%) vừa được cổng chấp nhận?**  
   Boxer và American Bulldog đều nằm trong 37 giống quen và có hình thái rất gần nhau. Cổng từ chối chỉ kiểm tra **trong/ngoài phạm vi 37 giống** (OOD), không thay thế được độ phân biệt giữa hai giống gần nhau bên trong phạm vi.
10. **Những cải tiến ưu tiên tiếp theo để đưa sản phẩm vào sử dụng thực tế?**  
    (a) Mời người thứ hai đánh giá độc lập các ca bất đồng về mảng trắng và bổ sung cá thể khác đặc điểm trong cùng giống, (b) thu thập tập kiểm tra mù chụp bằng điện thoại ngoài đời với nhiều giống lạ chưa từng thấy, (c) tối ưu hóa thời gian suy luận nhánh mèo (chuyển sang ONNX/FP16 hoặc chỉ gọi SigLIP2 khi điểm CLIP vùng biên).
