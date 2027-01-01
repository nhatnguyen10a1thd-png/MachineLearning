# PetLens 37

Nhận diện **37 giống chó mèo** của Oxford-IIIT Pet bằng ResNet-50 và hồi quy Softmax. Demo trả ba giống và điểm xác suất đã hiệu chỉnh cho mọi ảnh hợp lệ. Hệ thống chỉ có 37 nhãn nên ảnh nằm ngoài phạm vi vẫn nhận một dự đoán. Ba đặc điểm ngoại hình của V3.1 được tính riêng, không ảnh hưởng thứ hạng giống.

[Notebook chính V3 (Colab T4, c91e31)](notebooks/PetLens_Training.ipynb) · [Notebook PetLens 37 (CPU)](notebooks/archive/PetLens_Training_37.ipynb) · [Báo cáo 7 chương](docs/BAO_CAO.md) · [Kịch bản demo](docs/KICH_BAN_DEMO.md) · [Kết quả demo](runs/breed37/demo/metrics.csv) · [Thí nghiệm](runs/breed37/metrics.csv) · [Quy trình môn học](docs/Quy_trinh_thuc_hien_de_tai_hoc_may.md)

## Hai chế độ chạy của PetLens

Cả hai chế độ dùng chung mạng trích đặc trưng **ResNet-50 `c91e31`** và ba đặc điểm ngoại hình **V3.1**:

| Lệnh chạy (PowerShell) | Chế độ | Phạm vi & Tài nguyên | Tài liệu đối chiếu |
| --- | --- | --- | --- |
| `python -X utf8 -B app.py` | **PetLens 37** *(mặc định)* | Thuần CPU, không cần tải 2,15 GB VLM; 37 giống đã hiệu chỉnh (`T = 0,8871`) + 3 đặc điểm V3.1; **không bật cổng OOD**. | [Notebook PetLens 37](notebooks/archive/PetLens_Training_37.ipynb) · [Mục 5.19](docs/BAO_CAO.md#petlens37) |
| `$env:PETLENS_MODELS='v3.1'; python -X utf8 -B app.py` | **PetLens V3.1** *(đầy đủ)* | Đầy đủ **3 bài toán con**: 37 giống + 3 đặc điểm V3.1 (hiển thị đối chiếu mảng trắng V3) + **cổng từ chối OOD** CLIP/SigLIP2. | [Báo cáo](docs/BAO_CAO.md) · [Notebook V3](notebooks/archive/PetLens_Training_V3.ipynb) |
| `$env:PETLENS_MODELS='models'; python -X utf8 -B app.py` | **PetLens V3 gốc** (`c91e31`) | Đầy đủ 3 bài toán con dùng nhãn ngoại hình AI gốc của lượt `c91e31` + cổng OOD CLIP/SigLIP2. | [Mục 6.7](docs/BAO_CAO.md) |

## Chạy demo và kiểm tra tại máy

Dùng Python 3.11–3.13 64-bit từ thư mục đã giải nén. Nếu clone Git, lấy các tệp trọng số lớn bằng `git lfs pull`. Bản 37 giống dùng CPU, không cần tải CLIP hay SigLIP2. Chạy các lệnh sau trên PowerShell trong môi trường Python của dự án khi chưa đặt `PETLENS_MODELS`.

```powershell
python -m pip install -r requirements.txt
python -X utf8 -B -m tools.verify_37
python -X utf8 -B app.py
```

Mở [PetLens](http://127.0.0.1:5000). Chọn một trong bốn ảnh mẫu hoặc kéo ảnh JPG, PNG hay WebP có một thú cưng thuộc 37 giống. Giới hạn là 12 MiB kể cả dữ liệu biểu mẫu và 25 triệu điểm ảnh. Chi tiết kiểm thử cần bốn JPEG gốc, có trong ZIP chuyển máy.

## Cách đọc thí nghiệm

- **Demo mặc định.** [Dự đoán](runs/breed37/demo/predictions.csv), [51 lỗi](runs/breed37/demo/errors.csv), [ma trận nhầm lẫn](runs/breed37/demo/confusion.csv) và [từng giống](runs/breed37/demo/per_class.csv). Các mục sau mô tả quy trình thử ứng viên.
- Giữ bộ trích đặc trưng ResNet-50 của c91e31 để so sánh cùng nền. Toàn bộ 5.130 ảnh Oxford thuộc phần train được dùng cho Softmax mới, gồm 185 ảnh trước đó dành cho bộ lọc. Không huấn luyện lại bộ trích trong lượt này.
- So sánh bộ phân loại V3 nguyên bản với bốn giá trị C, mỗi bộ thử một hướng và hai hướng lật ngang. Trên 886 ảnh validation, ưu tiên số ảnh dự đoán đúng, rồi Macro-F1, log loss, cuối cùng ưu tiên một hướng. [Bảng chọn cấu hình](runs/breed37/validation.csv).
- Chọn nhiệt độ T chung trên 213 ảnh validation còn lại bằng log loss. T dương giữ nguyên thứ hạng. [Bảng hiệu chỉnh](runs/breed37/calibration.csv) và [cấu hình khóa trước khi chấm](runs/breed37/selection.json).
- Chấm trên cùng 1.099 ảnh Oxford mà V3 đã từng đánh giá. Tập này phục vụ đối chiếu lịch sử, chưa xác nhận khả năng tổng quát hóa ngoài Oxford. [Dự đoán từng ảnh](runs/breed37/predictions.csv), [lỗi cũ](runs/breed37/demo/errors.csv), [lỗi của ứng viên](runs/breed37/errors.csv), [chỉ số từng giống](runs/breed37/per_class.csv), [ma trận nhầm lẫn](runs/breed37/confusion.csv) và [độ tin cậy theo khoảng điểm](runs/breed37/confidence_bins.csv).

| Cùng 1.099 ảnh Oxford | Đúng | Top-1 | Top-3 | Macro-F1 | Log loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V3 trước lọc | 1048 | 95,36% | 99,09% | 95,37% | 0,19212 | 1,52% |
| **Demo 37 giống** | 1048 | 95,36% | 99,09% | 95,37% | 0,19035 | 1,62% |
| Ứng viên trước hiệu chỉnh | 1045 | 95,09% | 98,73% | 95,09% | 0,24345 | 2,89% |
| Ứng viên sau hiệu chỉnh | 1045 | 95,09% | 98,73% | 95,09% | 0,22407 | 2,45% |

Trên 886 ảnh validation, C = 1.000 với hai hướng đúng 842 ảnh, hơn C = 100 với hai hướng một ảnh và hơn V3 gốc bảy ảnh. T = 1,1273 được chọn bằng log loss trên phần hiệu chỉnh riêng. Trên test, ứng viên sửa 5 lỗi và phát sinh 8 lỗi so với V3. Giữ cấu hình thử nghiệm để đối chiếu. Sau khi xem kết quả, chọn bộ phân loại V3 trực tiếp cho demo, dùng một hướng ảnh và T = 0,8871 theo phép hiệu chỉnh V3 trước đây trên 886 ảnh. Tỷ lệ đúng không thay đổi sau khi hiệu chỉnh. Log loss của bản demo giảm và ECE tăng nhẹ so với V3 ban đầu. Đây là quyết định triển khai sau khi quan sát test, chưa phải xác nhận trên nguồn mới.

## Notebook chính V3 trên Colab

[Notebook V3 đã chạy](notebooks/PetLens_Training.ipynb) · [Báo cáo Word](docs/PetLens_Bao_cao_cuoi_ky_V3.docx) · [Báo cáo PDF](docs/PetLens_Bao_cao_cuoi_ky_V3.pdf)

1. [Tải gói đầu vào petlens-colab-v3-c91e31.zip](https://github.com/nhatnguyen10a1thd-png/MachineLearning/blob/main/runs/gpu_v3_20261231_171536_c91e31/petlens-colab-v3-c91e31.zip?raw=true) cho lượt `c91e31` (87,14 MiB). Nếu GitHub mở trang tệp, chọn **Download raw file**. Nếu đã clone bằng Git LFS, dùng tệp trong `runs/gpu_v3_20261231_171536_c91e31/`. [Nguồn và ghi công](runs/gpu_v3_20261231_171536_c91e31/COLAB_INPUT.md).
2. Chọn GPU T4, chạy notebook từ đầu và chọn tệp trên khi được hỏi. Nếu tải trước, đổi tên **bản này** thành `/content/petlens-colab-v3.zip`. Gói tạo lại cho [bản V3 lưu trữ](notebooks/archive/PetLens_Training_V3.ipynb) có tên tương tự nhưng mã SHA-256 khác.
3. Đối chiếu `INPUT_HASH=11bc330576c047af76a704c7a1b5679179bcdece26c869386d2d23431c847874`. Tệp ZIP có 91.370.023 byte. Nếu chỉ nhận được tệp văn bản nhỏ, tải lại tệp gốc từ liên kết ở bước 1.

## Tái lập PetLens 37 trên CPU hoặc Colab

- **Máy cá nhân.** Giải nén `data/PetLens-37.zip`, cài thư viện và Jupyter, mở `notebooks/PetLens_Training.ipynb`, chạy từ đầu với kernel mới. Gói này chứa các vector đã trích, mô hình, thống kê và ví dụ ảnh. Các dữ liệu Oxford dùng cho học tập, nghiên cứu. Chỉ clone Git sẽ thiếu ảnh và vector.
- **Google Colab.** Mở [notebook PetLens 37](notebooks/archive/PetLens_Training_37.ipynb) trong kho Git hoặc notebook trong gói PetLens-37, tải `data/petlens-37-input.zip` lên thư mục `/content/` và chạy tất cả ô. Notebook kiểm tra SHA-256 trước khi giải nén. Gói đầu vào chứa trọng số nền và đặc trưng, không chứa bộ phân loại mới hoặc kết quả test mới. Mã băm ở [colab-37.json](notebooks/colab-37.json).
- **Chạy lại từ ảnh gốc.** Đổi `USE_CACHE = False` ở bước 3. Hàm tải Oxford kiểm tra tệp nén và cần kết nối mạng khi máy thiếu bộ ảnh. Nên chọn GPU nếu muốn trích lại toàn bộ vector. Khi dùng cache, notebook vẫn chạy ResNet trên ảnh thật để đối chiếu, học lại bốn bộ phân loại, chọn cấu hình, hiệu chỉnh và kiểm thử Flask.
- **Đầu ra.** Mỗi lượt ghi vào `runs/replay37_<mã>` và không ghi đè bản phát hành. Muốn dùng kết quả riêng, đặt `PETLENS_37_DIR` trỏ tới thư mục con `demo` của lượt chạy để dùng bản triển khai, hoặc chính thư mục lượt chạy để dùng ứng viên. [Mã huấn luyện](tools/breed37.py) và [mã suy luận](petlens/breed37.py) dùng chung quy tắc tính logit.

## Kho lưu trữ V3 và V3.1

Các số liệu bên dưới chỉ mô tả các phiên bản cũ, với môi trường và dữ liệu cũ.

- [Gói mô hình T4 V3 mới tái lập (`c91e31`)](runs/gpu_v3_20261231_171536_c91e31/petlens_gpu_70_15_15_20261231_171536_c91e31.zip) · [Chỉ số test](runs/gpu_v3_20261231_171536_c91e31/results/metrics.csv) · [Kiểm thử Flask Colab](runs/gpu_v3_20261231_171536_c91e31/verification.json)
- [Kết quả giống chưa gặp, ablation & đa seed](runs/gpu_v3_20261231_171536_c91e31/results/experiments_v3) · [Đủ 3 seed ResNet-50](runs/review_v3/multiseed_resnet.csv) · [Kiểm tra sau huấn luyện](docs/KIEM_TRA_V3.md)
- [Kế hoạch của bản demo](docs/KE_HOACH_NHAN_DIEN_DAC_DIEM.md) · [Rubric chấm điểm](docs/RUBRIC_CHAM_DIEM.md)

---

## Tham chiếu lịch sử V3.1

Chế độ `PETLENS_MODELS=v3.1` dùng [nhánh mảng lông trắng V3.1](runs/v3_1/white_patch.npz) học từ 280 ảnh train có nhãn người rõ. Khi nhận ảnh, demo hiển thị thêm kết quả mảng trắng V3 ngay bên dưới để đối chiếu. Giống, bộ lọc, tai và độ dài lông tiếp tục dùng V3. API giữ `attributes.white_patch` cho kết quả hiện tại và bổ sung `white_patch_v3` trên ảnh được nhận ở chế độ so sánh. Ảnh bị từ chối không có thông tin ngoại hình.

| Trên 57 ảnh test mù có nhãn mảng trắng rõ | V3 | V3.1 |
| --- | ---: | ---: |
| Macro-F1 nhị phân trước lọc | 73,16% | 84,21% |
| Số ảnh hiển thị câu trả lời rõ sau lọc | 46 | 48 |
| Đúng / sai trong số đã hiển thị rõ | 36 / 10 | 44 / 4 |
| Macro-F1 trên các câu trả lời rõ | 77,88% | 90,30% |

Tập test đã được dùng ở lần kiểm chứng nhãn trước. Hai phiên bản trả lời trên các tập con khác nhau. Xem [giải thích giới hạn](docs/BAO_CAO.md#v31), [bảng kết quả](runs/v3_1/metrics.csv) và [quyết định chọn ngưỡng](runs/v3_1/selection.json).

## Tổng quan kết quả chính (lượt tái lập Colab T4 V3 `c91e31`)

Mô hình nền trong `models/clean.pt` và `models/appearance/heads.npz` đã được đồng bộ thẳng sang lượt tái lập Colab T4 V3 **`gpu_70_15_15_20261231_171536_c91e31`** (bản demo cũ trước đây được lưu dự phòng tại `runs/legacy_demo/models/`).

| Tập đánh giá / Hạng mục | Kết quả V3 (`c91e31`) | Ghi chú |
| --- | ---: | --- |
| Oxford test (`n = 1.099`) · Top-1 trước lọc / Macro-F1 | **95,36%** (1.048/1.099) / **95,37%** | ResNet-50 epoch 4, Softmax `C = 10` |
| Oxford test (`n = 1.099`) · Đúng trên ảnh nhận / Tổng thể | **96,24%** (997/1.036) / **90,72%** (997/1.099) | Chỉ ẩn 51 dự đoán đúng |
| Test 1.249 (`known` 1.132 / `unknown_breed` 95) | **93,64%** / **93,68%** | Đạt cả hai mục tiêu; `0/836` ảnh chó đổi quyết định |
| Ảnh lai `mixed` (`n = 9`) / `non_pet` (`n = 13`) | **66,67%** (6/9) / **100,00%** (13/13) | Cỡ mẫu nhỏ, xem Mục 5.4 & 5.12 |
| Mèo ngoài Oxford đợt 2 (`n = 136`) | **88,57%** (62/70) / **98,48%** (65/66) | 5 giống lạ đã có mẫu học ở V3 |
| Mèo ngoài Oxford gộp (`n = 324`) | **86,75%** (144/166) / **93,04%** (147/158) | V5.9 cùng tập: 81,93% / 77,85% |
| 10 giống mèo hoàn toàn chưa gặp (`n = 41`) | **80,49%** (33/41) | T2 có CLIP label: 80,00% (20/25); T3 zero-shot: 81,25% (13/16) |
| 3-seed GPU ResNet-50 (`42, 123, 2025`) | **94,78% ± 0,71%** Top-1 | Macro-F1 **94,76% ± 0,73%** |
| 10-seed V3 Cat Gate (gộp 324 ảnh) | **85,78% ± 0,86%** / **92,85% ± 0,43%** | `fresh136_reject`: 98,48% ± 0,00% |

*Mốc đối chiếu lịch sử:* lượt T4 ban đầu `runs/gpu_70_15_15_20261231_083006_36f643/` (Mục 5.1–5.6), demo cũ lưu tại `runs/legacy_demo/` (Mục 5.7), bản CLIP `runs/gate_clip_36f643/` (Mục 5.8), bản tích hợp 5.9 `runs/integrated_36f643/` (Mục 5.9), đối chứng giáo trình `runs/gate_course_36f643/` (Mục 5.10), 23 ảnh Wikimedia `runs/gate_external_36f643/` (Mục 5.11), và hai vòng CPU cục bộ `runs/gate_external_v2/`, `runs/gate_external_v3/` (Mục 5.12).

---

Trong 166 ảnh mèo giống quen ngoài Oxford, V3 nhận 144 và trả đúng giống cho **132/166 (79,52%)**. Tỷ lệ nhận khác với tỷ lệ trả đúng giống. Xem [bảng chi tiết và 150 ảnh thử bổ sung](runs/review_v3/external_accuracy.csv). [Đã duyệt đủ 407 ảnh](runs/attribute_audit/human_audit_report.md), gồm 399 ảnh mù và 8 ảnh có gợi ý. [Thử nghiệm huấn luyện lại](runs/attribute_audit/verified_retrain_comparison.csv) dùng đặc trưng cố định của c91e31. V3.1 chỉ áp dụng kết quả của nhánh mảng trắng.

## 1. Chạy lại V3.1 trên Windows (tùy chọn)

V3.1 nạp thêm ba tham số mảng trắng vào bộ nhớ sau khi đọc `models/clean.pt` và `models/appearance/heads.npz` của **lượt tái lập T4 V3 `c91e31`**, kèm **CLIP ViT-B/32 LAION-2B** và **SigLIP2 Base** cố định.

```powershell
python -m venv .venv-petlens
.\.venv-petlens\Scripts\python.exe -m pip install -r requirements.txt -r requirements-gates.txt
.\.venv-petlens\Scripts\python.exe -m tools.setup_gates
try { $env:PETLENS_MODELS='v3.1'; .\.venv-petlens\Scripts\python.exe app.py } finally { Remove-Item Env:PETLENS_MODELS }
```

Dùng Python 3.11–3.13 64-bit từ thư mục đã giải nén. Nếu clone Git, cần lấy trọng số thật bằng `git lfs pull`. Lần đầu, [setup_gates](tools/setup_gates.py) tải khoảng 2,15 GB từ Hugging Face nếu thiếu và kiểm tra SHA-256 của năm tệp trọng số. Có thể dùng bộ nhớ đệm có sẵn. Các lệnh `python` tiếp theo dùng Python trong môi trường vừa tạo.

Mở [PetLens trên máy](http://127.0.0.1:5000). Tải ảnh JPG, PNG hoặc WebP dưới 12 MB và tối đa 25 megapixel. Dùng `Ctrl+C` để dừng.

- **Đường dẫn trọng số bổ sung:**
  - CLIP (`laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, `open_clip_model.safetensors`): mặc định đọc từ cache Hugging Face cục bộ; đặt `PETLENS_CLIP` nếu lưu nơi khác. Mã tự kiểm tra SHA-256 trước khi nạp.
  - SigLIP2 (`google/siglip2-base-patch16-224`): mặc định đọc từ `data/cat_extra/siglip2/`; đặt `PETLENS_SIGLIP` nếu lưu nơi khác.
- **Chạy riêng V3 gốc** trên PowerShell bằng đoạn lệnh sau. Giá trị `v3.1` chọn chế độ đối chiếu. Các giá trị khác là đường dẫn tới thư mục trọng số cũ. Khi bỏ biến này, `python app.py` chạy bản 37 giống.
  ```powershell
  $env:PETLENS_MODELS = 'models'
  try { python app.py } finally { Remove-Item Env:PETLENS_MODELS }
  ```
- **Các mốc thử nghiệm cũ** — đặt `PETLENS_MODELS` trỏ tới `runs/legacy_demo/models`, `runs/integrated_36f643/models` hoặc `runs/gate_clip_36f643/models`:
  ```powershell
  $env:PETLENS_MODELS = 'runs/legacy_demo/models'
  try { python app.py } finally { Remove-Item Env:PETLENS_MODELS }
  ```
- Xem kịch bản bảo vệ 6 phút, 6 ảnh mẫu held-out (`results/examples.csv`) và 14 ca demo/phản ví dụ đã kiểm thử tại [docs/KICH_BAN_DEMO.md](docs/KICH_BAN_DEMO.md).

---

## 2. Tái lập V3.1 trên CPU và V3 trên Colab

### V3.1 trên bộ nền đã khóa

Gói `data/PetLens-V3.1.zip` có 407 ảnh, nhãn đã duyệt, bộ nền V3 và các ảnh đối chiếu Flask. Chạy từ thư mục giải nén. Lệnh huấn luyện ghi vào thư mục mới, từ chối ghi đè. Lệnh kiểm tra chạy hai tiến trình Flask trên cùng ảnh, dùng hai phiên bản đã phát hành và ghi [bảng đối chiếu](runs/v3_1/flask_check.csv).

```powershell
python -X utf8 -B -m tools.train_v31 --out runs/replay_v31
python -X utf8 -B -m tools.verify_v31
```

[Huấn luyện V3.1](tools/train_v31.py) dùng encoder và đầu phân loại gốc của c91e31. Tệp `selection.json` ghi SHA-256, số ảnh và ngưỡng. Nếu chỉ clone Git, cần thêm ảnh gốc cùng `attributes_verified.csv`, `human_audit.csv` và `human_audit.seen` trong `data/appearance/`. Các tệp này có sẵn trong gói chuyển máy. Huấn luyện lại từ đầu trên GPU có thể tạo encoder khác. Không ghép nhánh V3.1 đã phát hành với encoder khác.

### V3 trên Google Colab T4

Gói chuyển máy `data/PetLens-V3.1.zip` chứa mã, báo cáo, kết quả, ảnh mẫu, 407 ảnh để duyệt, trọng số chính và ZIP đầu vào Colab. Hai mô hình ngoài được lấy bằng `tools.setup_gates`. Kho ảnh đầy đủ để chạy lại các thí nghiệm CPU vẫn ở máy phát triển. Khi cần tiết kiệm GPU, đặt `RUN_EXTRA_SEEDS = False` ở Mục 11.4 để bỏ hai seed bổ sung. Mặc định chạy đủ và báo lỗi nếu bảng thiếu chỉ số.

1. Mở [notebook lưu trữ V3](notebooks/archive/PetLens_Training_V3.ipynb) trên [Google Colab](https://colab.research.google.com/) và chọn runtime **T4 GPU**.
2. Tải tệp `data/petlens-colab-v3.zip` (`87,13 MiB`, `INPUT_HASH=12e57cf40d4d3f09467936fde29fcef6c205c5c10386ba486ca21090fd6cee68`) vào `/content/` qua ngăn **Files** hoặc nút **Choose Files** ở ô 2.
3. Bấm **Runtime → Run all**. Notebook xác minh SHA-256 của gói, tự tải Oxford-IIIT Pet, trọng số ImageNet V2, CLIP và SigLIP2, huấn luyện trọn bộ ResNet-50 + V3 (Mục 10.3b), đánh giá test & ảnh ngoài Oxford & giống chưa gặp (Mục 11.3), chạy trọn bộ thí nghiệm GPU (Mục 11.4: unseen breeds, ablation, 10-seed V3, bootstrap 95% CI và 2 seed bổ sung ResNet-50), kiểm thử Flask và xuất `petlens_gpu_70_15_15_<ngày>_<giờ>_<mã>.zip`.
4. Tạo lại đầu vào trên máy có đủ 1.102 ảnh ngoài Oxford. Git chỉ lưu manifest, không chứa ZIP hay các ảnh gốc. Khi sửa nguồn, thay `INPUT_HASH` ở notebook V3 lưu trữ và mục này của README bằng giá trị lệnh in ra rồi chạy kiểm thử. [Danh sách băm](notebooks/colab-input.json) được tạo cùng ZIP.
   ```powershell
   python -X utf8 -B tools/build_colab.py
   python -X utf8 -B -m unittest discover -s tests -p test_colab_bundle.py -v
   ```

---

## 3. Công cụ kiểm chứng 407 nhãn ngoại hình, thí nghiệm và demo pack

### Kiểm chứng 407 nhãn ngoại hình (chế độ mù + Cohen’s κ)
Bảng nhãn sau duyệt nằm tại `data/appearance/attributes_verified.csv`. Gói chuyển máy có bản sao nhãn để tái lập thống kê, đã bỏ tên người duyệt, ghi chú và thời gian. ZIP huấn luyện Colab giữ nhãn AI gốc để tái lập mốc c91e31. Lệnh `--report` và `--apply` cần tệp `human_audit.csv` trên máy chạy. Khi chỉ có bản clone Git không kèm tệp này, đọc báo cáo đã lưu thay vì chạy lại.
```powershell
python -X utf8 -B -m petlens.attribute_audit --triage --report   # Tiền sàng lọc tự động CLIP+SigLIP2+Logistic
python -X utf8 -B tools/review_attributes.py                      # Mở web duyệt mù tại http://127.0.0.1:5055
python -X utf8 -B tools/review_attributes.py --report             # Xuất tỷ lệ đồng thuận & Cohen's κ (AI vs người)
python -X utf8 -B tools/review_attributes.py --apply              # Xuất attributes_verified.csv & đánh giá lại
```
Phím tắt trên giao diện duyệt: tai (`1/2/3`), lông (`Q/W/E`), mảng trắng (`A/S/D`), hiện/ẩn nhãn AI (`H`), lưu & tiếp (`Enter`/`→`), ảnh trước (`←`). Ảnh đã mở gợi ý sẽ được đánh dấu có gợi ý kể cả khi ẩn lại. Dùng bộ lọc mặc định và tránh phím H khi duyệt mù.

### Chạy lại thí nghiệm khoa học (giống chưa gặp, ablation, đa seed)
Lệnh đầu dùng bảng đã lưu. Các lệnh còn lại cần kho ảnh cục bộ đầy đủ. Sau khi chạy `tools.check_extra_cats`, dùng lại `tools.report_v3` để tổng hợp kết quả.
```powershell
python -X utf8 -B -m tools.report_v3
python -X utf8 -B -m petlens.calibration
python -X utf8 -B -m tools.check_extra_cats
python -X utf8 -B -m petlens.experiments --stage all --device auto --run-dir runs/gpu_v3_20261231_171536_c91e31 --cache-dir data/cache_c91e31 --fig-dir runs/experiments_v3/figures
```

### Tạo lại 6 ảnh mẫu gallery & 14 ca demo/phản ví dụ đã kiểm thử
```powershell
python -X utf8 -B tools/build_demo_pack.py
```

---

## 4. Cấu trúc dự án

| Vị trí | Nội dung |
| --- | --- |
| [Notebook chính V3](notebooks/PetLens_Training.ipynb) | Kết quả Colab T4 của lượt `c91e31`, đối chiếu Gradient Descent và scikit-learn |
| [Notebook PetLens 37](notebooks/archive/PetLens_Training_37.ipynb) | Phân loại 37 giống, 5 giai đoạn và 14 bước |
| [Notebook lưu trữ V3](notebooks/archive/PetLens_Training_V3.ipynb) | Huấn luyện ResNet-50 trên GPU, tính năng ngoại hình và bộ lọc thế hệ trước |
| [notebooks/archive/](notebooks/archive) | Các notebook tư liệu trước đây |
| [app.py](app.py), [petlens/](petlens) | Mã chạy PetLens 37, V3.1 và V3, trích đặc trưng, `external_gate.py`, `experiments.py`, `attribute_audit.py` |
| [tools/](tools) | `build_colab.py`, `colab_multiseed.py`, `review_attributes.py`, `build_demo_pack.py`, `anti.py` |
| [docs/](docs) | [Báo cáo 7 chương](docs/BAO_CAO.md), [kịch bản demo](docs/KICH_BAN_DEMO.md), [rubric](docs/RUBRIC_CHAM_DIEM.md), [kế hoạch ngoại hình](docs/KE_HOACH_NHAN_DIEN_DAC_DIEM.md) |
| [models/](models) | Trọng số nền V3 giữ nguyên (lượt tái lập T4 `c91e31`) |
| [runs/v3_1/](runs/v3_1) | Nhánh mảng trắng V3.1, cấu hình đã khóa, dự đoán và kết quả đối chiếu |
| `runs/legacy_demo/` | Bản sao dự phòng demo cũ trước khi nâng cấp sang V3 |
| `runs/gpu_v3_20261231_171536_c91e31/` | Gói tái lập hoàn chỉnh Colab T4 V3 (85 tệp, 29 hình, `lock.json`, `verification.json`) |
| `runs/attribute_audit/` | Bảng ưu tiên duyệt `triage.csv`, tóm tắt tiền sàng lọc và báo cáo Cohen's κ |
| `runs/demo_pack/` | 14 ca demo & phản ví dụ đã kiểm thử thật qua Flask V3 |
| [tests/](tests) | Kiểm thử tự động. GitHub Actions chỉ chạy phần kiểm tra đồng bộ không cần trọng số |

---

## 5. Kiểm thử tự động

```powershell
python -X utf8 -B -m petlens.manual
python -X utf8 -B -m unittest discover -s tests -v
```
