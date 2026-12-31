# PetLens

PetLens dự đoán **37 giống chó mèo**, **3 đặc điểm ngoại hình** (`ear_shape`, `coat_length`, `white_patch`) kèm cảnh báo **“Chưa đủ chắc”**, và có **bộ kiểm tra phạm vi (Rejection Gate)** để phát hiện ảnh giống lạ, chó lai và ảnh không có chó mèo.

- [Notebook chính, 5 giai đoạn và 14 bước](notebooks/PetLens_Training.ipynb) · [Báo cáo 7 chương](docs/BAO_CAO.md)
- [Gói mô hình T4 và kết quả](runs/gpu_70_15_15_20261231_083006_36f643/petlens_gpu_70_15_15_20261231_083006_36f643.zip) · [Chỉ số test](runs/gpu_70_15_15_20261231_083006_36f643/results/metrics.csv) · [Kiểm thử Flask](runs/gpu_70_15_15_20261231_083006_36f643/verification.json)
- [Kế hoạch của bản demo](docs/KE_HOACH_NHAN_DIEN_DAC_DIEM.md) · [Yêu cầu ban đầu](docs/PROMPT_ANTIGRAVITY_PETLENS.md)

**Kết quả T4 trên phép chia mới 70/15/15.** Đã chạy 8 epoch, chọn epoch 4 (loss validation 0,2199) và Softmax C = 10. Trên Oxford test, đúng 1.048/1.099 ảnh trước lọc (95,36%), 849/860 ảnh được nhận (98,72%) và 849/1.099 ảnh tính cả từ chối (77,25%). Bộ lọc từ chối 91/95 ảnh giống lạ và nhận 878/1.132 ảnh quen. Chưa đạt mục tiêu nhận 90% ảnh quen.

**Phiên bản triển khai.** Gói T4 nằm riêng trong `runs/gpu_70_15_15_20261231_083006_36f643/`. Chạy `python app.py` vẫn dùng bản demo gốc. Khi thử bản mới, dùng một bản sao ứng dụng và thay cả hai tệp trong thư mục `models/` của bản sao bằng cặp từ cùng ZIP.

---

### Bộ lọc riêng cho mèo

[Báo cáo mục 5.9](docs/BAO_CAO.md) · [83 ảnh bổ sung và nguồn](runs/gate_cat_36f643/extra.csv) · [So sánh](runs/gate_cat_36f643/comparison.csv) · [Quyết định từng ảnh](runs/gate_cat_36f643/test.csv)

Trên test hiện có, bản này nhận **1.042/1.132 ảnh quen (92,05%)** và từ chối **92/95 ảnh giống lạ (96,84%)**. Cả 836 ảnh chó giữ nguyên quyết định của T4 + CLIP. Riêng mèo nhận 333/371 ảnh quen, trong đó chỉ 4/16 ảnh quen Wikimedia. Cần xác minh trên ảnh mới từ cùng nguồn trước khi triển khai rộng.

Thử nghiệm chạy CPU với CLIP như bên dưới, thêm `transformers==4.57.6`, `sentencepiece` và [SigLIP2 Base](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2). Máy thử đã có trọng số và tokenizer trong `data/cat_extra/siglip2/`. Thư mục này và ảnh gốc tại `data/cat_extra/commons/` nằm ngoài Git. Chạy bản thử trong PowerShell bằng lệnh sau.

```powershell
$env:PETLENS_MODELS = 'runs/gate_cat_36f643/models'
try { python app.py } finally { Remove-Item Env:PETLENS_MODELS }
```

Để học lại nhánh mèo từ dữ liệu hiện có, chỉ định một thư mục đầu ra mới. Lệnh kiểm tra mã SHA-256 của ảnh bổ sung và dùng đúng các vai trò trong `splits.csv`. Lệnh này không chấm lại test.

```powershell
python -m petlens.cat_gate runs/gpu_70_15_15_20261231_083006_36f643 runs/gate_clip_36f643 runs/gate_cat_36f643/extra.csv runs/gate_cat_recheck
```

### Thử nghiệm sau T4 với CLIP

[Báo cáo mục 5.8](docs/BAO_CAO.md) · [So sánh theo loài](runs/gate_clip_36f643/comparison.csv) · [Hiệu chỉnh](runs/gate_clip_36f643/gate_calibration.csv) · [Test](runs/gate_clip_36f643/test.csv)

Bản thử nhận 1.000/1.132 ảnh quen (88,34%) và từ chối 84/95 ảnh giống lạ (88,42%). Chưa đạt hai mục tiêu trên test. Cả hai bản dùng CLIP cần thêm `open_clip_torch==3.3.0` và tệp `open_clip_model.safetensors` của `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`. Máy thử đã có tệp trong bộ nhớ đệm. Nếu tệp nằm nơi khác, đặt biến `PETLENS_CLIP` trỏ tới tệp. Mã kiểm tra SHA-256 trước khi nạp.

Chạy riêng bản thử trong PowerShell. Khi dừng Flask, lệnh cuối bỏ lựa chọn mô hình trong phiên này.

```powershell
$env:PETLENS_MODELS = 'runs/gate_clip_36f643/models'
try { python app.py } finally { Remove-Item Env:PETLENS_MODELS }
```

Để tái lập từ gói T4, dùng thư mục đầu ra mới, ảnh gốc và cùng trọng số CLIP. Bước này chạy trên CPU và giữ nguyên notebook T4.

```powershell
python -m petlens.clip_gate runs/gpu_70_15_15_20261231_083006_36f643 runs/gate_clip_recheck
```

## 1. Chạy demo web hiện hành trên Windows (Flask CPU)

Demo hiện hành sử dụng `models/clean.pt` (Git LFS) và `models/appearance/heads.npz`.

```powershell
python app.py
```

Mở [PetLens trên máy](http://127.0.0.1:5000). Tải ảnh JPG, PNG hoặc WebP dưới 12 MB và tối đa 25 megapixel. Dùng `Ctrl+C` để dừng.

---

## 2. Huấn luyện trên Google Colab T4

1. Mở [PetLens_Training.ipynb](notebooks/PetLens_Training.ipynb) trên [Colab](https://colab.research.google.com/) và chọn GPU T4.
2. Trong ngăn **Tệp**, chọn **Tải lên bộ nhớ phiên** và đưa `data/petlens-colab.zip` vào `/content/`. Đợi quá trình tải hoàn tất. Nếu chưa có tệp trong phiên, ô thứ hai cũng cho phép chọn ZIP.
3. Bấm **Chạy tất cả**. Notebook xác minh SHA-256 của gói, tự tải Oxford-IIIT Pet và trọng số ImageNet V2. Không cần kết nối Drive hay khóa truy cập.
4. Cuối lượt chạy, lưu gói `petlens_gpu_70_15_15_<ngày>_<giờ>_<mã>.zip` và giải nén vào thư mục riêng trong `runs/`. Xem `verification.json` trước khi dùng. Cần kiểm tra kết quả Flask vì notebook vẫn cho tải gói để chẩn đoán nếu bước xác minh gặp lỗi.

**Gói đầu vào** đi kèm bản bàn giao cục bộ, gồm 350 ảnh Wikimedia, hai bảng CSV, danh sách giống và mã kiểm thử Flask. Gói có 25.904.704 byte, SHA-256 `36cde95d6d161453564c4d9338cb3d1113bc52c5a3c826192427cacbb35c260d`. Tệp ZIP trong `data/` bị loại khỏi Git, cần gửi cùng notebook khi chuyển máy.

### Phép chia và đường đi của mô hình

- Oxford có 5.130 ảnh train (4.945 học giống, 185 học bộ lọc), 1.099 ảnh validation (886 chọn mô hình, 213 hiệu chỉnh bộ lọc) và 1.099 ảnh test. Wikimedia có 100 / 100 / 150 ảnh riêng cho bộ lọc và đánh giá.
- Kiểm tra trùng ảnh trên cả kho trước khi chia. Sau đó EDA chỉ dùng Oxford train. Trimap dùng để đo tỷ lệ chủ thể và kiểm tra chất lượng ảnh. Ứng dụng chỉ nhận ảnh màu.
- Tinh chỉnh ResNet-50 trong 8 epoch với batch 48. Dùng checkpoint có loss validation thấp nhất để tạo đặc trưng 2.048 chiều. Học Softmax giống, ba Logistic đặc điểm và một Logistic kiểm tra phạm vi. Khóa cấu hình rồi mới đánh giá 1.249 ảnh test.
- Notebook xuất `models/clean.pt` và `models/appearance/heads.npz` vào cùng gói. Flask nạp hai tệp cùng phiên để suy luận độc lập. Bản demo ở thư mục gốc được giữ nguyên. Khi chạy thử trên CPU, notebook dùng tập phát triển nhỏ, khởi tạo ngẫu nhiên và không chấm test chính thức.

---

## 3. Cấu trúc dự án

| Vị trí | Nội dung |
| --- | --- |
| [notebooks/PetLens_Training.ipynb](notebooks/PetLens_Training.ipynb) | **Notebook chính duy nhất** (độc lập, Colab T4 GPU, 5 giai đoạn / 14 bước) |
| [notebooks/archive/](notebooks/archive) | 4 notebook tư liệu trước đây: [Buoc0_Pet37.ipynb](notebooks/archive/Buoc0_Pet37.ipynb), [Buoi7_8_DoiChieu.ipynb](notebooks/archive/Buoi7_8_DoiChieu.ipynb), [Pet37_Colab.ipynb](notebooks/archive/Pet37_Colab.ipynb), [PetLens_Appearance.ipynb](notebooks/archive/PetLens_Appearance.ipynb) |
| [app.py](app.py), [petlens/](petlens) | Mã chạy demo Flask, xử lý ảnh, trích đặc trưng và huấn luyện cũ (giữ nguyên) |
| [docs/](docs) | [Báo cáo 7 chương](docs/BAO_CAO.md), [đặc tả](docs/PROMPT_ANTIGRAVITY_PETLENS.md), [kế hoạch ngoại hình](docs/KE_HOACH_NHAN_DIEN_DAC_DIEM.md), [rubric](docs/RUBRIC_CHAM_DIEM.md), [quy trình 14 bước](docs/Quy_trinh_thuc_hien_de_tai_hoc_may.md) |
| [data/](data) | Dữ liệu gốc `oxford-iiit-pet/`, `appearance/images.csv`, `appearance/attributes.csv`, cache cũ |
| [models/](models), [results/](results) | Trọng số và kết quả của **bản demo hiện hành** (không bị ghi đè) |
| `runs/` | Thư mục riêng theo từng lượt chạy. Xem `train_history.csv`, `results/selection.json`, `results/metrics.csv`, `results/predictions.csv` và `verification.json`. |
| [tests/](tests) | Kiểm thử tự động cho pipeline ngoại hình, API Flask và ranh giới chia tập |

---

## 4. Kết quả tham chiếu bản demo hiện hành (`results/appearance/metrics.csv`)

*Thuộc phép chia Oxford cũ để đối chiếu — không so trực tiếp với phép chia mới 70/15/15.*

| Hạng mục | Kết quả |
| --- | ---: |
| Gate · Từ chối giống lạ (`unknown_breed`, n = 95) / chó lai (`mixed`, n = 9) / `non_pet` (n = 13) | **92,63%** / **88,89%** / **100,00%** |
| Gate · Chấp nhận ảnh 37 giống (`known`, n = 3.702) | **70,80%** |
| Giống (Oxford) · Top-1 trước lọc (n = 3.669) / được chấp nhận (n = 2.604) | **93,13%** / **98,46%** |
| Đặc điểm (`clear`) · `ear_shape` (n = 69) / `coat_length` (n = 66) / `white_patch` (n = 65) | **100,00%** / **100,00%** / **90,59%** |

---

## 5. Kiểm thử tự động

```powershell
python -B -m petlens.manual
python -B -m unittest discover -s tests -v
```
