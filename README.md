# PetLens

PetLens dự đoán **37 giống chó mèo**, **3 đặc điểm ngoại hình** (`ear_shape`, `coat_length`, `white_patch`) kèm cảnh báo **“Chưa đủ chắc”**, và có **bộ kiểm tra phạm vi (Rejection Gate V3)** để phát hiện ảnh giống lạ, chó lai và ảnh không có chó mèo.

- [Notebook chính, 5 giai đoạn và 14 bước (đồng bộ V3)](notebooks/PetLens_Training.ipynb) · [Báo cáo 7 chương](docs/BAO_CAO.md) · [Kịch bản demo & phản ví dụ](docs/KICH_BAN_DEMO.md)
- [Gói mô hình T4 V3 mới tái lập (`c91e31`)](runs/gpu_v3_20261231_171536_c91e31/petlens_gpu_70_15_15_20261231_171536_c91e31.zip) · [Chỉ số test](runs/gpu_v3_20261231_171536_c91e31/results/metrics.csv) · [Kiểm thử Flask Colab](runs/gpu_v3_20261231_171536_c91e31/verification.json)
- [Kết quả giống chưa gặp, ablation & đa seed](runs/gpu_v3_20261231_171536_c91e31/results/experiments_v3) · [3-seed GPU ResNet-50](runs/gpu_v3_20261231_171536_c91e31/results/multiseed_resnet.csv)
- [Kế hoạch của bản demo](docs/KE_HOACH_NHAN_DIEN_DAC_DIEM.md) · [Rubric chấm điểm](docs/RUBRIC_CHAM_DIEM.md)

---

## Tổng quan kết quả chính (lượt tái lập Colab T4 V3 `c91e31`)

Mô hình mặc định trong `models/clean.pt` và `models/appearance/heads.npz` đã được đồng bộ thẳng sang lượt tái lập Colab T4 V3 **`gpu_70_15_15_20261231_171536_c91e31`** (bản demo cũ trước đây được lưu dự phòng tại `runs/legacy_demo/models/`).

| Tập đánh giá / Hạng mục | Kết quả V3 (`c91e31`) | Ghi chú |
| --- | ---: | --- |
| Oxford test (`n = 1.099`) · Top-1 trước lọc / Macro-F1 | **95,36%** (1.048/1.099) / **95,37%** | ResNet-50 epoch 4, Softmax `C = 10` |
| Oxford test (`n = 1.099`) · Đúng trên ảnh nhận / Tổng thể | **96,24%** (997/1.036) / **90,72%** (997/1.099) | Chỉ ẩn 51 dự đoán đúng |
| Test 1.249 (`known` 1.132 / `unknown_breed` 95) | **93,64%** / **93,68%** | Đạt cả hai mục tiêu; `0/836` ảnh chó đổi quyết định |
| Ảnh lai `mixed` (`n = 9`) / `non_pet` (`n = 13`) | **66,67%** (6/9) / **100,00%** (13/13) | Cỡ mẫu nhỏ, xem Mục 5.4 & 5.12 |
| Mèo ngoài Oxford đợt 2 (`n = 136`) | **88,57%** (62/70) / **98,48%** (65/66) | 5 giống lạ đã có mẫu học ở V3 |
| Mèo ngoài Oxford gộp (`n = 324`) | **86,75%** (144/166) / **93,04%** (147/158) | V5.9 cùng tập: 81,93% / 77,85% |
| 10 giống mèo hoàn toàn chưa gặp (`n = 41`) | **80,49%** (33/41) | T2 có CLIP label: 80,00% (20/25); T3 zero-shot: 81,25% (13/16) |
| 3-seed GPU ResNet-50 (`42, 123, 2025`) | **94,78% ± 0,71%** Top-1 | Macro-F1 **94,75% ± 0,73%** |
| 10-seed V3 Cat Gate (gộp 324 ảnh) | **85,78% ± 0,86%** / **92,85% ± 0,43%** | `fresh136_reject`: 98,48% ± 0,00% |

*Mốc đối chiếu lịch sử:* lượt T4 ban đầu `runs/gpu_70_15_15_20261231_083006_36f643/` (Mục 5.1–5.6), demo cũ lưu tại `runs/legacy_demo/` (Mục 5.7), bản CLIP `runs/gate_clip_36f643/` (Mục 5.8), bản tích hợp 5.9 `runs/integrated_36f643/` (Mục 5.9), đối chứng giáo trình `runs/gate_course_36f643/` (Mục 5.10), 23 ảnh Wikimedia `runs/gate_external_36f643/` (Mục 5.11), và hai vòng CPU cục bộ `runs/gate_external_v2/`, `runs/gate_external_v3/` (Mục 5.12).

---

## 1. Chạy demo web Flask V3 trên Windows (CPU)

Demo mặc định nạp `models/clean.pt` và `models/appearance/heads.npz` của **lượt tái lập T4 V3 `c91e31`**, kèm **CLIP ViT-B/32 LAION-2B** và **SigLIP2 Base** cố định.

```powershell
python -m pip install -r requirements-gates.txt
python app.py
```

Mở [PetLens trên máy](http://127.0.0.1:5000). Tải ảnh JPG, PNG hoặc WebP dưới 12 MB và tối đa 25 megapixel. Dùng `Ctrl+C` để dừng.

- **Đường dẫn trọng số bổ sung:**
  - CLIP (`laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, `open_clip_model.safetensors`): mặc định đọc từ cache Hugging Face cục bộ; đặt `PETLENS_CLIP` nếu lưu nơi khác. Mã tự kiểm tra SHA-256 trước khi nạp.
  - SigLIP2 (`google/siglip2-base-patch16-224`): mặc định đọc từ `data/cat_extra/siglip2/`; đặt `PETLENS_SIGLIP` nếu lưu nơi khác.
- **Chạy thử bản demo cũ hoặc các mốc thử nghiệm:** đặt `PETLENS_MODELS` trỏ tới `runs/legacy_demo/models`, `runs/integrated_36f643/models` hoặc `runs/gate_clip_36f643/models`:
  ```powershell
  $env:PETLENS_MODELS = 'runs/legacy_demo/models'
  try { python app.py } finally { Remove-Item Env:PETLENS_MODELS }
  ```
- Xem kịch bản bảo vệ 6 phút, 6 ảnh mẫu held-out (`results/examples.csv`) và 14 ca demo/phản ví dụ đã kiểm thử tại [docs/KICH_BAN_DEMO.md](docs/KICH_BAN_DEMO.md).

---

## 2. Huấn luyện và tái lập trên Google Colab T4

1. Mở [notebooks/PetLens_Training.ipynb](notebooks/PetLens_Training.ipynb) trên [Google Colab](https://colab.research.google.com/) và chọn runtime **T4 GPU**.
2. Tải tệp `data/petlens-colab-v3.zip` (`87,14 MB`, `INPUT_HASH=11bc330576c047af76a704c7a1b5679179bcdece26c869386d2d23431c847874`) vào `/content/` qua ngăn **Files** hoặc nút **Choose Files** ở ô 2.
3. Bấm **Runtime → Run all**. Notebook xác minh SHA-256 của gói, tự tải Oxford-IIIT Pet, trọng số ImageNet V2, CLIP và SigLIP2, huấn luyện trọn bộ ResNet-50 + V3 (Mục 10.3b), đánh giá test & ảnh ngoài Oxford & giống chưa gặp (Mục 11.3), chạy trọn bộ thí nghiệm GPU (Mục 11.4: unseen breeds, ablation, 10-seed V3, bootstrap 95% CI và 2 seed bổ sung ResNet-50), kiểm thử Flask và xuất `petlens_gpu_70_15_15_<ngày>_<giờ>_<mã>.zip`.
4. Tạo lại gói đầu vào Colab V3 khi cần (tự đối chiếu SHA-256 mọi ảnh gốc và mã nguồn):
   ```powershell
   python -X utf8 -B tools/build_colab.py
   ```

---

## 3. Công cụ kiểm chứng 407 nhãn ngoại hình, thí nghiệm và demo pack

### Kiểm chứng 407 nhãn ngoại hình (chế độ mù + Cohen's κ)
```powershell
python -X utf8 -B -m petlens.attribute_audit --triage --report   # Tiền sàng lọc tự động CLIP+SigLIP2+Logistic
python -X utf8 -B tools/review_attributes.py                      # Mở web duyệt mù tại http://127.0.0.1:5055
python -X utf8 -B tools/review_attributes.py --report             # Xuất tỷ lệ đồng thuận & Cohen's κ (AI vs người)
python -X utf8 -B tools/review_attributes.py --apply              # Xuất attributes_verified.csv & đánh giá lại
```
Phím tắt trên giao diện duyệt: tai (`1/2/3`), lông (`Q/W/E`), mảng trắng (`A/S/D`), hiện/ẩn nhãn AI (`H`), lưu & tiếp (`Enter`/`→`), ảnh trước (`←`).

### Chạy lại thí nghiệm khoa học (giống chưa gặp, ablation, đa seed)
```powershell
python -X utf8 -B -m petlens.experiments --stage all --device auto
```

### Tạo lại 6 ảnh mẫu gallery & 14 ca demo/phản ví dụ đã kiểm thử
```powershell
python -X utf8 -B tools/build_demo_pack.py
```

---

## 4. Cấu trúc dự án

| Vị trí | Nội dung |
| --- | --- |
| [notebooks/PetLens_Training.ipynb](notebooks/PetLens_Training.ipynb) | Notebook chính duy nhất (Colab T4 GPU, 5 giai đoạn / 14 bước, tích hợp V3 & Mục 11.4) |
| [notebooks/archive/](notebooks/archive) | 4 notebook tư liệu trước đây |
| [app.py](app.py), [petlens/](petlens) | Mã chạy demo Flask V3, trích đặc trưng, `external_gate.py`, `experiments.py`, `attribute_audit.py` |
| [tools/](tools) | `build_colab.py`, `colab_multiseed.py`, `review_attributes.py`, `build_demo_pack.py`, `anti.py` |
| [docs/](docs) | [Báo cáo 7 chương](docs/BAO_CAO.md), [kịch bản demo](docs/KICH_BAN_DEMO.md), [rubric](docs/RUBRIC_CHAM_DIEM.md), [kế hoạch ngoại hình](docs/KE_HOACH_NHAN_DIEN_DAC_DIEM.md) |
| [models/](models) | Trọng số mặc định Flask V3 (lượt tái lập T4 `c91e31`) |
| `runs/legacy_demo/` | Bản sao dự phòng demo cũ trước khi nâng cấp sang V3 |
| `runs/gpu_v3_20261231_171536_c91e31/` | Gói tái lập hoàn chỉnh Colab T4 V3 (85 tệp, 29 hình, `lock.json`, `verification.json`) |
| `runs/attribute_audit/` | Bảng ưu tiên duyệt `triage.csv`, tóm tắt tiền sàng lọc và báo cáo Cohen's κ |
| `runs/demo_pack/` | 14 ca demo & phản ví dụ đã kiểm thử thật qua Flask V3 |
| [tests/](tests) | Kiểm thử tự động (27 ca) |

---

## 5. Kiểm thử tự động

```powershell
python -X utf8 -B -m petlens.manual
python -X utf8 -B -m unittest discover -s tests -v
```
