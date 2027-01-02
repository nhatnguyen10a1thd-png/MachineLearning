# PetLens V3 · Gói nộp & Hướng dẫn chạy

**Gói nộp chính (3 tệp):**
- [Báo cáo cuối kỳ PDF](docs/BaoCaoCuoiKy_MachineLearning.pdf) · [Bản Word chỉnh sửa](docs/BaoCaoCuoiKy_MachineLearning.docx)
- [Notebook huấn luyện nộp](notebooks/PetLens_Training.ipynb) (chạy CPU từ CSV, 5 giai đoạn / 14 bước)
- [Slide thuyết trình 15 phút](docs/PetLens_Presentation_15m.pptx) (15 slide chính + 3 phụ lục Q&A)

**Bản nộp V3** huấn luyện từ CSV trên Colab T4 (kết quả tại [lượt chạy từ CSV](runs/csv_20270102_045337_613612/)). Bản demo Flask nhận ảnh gốc bằng bộ trọng số của [lượt huấn luyện GPU gốc](runs/gpu_v3_20261231_171536_c91e31/). Hai bản cùng nhận diện 37 giống chó mèo, dự đoán ba đặc điểm ngoại hình và có thể từ chối ảnh ngoài phạm vi. Các tài nguyên đối chiếu khác (CSV đặc trưng, notebook tạo CSV, báo cáo thực nghiệm mở rộng [BAO_CAO.md](docs/BAO_CAO.md), kịch bản demo [KICH_BAN_DEMO.md](docs/KICH_BAN_DEMO.md), mã nguồn Flask và bộ kiểm thử **58/58 unit tests**) được lưu đầy đủ trong kho GitHub này.

## Hai notebook và một CSV

1. **Tạo dữ liệu** — chạy [PetLens_Features.ipynb](notebooks/PetLens_Features.ipynb) một lần sau khi cài đặt như bên dưới. Trên Colab, chọn **GPU T4** và tải lên `petlens-colab-v3-c91e31.zip`, `splits.csv` và `models/clean.pt` của [lượt c91e31](runs/gpu_v3_20261231_171536_c91e31/). Notebook trích ResNet-50 theo từng tập chính, mỗi lô tối đa 64 ảnh, rồi kiểm tra từng giá trị `float32` khi đọc lại CSV. Tệp `petlens_features.csv` được lưu trong `notebooks/` trên máy hoặc tải về từ Colab.
2. **Nộp cho giảng viên** — gửi [PetLens_Training.ipynb](notebooks/PetLens_Training.ipynb) và [petlens_features.csv](notebooks/petlens_features.csv). Đặt cùng thư mục và **Run all** trên CPU với `numpy`, `pandas`, `matplotlib`, `scikit-learn` hoặc chọn CSV khi Colab hỏi. Không cần kho mã, ảnh hay trọng số. Mỗi lượt lưu kết quả trong `runs/csv_…/`.

Mỗi dòng tương ứng một trong 8.430 ảnh: 7.678 ảnh chính, 405 ảnh bổ sung cho nhánh mèo và 347 ảnh kiểm tra ngoài. Giữ nguyên `role` vì ResNet-50 đã học trên phần `train_model` của phép chia này. Các cột `f0000`–`f2047` là đầu vào phân loại giống và ngoại hình. Các cột CLIP/SigLIP2 chỉ phục vụ bộ lọc. Không lưu lại CSV qua Excel.

## Chạy đúng cấu hình trong báo cáo

Dùng PowerShell tại thư mục gốc với Python 3.11–3.13 64-bit. Nếu clone từ Git, chạy `git lfs pull` trước. Cài đặt lần đầu trong môi trường Python của dự án. CLIP và SigLIP2 cần tải khoảng 2,15 GB nếu chưa có trên máy.

```powershell
python -m pip install -r requirements.txt -r requirements-gates.txt
python -m tools.setup_gates
```

Mỗi lần trình diễn, chạy hai dòng sau trong cùng cửa sổ.

```powershell
$env:PETLENS_MODELS = 'models'
python -X utf8 -B app.py
```

Mở [PetLens](http://127.0.0.1:5000), thử ảnh Abyssinian rồi thử một ảnh ngoài phạm vi. Ba chế độ chạy trên cùng `app.py`:
- **V3 (khớp báo cáo CSV):** đặt `$env:PETLENS_MODELS = 'models'` trước khi chạy.
- **V3.1 (so sánh nhánh mảng trắng nhãn người):** đặt `$env:PETLENS_MODELS = 'v3.1'` (hiển thị song song V3.1 và V3).
- **PetLens 37 (mặc định gọn nhẹ thuần CPU):** bỏ biến môi trường `PETLENS_MODELS` (không cổng OOD, không cần tải 2,15 GB VLM; hiệu chỉnh nhiệt độ `T = 0,8871`).

Chi tiết xem [kịch bản demo 14 ca](docs/KICH_BAN_DEMO.md).

## Tái lập lượt gốc trên Google Colab

Chỉ dùng [notebook lưu trữ c91e31](notebooks/archive/PetLens_Training_c91e31.ipynb) nếu muốn tinh chỉnh lại ResNet-50, chạy lại thí nghiệm GPU và kiểm tra Flask như báo cáo. Không cần bước này khi chấm bản nộp CSV.

1. [Tải gói đầu vào petlens-colab-v3-c91e31.zip](https://github.com/nhatnguyen10a1thd-png/MachineLearning/blob/main/runs/gpu_v3_20261231_171536_c91e31/petlens-colab-v3-c91e31.zip?raw=true) cho lượt `c91e31` (87,14 MiB). Nếu GitHub mở trang tệp, chọn **Download raw file**. Nếu đã clone bằng Git LFS, dùng tệp trong `runs/gpu_v3_20261231_171536_c91e31/`. [Nguồn và ghi công](runs/gpu_v3_20261231_171536_c91e31/COLAB_INPUT.md).
2. Chọn GPU T4, chạy notebook từ đầu và chọn tệp trên khi được hỏi. Nếu tải trước, đổi tên **bản này** thành `/content/petlens-colab-v3.zip`.
3. Đối chiếu `INPUT_HASH=11bc330576c047af76a704c7a1b5679179bcdece26c869386d2d23431c847874`. Tệp ZIP có 91.370.023 byte. Nếu chỉ nhận được tệp văn bản nhỏ, tải lại tệp gốc từ liên kết ở bước 1.

## Kết quả và kiểm thử

Các lượt dùng cùng 1.099 ảnh Oxford. Đối chiếu theo `image_id`, bản nộp CSV trên T4 cho cùng nhãn giống và quyết định nhận hoặc từ chối với `c91e31` trên [1.249 ảnh test](runs/csv_20270102_045337_613612/results/gate_predictions.csv) và [347 ảnh kiểm tra ngoài](runs/csv_20270102_045337_613612/results/external_predictions.csv). Điểm lọc lệch tối đa 0,0000191.

| Lượt chạy | Đúng trước lọc | Đúng trên ảnh đã nhận | Vừa đúng vừa được nhận |
|---|---:|---:|---:|
| [Bản nộp CSV · T4, lô 64](runs/csv_20270102_045337_613612/results/metrics.csv) | 1.048/1.099 (95,36%) | 997/1.036 (96,24%) | 997/1.099 (90,72%) |
| CSV trước đó · L4, lô 32 | 1.046/1.099 (95,18%) | 996/1.036 (96,14%) | 996/1.099 (90,63%) |
| Báo cáo gốc `c91e31` | 1.048/1.099 (95,36%) | 997/1.036 (96,24%) | 997/1.099 (90,72%) |

[Bảng chỉ số](runs/gpu_v3_20261231_171536_c91e31/results/metrics.csv) · [Kiểm tra Flask](runs/gpu_v3_20261231_171536_c91e31/verification.json) · [Phân tích thí nghiệm](docs/BAO_CAO.md) · [Kiểm tra sau huấn luyện](docs/KIEM_TRA_V3.md)

Bộ kiểm thử tự động hiện đạt **58/58 ca kiểm thử** (`unittest`):

```powershell
python -X utf8 -B -m unittest discover -s tests -v
```

<details>
<summary>Dữ liệu đối chiếu cho kiểm thử</summary>

Các thư mục `runs/` và `notebooks/archive/` giữ kết quả và mã đối chiếu cho các thí nghiệm. Bộ kiểm thử kiểm tra riêng [đầu vào tạo từ mã nguồn](notebooks/colab-input.json) với `INPUT_HASH=12e57cf40d4d3f09467936fde29fcef6c205c5c10386ba486ca21090fd6cee68`. Khi tái lập báo cáo, dùng gói `c91e31` ở trên.

</details>
