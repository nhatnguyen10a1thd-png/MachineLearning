# PetLens

PetLens dự đoán 37 giống chó mèo, dáng tai, độ dài lông và mảng lông trắng. Mô hình học từ ảnh Oxford-IIIT Pet và dùng thêm ảnh Wikimedia Commons để học cách từ chối ảnh ngoài phạm vi.

Ảnh qua bước kiểm tra phạm vi sẽ có ba dự đoán giống. Mỗi đặc điểm có thể hiện “Chưa đủ chắc”. Nếu PetLens từ chối ảnh, ứng dụng chỉ hiện thông báo. [Kết quả đo](results/appearance/metrics.csv) · [Dữ liệu và cách đánh giá](docs/KE_HOACH_NHAN_DIEN_DAC_DIEM.md)

## Chạy demo trên Windows

Demo dùng `models/clean.pt` (ResNet-50, Git LFS) và `models/appearance/heads.npz` (các bộ phân loại và ngưỡng). Khi lấy dự án từ GitHub, cài Git LFS trước khi clone hoặc chạy `git lfs pull` trong thư mục đã clone.

Tại thư mục dự án, chạy lệnh dưới đây nếu Python hiện tại đã có các gói trong [requirements.txt](requirements.txt).

```powershell
python app.py
```

Các lệnh dưới đây tạo môi trường riêng cho PetLens bằng Python đang dùng trên máy.

```powershell
python -m venv .venv-petlens
.\.venv-petlens\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-petlens\Scripts\python.exe app.py
```

Mở [PetLens trên máy](http://127.0.0.1:5000). Chọn ảnh mẫu hoặc tải ảnh JPG, PNG, WebP dưới 12 MB và tối đa 25 megapixel. Ảnh được xử lý trong bộ nhớ trên máy. Dùng Ctrl+C để dừng máy chủ.

Khi chuyển demo sang máy khác, mang theo [app.py](app.py), [petlens/](petlens), [requirements.txt](requirements.txt), hai tệp trọng số trên, [danh sách mẫu](results/examples.csv) và [ảnh mẫu](results/examples).

## Dữ liệu và huấn luyện bản ngoại hình

1. Kiểm tra [ảnh đầu vào](data/appearance/images.csv) và [nhãn theo từng ảnh](data/appearance/attributes.csv). Chọn một `image_id` để truy vết ảnh qua từng bước.
2. Chạy các lệnh sau trong thư mục dự án. Lệnh đầu tải các ảnh còn thiếu. Lệnh thứ hai dùng GPU nếu có, hoặc chạy trên CPU. Lệnh cuối huấn luyện lại, ghi trọng số và các bảng kết quả.

```powershell
python -m petlens.prepare_appearance --download
python -m petlens.prepare_appearance
python -m petlens.train_appearance
```

3. Mở [bảng đối soát](data/appearance/processed/manifest.csv) để lấy đường dẫn PNG 256 × 256, thông tin ảnh gốc và lỗi. Các tệp `data/appearance/features/{train,val,test}.npz` chứa ID, ma trận `X` và điểm `max_breed_score` sau bước huấn luyện. [Cấu hình đã chọn](results/appearance/selection.json) · [Dự đoán từng ảnh](results/appearance/predictions.csv)

Để chạy trên Colab, mở [PetLens_Appearance.ipynb](notebooks/PetLens_Appearance.ipynb), chọn GPU T4 và tải lên `data/petlens-input.zip` khi được hỏi. Có thể tạo lại gói từ thư mục dự án với lệnh dưới đây.

```powershell
python -m petlens.prepare_appearance --pack
```

## Cấu trúc dự án

| Vị trí | Nội dung |
| --- | --- |
| [app.py](app.py), [petlens/](petlens) | Điểm chạy demo, mã huấn luyện và đánh giá, giao diện Flask trong petlens/templates và petlens/static |
| [notebooks/](notebooks) | Notebook ngoại hình và ba notebook thí nghiệm trước đây |
| [docs/](docs) | [Báo cáo](docs/BAO_CAO.md), [rubric](docs/RUBRIC_CHAM_DIEM.md) và [quy trình](docs/Quy_trinh_thuc_hien_de_tai_hoc_may.md). Tài liệu học tập được lưu cục bộ trong `docs/Tailieu/`. |
| [data/](data) | Nhãn gốc và dữ liệu Oxford-IIIT Pet tải về khi huấn luyện |
| [models/](models) | Checkpoint dùng cho demo và trọng số đối chiếu Logistic/Softmax |
| [results/](results) | Kết quả đa nhiệm, [EDA](results/eda), [đối chiếu](results/compare), [danh sách chia tập](results/splits) và [ảnh mẫu](results/examples) |
| [results/archives/](results/archives) | Các bản ZIP xuất từ Colab gồm [Bước 0](results/archives/Buoc0_Pet37.zip), [Bước 0 trước đó](results/archives/step0.zip) và [đối chiếu Buổi 7–8](results/archives/buoi7_8.zip) |
| [tests/](tests) | Kiểm thử quy trình lựa chọn mô hình và chia tập |

## Chạy riêng Bước 0 theo Buổi 2

Mở [Buoc0_Pet37.ipynb](notebooks/Buoc0_Pet37.ipynb) trong Google Colab, chọn **CPU** và bấm **Run all**. Notebook dừng sau khi lưu bảng, biểu đồ và danh sách chia tập. Có thể đọc trực tiếp các kết quả đã chạy dưới từng ô lệnh.

- **0.1–0.2** kiểm tra cấu trúc dữ liệu, cặp JPG–PNG, nhãn thiếu và ảnh trùng.
- **0.3–0.5** xem phân bố, ngoại lệ, quan hệ giữa các biến và VIF trên train.
- **0.6–0.7** đối chiếu nhãn gốc, kiểm tra cách mã hóa, chuẩn hóa và xác định đầu vào từng nhiệm vụ.

[Bài gốc Buổi 2](<docs/Tailieu/Học tập trên lớp và BTVN/Buoi2/24110288_Buoi2.ipynb>) · [Tổng kết xử lý](results/eda/summary.csv) · [Bảy trường hợp có mặt nạ toàn nền](results/eda/empty_masks.png) · [Tệp ZIP Bước 0](results/archives/Buoc0_Pet37.zip)

## Notebook đầy đủ của đồ án

Mở [Buoi7_8_DoiChieu.ipynb](notebooks/Buoi7_8_DoiChieu.ipynb) để xem công thức và kết quả đã chạy trên Colab. Khi thực hành, chọn T4 và chạy lần lượt từ mục 0. Mục lục Colab cho phép chuyển nhanh tới từng phần. [Pet37_Colab.ipynb](notebooks/Pet37_Colab.ipynb) dùng cùng thứ tự, thêm các mục 1.5, 2.5 và 3.3 cho ResNet đa nhiệm.

| Mục | Việc thực hiện | Kết quả có thể kiểm tra |
|---|---|---|
| 0.1–0.2 · Hiểu và kiểm tra dữ liệu | Chia 3.680 ảnh theo giống, kiểm tra tệp thiếu, trùng ảnh và nhãn gốc | [Train](results/splits/train.csv) · [Validation](results/splits/validation.csv) · [Chất lượng](results/eda/quality.csv) |
| 0.3–0.5 · Phân tích trên train | Xem phân bố, ngoại lệ, quan hệ giữa các biến và đa cộng tuyến | [IQR](results/eda/iqr.csv) · [Ảnh cực trị](results/eda/extremes.png) · [Pearson và Spearman](results/eda/correlations.csv) · [VIF](results/eda/vif.csv) |
| 0.6–0.7 · Tiền xử lý và chọn đặc trưng | Xử lý mặt nạ rỗng, mã hóa, chuẩn hóa và xác định đầu vào từng nhiệm vụ | [Ảnh và nhãn](results/eda/mask_audit.png) · [Trước và sau resize](results/eda/resize.png) · [Điểm học Logistic](results/eda/points.csv) · [Bảng train](results/eda/train_descriptors.csv) |
| 1.2–1.4 · Train | Học trung bình đặc trưng, W và b từ 3.128 ảnh, thử η = 0,1 và 5,0 | [Ba bước Logistic](results/compare/logistic_trace.csv) · [Ba bước Softmax](results/compare/softmax_trace.csv) |
| 2.1 · Validation | Trên 552 ảnh, tìm cặp tốc độ học và epoch có loss nhỏ nhất | [Bảng Logistic](results/compare/logistic_search.csv) · [Bảng Softmax](results/compare/softmax_search.csv) |
| 2.3–2.4 · Chốt cấu hình | Chọn T để hiệu chỉnh xác suất của Softmax sklearn rồi ghi quyết định | [Thử T](results/compare/temperature_search.csv) · [Cấu hình đã chốt](results/compare/selection.json) |
| 3 · Test | Kiểm tra cấu hình, mở 3.669 ảnh test, dự đoán và phân tích lỗi | [Test](results/splits/test.csv) · [Điểm](results/compare/test.csv) · [10 ảnh đầu](results/compare/first10.csv) |

Trong vòng lặp train, gradient thay đổi W và b. Validation chỉ so sánh các bộ trọng số đã lưu. Với Softmax sklearn, T thay đổi mức tự tin mà vẫn giữ nguyên thứ tự các giống. Test dùng cấu hình đã chốt. Nếu đổi siêu tham số, chạy lại từ train và ghi rõ lần đánh giá mới dùng lại cùng test.

| Mô hình | Tự viết | Scikit-learn |
|---|---:|---:|
| Buổi 7 · Logistic Regression, IoU vùng thú cưng | 92,06% | 92,88% |
| Buổi 8 · Softmax Regression, Accuracy giống | 92,61% | 92,40% |

Hai bản dùng chung ResNet-50 cố định để trích đặc trưng. Phần tự viết gồm xác suất, hàm mất mát, gradient, cập nhật W và b, chọn epoch và dự đoán. Phần thư viện dùng `LogisticRegression.fit` với L-BFGS. Mạng đa nhiệm của thí nghiệm phân đoạn được huấn luyện riêng bằng PyTorch.

Ô **Xem dữ liệu huấn luyện Logistic và Softmax** hiển thị ID ảnh, các cột đặc trưng và nhãn thật. Em có thể đổi dòng hoặc cột trong ô để xem thêm dữ liệu. Phần học trên ảnh dùng CuPy và CUDA có sẵn trong phiên Colab T4 đã thử. Scikit-learn chạy trên CPU của Colab.

[Bảng đối chiếu](results/compare/test.csv) · [Từng ảnh](results/compare/predictions.csv) · [Đường loss](results/compare/learning.png) · [Ví dụ tách nền](results/compare/examples.png) · [Bốn bộ trọng số](models/compare)

![Giao diện thí nghiệm phân đoạn trước đây](results/demo.png)

## Huấn luyện lại thí nghiệm đa nhiệm có phân đoạn

1. Vào [Google Colab](https://colab.research.google.com/), chọn **File → Upload notebook** và mở [Pet37_Colab.ipynb](notebooks/Pet37_Colab.ipynb).
2. Chọn **Runtime → Change runtime type → T4 GPU** rồi **Run all**. Notebook có đủ mã nguồn, dùng PyTorch CUDA cài sẵn trong Colab và tải bộ dữ liệu tự động.
3. Ô cuối tải xuống `pet37.zip`. Lưu vào thư mục riêng cho từng lần chạy. Khi thay `clean.pt`, cần tạo lại đặc trưng và huấn luyện lại các bộ phân loại ngoại hình.

## Đọc mã và kết quả

| Tệp | Nội dung |
|---|---|
| [pets.py](petlens/pets.py) | Dữ liệu, chia tập, chuẩn hóa và tăng cường đồng bộ ảnh với mặt nạ |
| [model.py](petlens/model.py) | Kiến trúc ResNet hai nhánh và cách tính trung bình xác suất |
| [manual.py](petlens/manual.py) | Hai thuật toán tự viết, ví dụ tính tay và kiểm tra kết quả |
| [library.py](petlens/library.py) | Hai thuật toán dùng scikit-learn theo BTVN Buổi 7 và Buổi 8 |
| [compare.py](petlens/compare.py) | Trích đặc trưng, train và chấm hai bản trong cùng điều kiện dữ liệu |
| [softmax.py](petlens/softmax.py) | Kiểm tra bổ sung gradient của Softmax với PyTorch qua 200 bước |
| [train.py](petlens/train.py) | Train ResNet và lưu từng epoch vào models/candidates trên Colab |
| [validation.py](petlens/validation.py) | Chấm ứng viên, chọn epoch, tốc độ học, nhiệt độ và cấu hình đa nhiệm |
| [evaluate.py](petlens/evaluate.py) | Đánh giá cấu hình đã chốt, lưu dự đoán và phân tích lỗi trên test |
| [figures.py](petlens/figures.py) | Vẽ lại biểu đồ từ CSV bằng `python -m petlens.figures` |
| [petlens/app.py](petlens/app.py) | API nhận ảnh và trả kết quả cho giao diện Flask |
| [Báo cáo](docs/BAO_CAO.md) | Phương pháp, thí nghiệm, lỗi và giới hạn |
| [Bảng validation](results/validation.csv) · [Bảng test](results/test.csv) | Chỉ số của từng cấu hình |

## Kiểm tra và vẽ lại biểu đồ

Chạy các lệnh dưới đây tại thư mục dự án bằng Python đã cài các gói cần thiết. Nếu dùng môi trường `.venv-petlens`, thay `python` bằng `.\.venv-petlens\Scripts\python.exe`.

```powershell
python -m petlens.manual
python -m unittest discover -s tests -v
python -m petlens.figures
```

Lệnh đầu kiểm chứng một bước Logistic và Softmax trên ví dụ tính tay. Lệnh cuối vẽ lại biểu đồ từ CSV hiện có.

Giá trị Accuracy là tỷ lệ đoán đúng giống ở vị trí đầu tiên. IoU của thí nghiệm phân đoạn tính riêng cho vùng thú cưng, lấy trung bình trên ảnh và bỏ qua điểm ảnh có nhãn 3. Xác suất trên giao diện thể hiện mức ưu tiên trong 37 giống đã học. Bộ kiểm tra phạm vi được đánh giá thêm trên ảnh giống lai, giống mới và ảnh không có chó mèo. Phạm vi của demo là một thú cưng chính trong ảnh.
