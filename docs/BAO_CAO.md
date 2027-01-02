# PetLens · Nhận diện giống chó mèo và đặc điểm ngoại hình

> **Gói nộp chính (3 tệp):** [Báo cáo cuối kỳ PDF](BaoCaoCuoiKy_MachineLearning.pdf) · [Notebook huấn luyện từ CSV](../notebooks/PetLens_Training.ipynb) · [Slide 15 phút](PetLens_Presentation_15m.pptx). Tài liệu `BAO_CAO.md` này là nhật ký thực nghiệm đầy đủ trên GitHub (các thí nghiệm mở rộng được tóm lược tại Mục 4.6.8 của báo cáo PDF). Để chạy Flask từ ảnh gốc, xem [README](../README.md).
>
> **Chú thích nhanh các mã định danh kỹ thuật trong nhật ký này:**
> - `c91e31`: mã rút gọn (6 ký tự cuối) của lượt huấn luyện GPU T4 chính thức (`runs/gpu_v3_20261231_171536_c91e31/`), nơi tinh chỉnh ResNet-50 và chốt phép chia `splits.csv`.
> - `36f643`: mã rút gọn của lượt huấn luyện GPU T4 ban đầu dùng làm mốc đối chứng (`runs/gpu_70_15_15_20261231_083006_36f643/`).
> - `613612`: mã rút gọn của lượt huấn luyện nộp bài từ tệp CSV (`runs/csv_20270102_045337_613612/`).
> - `d0a7fb8`: mã commit cố định của bộ dữ liệu mèo bổ sung `mus4towa/cat_breeds_dataset` trên Hugging Face.

## Kết quả bản nộp từ CSV

Lượt `csv_20270102_045337_613612` dùng hai phiên Colab Tesla T4 High-RAM độc lập. Phiên thứ hai chỉ nhận một tệp CSV, không nạp bộ phân loại đã học.

1. **Ảnh → đặc trưng.** [PetLens_Features.ipynb](../notebooks/PetLens_Features.ipynb) dùng `clean.pt`, `splits.csv` và gói ảnh bổ sung của `c91e31`. ResNet-50 đã tinh chỉnh được giữ cố định. Notebook sắp ảnh theo `image_id` trong từng vai trò chính, trích theo lô tối đa 64 ảnh, gộp trung bình và chuẩn hóa L2 từng vector. Ảnh bổ sung và hai bộ trích CLIP, SigLIP2 dùng lô 16. Cả 17.264.640 giá trị ResNet-50 `float32` đều khớp sau khi ghi và đọc lại CSV.
2. **CSV → mô hình.** Mỗi dòng ứng với một ảnh. Trong 3.608 cột, `f0000`–`f2047` dùng để học giống và ngoại hình. Chỉ 2.681 ảnh cần thêm vector và điểm cosine CLIP/SigLIP2 của bộ lọc. Không dùng mã ảnh, vai trò hoặc nhãn thật làm đặc trưng. Giữ nguyên phép chia vì bộ trích đã học trên `train_model`.
3. **Khóa và đánh giá.** Bước 3–7 kiểm tra phép chia và chuẩn bị ma trận. Bước 8–10 đối chiếu GD tự viết bằng NumPy với L-BFGS, chọn `C = 10` theo log loss trên validation (0,18222), hiệu chỉnh bộ lọc rồi [khóa](../runs/csv_20270102_045337_613612/lock.json) trọng số và cấu hình. Chỉ sau khi kiểm tra khóa mới đọc vector test và kiểm tra ngoài để chấm ở bước 11–12. Bước 13 dự đoán từ một dòng CSV; bước 14 tổng kết.

| Vai trò trong CSV | Số ảnh | Cách sử dụng |
|---|---:|---|
| `train_model` / `val_model` | 4.945 / 886 | Học, chọn bộ phân loại và ngưỡng ngoại hình |
| `gate_fit` / `gate_calibration` | 285 / 313 | Học và hiệu chỉnh bộ lọc cơ sở |
| `cat_fit` | 405 | Bổ sung cho nhánh mèo, không tăng số ảnh học giống |
| `test` | 1.249 | 1.099 ảnh Oxford và 150 ảnh kiểm tra khác |
| `external_audit` | 347 | 23 ảnh Wikimedia và hai đợt 188, 136 ảnh |
| **Tổng** | **8.430** | **Một dòng cho mỗi mã ảnh** |

**[Kết quả thực đo](../runs/csv_20270102_045337_613612/results/metrics.csv).** Trước lọc, 1.048/1.099 ảnh Oxford đúng giống (95,36%). Trong 1.036 ảnh được nhận, 997 ảnh đúng (96,24%). Như vậy 997/1.099 ảnh đầu vào nhận được câu trả lời đúng (90,72%). Trên hai đợt ảnh ngoài, tỷ lệ nhận quen là 144/166 (86,75%; Wilson 95%: 80,7–91,1%) và từ chối lạ là 147/158 (93,04%; 88,0–96,1%). Không gộp 23 ảnh Wikimedia vào hai tỷ lệ này.

Đối chiếu theo `image_id` với `c91e31`: nhãn giống đứng đầu và quyết định nhận/từ chối khớp trên [1.249 ảnh test](../runs/csv_20270102_045337_613612/results/gate_predictions.csv) và [347 ảnh ngoài](../runs/csv_20270102_045337_613612/results/external_predictions.csv). Điểm lọc lệch tối đa 0,0000191. Đây là kiểm tra tái lập trên cùng ảnh, không phải một tập test mới. [Cấu hình và SHA-256 của CSV](../runs/csv_20270102_045337_613612/results/selection.json) xác định đúng lượt nộp.

## Thí nghiệm gốc và các cấu hình triển khai

Các mục dưới đây ghi lại quá trình phát triển. Tinh chỉnh ResNet-50, thử nhiều seed, bootstrap và kiểm thử Flask thuộc các thí nghiệm riêng, không phải đầu ra của notebook đọc CSV. Bản nộp dùng V3; không thay nhãn mảng trắng bằng V3.1 hay hiệu chỉnh nhiệt độ như PetLens 37.

- **PetLens V3 (`PETLENS_MODELS=models`)** phân loại 37 giống, dự đoán ba đặc điểm và lọc ảnh ngoài phạm vi bằng CLIP và SigLIP2. [Notebook V3 gốc](../notebooks/archive/PetLens_Training_c91e31.ipynb) lưu lượt tinh chỉnh trên T4 và kiểm thử Flask. **V3.1** (`PETLENS_MODELS=v3.1`) bổ sung kết quả mảng lông trắng từ nhãn người đã duyệt.
- **PetLens 37 (mặc định `python app.py`) — Bản gọn nhẹ thuần CPU:** phân loại trực tiếp 37 giống bằng Softmax kèm hiệu chỉnh nhiệt độ (`T = 0,8871`) và 3 đặc điểm V3.1, không bật cổng OOD và không cần tải 2,15 GB trọng số VLM. Tái lập theo quy trình 5 giai đoạn / 14 bước tại [notebook CPU](../notebooks/archive/PetLens_Training_37.ipynb) và trình bày chi tiết ở [Mục 5.19](#petlens37) và [Mục 6.9](#verify37).

[Notebook PetLens 37 (CPU)](../notebooks/archive/PetLens_Training_37.ipynb) · [Notebook V3 đầy đủ (Colab T4)](../notebooks/archive/PetLens_Training_c91e31.ipynb) · [Kết quả demo PetLens 37](../runs/breed37/demo/metrics.csv) · [Kết quả ứng viên](../runs/breed37/metrics.csv) · [Hướng dẫn chạy](../README.md) · [Quy trình học máy](Quy_trinh_thuc_hien_de_tai_hoc_may.md)

**Kết quả chính (lượt tái lập Colab T4 V3 `c91e31`).** [Bản V3 chính thức](../runs/gpu_v3_20261231_171536_c91e31/petlens_gpu_70_15_15_20261231_171536_c91e31.zip) đúng **1.048/1.099 ảnh Oxford trước lọc (95,36%)**, **997/1.036 ảnh được nhận (96,24%)** và hiển thị đúng **997/1.099 ảnh sau lọc (90,72%)**, Macro-F1 **95,37%**. Trên test 1.249 ảnh, bộ lọc nhận **1.060/1.132 ảnh quen (93,64%)** và loại **89/95 ảnh giống lạ (93,68%)**, có **0/836** quyết định thay đổi trên ảnh chó so với T4 + CLIP. Trên 324 ảnh mèo ngoài Oxford gộp hai đợt, V3 đạt **86,75%** nhận quen và **93,04%** loại lạ (đợt 2 riêng: 88,57% / 98,48%). Trên 41 ảnh thuộc 10 giống mèo hoàn toàn chưa gặp, tỷ lệ loại đạt **80,49%** (33/41). Chế độ `PETLENS_MODELS=v3.1` chạy [V3.1](#v31) trên nền V3 `c91e31`. Chỉ nhánh mảng lông trắng dùng nhãn người đã duyệt. Giao diện hiển thị cả hai kết quả mảng trắng.

Mục 5.1–5.6 trình bày mốc T4 ban đầu (`36f643`), mục 5.7 mô tả demo cũ. Mục 5.8–5.12 đối chiếu quá trình phát triển bộ lọc. Mục 5.13–5.16 trình bày đánh giá giống mèo chưa gặp, thí nghiệm loại bỏ từng thành phần, độ ổn định đa seed/bootstrap và kiểm chứng 407 nhãn ngoại hình. Mục 5.17–5.18 trình bày kiểm tra sau huấn luyện và nhánh V3.1; Mục 5.19 đánh giá cấu hình phân loại trực tiếp **PetLens 37** trên cùng bộ trích `c91e31`.

## Chương 1. Tổng quan đề tài

### 1.1. Lý do chọn đề tài và vấn đề thực tế
Bộ phân loại chỉ học 37 giống vẫn chọn một trong 37 nhãn khi nhận ảnh giống khác, chó lai hoặc đồ vật. PetLens bổ sung bước kiểm tra phạm vi trước khi hiển thị kết quả. Với ảnh phù hợp, người dùng nhận tên giống và mô tả ngoại hình kèm thông báo khi mô hình chưa đủ chắc.

### 1.2. Mục tiêu, đầu vào, đầu ra và phạm vi
**PetLens** nhận một bức ảnh RGB chứa **một con chó hoặc mèo chính** (JPG/PNG/WebP, $\le 12$ MB, $\le 25$ megapixel) và giải quyết đồng thời **3 bài toán con**:

| Bài toán con | Loại bài toán | Đầu ra trên sản phẩm | Chỉ số đánh giá chính |
| --- | --- | --- | --- |
| **1. Nhận diện 37 giống** | Phân loại đa lớp ($K = 37$) | Top-3 giống + xác suất Softmax | Top-1 (trước lọc / được nhận / tổng thể), Precision, Recall, Macro-F1, Ma trận nhầm lẫn 37×37 |
| **2. Đặc điểm ngoại hình** | 3 bài toán nhị phân độc lập | `ear_shape`, `coat_length`, `white_patch` hoặc **“Chưa đủ chắc”** | Macro-F1 (`clear`, mốc tra theo **giống dự đoán**, `within_breed`, `displayed`), `uncertain_rate` |
| **3. Kiểm tra phạm vi (Rejection Gate)** | Phân loại nhị phân OOD | `accepted` hoặc `rejected` | Reject rate trên `unknown_breed` (mục tiêu $\ge 90\%$), `mixed`, `non_pet`; Accept rate trên `known` (mục tiêu $\ge 90\%$) |

**Hai chế độ triển khai:** chế độ `PETLENS_MODELS=v3.1` (hoặc `models` cho V3 gốc) thực thi đầy đủ cả **3 bài toán con** trên, bao gồm cổng từ chối OOD dùng CLIP và SigLIP2. Chế độ mặc định `python app.py` (**PetLens 37**) bỏ qua cổng OOD để chạy hoàn toàn trên CPU không cần tải 2,15 GB trọng số VLM; chế độ này luôn trả về Top-3 trong 37 giống đã học (có hiệu chỉnh nhiệt độ) kèm 3 đặc điểm ngoại hình V3.1.

---

## Chương 2. Cơ sở lý thuyết và các nghiên cứu liên quan

Bảng dưới đây tổng hợp các công trình nền tảng và kỹ thuật được kế thừa trong PetLens, kèm phạm vi áp dụng và giới hạn cần lưu ý khi diễn giải kết quả.

| Công trình | Dataset / Bài toán | Phương pháp | Áp dụng trong PetLens | Hạn chế lưu ý |
| --- | --- | --- | --- | --- |
| Parkhi và cộng sự, 2012 [1] | Oxford-IIIT Pet (37 giống chó mèo) | Phân loại giống mịn kết hợp mô hình hình dáng và bộ lông | Nguồn dữ liệu 7.328 ảnh gốc, nhãn giống và mặt nạ trimap phục vụ EDA | Nhãn chỉ bao phủ 37 giống quen; một số giống gần nhau có tỷ lệ nhầm cao |
| He và cộng sự, 2016 [2] | ImageNet (phân loại ảnh 1.000 lớp) | Mạng dư sâu **ResNet-50** có kết nối tắt | Backbone trích xuất đặc trưng 2.048 chiều (`IMAGENET1K_V2`), tinh chỉnh `layer3`/`layer4` | Chi phí tính toán cao khi chạy lại từ đầu; cần tinh chỉnh cẩn thận tránh quá khớp |
| Hendrycks & Gimpel, 2016 [3] | Phát hiện mẫu sai & OOD | Ngưỡng xác suất Softmax cực đại ($\max p$) | Mốc cơ sở `A0` cho bài toán kiểm tra phạm vi (Rejection Gate) | Dễ quá tự tin trên mẫu OOD gần giống quen |
| Guo và cộng sự, 2017 [4] | Hiệu chỉnh độ tin cậy mạng nơ-ron | **Temperature Scaling** tối thiểu hóa NLL & đo **ECE** | Hiệu chỉnh phân phối xác suất cho PetLens 37 và kiểm chứng V3 (Mục 5.17, 5.19) | Không đổi thứ hạng Top-1; có thể giảm NLL nhưng làm ECE tăng nhẹ trên test nhỏ |
| Radford và cộng sự, 2021 [5]; Cherti và cộng sự, 2023 [6] | Image–Text zero-shot (WIT, LAION-2B) | **CLIP / OpenCLIP ViT-B/32** huấn luyện tương phản ảnh–văn bản | Trích đặc trưng cố định & tính text-margin đối chứng cho 37 giống quen và 175 mô tả đối chứng | Danh sách văn bản `clip_labels.txt` có thể tạo thiên lệch nếu chứa tên giống test |
| Zhai và cộng sự, 2023 [7]; Tschannen và cộng sự, 2025 [8] | Multimodal WebLI (zero-shot & dense features) | **SigLIP / SigLIP 2** tối ưu hàm mất mát sigmoid | Bổ sung bộ trích cố định cho nhánh lọc mèo V3 (mô tả 12 giống quen vs 43 đối chứng) | Tăng độ trễ suy luận trên CPU (~1,2–2,0s/ảnh mèo); cần tách riêng đánh giá giống chưa gặp |
| Cohen, 1960 [9] | Đo độ đồng thuận giữa hai người gán nhãn | Hệ số **Cohen’s $\kappa$** loại bỏ đồng thuận ngẫu nhiên | Đánh giá mù 399/407 ảnh ngoại hình giữa trợ lý AI và người duyệt (Mục 5.16) | Không xác định khi chỉ có một lớp; không thay thế đồng thuận giữa nhiều người duyệt |
| Géron, 2022 [10] | Quy trình học máy ứng dụng | Chia tập không rò rỉ, chuẩn hóa, Logistic/Softmax có phạt L2 | Thiết kế pipeline 70/15/15, `StandardScaler` fit trên train và cài đặt GD+L2 kiểm chứng | Tài liệu thực hành tổng quát, cần đối chiếu bằng thực nghiệm riêng trên dữ liệu ảnh |

### 2.1. Công thức cốt lõi
1. **ResNet-50 (`task="breed"`) & chuẩn hóa $L_2$ [2]:** Đóng băng `conv1`..`layer2` (`BatchNorm2d` giữ chế độ `eval()`), tinh chỉnh `layer3`, `layer4` và lớp `classify (2048 → 37)`. Vector Global Average Pooling $f \in \mathbb{R}^{2048}$ được chuẩn hóa đơn vị $x = f / \max(\|f\|_2, 10^{-12})$. Tâm giống $\mu_c = \bar{x}_c / \|\bar{x}_c\|_2$.
2. **Logistic Regression + phạt L2 + trọng số mẫu $s_i$ [10]** ($S = \sum s_i$, $p_i = \sigma(x_i^\top w + b)$):
   $$L(w, b) = -\frac{1}{S}\sum_{i=1}^m s_i\big[y_i\log p_i + (1-y_i)\log(1-p_i)\big] + \frac{1}{2CS}\|w\|_2^2$$
3. **Softmax Regression đa lớp + phạt L2 [10]** ($Z = XW + b$, nhãn one-hot $Y$):
   $$L(W, b) = -\frac{1}{m}\sum_{i=1}^m\sum_{k=1}^{37} Y_{ik}\log P_{ik} + \frac{1}{2Cm}\|W\|_F^2$$
4. **Rejection Gate 2 tín hiệu [3]:** $(\text{log\_odds}(p_{\max}),\ \max_c x^\top \mu_c)$, chuẩn hóa bằng `StandardScaler` trên `gate_fit`, học Logistic cân bằng lớp (`class_weight="balanced"`), gộp phép chuẩn hóa vào `(gate_w, gate_b)`.
5. **Hiệu chỉnh nhiệt độ (Temperature Scaling) và ECE [4]:** Chia đều các logit sau huấn luyện cho một nhiệt độ toàn cục $T > 0$ tối ưu hóa negative log-likelihood trên tập xác thực, đồng thời theo dõi sai số hiệu chuẩn kỳ vọng trên $B = 10$ khoảng điểm:
   $$p_k(T) = \frac{\exp(z_k / T)}{\sum_{j=1}^{37} \exp(z_j / T)}, \qquad \text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N}\,\big|\text{acc}(b) - \text{conf}(b)\big|$$
6. **Hệ số đồng thuận Cohen’s $\kappa$ [9]:** Đo mức độ nhất quán giữa nhãn AI và người duyệt sau khi hiệu chỉnh xác suất trùng khớp ngẫu nhiên $p_e$, với $p_o$ là tỷ lệ quan sát đồng thuận:
   $$\kappa = \frac{p_o - p_e}{1 - p_e}$$

---

## Chương 3. Khám phá và chuẩn bị dữ liệu

### 3.1. Một ảnh có thể xuất hiện ở cả hai phía của phép đánh giá không?

[Danh mục ảnh](../data/appearance/images.csv) có 7.328 ảnh Oxford-IIIT Pet và 350 ảnh Wikimedia Commons. [Bảng đặc điểm](../data/appearance/attributes.csv) có 407 ảnh Oxford do trợ lý AI gán nhãn; kết quả đối chiếu với người duyệt được trình bày ở mục 5.16. Ghép hai bảng theo `image_id` và kiểm tra mỗi khóa chỉ xuất hiện một lần ở từng bảng. Ảnh chưa gán nhãn ngoại hình vẫn có thể dùng cho phân loại giống.

Trước khi chia tập, notebook gốc kiểm tra SHA-256 của tệp và ảnh RGB sau khi đưa về 256 × 256. Không có bản sao chính xác theo hai phép kiểm tra trên 7.678 ảnh. Tuy nhiên, lấy màu trung bình theo lưới 16 × 16 rồi so sánh từng cặp với ngưỡng RMSE dưới 5 cho **18 cặp nghi gần trùng**, tất cả thuộc Oxford.

![Số cặp ảnh gần trùng có vai trò khác nhau trước và sau điều chỉnh](figures/01_groups.png)

*Hình 3.1. Tám cặp bị tách ở lần chia ban đầu, gồm sáu cặp train–test và hai cặp train–validation.*

Gộp các cặp với thông tin `group_id` có sẵn thành nhóm liên thông. Chẳng hạn, `Bombay_132` liên quan tới cả `Bombay_107` và `Bombay_19`. Chuyển một ảnh có thể giải quyết hai xung đột. Sau **7 lần đổi** với ảnh đơn cùng nguồn, giống và tình trạng nhãn, **không còn cặp nào khác tập hoặc khác vai trò**. Kiểm tra lặp với seed 42 cho cùng kết quả. Phép đo này vẫn có thể bỏ sót ảnh chụp lại cùng cá thể từ góc khác.

| Nguồn | Học giống | Học bộ lọc | Chọn mô hình | Hiệu chỉnh bộ lọc | Test | Tổng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oxford | 4.945 | 185 | 886 | 213 | 1.099 | 7.328 |
| Wikimedia | 0 | 100 | 0 | 100 | 150 | 350 |
| Tổng | 4.945 | 285 | 886 | 313 | 1.249 | 7.678 |

**Oxford được chia 5.130 / 1.099 / 1.099**, gần đúng 70/15/15. Trong đó 285 / 61 / 61 ảnh có nhãn đặc điểm, mỗi tập đủ 37 giống. Hai cặp đã khai báo của Wheaten Terrier và Yorkshire Terrier nằm trong nhóm học giống. Wikimedia giữ vai trò riêng, mỗi giống lạ chỉ thuộc một vai trò. Trong 150 ảnh Wikimedia test có 33 ảnh giống quen, 95 ảnh giống lạ, 9 ảnh lai và 13 ảnh không phải chó mèo.

Việc rà soát trùng lặp cần đọc ảnh của cả kho. Các thống kê khám phá ảnh gốc dưới đây dùng **5.130 ảnh Oxford train**, gồm 4.945 ảnh học giống và 185 ảnh dành cho bộ lọc. Bản nộp trích trước vector của mọi ảnh bằng các mạng đóng băng; chỉ dùng dữ liệu phát triển để học và chọn cấu hình.

### 3.2. Có cần cân bằng lại dữ liệu?

| Loài | Số giống | Số ảnh train | Tỷ lệ |
| --- | ---: | ---: | ---: |
| Chó | 25 | 3.472 | 67,7% |
| Mèo | 12 | 1.658 | 32,3% |

![Hai biểu đồ phân bố theo loài và theo từng giống](figures/04_breeds.png)

*Hình 3.2. Cột bên trái cho thấy chênh lệch theo loài. Các thanh bên phải gần bằng nhau khi xét từng giống.*

Số ảnh chó gấp 2,09 lần số ảnh mèo. Tuy nhiên, mỗi giống có từ 128 đến 141 ảnh, trung vị 140. Nếu giảm số ảnh chó để cân bằng hai loài, nhiều giống chó sẽ mất mẫu học. Vì nhãn đích là 37 giống, giữ nguyên ảnh và kiểm tra Macro-F1 cùng ma trận nhầm lẫn theo lớp.

### 3.3. Khi nào thiếu dữ liệu buộc phải loại mẫu?

Cả 5.130 ảnh đều đọc được và khớp kích thước với trimap. Có 5.129 ảnh RGB và một ảnh RGBA. Đưa tất cả về RGB. Có 11 mặt nạ không có pixel thuộc lớp thú cưng. Gán thiếu cho tỷ lệ diện tích trên các ảnh này và dùng **5.119 mặt nạ hợp lệ** để thống kê. Nhãn giống vẫn còn giá trị. Trimap chỉ phục vụ EDA.

Chỉ 285/5.130 ảnh (5,56%) có nhãn đặc điểm. Với từng đặc điểm, phân biệt ảnh chưa gán nhãn với ảnh đã xem nhưng khó xác định (`unclear`).

| Đặc điểm | Nhãn thứ nhất | Nhãn thứ hai | Khó xác định | Dùng để học | Giống có cả hai giá trị / giống có nhãn rõ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tai | Cụp 116 | Dựng 140 | 29 (10,2%) | 256 | 4/37 |
| Chiều dài lông | Ngắn 132 | Dài 120 | 33 (11,6%) | 252 | 4/36 |
| Mảng trắng | Không 130 | Có 109 | 46 (16,1%) | 239 | 19/36 |

![Số lượng nhãn âm, dương và khó xác định ở ba đặc điểm](figures/05_labels.png)

*Hình 3.3. Mảng trắng có nhiều nhãn khó xác định nhất. Mỗi bộ phân loại chỉ bỏ nhãn thiếu hoặc không rõ của chính đặc điểm đó.*

Một mô hình tra đặc điểm phổ biến theo giống có thể đạt điểm cao về tai và lông. Vì thế, cần so Logistic với mốc tra theo **giống dự đoán** trên cùng ảnh. Tách thêm nhóm giống có cả hai giá trị trong tập đánh giá để kiểm tra khả năng phân biệt các cá thể cùng giống.

### 3.4. Tỷ lệ thú cưng trong khung có giải thích nhãn khó xác định?

Tính tỷ lệ số pixel lớp 1 trên tổng số pixel. Trung vị trên 5.119 mặt nạ là 27,46%. Chia riêng 285 ảnh có nhãn thành bốn nhóm theo tỷ lệ này, từ chủ thể nhỏ nhất (Q1) đến lớn nhất (Q4).

| Số nhãn khó xác định | Q1 (72 ảnh) | Q2 (71 ảnh) | Q3 (71 ảnh) | Q4 (71 ảnh) |
| --- | ---: | ---: | ---: | ---: |
| Tai | 6 | 8 | 6 | 9 |
| Chiều dài lông | 17 | 7 | 4 | 5 |
| Mảng trắng | 15 | 7 | 11 | 13 |

![Tỷ lệ chủ thể theo loài, độ sáng theo nhãn mảng trắng và tỷ lệ nhãn khó xác định theo tứ phân vị](figures/11_groups.png)

*Hình 3.4. Hai biểu đồ hộp mô tả phân bố trong từng nhóm. Biểu đồ đường dùng tỷ lệ trên số ảnh của từng tứ phân vị.*

- **Theo loài.** Chủ thể chiếm dưới 25% khung ở 1.655/3.465 ảnh chó (47,8%) và 600/1.654 ảnh mèo (36,3%). Một ngưỡng loại ảnh chung theo diện tích sẽ ảnh hưởng nhiều hơn đến chó.
- **Theo độ sáng.** Trung vị khi không có và có mảng trắng lần lượt là 115,9 và 113,1 trên thang 0–255. Hai hộp chồng lấn nhiều. Độ sáng toàn ảnh bao gồm nền nên không dùng một ngưỡng sáng để dự đoán mảng trắng.
- **Theo kích thước.** Nhãn lông khó xác định ở Q1 chiếm 17/72 (23,6%), gấp 3,35 lần Q4 (5/71). Với tai và mảng trắng, tỷ lệ biến động theo cả hai hướng. Diện tích chưa đủ để quyết định bỏ ảnh.

![Bốn cặp ảnh cùng nhóm diện tích dùng để đối chiếu độ rõ của lông](figures/12_quartiles.png)

*Hình 3.5. Tám ảnh minh họa đều là mèo theo thứ tự lấy mẫu. Không suy rộng quan sát trên tám ảnh này cho chó.*

Ở Q1, `Bengal_163` mờ hơn `Abyssinian_1`. Đến Q3, `Sphynx_193` gần như không có lông nên khó áp dụng hai nhãn ngắn và dài. Ở Q4, `Abyssinian_193` vẫn bị ngược sáng. Cần tách nguyên nhân khó quan sát khỏi trường hợp hai lựa chọn chưa phù hợp khi rà nhãn. Hiện giữ ảnh cho các nhiệm vụ còn nhãn rõ.

### 3.5. Ngoại lệ nào đáng kiểm tra?

Dùng hai hàng rào Q1 − 1,5 × IQR và Q3 + 1,5 × IQR trên 12 biến. Có **1.283 ảnh riêng biệt (25,01%)** vượt ít nhất một hàng rào. Không cộng số cờ của từng biến vì một ảnh có thể bị gắn nhiều cờ.

| Biến | Trung vị | Dưới hàng rào | Trên hàng rào |
| --- | ---: | ---: | ---: |
| Diện tích ảnh (MP) | 0,1675 | 716 | 359 |
| Tỷ lệ rộng/cao | 1,333 | 0 | 0 |
| Độ sáng (0–255) | 114,8 | 14 | 74 |
| Tỷ lệ chủ thể | 27,46% | 0 | 45 |

![Ảnh cực trị đối chiếu với ảnh gần trung vị](figures/09_extremes.png)

*Hình 3.6. Đối chiếu ảnh gốc trước khi quyết định xử lý ngoại lệ.*

`Egyptian_Mau_162` có 7,99 MP, còn `Bombay_70` chỉ có 0,014 MP. Cả hai vẫn thấy được thú cưng. Hai cực trị diện tích chủ thể là 1,2% và 94,7% khung. Việc kiểm tra mẫu cho thấy xóa toàn bộ ảnh bị gắn cờ sẽ loại cả ảnh có ích. Giữ đủ 5.130 ảnh. Dùng biến đổi log khi cần quan sát đuôi dài của diện tích trên biểu đồ.

### 3.6. Có thể suy ra kích thước chủ thể từ độ phân giải không?

![Đồ thị phân tán theo kích thước, diện tích chủ thể và ánh sáng](figures/10_scatter.png)

*Hình 3.7. Có 4.234/5.130 ảnh có ít nhất một cạnh bằng 500 pixel, tạo thành hai dải giao nhau trên đồ thị.*

| Cặp biến | Pearson | Spearman | Nhận xét |
| --- | ---: | ---: | --- |
| Chiều rộng và chiều cao | +0,362 | −0,066 | Nếu tạm giới hạn diện tích từ P1 đến P99, Pearson còn −0,100 trên 5.027 ảnh. Hệ số nhạy với vài ảnh rất lớn. |
| Megapixel và tỷ lệ chủ thể | −0,004 | +0,031 | Không thấy quan hệ tuyến tính hoặc đơn điệu rõ. Ảnh lớn vẫn có thể chứa chủ thể nhỏ. |
| Kênh G và độ sáng | +0,985 | +0,981 | Độ sáng được tính từ màu, hai biến mang nhiều thông tin chung. |
| Tỷ lệ chủ thể và nền | −0,974 | −0,977 | Hai tỷ lệ cùng phần biên có tổng bằng 1. Quan hệ này xuất phát một phần từ cách định nghĩa. |

Trong hồi quy trên **bảng mô tả**, VIF của R, G, B lần lượt là 3,67, 7,26 và 4,12. Thay ba giá trị trung bình bằng độ sáng cho VIF của độ sáng bằng 1,02. Dùng độ sáng để tóm tắt bảng, giữ đủ ba kênh RGB ở đầu vào ResNet-50. Phép thử giới hạn P1–P99 không thay đổi danh sách huấn luyện.

### 3.7. Biến đổi ảnh có làm sai hình dáng không?

Tỷ lệ rộng/cao trải từ 0,42 tới 2,17. Kéo thẳng thành hình vuông làm đổi tỷ lệ tai và khuôn mặt. Theo kết quả so sánh trong notebook gốc, `PetLens_Features.ipynb` xoay theo EXIF, chuyển RGB, co giãn giữ tỷ lệ bằng nội suy song tuyến tính rồi đệm màu (124, 116, 104) đến 256 × 256. Flask dùng cùng quy tắc.

Kiểm tra pixel (128, 128) của `Abyssinian_1` sau đệm. RGB (124, 97, 70) sau chia 255, trừ trung bình và chia độ lệch chuẩn ImageNet cho (0,0056, −0,3375, −0,5844), khớp tensor với sai số dưới 10⁻⁶. Chỉ khi học mới cắt ngẫu nhiên với tỷ lệ cạnh 78–100%, lật ngang và đổi sáng tối đa 10%. Validation, test và Flask giữ phép biến đổi cố định. Tên tệp, mã ảnh, nhãn thật và mặt nạ không đi vào vector dự đoán.

---

## Chương 4. Xây dựng mô hình và chọn cấu hình

### 4.1. Tinh chỉnh mạng trích đặc trưng

Khởi tạo ResNet-50 từ `IMAGENET1K_V2` để tránh sử dụng trọng số đã học theo phép chia cũ. Mạng học phân loại giống trên 4.945 ảnh. Các lớp đến hết `layer2` được đóng băng. BatchNorm dùng thống kê đã lưu. Lịch OneCycleLR đặt tốc độ học cực đại tương ứng 0,00005 cho `layer3`, 0,0001 cho `layer4` và 0,003 cho lớp phân loại. Dùng AdamW với weight decay 0,01, batch 48 và tối đa 8 epoch trên GPU.

Chọn epoch có cross-entropy thấp nhất trên 886 ảnh `val_model`. Từ checkpoint này, trích vector 2.048 chiều và chuẩn hóa L2. Không dùng bộ nhớ đệm đặc trưng của demo.

### 4.2. Kiểm chứng công thức và chọn mô hình cuối

Cài đặt Gradient Descent (GD) với phạt L2 cho Softmax 37 lớp và bốn hồi quy Logistic. Kiểm tra một bước trên hai mẫu với sai số dưới 10⁻¹². Kiểm tra đạo hàm bằng sai phân hữu hạn, có L2 và có trọng số mẫu cho Logistic, với sai số dưới 10⁻⁶. Dùng chung trọng số để đối chiếu xác suất tự tính với scikit-learn. Khi học độc lập, so sánh log-loss trên validation giữa GD và L-BFGS. Việc khớp công thức không đảm bảo hai cách tối ưu hội tụ tới cùng một nghiệm.

| Thành phần xuất ra | Dữ liệu học | Quy tắc lựa chọn đã định trước |
| --- | --- | --- |
| Softmax 37 giống | 4.945 ảnh | Thử C bằng 10, 100 và 1.000. Chọn log-loss thấp nhất trên 886 ảnh validation. |
| Ba Logistic ngoại hình | 256 / 252 / 239 nhãn rõ | C cố định 10. Chọn ngưỡng từ 0,55 đến 0,80, bước 0,05, theo Macro-F1 cao nhất với độ phủ ít nhất 80% nhãn rõ trên validation. Dùng 0,50 nếu không có ngưỡng thỏa. |
| Logistic kiểm tra phạm vi | 185 ảnh Oxford và 100 ảnh Wikimedia | C cố định 1, cân bằng trọng số lớp. Chỉ ước lượng trung bình và độ lệch chuẩn từ tập học bộ lọc. |

Các hệ số đóng gói lấy từ scikit-learn. Trên 313 ảnh hiệu chỉnh, đặt ngưỡng cho từng phương pháp (Logistic và xác suất Softmax lớn nhất) sao cho loại ít nhất 90% trong 87 ảnh giống lạ. Theo dõi riêng tỷ lệ nhận 213 ảnh quen. Bốn ảnh lai và chín ảnh không có chó mèo không quyết định ngưỡng. Cố định cấu hình trước khi chấm. Không chỉnh lại ngưỡng theo điểm test.

---

## Chương 5. Thực nghiệm và thảo luận

### 5.1. Chọn checkpoint trên validation

Lượt [`gpu_70_15_15_20261231_083006_36f643`](../runs/gpu_70_15_15_20261231_083006_36f643) sử dụng Tesla T4, Python 3.13.18, PyTorch 2.14.1, CUDA 13.0 và scikit-learn 1.6.1. Tổng thời gian ghi trong [8 epoch](../runs/gpu_70_15_15_20261231_083006_36f643/train_history.csv) là **151,40 giây**, chưa gồm tải dữ liệu, EDA, trích đặc trưng và kiểm thử. Seed 42. Cấu hình và phiên bản thư viện được lưu cùng mô hình.

| Epoch | Loss train | Loss validation | Accuracy train | Accuracy validation |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,6829 | 0,3851 | 60,91% | 89,50% |
| 2 | 0,2519 | 0,2697 | 91,91% | 92,55% |
| 3 | 0,1215 | 0,2594 | 96,20% | 92,10% |
| **4** | **0,0783** | **0,2199** | **97,45%** | **93,68%** |
| 5 | 0,0290 | 0,2609 | 99,05% | 93,68% |
| 6 | 0,0099 | 0,2392 | 99,74% | 94,70% |
| 7 | 0,0051 | 0,2429 | 99,84% | 94,70% |
| 8 | 0,0026 | 0,2394 | 99,96% | 94,81% |

![Loss và độ chính xác trên train và validation qua tám epoch](figures/19_resnet.png)

*Hình 5.1. Đường màu cam mô tả 886 ảnh validation. Hai biểu đồ đạt giá trị tốt nhất ở hai epoch khác nhau.*

Từ epoch 4 đến 8, accuracy validation tăng 1,13 điểm phần trăm nhưng loss tăng từ 0,2199 lên 0,2394. Accuracy chỉ xét nhãn đứng đầu. Cross-entropy còn phạt mạnh khi mô hình gán xác suất thấp cho nhãn thật. Loss train tiếp tục giảm trong khi loss validation không lập mức thấp mới, cho thấy nguy cơ quá khớp. Giữ **epoch 4** theo tiêu chí đã chọn. Các điểm giống ở phần sau dùng Softmax học trên đặc trưng từ checkpoint này.

### 5.2. Hai phương pháp tối ưu có cho cùng kết quả?

Đối chiếu [GD tự viết với L-BFGS](../runs/gpu_70_15_15_20261231_083006_36f643/results/solver_comparison.csv) tại cùng hệ số C. Điểm của bài toán giống là accuracy, các hàng còn lại dùng Macro-F1 với ngưỡng 0,50. Bộ lọc được đối chiếu trên tập hiệu chỉnh.

| Bộ phân loại | Log-loss GD | Log-loss L-BFGS | Điểm GD | Điểm L-BFGS |
| --- | ---: | ---: | ---: | ---: |
| Giống, C = 1.000 | 0,1804 | 0,2524 | 94,36% | 94,81% |
| Tai, C = 10 | 0,0552 | 0,0552 | 100,00% | 100,00% |
| Lông, C = 10 | 0,0575 | 0,0570 | 100,00% | 100,00% |
| Mảng trắng, C = 10 | 0,3543 | 0,3548 | 88,19% | 88,19% |
| Bộ lọc cân bằng lớp, C = 1 | 0,3243 | 0,3244 | 83,75% | 83,75% |

![Diễn biến hàm mất mát của năm bộ phân loại và mốc so sánh scikit-learn](figures/20_solvers.png)

*Hình 5.2. Đường GD trên train gồm phạt L2. Đường validation và đường tham chiếu L-BFGS biểu diễn log-loss dự đoán.*

Với cùng trọng số, sai khác xác suất lớn nhất chỉ 2,2 × 10⁻¹⁶. Khi học riêng, GD cho log-loss giống thấp hơn 0,0720 tại C = 1.000 nhưng accuracy thấp hơn 0,45 điểm phần trăm. Bốn bài toán nhị phân có điểm bằng nhau ở độ chính xác báo cáo. Thí nghiệm này kiểm tra cách cài đặt và tối ưu. Việc xuất trọng số dùng scikit-learn theo thiết kế đã chốt, chưa đủ cơ sở kết luận L-BFGS tốt hơn mọi cấu hình GD.

**Chọn C cho Softmax.** Trên [lưới validation](../runs/gpu_70_15_15_20261231_083006_36f643/results/breed_grid.csv), C bằng 10, 100 và 1.000 lần lượt cho log-loss 0,1822, 0,1914 và 0,2524, với accuracy 94,24%, 94,47% và 94,81%. Chọn **C = 10** vì có log-loss thấp nhất trong lưới của scikit-learn.

**Ngưỡng hiển thị.** [Kết quả dò ngưỡng](../runs/gpu_70_15_15_20261231_083006_36f643/results/trait_grid.csv) cho thấy tai và lông cùng chọn 0,55, giữ lần lượt 55/55 và 54/56 nhãn rõ. Mảng trắng chọn 0,65 với 44/51 nhãn (86,27%), Macro-F1 88,49%. Tại 0,80, Macro-F1 lên 92,06% nhưng chỉ giữ 38/51 nhãn (74,51%), dưới mức phủ 80%.

**Ngưỡng lọc.** Logistic chọn 0,826530 và Max-Softmax chọn 0,972264. Cả hai đều loại 79/87 ảnh giống lạ trên tập hiệu chỉnh. Logistic nhận 163/213 ảnh quen, Max-Softmax nhận 142/213. Cấu hình được [ghi lại](../runs/gpu_70_15_15_20261231_083006_36f643/results/selection.json) trước khi chấm test.

### 5.3. Bao nhiêu ảnh được trả lời đúng?

[Chỉ số](../runs/gpu_70_15_15_20261231_083006_36f643/results/metrics.csv) và [dự đoán từng ảnh](../runs/gpu_70_15_15_20261231_083006_36f643/results/predictions.csv) bao phủ 1.249 ảnh test. Đánh giá tên giống trên 1.099 ảnh Oxford và 33 ảnh Wikimedia thuộc 37 giống. Với ảnh ngoài phạm vi, đánh giá khả năng từ chối ở mục 5.4.

| Phép đo | Oxford | Wikimedia thuộc 37 giống |
| --- | ---: | ---: |
| Top-1 trước lọc | 1.048/1.099 (95,36%) | 28/33 (84,85%) |
| Tỷ lệ được nhận | 860/1.099 (78,25%) | 18/33 (54,55%) |
| Top-1 trong số ảnh được nhận | 849/860 (98,72%) | 18/18 (100,00%) |
| **Trả lời đúng trên toàn bộ ảnh** | **849/1.099 (77,25%)** | **18/33 (54,55%)** |
| Dự đoán vốn đúng nhưng bị ẩn | 199 | 10 |

Trên Oxford, mốc luôn đoán Havanese đúng 29/1.099 ảnh (2,64%). Trước lọc, Precision, Recall và F1 trung bình theo 37 lớp lần lượt là **95,59%, 95,31% và 95,37%**. Macro-F1 gần accuracy chung nhưng vẫn có khác biệt theo từng giống.

Trong 51 dự đoán sai, bộ lọc chặn 40 và còn 11 câu trả lời sai. Trong 1.048 dự đoán đúng, bộ lọc ẩn 199 (18,99%). Vì vậy, **98,72%** trả lời câu hỏi “Khi PetLens đưa ra kết quả, bao nhiêu lần kết quả đúng?”, còn **77,25%** cho biết khả năng nhận được câu trả lời đúng khi gửi một ảnh Oxford bất kỳ. Trên Wikimedia, chỉ 18 ảnh được nhận nên chưa thể suy rộng tỷ lệ 100% cho ảnh ngoài thực tế.

### 5.4. Bộ lọc có đạt hai mục tiêu 90%?

| Nhóm test và tiêu chí | Logistic hai tín hiệu | Max-Softmax |
| --- | ---: | ---: |
| Nhận ảnh thuộc 37 giống | **878/1.132 (77,56%)** | 788/1.132 (69,61%) |
| Từ chối giống lạ | **91/95 (95,79%)** | 93/95 (97,89%) |
| Từ chối ảnh lai | 8/9 (88,89%) | 8/9 (88,89%) |
| Từ chối ảnh không phải chó mèo | 13/13 (100,00%) | 13/13 (100,00%) |

Bộ lọc Logistic **đạt mục tiêu từ chối giống lạ** và **thiếu 12,44 điểm phần trăm so với mục tiêu nhận ảnh quen**. So với Max-Softmax, Logistic nhận thêm 90 ảnh quen tính theo tổng số, đồng thời để lọt thêm hai ảnh giống lạ. Chỉ một ảnh đã tương ứng 11,11 điểm phần trăm ở nhóm lai và 7,69 điểm ở nhóm không phải chó mèo.

### 5.5. Mô hình ngoại hình có làm tốt hơn tra theo giống?

| Đặc điểm | Macro-F1 trên nhãn rõ | Tra theo giống dự đoán | Tỷ lệ chưa chắc trên nhãn rõ | Macro-F1 khi hiển thị | Cùng giống có cả hai nhãn, Logistic / tra bảng |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tai | 98,04% (53) | 98,04% | 0/53 | 97,46% (40) | 33,33% / 33,33% (2) |
| Chiều dài lông | 98,17% (55) | 96,35% | 0/55 | 100,00% (42) | 100,00% / 100,00% (2) |
| Mảng trắng | 91,00% (56) | 87,46% | 12,50% · 7/56 | 92,85% (42) | 61,90% / 61,90% (8) |

Số trong ngoặc là số ảnh. Cột nhãn rõ dùng dự đoán nhị phân thô. Cột hiển thị chỉ chấm ảnh vượt cả bộ lọc lẫn ngưỡng đặc điểm. Vì vậy, ngay cả khi bộ phân loại tai luôn đủ tự tin, chỉ 40/53 ảnh có kết quả hiển thị.

Logistic tăng 1,82 điểm phần trăm ở chiều dài lông và 3,54 điểm ở mảng trắng so với tra bảng. Với tai, hai cách bằng điểm. Trong các giống có cả hai giá trị, hai cách cũng bằng điểm và chỉ có 2, 2, 8 ảnh tương ứng. Chưa thể kết luận mô hình đã học được khác biệt giữa cá thể cùng giống một cách ổn định.

### 5.6. Mô hình sai ở đâu?

![Ma trận nhầm lẫn 37 lớp trước khi lọc trên Oxford test](figures/21_confusion.png)

*Hình 5.3. Hàng là giống thật, cột là dự đoán trước lọc. Tổng các ô là 1.099, đường chéo có 1.048 ảnh.*

Cặp nhầm nhiều nhất theo một hướng là Ragdoll sang Birman, 4/31 ảnh Ragdoll. Ba ảnh Egyptian Mau bị nhận thành Bengal. Bộ lọc cũng từ chối nhiều ảnh ở một số giống chó. Chỉ 13/29 ảnh American Pit Bull Terrier và 13/28 ảnh Staffordshire Bull Terrier được nhận. Cần kiểm tra riêng các cặp dễ nhầm và tỷ lệ được trả lời theo giống khi mở rộng bộ dữ liệu.

![Bốn nhóm sai số, từ đoán sai giống đến nhận nhầm ảnh lai](figures/22_errors.png)

*Hình 5.4. Mỗi cột lấy tối đa hai ảnh có điểm bộ lọc cao nhất trong nhóm. Tên bên phải mũi tên là dự đoán thô. Điểm Gate biểu thị mức độ thuộc phạm vi.*

- `english_setter_37` có điểm thuộc phạm vi 0,983 nhưng bị đoán thành English Cocker Spaniel. Một ảnh có thể đúng phạm vi và sai tên giống.
- `Maine_Coon_204` được phân loại đúng nhưng điểm 0,825203 thấp hơn ngưỡng 0,826530. Đây là ví dụ chi phí của việc từ chối ảnh gần ranh giới.
- Trong bốn ảnh giống lạ lọt cổng có hai ảnh Ocicat (gán thành Egyptian Mau và Bengal), một ảnh Selkirk Rex và một ảnh Australian Cattle Dog. Cột ba của hình 5.4 hiển thị hai ca có điểm cổng cao nhất gồm Ocicat (0,982, nhầm sang Egyptian Mau do hoa văn đốm tương tự) và Australian Cattle Dog (0,936, nhầm sang Miniature Pinscher). Cột cuối là ảnh chó lai bị gán Wheaten Terrier. Đây là các giả thuyết để kiểm tra trên mẫu mới. Không thay đổi ngưỡng dựa vào lỗi test.

Ảnh Oxford dùng cho nghiên cứu từ Oxford-IIIT Pet. Ảnh Wikimedia trong hình 5.4 đã được đổi kích thước và đệm viền theo quy trình tiền xử lý, gồm [Ocicat của Trey W-M, CC BY 4.0](https://commons.wikimedia.org/wiki/File:Lakota_-_Silver_Chocolate_Ocicat,_Male.jpg), [Peanut của Katie Streeff, CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:A_dog_named_Peanut,_sitting_in_a_car.jpg) và [Cockapoo của LinkIII, CC BY 2.5](https://commons.wikimedia.org/wiki/File:A_2-years-old_Cockapoo.jpg).

### 5.7. Kết quả tham chiếu của demo dùng phép chia cũ

Nguồn đối chiếu gồm [chỉ số tổng hợp](../results/appearance/metrics.csv) và [dự đoán từng ảnh](../results/appearance/predictions.csv). Không so sánh trực tiếp hai phiên bản do khác tập test Oxford.

| Hạng mục (Demo hiện hành · `results/appearance/metrics.csv`) | Mẫu số ($n$) | Kết quả |
| --- | ---: | ---: |
| Gate · Từ chối ảnh giống lạ (`unknown_breed`) | 95 | **92,63%** (88/95) |
| Gate · Từ chối ảnh chó lai (`mixed`) | 9 | **88,89%** (8/9) |
| Gate · Từ chối ảnh không phải chó mèo (`non_pet`) | 13 | **100,00%** (13/13) |
| Gate · Chấp nhận ảnh 37 giống (`known`) | 3.702 | **70,80%** (2.621/3.702) |
| Giống (Oxford) · Top-1 trước lọc | 3.669 | **93,13%** |
| Giống (Oxford) · Top-1 trên ảnh được chấp nhận | 2.604 | **98,46%** |
| Đặc điểm · `ear_shape` (`clear` / `displayed`) | 69 / 50 | **100,00%** / **100,00%** |
| Đặc điểm · `coat_length` (`clear` / `displayed`) | 66 / 52 | **100,00%** / **100,00%** |
| Đặc điểm · `white_patch` (`clear` / `displayed` / `within_breed`) | 65 / 38 / 8 | **90,59%** / **94,60%** / **61,90%** |

**Tác động của bộ lọc trên Oxford cũ.** Mô hình dự đoán đúng 3.417/3.669 ảnh trước lọc. Trong 2.604 ảnh được nhận, có 2.564 ảnh đúng và 40 ảnh sai. Bộ lọc chặn 212/252 lỗi nhưng cũng ẩn 853 dự đoán vốn đúng. Tỷ lệ đúng trong số câu trả lời là 98,46%, còn tỷ lệ trả lời đúng trên toàn bộ ảnh Oxford là **2.564/3.669 (69,88%)**.

---

### 5.8. Kiểm tra thêm bằng CLIP có giúp nhận nhiều ảnh quen hơn?

**Giả thuyết.** ResNet có thể xếp một ảnh lạ gần tâm của giống quen. Nếu mô tả của một giống khác khớp ảnh hơn, CLIP có thể cung cấp thêm bằng chứng để từ chối. Thử nghiệm sau huấn luyện dùng nguyên trọng số T4, giữ nguyên dự đoán giống, ba đặc điểm và các tập dữ liệu. Chỉ quyết định nhận hay từ chối thay đổi.

**Cách chọn.** Trên dữ liệu phát triển, đã thử độ mạnh đặc trưng, lật ảnh, cắt giữa, hai bộ trọng số CLIP và các cách kết hợp điểm. Bản được chọn dùng CLIP ViT-B/32 LAION-2B cố định. Với từng giống, lấy độ tương đồng cosine với tâm ResNet trừ trung bình 37 tâm, rồi cộng 6 lần chênh lệch giữa độ khớp CLIP của giống đó và mô tả đối chứng khớp nhất. Lấy điểm lớn nhất trong 37 kết quả. Đây là điểm so sánh, không phải xác suất. Danh sách gồm [37 mô tả giống quen và 175 mô tả đối chứng](../petlens/clip_labels.txt), có thể bao gồm tên giống lạ xuất hiện trong ảnh đánh giá. Thử nghiệm đo khả năng từ chối giống ngoài 37 lớp, không chứng minh CLIP chưa từng biết các giống này.

Ngưỡng phụ thuộc loài **dự đoán** từ giống đứng đầu của ResNet. Trên `gate_calibration`, xét các điểm cắt giữa hai giá trị khác nhau, ưu tiên cặp đạt đồng thời hai mục tiêu rồi tối đa hóa tỷ lệ thấp hơn. Điểm bằng ngưỡng được nhận. Khóa ngưỡng mèo 0,487706 và chó 0,350598 trước khi chấm test. Các cấu hình đã được so sánh trên tập hiệu chỉnh nên kết quả ở đó có thể lạc quan.

| Phép đo | Nhận giống quen ≥ 90% | Từ chối giống lạ > 90% |
| --- | ---: | ---: |
| T4 trên hiệu chỉnh | 163/213 (76,53%) | 79/87 (90,80%) |
| T4 + CLIP trên hiệu chỉnh | 194/213 (91,08%) | 79/87 (90,80%) |
| T4 trên test | 878/1.132 (77,56%) | 91/95 (95,79%) |
| T4 + CLIP trên test | **1.000/1.132 (88,34%)** | **84/95 (88,42%)** |

![Tỷ lệ nhận ảnh quen và từ chối giống lạ theo loài](figures/23_gate_clip.png)

*Hình 5.5. [Kết quả theo loài thật](../runs/gate_clip_36f643/comparison.csv) trên cùng tập test đã dùng cho T4. Đường đứt đánh dấu 90%.*

**Nhận xét.** Nhóm chó đạt 709/761 ảnh quen và 63/66 ảnh lạ. Nhóm mèo chỉ đạt 291/371 và 21/29. Trong 11 ảnh giống lạ lọt qua có 8 ảnh mèo. Theo nguồn, bộ lọc nhận 978/1.099 ảnh quen Oxford và 22/33 ảnh quen Wikimedia. Tập hiệu chỉnh chỉ có ảnh quen Oxford, nên cần đo thêm trên nhiều nguồn. Với ảnh lai, từ chối 6/9. Với ảnh ngoài chó mèo, từ chối 13/13. Hai nhóm này không tính vào 95 ảnh giống lạ.

Trên Oxford, số câu trả lời đúng tăng từ 849 lên 949 trong 1.099 ảnh, đạt 86,35%. Độ chính xác trong số câu trả lời giảm từ 98,72% xuống 949/978 (97,03%). Cả 1.249 dự đoán giống trước lọc đều khớp bản T4.

**Quyết định.** Giữ riêng [bản thử nghiệm](../runs/gate_clip_36f643/). Còn thiếu 19 ảnh quen được nhận và 2 ảnh giống lạ bị từ chối để đạt 1.019/1.132 và 86/95. Test này đã có kết quả T4 trước đó. Không chọn lại ngưỡng theo lỗi test. Vòng tiếp theo cần thêm ảnh mèo quen và lạ từ cùng nguồn, tách cá thể và giống lạ giữa huấn luyện, hiệu chỉnh và một tập kiểm tra mới. Nên đánh giá riêng mức nhầm giữa các giống mèo có ngoại hình gần nhau trước khi thay bộ lọc.

### 5.9. Học bộ lọc riêng cho mèo có giữ được kết quả của chó?

**Quan sát dữ liệu.** Bản T4 + CLIP ở mục 5.8 nhận 284/355 ảnh mèo quen Oxford và 7/16 ảnh mèo quen Wikimedia. Trong khi đó, cả 29 ảnh mèo lạ đều đến từ Wikimedia. Nếu mô hình dựa vào dấu hiệu nguồn ảnh, tỷ lệ từ chối giống lạ có thể cao ngay cả khi nó chưa phân biệt tốt các giống. Do đó, cần bổ sung cả mèo quen lẫn mèo lạ cùng nguồn và báo cáo theo từng nguồn.

Từ 135 ảnh trong các danh mục Wikimedia Commons, rà soát bằng mắt và loại 50 ảnh, bao gồm ảnh tài liệu, hình vẽ, ảnh chỉ có bộ phận cơ thể, ảnh khó xác định nhãn và ảnh lặp. Loại tiếp 2 ảnh gần trùng bằng mã băm cảm nhận. Đối chiếu mã SHA-256 với danh mục gốc và kiểm tra độ tương tự CLIP với các ảnh đã trích đặc trưng. Giữ [83 ảnh kèm nguồn, tác giả, giấy phép và mã tệp](../runs/gate_cat_36f643/extra.csv). Nhãn theo danh mục chưa được chuyên gia xác minh. Không thể loại trừ hoàn toàn ảnh cùng cá thể.

| Vai trò của ảnh mèo | Quen | Lạ |
| --- | ---: | ---: |
| Học từ `gate_fit` ban đầu | 60 | 22 |
| Bổ sung từ `val_model` Oxford | 285 | 0 |
| Bổ sung mới từ Wikimedia | 37 | 46 |
| **Tổng học bộ lọc** | **382** | **68** |
| Hiệu chỉnh riêng | 69 | 20 |
| Test cũ, giữ nguyên | 371 | 29 |

285 ảnh Oxford đã tham gia chọn ResNet. Từ bước này chúng là dữ liệu học của bộ lọc mèo, không dùng làm bằng chứng đánh giá độc lập. Phép chia 70/15/15 và trọng số ResNet gốc giữ nguyên. Các giống lạ bổ sung được tách khỏi những giống lạ của hiệu chỉnh và test.

**Cách học.** Chỉ dùng nhánh mới khi giống đứng đầu của ResNet và mô tả khớp nhất của CLIP cùng chỉ ra mèo. Logistic Regression nhận điểm bộ lọc cũ, chênh lệch độ khớp giữa 12 mô tả mèo quen và 43 mô tả đối chứng của [SigLIP2 Base](https://huggingface.co/google/siglip2-base-patch16-224), cùng vector ảnh CLIP và SigLIP2. Hai điểm được chuẩn hóa theo phần học. Vector ghép được trừ trung bình, chuẩn hóa L2 và nhân 0,5. Tăng trọng số ảnh quen Wikimedia theo căn bậc hai tỷ lệ số ảnh quen Oxford trên Wikimedia, rồi cân bằng tổng trọng số hai nhãn. Các bộ trích đặc trưng đều được giữ cố định.

Đã thử các cách kết hợp điểm và vector, kiểm tra chéo theo giống trên phần học và chọn ngưỡng trên tập hiệu chỉnh. Với C = 5, ngưỡng 0,815826 trên điểm quyết định Logistic nhận 66/69 ảnh quen và từ chối 19/20 ảnh lạ. Ngưỡng được khóa trước khi chấm phiên bản này. Test đã được dùng để đánh giá các phiên bản trước nên chưa phải lần kiểm chứng độc lập mới.

![So sánh trước và sau khi học bộ lọc mèo theo loài và nguồn](figures/24_gate_cat.png)

*Hình 5.6. [Số đếm theo loài thật](../runs/gate_cat_36f643/comparison.csv) trên cùng 1.249 ảnh. Hai mục tiêu chính không tính 9 ảnh lai và 13 ảnh ngoài chó mèo.*

| Nhóm | Nhận quen trước → sau | Từ chối lạ trước → sau |
| --- | ---: | ---: |
| Toàn bộ | 1.000 → **1.042/1.132 (92,05%)** | 84 → **92/95 (96,84%)** |
| Chó | 709 → 709/761 (93,17%) | 63 → 63/66 (95,45%) |
| Mèo | 291 → 333/371 (89,76%) | 21 → 29/29 (100%) |

**Nhận xét và quyết định.** Toàn bộ tập test đạt hai mục tiêu. Riêng mèo cần nhận thêm một ảnh quen để đạt 334/371. Mức tăng ròng 42 ảnh quen gồm tăng 45 ảnh Oxford và giảm 3 ảnh Wikimedia. Tỷ lệ nhận mèo quen Oxford là 329/355 (92,68%), còn Wikimedia chỉ 4/16 (25%). Việc từ chối đúng 29/29 ảnh lạ có thể chịu ảnh hưởng của nguồn dữ liệu. Giữ riêng mô hình và ngưỡng, ưu tiên kiểm tra với nhiều ảnh quen và lạ chụp trong điều kiện tương đồng trước khi thay bản demo.

### 5.10. Giảm lệch nguồn bằng thuật toán trong 14 buổi học

**Câu hỏi.** Mục 5.9 chỉ nhận 4/16 ảnh mèo quen Wikimedia. Liệu giảm số đặc trưng và tăng trọng số ảnh quen Wikimedia có giúp nhận thêm ảnh từ nguồn này mà vẫn đạt cả hai mục tiêu chung?

**Thiết kế.** Giữ cố định ResNet, CLIP, SigLIP2, Softmax phân loại giống và quy tắc chuyển nhánh. Chỉ học lại bộ lọc nhị phân của mèo. Các phương pháp được đối chiếu với bài học gồm PCA (buổi 3), Logistic (buổi 7), Softmax dùng để tính độ chênh xác suất (buổi 8), Bernoulli Naive Bayes (buổi 9) và cây quyết định Gini (buổi 12). PCA là bước giảm chiều trước Logistic. Với Naive Bayes, nhị phân hóa hai điểm theo trung bình của lượt học.

Trong 450 ảnh học có 345 ảnh quen Oxford, 37 ảnh quen Wikimedia và 68 ảnh lạ Wikimedia. Chia 5 lượt theo giống, mỗi ảnh được dự đoán một lần khi toàn bộ giống đó nằm ngoài lượt học. Quy tắc này áp dụng cho bộ lọc, còn ResNet đã học các giống quen từ trước. Mỗi lượt tự ước lượng trung bình, độ lệch chuẩn, PCA nếu có và trọng số mẫu. Với các ứng viên mới, hai nhóm quen đóng góp mỗi nhóm 25% tổng trọng số, nhóm lạ đóng góp 50%. Nguồn ảnh không đi vào hàm dự đoán.

Ngưỡng được chọn từ dự đoán ngoài mẫu gộp của 5 lượt. Ưu tiên đạt đồng thời hai mục tiêu cho mèo, sau đó tối đa hóa tỷ lệ thấp hơn giữa nhận quen và từ chối lạ. Các tỷ lệ này phục vụ chọn mô hình và có thể lạc quan vì ngưỡng được chọn trên cùng các dự đoán. [Bảng đầy đủ](../runs/gate_course_36f643/cross_validation.csv) có thêm phương án thử độ chênh Softmax và độ gần với tâm giống do văn bản gợi ý.

| Kiểm tra chéo trên phần học | Nhận quen /382 | Trong đó Wikimedia /37 | Từ chối lạ /68 |
| --- | ---: | ---: | ---: |
| Cấu hình mục 5.9, giữ ngưỡng cũ | 316 | 16 | 60 |
| Cấu hình mục 5.9, chọn ngưỡng cùng cách | 327 | 21 | 59 |
| Logistic hai điểm | 317 | **31** | 56 |
| Cây quyết định, độ sâu tối đa 3 | 291 | 25 | 53 |
| Bernoulli Naive Bayes | 301 | 26 | 57 |
| Logistic và PCA 64 chiều | 328 | 23 | 57 |
| Logistic dùng cả vector ảnh, C = 1 | 330 | 29 | 56 |
| Logistic dùng cả vector ảnh, C = 5 | 334 | 24 | 57 |

**Lựa chọn.** Không phương án nào đạt đồng thời 90% nhận quen và trên 90% từ chối lạ cho riêng mèo trong kiểm tra chéo. Chọn Logistic hai điểm để kiểm tra khả năng cải thiện nhóm yếu nhất. Mô hình dùng điểm T4 + CLIP và chênh lệch SigLIP2 giữa mô tả quen và đối chứng. Hai điểm được chuẩn hóa. Với ngưỡng xác suất 0,514527 đã khóa, [tập hiệu chỉnh](../runs/gate_course_36f643/gate_calibration.csv) nhận 60/69 ảnh mèo quen và từ chối 17/20 ảnh mèo lạ. Sau khi cộng nhánh chó cố định, kết quả là 195/213 và 79/87. Chỉ ứng viên này được chấm trên test cũ.

![So sánh hai bộ lọc theo nguồn và mục tiêu chung](figures/25_course_gate.png)

*Hình 5.7. [Đối chiếu từng ảnh](../runs/gate_course_36f643/test.csv) trên cùng tập test. Hai hàng cuối so sánh theo toàn bộ ảnh giống quen và giống lạ.*

**Nhận xét.** So với mục 5.9, số ảnh mèo quen Wikimedia được nhận tăng từ 4 lên 10 trên 16. Số ảnh mèo quen Oxford được nhận giảm từ 329 xuống 297 trên 355. Có 8/29 ảnh mèo lạ lọt qua. Cả 836 ảnh chó giữ nguyên điểm và quyết định. Tỷ lệ chung còn **1.016/1.132 (89,75%)** nhận quen và **84/95 (88,42%)** từ chối lạ. So sánh này thay đổi cả trọng số, số đặc trưng, hệ số C và cách chọn ngưỡng nên chưa thể quy kết kết quả cho riêng một yếu tố.

Trong 43 ảnh mèo Wikimedia thực sự đi qua nhánh mèo (15 quen, 28 lạ), [ROC AUC](../runs/gate_course_36f643/wiki_auc.csv) tăng từ 0,795 lên 0,843. Chênh lệch ước tính là +0,048, khoảng phân vị 95% từ +0,007 đến +0,131 khi lấy mẫu lại 10.000 lần theo giống trong từng nhóm, dùng chung mẫu cho hai bộ lọc. Mỗi nhóm chỉ có 6 giống. Đây là kết quả thăm dò trên test đã dùng trước đó.

**Quyết định.** Giữ mô hình mục 5.9 làm mốc. Lưu ứng viên riêng để tái lập thí nghiệm. Trước lần so sánh tiếp theo, cần tập độc lập có ảnh mèo quen và lạ từ cùng nguồn, đặc biệt là các giống dễ nhầm. Không điều chỉnh ngưỡng dựa trên các lỗi test vừa thấy.

### 5.11. Bộ lọc có giữ được kết quả trên ảnh mới?

**Quan sát dữ liệu học.** Có 345 ảnh mèo quen Oxford, 37 ảnh quen Wikimedia và 68 ảnh lạ Wikimedia. Tất cả ảnh lạ đều đến từ một nguồn. Mô hình có thể dùng dấu hiệu của nguồn ảnh để phân biệt hai nhóm. Vì vậy cần kiểm tra theo từng nguồn và kiểm tra thêm ảnh quen lẫn ảnh lạ từ cùng nguồn.

![Số ảnh học theo nguồn](figures/26_cat_sources.png)

*Hình 5.8. Phân bố nguồn dữ liệu học của nhánh lọc mèo (345 ảnh Oxford quen, 37 ảnh Wikimedia quen và 68 ảnh Wikimedia lạ).*

**Đọc biểu đồ.** Tỷ lệ nhận mèo quen Oxford tăng từ 284/355 (80%) lên 329/355 (92,68%). Wikimedia giảm từ 7/16 (43,75%) xuống 4/16 (25%). Cộng hai nguồn cho 333/371, còn thiếu một ảnh để đạt ít nhất 90% trên nhóm mèo quen. Nhánh mèo từ chối 29/29 ảnh lạ trên test này. Chỉ số nhận quen đo việc mở cổng, chưa bảo đảm dự đoán giống đúng.

![Tỷ lệ nhận ảnh mèo quen theo nguồn](figures/27_cat_release.png)

*Hình 5.9. Tỷ lệ nhận ảnh mèo quen tách theo nguồn Oxford và Wikimedia trên tập test.*

**Cách kiểm tra.** Giữ nguyên bộ lọc mục 5.9. [Danh sách 23 ảnh mới](../runs/gate_external_36f643/manifest.csv) lưu nguồn, giấy phép, tác giả và SHA-256. Đã loại ảnh trùng và rà soát ảnh gần trùng. Ảnh này nằm ngoài tập học, hiệu chỉnh và test 1.249 ảnh. Đây vẫn là Wikimedia, nhãn theo danh mục và chưa được chuyên gia kiểm chứng.

| Nhóm | Quyết định đúng theo phạm vi | Theo giống |
|---|---:|---|
| Quen | Nhận 2/9 (22,22%) | Persian 1/4, Ragdoll 1/3, Sphynx 0/2 |
| Lạ | Từ chối 11/14 (78,57%) | Chausie 4/5, Don Sphynx 2/4, German Rex 2/2, Lykoi 3/3 |

**Quyết định.** [Đối chiếu từng ảnh](../runs/gate_external_36f643/predictions.csv) cho thấy bộ lọc chưa đạt hai mục tiêu trên mẫu mới. Mỗi ảnh quen tương ứng 11,11 điểm phần trăm nên chưa thể suy rộng. Giữ nguyên ngưỡng, ưu tiên bổ sung ảnh quen ngoài Oxford và xác minh nhãn các giống gần nhau. Đánh giá lần sau cần một tập mới chưa dùng để chọn mô hình.

### 5.12. Hai vòng bổ sung ảnh mèo ngoài Oxford

**Dữ liệu.** Sau khi lọc, có 646 ảnh mới ngoài Oxford. Vòng 1 thêm 208 ảnh vào 450 ảnh phát triển và giữ riêng 188 ảnh. Vòng 2 giữ các ảnh học vòng 1, bổ sung 114 ảnh học và giữ riêng 136 ảnh khác. Không chuyển ảnh kiểm tra vòng trước sang tập học. Bộ 23 ảnh ở mục 5.11 vẫn đứng riêng.

Nguồn gồm [bộ 15 giống của mus4towa](https://huggingface.co/datasets/mus4towa/cat_breeds_dataset/tree/d0a7fb8cc9a14e8f43ae6ee34861ce4666ac6343) và Wikimedia Commons. Chia theo các đoạn tệp khác nhau trong từng thư mục giống, đối chiếu SHA-256, kiểm tra gần trùng bằng hàm băm cảm nhận và đặc trưng CLIP, rà ảnh ghép hoặc nhiều thú cưng. Danh sách [vòng 1](../runs/gate_external_v2/manifest.csv) và [vòng 2](../runs/gate_external_v3/manifest.csv) lưu nguồn và vai trò của từng ảnh. Nhãn theo thư mục chưa qua chuyên gia. Một số ảnh có dấu bản quyền. Không có mã cá thể để loại trừ hoàn toàn việc cùng một con mèo xuất hiện ở hai tập.

**Mô hình.** Dùng lại ResNet-50, CLIP và SigLIP2 của bản tích hợp. Thuật toán học mới duy nhất là hồi quy Logistic. Giữ nguyên quy tắc chuyển nhánh, ngưỡng chó, các đầu giống và ngoại hình. Chọn C và ngưỡng từ dự đoán ngoài mẫu qua 5 lượt, sau đó khóa trọng số rồi mới chấm. Ảnh không qua nhánh mèo vẫn nằm trong mẫu số.

- [Vòng 1](../runs/gate_external_v2/cross_validation.csv) tách theo giống. Cấu hình chọn C = 0.1, dùng độ chênh giữa mô tả giống quen và lạ cùng điểm CLIP ban đầu. Trong 60 ảnh giống lạ chưa dùng để học bộ lọc vòng 1, loại được 51 ảnh.
- [Vòng 2](../runs/gate_external_v3/cross_validation.csv) tách theo nhóm ảnh, phân tầng theo nguồn và phạm vi. Logistic có thêm lựa chọn dùng vector ảnh. Cấu hình chọn C = 1, hệ số nhân vector ảnh = 2. Cả năm giống ngoài 37 lớp đều có ví dụ âm khi học. Kết quả đo khả năng nhận ảnh mới của các giống này. Chưa thể suy ra hiệu quả trên giống hoàn toàn chưa gặp.

| Ảnh chấm và mô hình | Nhận ảnh quen | Loại ảnh giống lạ |
|---|---:|---:|
| Vòng 1 · Mốc tích hợp | 81/96 (84,38%) | 68/92 (73,91%) |
| Vòng 1 · Logistic mới | 81/96 (84,38%) | 75/92 (81,52%) |
| Vòng 2 · Mốc tích hợp | 55/70 (78,57%) | 55/66 (83,33%) |
| Vòng 2 · Logistic mới | 63/70 (90,00%) | 65/66 (98,48%) |
| 23 ảnh cũ · Logistic vòng 2 | 5/9 (55,56%) | 10/14 (71,43%) |
| 1.249 ảnh cũ · Logistic vòng 2 | 1062/1132 (93,82%) | 89/95 (93,68%) |

![Đối chiếu hai mô hình trên cùng ảnh trong từng vòng](figures/28_external_cats.png)

*Hình 5.10. Đối chiếu mốc tích hợp 5.9 và Logistic mới trên tập kiểm tra ngoài Oxford ở vòng 1 (n = 188) và vòng 2 (n = 136).*

**Cách đọc.** So hai cột trong từng nhóm của cùng một vòng. Hai vòng có tập kiểm tra khác nhau. Đường gạch ở 90% là mốc tối thiểu nhận ảnh quen. Tỷ lệ loại ảnh giống lạ phải vượt đường này. Trên 836 ảnh chó, điểm và quyết định giống bản tích hợp ở cả hai vòng. [Chi tiết vòng 1](../runs/gate_external_v2/summary.csv) · [Chi tiết vòng 2](../runs/gate_external_v3/summary.csv).

**Nhận xét.** Trên 136 ảnh vòng 2, cấu hình mới nhận thêm 8 ảnh quen và loại thêm 10 ảnh lạ so với bản tích hợp. Trong 7 ảnh quen bị loại, 3 ảnh là Maine Coon. Một ảnh Siberian lọt qua. Tỷ lệ nhận quen vừa đủ 90%, chỉ cần loại nhầm thêm một ảnh là hụt mục tiêu.

**Kiểm tra độ ổn định.** Chấm lại cùng mô hình vòng 2 trên 188 ảnh vòng 1 cho kết quả 82/96 quen và 81/92 lạ. [Gộp 324 ảnh](../runs/gate_external_v3/combined.csv), nhận quen từ 136/166 (81,93%) lên **145/166 (87,35%)**, loại giống lạ từ 123/158 (77,85%) lên **146/158 (92,41%)**. Đây là phép tổng hợp sau hai vòng, không phải một lần kiểm định mù. Tập 23 ảnh Wikimedia trước đó có 5/9 ảnh quen được nhận và 10/14 ảnh lạ bị loại. Trên 400 ảnh mèo thuộc test cũ, nhận 353/371 ảnh quen nhưng chỉ loại 26/29 ảnh lạ, giảm ba ảnh so với mục 5.9.

**Đối chiếu cấu hình.** Trên Colab T4 (scikit-learn 1.6.1), kiểm tra chéo 5 lượt chọn `C = 0,1`, `image_scale = 6,0` ở cả lượt gốc `c91e31` và lượt CSV. Ngưỡng lần lượt là `0,235856` và `0,235857` khi làm tròn sáu chữ số. Máy CPU Windows (scikit-learn 1.9.0) chọn `C = 1,0`, `image_scale = 2,0`. Trên 324 ảnh ngoài Oxford, T4 đạt **144/166 (86,75%)** nhận quen và **147/158 (93,04%)** loại lạ (so với bản CPU cục bộ 87,35% / 92,41%), trên đợt 2 (136 ảnh) đạt **62/70 (88,57%)** / **65/66 (98,48%)**, và trên test 1.249 đạt **1.060/1.132 (93,64%)** / **89/95 (93,68%)**. Số ảnh chó đổi quyết định vẫn là **0/836**. Chỉ số nhận quen đo việc mở cổng, không đo độ chính xác tên giống.

![So sánh bản tích hợp 5.9 và V3 trên lượt tái lập Colab T4 c91e31](figures/28b_v3_external.png)

*Hình 5.11. [Bảng đối chiếu V3 vs V5.9](../runs/gpu_v3_20261231_171536_c91e31/results/v3_vs_v59_summary.csv) trên cùng lượt tái lập Colab T4 `c91e31`.*

### 5.13. Đánh giá trên giống mèo hoàn toàn chưa gặp

**Vấn đề cần kiểm chứng.** Cả 5 giống mèo lạ trong 66 ảnh `external_audit` vòng 2 (`Exotic Shorthair`, `Munchkin`, `Scottish Fold`, `Siberian`, `Turkish Angora`) đều đã có ảnh âm khi học V3. Do đó, con số 98,48% ở mục 5.12 chưa đủ để khẳng định khả năng tổng quát hóa lên **giống mèo hoàn toàn chưa gặp**. Thí nghiệm tách hai góc nhìn độc lập trên lượt `c91e31`: (a) **Leave-Breeds-Out CV** (`GroupKFold(5)` theo tên giống đã chuẩn hóa, loại bỏ hậu tố `cats`/`(cat)`/số nhiều) so với `StratifiedGroupKFold` theo nhóm ảnh; và (b) tách toàn bộ ảnh mèo lạ held-out (`n = 201`) thành **3 tầng độ lạ** theo cả tập học V3 lẫn danh sách văn bản `clip_labels.txt`.

| Phép chia kiểm tra chéo (772 ảnh phát triển V3) | Mô hình | OOF Nhận quen ngoài Oxford | OOF Loại lạ ngoài Oxford | ROC AUC ngoài Oxford |
| --- | --- | ---: | ---: | ---: |
| Cố định (không học cat gate) | `T4 + CLIP` | 73,08% | 80,83% | 0,8269 |
| `StratifiedGroupKFold` (nhóm ảnh) | V2 (`margin`, C=0,1) | 83,33% | 82,90% | 0,9072 |
| `StratifiedGroupKFold` (nhóm ảnh) | **V3 (`margin+visual`)** | **89,32%** | **90,67%** | **0,9531** |
| `StratifiedGroupKFold` (nhóm ảnh) | Chỉ vector ảnh | 82,91% | 82,38% | 0,9014 |
| **Leave-Breeds-Out** (100% giống lạ) | **V2 (`margin`, C=0,1)** | **79,91%** | **79,27%** | **0,8667** |
| **Leave-Breeds-Out** (100% giống lạ) | V3 (`margin+visual`) | 71,79% | 68,39% | 0,7379 |
| **Leave-Breeds-Out** (100% giống lạ) | Chỉ vector ảnh | 45,30% | 45,60% | 0,4111 |

| Tầng độ lạ held-out ([strata_summary.csv](../runs/gpu_v3_20261231_171536_c91e31/results/experiments_v3/unseen_breeds/strata_summary.csv)) | n (số giống) | T4 Base | T4 + CLIP | V5.9 | V2 | **V3 (`c91e31`)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **T1 · Đã có mẫu học ở V3** | 160 (5) | 75,00% | 79,37% | 79,37% | 85,62% | **93,75%** (150/160) |
| **T2 · Chưa học V3, CÓ tên trong `clip_labels.txt`** | 25 (5) | 80,00% | 52,00% | 96,00% | 68,00% | **80,00%** (20/25) |
| **T3 · Chưa học V3, KHÔNG CÓ trong `clip_labels.txt` (zero-shot)** | 16 (5) | 75,00% | 75,00% | 75,00% | 75,00% | **81,25%** (13/16) |
| **Gộp T2 + T3 (giống hoàn toàn chưa gặp)** | **41 (10)** | 78,05% | 60,98% | 87,80% | 70,73% | **80,49%** (33/41) |
| *Ghi chú riêng: `gate_calibration` chưa gặp (không phải test mù)* | *17 (3)* | *70,59%* | *82,35%* | *94,12%* | *82,35%* | *70,59%* (12/17) |

![Khả năng từ chối theo 3 tầng độ lạ và đối chiếu Leave-Breeds-Out CV](figures/29_unseen_cat_breeds.png)

*Hình 5.12. [Chi tiết từng giống](../runs/gpu_v3_20261231_171536_c91e31/results/experiments_v3/unseen_breeds/by_breed.csv). Tầng T2 gồm Balinese (2/3), Burmese (1/1), Chausie (3/5), Ocicat (5/6), Selkirk Rex (9/10). Tầng T3 gồm British Longhair (2/3), Don Sphynx (2/4), European Shorthair (4/4), German Rex (2/2), Lykoi (3/3).*

**Phát hiện quan trọng.** Vector ảnh CLIP + SigLIP2 giúp V3 từ chối rất tốt các giống đã từng thấy mẫu âm (**93,75%** ở T1, ROC AUC 0,9531 trên SGK), nhưng lại **kém tổng quát hóa hơn** điểm margin thuần ngữ nghĩa khi gặp giống hoàn toàn chưa thấy trong kiểm tra chéo (`Leave-Breeds-Out`: V3 giảm từ 90,67% xuống **68,39%**, `VisualOnly` tụt xuống 45,60%, trong khi V2 giữ **79,27%**, AUC 0,8667). Trên tập held-out zero-shot T3 (`n = 16`), V3 đạt 81,25% (cao hơn các mốc cũ 75,00%), nhưng gộp T2+T3 (`n = 41`) đạt **80,49%** — khoảng tin cậy cluster-bootstrap 95% theo 10 giống là **[68,57%, 90,63%]**, chưa đạt chắc chắn mục tiêu >90% cho giống mèo hoàn toàn chưa gặp. Do đó **chưa thể tuyên bố** mô hình giải quyết triệt để OOD với giống mèo mới hoàn toàn.

### 5.14. Thí nghiệm loại bỏ từng thành phần mô hình (Ablation Study)

#### a) Ablation kiến trúc và yếu tố đơn lẻ cho Rejection Gate

Thực hiện cả ablation lũy tiến (`A0 → A5`) lẫn loại bỏ đúng **1 yếu tố** trên cùng 772 ảnh phát triển V3, cùng 5 fold `StratifiedGroupKFold` và cùng quy tắc chọn ngưỡng OOF (khắc phục giới hạn ở mục 5.10 khi so nhiều bộ phân loại trên cùng ma trận đặc trưng và cùng trọng số mẫu).

| Biến thể ([gate_ablation.csv](../runs/gpu_v3_20261231_171536_c91e31/results/experiments_v3/ablation/gate_ablation.csv)) | Test 1.249 quen | Test 1.249 lạ | 324 ngoài quen | 324 ngoài lạ | 41 chưa gặp lạ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A0` · Max-Softmax (Hendrycks & Gimpel) | 69,61% | 97,89% | 48,80% | 81,01% | 82,93% (34/41) |
| `A1` · ResNet 2-tín hiệu Logistic | 77,56% | 95,79% | 60,84% | 74,05% | 78,05% (32/41) |
| `A2` · ResNet + CLIP text-margin | 88,34% | 88,42% | 78,92% | 78,48% | 60,98% (25/41) |
| `A3` · + Nhánh mèo SigLIP2 (chỉ margin) | 90,02% | 91,58% | 83,13% | 87,97% | 75,61% (31/41) |
| `A4` · + Nhánh mèo (chỉ vector ảnh) | 94,17% | 93,68% | 85,54% | 82,28% | 68,29% (28/41) |
| **`A5` · Full V3 (`c91e31` xuất xưởng)** | **93,64%** | **93,68%** | **86,75%** | **93,04%** | **80,49%** (33/41) |

| Loại bỏ đúng 1 yếu tố ([single_factor_ablation.csv](../runs/gpu_v3_20261231_171536_c91e31/results/experiments_v3/ablation/single_factor_ablation.csv)) | OOF ngoài quen / lạ | 324 ngoài quen | 324 ngoài lạ | 41 chưa gặp lạ |
| --- | ---: | ---: | ---: | ---: |
| **V3 đầy đủ (Logistic, C=1, scale=2)** | **89,32% / 90,67%** | **86,14%** | **93,04%** | **80,49%** (33/41) |
| − Bỏ CLIP trong nhánh mèo | 90,60% / 88,60% | 83,73% | 91,14% | 80,49% (33/41) |
| − Bỏ SigLIP2 trong nhánh mèo | 83,76% / 83,94% | 84,94% | 87,34% | **63,41%** (26/41) |
| − Bỏ vector ảnh (`image_scale = 0`) | 82,48% / 82,90% | 83,13% | 87,97% | 75,61% (31/41) |
| − Bỏ đặc trưng margin (chỉ vector ảnh) | 82,91% / 82,38% | 85,54% | 82,28% | 68,29% (28/41) |
| − Bỏ trọng số nguồn (cân bằng đều) | 89,32% / 89,64% | 84,94% | 90,51% | 80,49% (33/41) |
| Thay bộ phân loại: `PCA-64 + Logistic` | 88,46% / 88,08% | 84,94% | 91,14% | 80,49% (33/41) |
| Thay bộ phân loại: `DecisionTree (d=5)` | 78,63% / 75,65% | 78,31% | 86,08% | 78,05% (32/41) |
| Thay bộ phân loại: `BernoulliNB` | 76,07% / 75,13% | 67,47% | 97,47% | **41,46%** (17/41) |

![Ablation lũy tiến và loại bỏ từng yếu tố cho Rejection Gate](figures/30_ablation_gate.png)

*Hình 5.13. Mỗi thành phần đều đóng góp rõ ràng: bỏ **SigLIP2** làm tỷ lệ loại 41 giống mèo chưa gặp giảm **17,08 điểm %** (80,49% → 63,41%); bỏ **margin** làm loại lạ trên 324 ảnh giảm **10,76 điểm %** và trên 41 giống chưa gặp giảm **12,20 điểm %**; bỏ **trọng số nguồn** làm 324 ảnh ngoài mất cả nhận quen lẫn loại lạ. Trên cùng ma trận đặc trưng và trọng số mẫu, **Logistic Regression** vượt trội so với `DecisionTree` và `BernoulliNB`, đồng thời nhỉnh hơn `PCA-64 + Logistic`.*

#### b) Ablation phân loại 37 giống và 3 đặc điểm ngoại hình

| Thí nghiệm ([breed_trait_ablation.csv](../runs/gpu_v3_20261231_171536_c91e31/results/experiments_v3/ablation/breed_trait_ablation.csv)) | Biến thể | Val log-loss | Val Top-1 | Oxford Test Top-1 | Test Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Encoder (C=10, L2) | **ResNet-50 tinh chỉnh (T4 epoch 4)** | **0,18222** | **94,24%** | **95,36%** | **95,37%** |
| Encoder (C=10, L2) | ResNet-50 đóng băng `IMAGENET1K_V2` | 0,23169 | 92,89% | 93,90% | 93,87% |
| Chuẩn hóa (T4, C=10) | **Chuẩn hóa $L_2$** | **0,18222** | **94,24%** | **95,36%** | **95,37%** |
| Chuẩn hóa (T4, C=10) | GAP thô (không chuẩn hóa $L_2$) | 0,30545 | 94,24% | 94,72% | 94,75% |
| Lưới siêu tham số `C` | `C = 0,1` / `1` / **`10`** / `100` / `1000` | 0,894 / 0,279 / **0,182** / 0,191 / 0,252 | 93,00 / 94,13 / **94,24** / 94,47 / 94,81% | 94,45 / 94,90 / **95,36** / 94,81 / 94,27% | 94,44 / 94,92 / **95,37** / 94,80 / 94,27% |
| Ngoại hình `white_patch` | Tra giống / Frozen / T4 (0,50) / **T4 (ngưỡng 0,65)** | — | — | 87,50 / 89,29 / 91,07 / **93,88%** | 87,46 / 89,16 / 91,00 / **93,84%** |

![Ablation cho ResNet-50, chuẩn hóa L2, lưới C và 3 đặc điểm ngoại hình](figures/31_ablation_breed_traits.png)

*Hình 5.14. Tinh chỉnh ResNet-50 giúp giảm val log-loss từ 0,2317 xuống 0,1822 và tăng Test Top-1 thêm **+1,46 điểm %**. Chuẩn hóa $L_2$ giảm mạnh val log-loss (−0,1232) và tăng +0,64 điểm % Top-1. Trên lưới `C`, `C = 10` đạt đồng thời val log-loss thấp nhất và Test Top-1 cao nhất. Riêng `ear_shape` (n=53) ở bản đóng băng đạt 100% vs 98,04% ở bản tinh chỉnh (chỉ lệch 1 ảnh).*

### 5.15. Độ ổn định qua nhiều seed và khoảng tin cậy Bootstrap 95%

#### a) 3-seed tinh chỉnh ResNet-50 trên Colab T4 (`multiseed_resnet.csv`)

| Seed | Epoch chọn | Val loss ResNet | Val loss Softmax (C=10) | Val Acc Softmax | Oxford Test Top-1 | Test Macro-F1 | Thời gian |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **42** *(lượt chính `c91e31`)* | 4 | 0,219881 | 0,182222 | 94,24% | **95,36%** | **95,37%** | 156,14s |
| 123 | 3 | 0,231346 | 0,171769 | 95,49% | 95,00% | 94,94% | 197,67s |
| 2025 | 3 | 0,222620 | 0,169169 | 95,71% | 93,99% | 93,95% | 195,26s |
| **Trung bình ± độ lệch chuẩn** | — | 0,2246 ± 0,0060 | 0,1744 ± 0,0069 | 95,15% ± 0,79% | **94,78% ± 0,71%** | **94,76% ± 0,73%** | — |

*(Giá trị Test Top-1/Macro-F1 của seed 42 lấy từ [metrics.csv](../runs/gpu_v3_20261231_171536_c91e31/results/metrics.csv); hai seed 123 và 2025 từ [multiseed_resnet.csv](../runs/gpu_v3_20261231_171536_c91e31/results/multiseed_resnet.csv). Đã sửa bộ lọc tên chỉ số trong `tools/colab_multiseed.py` cho các lần chạy sau.)*

#### b) 10-seed chia fold cho V3 Cat Gate & 5-seed khởi tạo GD+L2

| Chỉ số ([v3_multiseed_summary.csv](../runs/gpu_v3_20261231_171536_c91e31/results/experiments_v3/stability/v3_multiseed_summary.csv)) | Trung bình | Độ lệch chuẩn | Nhỏ nhất | Lớn nhất |
| --- | ---: | ---: | ---: | ---: |
| Test 1.249 · Nhận quen | 93,56% | 0,35% | 92,58% | 93,82% |
| Test 1.249 · Loại lạ | 93,47% | 0,66% | 91,58% | 93,68% |
| Đợt 2 (136) · Nhận quen | 87,71% | 2,25% | 84,29% | 90,00% |
| Đợt 2 (136) · Loại lạ | **98,48%** | **0,00%** | 98,48% | 98,48% |
| Gộp 324 · Nhận quen | 85,78% | 0,86% | 84,34% | 86,75% |
| Gộp 324 · Loại lạ | 92,85% | 0,43% | 92,41% | 93,67% |
| 41 giống chưa gặp · Loại lạ | 79,51% | 1,71% | 75,61% | 80,49% |

Với tối ưu hóa Softmax C=10 qua 5 seed khởi tạo ngẫu nhiên (`42, 123, 2024, 2025, 777`, [solver_multiseed.csv](../runs/gpu_v3_20261231_171536_c91e31/results/experiments_v3/stability/solver_multiseed.csv)), GD+L2 (400 bước) đạt val log-loss ổn định ở **0,38059–0,38075** và Test accuracy **94,45%–94,54%** (so với nghiệm L-BFGS 95,36%).

#### c) Khoảng tin cậy Bootstrap 95% (5.000 lượt lấy mẫu lại, [bootstrap_ci.csv](../runs/gpu_v3_20261231_171536_c91e31/results/experiments_v3/stability/bootstrap_ci.csv))

| Chỉ số V3 (`c91e31`) | n (cụm) | Ước lượng điểm | CI 95% |
| --- | ---: | ---: | --- |
| Oxford Test Top-1 trước lọc | 1.099 | 95,36% | [94,18%, 96,54%] |
| Oxford Test Top-1 tổng thể (sau lọc) | 1.099 | 90,72% | [88,90%, 92,36%] |
| Test 1.249 · Nhận quen | 1.132 | 93,64% | [92,23%, 95,05%] |
| Test 1.249 · Loại lạ | 95 | 93,68% | [88,42%, 97,89%] |
| Đợt 2 (136) · Nhận quen / Loại lạ | 70 / 66 | 88,57% / 98,48% | [80,00%, 95,71%] / [95,45%, 100,00%] |
| Gộp 324 · Nhận quen | 166 | 86,75% | [81,33%, 91,57%] |
| Gộp 324 · Loại lạ (theo giống / 6 cụm) | 158 (6) | 93,04% | [89,39%, 95,74%] |
| 41 giống chưa gặp · Loại lạ (theo giống / 10 cụm) | 41 (10) | 80,49% | [68,57%, 90,63%] |

![Độ ổn định qua 10 seed chia fold và khoảng tin cậy Bootstrap 95%](figures/32_stability_multiseed.png)

*Hình 5.15. Kết quả V3 rất ổn định giữa các seed trên test chính và tập loại lạ (`std` 0,00%–0,86%). Riêng tỷ lệ nhận quen ở đợt 2 (`n = 70`) dao động 2,25% và khoảng tin cậy rộng [80,00%, 95,71%] do cỡ mẫu nhỏ.*

### 5.16. Kiểm chứng 407 nhãn ngoại hình và đánh giá sau duyệt

Vì 407 nhãn trong `data/appearance/attributes.csv` hiện do trợ lý AI gán, đồ án triển khai quy trình kiểm chứng 2 bước: (1) **tiền sàng lọc tự động** bằng đồng thuận CLIP + SigLIP2 zero-shot, bộ phân loại Logistic V3 và đối chiếu đa số theo giống ([auto_audit_summary.csv](../runs/attribute_audit/auto_audit_summary.csv), [triage.csv](../runs/attribute_audit/triage.csv)); và (2) **công cụ web duyệt mù** (`python tools/review_attributes.py`, `http://127.0.0.1:5055`) ẩn nhãn AI mặc định để tránh thiên lệch neo giữ, tự động tính hệ số **Cohen's κ** (3 lớp & 2 lớp rõ) kèm CI 95% bootstrap.

| Đặc điểm | Tổng | Rõ (AI) | `unclear` (AI) | Lệch Logistic | Lệch đồng thuận VLM | Đồng thuận VLM trên ảnh rõ | Lệch đa số giống | Ảnh thuộc giống có 2 nhãn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ear_shape` | 407 | 364 | 43 | 3 | 58 | 76,23% (244 ảnh) | 8 | 66 |
| `coat_length` | 407 | 363 | 44 | 1 | 22 | 92,81% (306 ảnh) | 9 | 66 |
| `white_patch` | 407 | 346 | 61 | 23 | 62 | 72,81% (228 ảnh) | 46 | 253 |

**Kết quả sau duyệt.** Người duyệt đã chấm đủ 1.221 giá trị của 407 ảnh khác nhau (285 train, 61 validation và 61 test). Trong đó, 399 ảnh được duyệt mù và 8 ảnh đã mở gợi ý (6 train, 1 validation, 1 test). So với nhãn AI, 210 ảnh có ít nhất một khác biệt, kể cả trường hợp một trong hai bên chọn `unclear`. Đây là mức bất đồng giữa hai nguồn nhãn, không thể coi tất cả là lỗi AI.

| Đặc điểm | Đồng thuận trên 399 ảnh mù | Cohen’s κ ba lớp (CI 95%) | Đồng thuận khi cả hai cùng chọn nhãn rõ |
| --- | ---: | ---: | ---: |
| Dáng tai | 87,22% | 0,7690 [0,715–0,822] | 98,01% (n = 352) |
| Độ dài lông | 85,21% | 0,7327 [0,673–0,788] | 95,51% (n = 356) |
| Mảng lông trắng | 63,66% | 0,3805 [0,309–0,449] | 75,45% (n = 334) |

[Báo cáo đầy đủ](../runs/attribute_audit/human_audit_report.md) tách lượt mù khỏi tổng thể. Trên 334 ảnh mù mà hai bên cùng chọn nhãn rõ cho mảng trắng, 69 ảnh được AI gán “không” và người gán “có”, 13 ảnh ngược lại. Cần thống nhất tiêu chí nhận diện mảng trắng và kiểm tra thêm với người thứ hai.

**Thử nghiệm thay nhãn huấn luyện.** Giữ nguyên đặc trưng ResNet-50 của c91e31, chuẩn hóa L2 và huấn luyện lại Logistic Regression với C = 10 cho từng nguồn nhãn. Loại nhãn khó rõ theo từng đặc điểm, nên số mẫu huấn luyện cũng thay đổi. Cả hai mô hình dự đoán nhị phân trên cùng tập test mù có nhãn người rõ, trước bộ lọc và ngưỡng cảnh báo. Các số liệu này khác chỉ số so với nhãn AI ở các mục trước.

| Đặc điểm | Train AI → người | Test mù rõ | Macro-F1 huấn luyện bằng nhãn AI → người | Số lỗi AI → người |
| --- | ---: | ---: | ---: | ---: |
| Dáng tai | 256 → 278 | 58 | 92,97% → 91,17% | 4 → 5 |
| Độ dài lông | 252 → 285 | 60 | 95,00% → 91,66% | 3 → 5 |
| Mảng lông trắng | 239 → 280 | 57 | **73,16% → 84,21%** | **15 → 8** |

[Bảng huấn luyện lại](../runs/attribute_audit/verified_retrain_comparison.csv) và [so sánh ghép cặp](../runs/attribute_audit/paired_comparison.csv) cho thấy nhánh mảng trắng sửa 11 lỗi và phát sinh 4 lỗi mới trên test. Trên 59 ảnh validation mù rõ, Macro-F1 cũng tăng từ 74,46% lên 84,87%. Khoảng bootstrap 95% cho chênh lệch Macro-F1 test là −1,61 đến +24,04 điểm phần trăm, còn chứa 0. Lấy lại mẫu 10.000 lần theo ảnh với cùng chỉ số cho cả hai mô hình, dùng NumPy `default_rng(42)` lần lượt theo thứ tự trong bảng, validation trước test cho mỗi đặc điểm. Khoảng này chỉ phản ánh bất định lấy mẫu với hai mô hình cố định. Cần thêm ảnh mới được duyệt độc lập để xác nhận mức cải thiện.

### 5.17. Kiểm tra sau huấn luyện trên mô hình đã khóa

[Bảng ba seed đã đối chiếu](../runs/review_v3/multiseed_resnet.csv) bổ sung hai ô trống của seed 42 từ kết quả gốc. Macro-F1 trung bình là 94,75537% trước khi làm tròn. Độ lệch chuẩn mẫu giữa ba seed phản ánh biến thiên huấn luyện trên cùng phép chia.

Với ảnh giống quen, tỷ lệ nhận đo số ảnh đi qua bộ lọc. Độ chính xác toàn hệ thống còn đòi hỏi giống dự đoán khớp nhãn gốc. Ảnh bị từ chối không được tính là trả đúng giống.

| Tập mèo ngoài Oxford | Ảnh quen được nhận | Đúng trên ảnh nhận | Đúng trên toàn bộ ảnh quen | Từ chối ảnh lạ |
| --- | ---: | ---: | ---: | ---: |
| Vòng 1 | 82/96 | 76/82 | 79,17% | 82/92 |
| Vòng 2 | 62/70 | 56/62 | 80,00% | 65/66 |
| Gộp 2 vòng | 144/166 | 132/144 (91,67%) | **79,52%** | 147/158 |
| Thử bổ sung, cùng nguồn | 82/100 | 76/82 (92,68%) | **76,00%** | 47/50 |

Trong [lượt bổ sung](../runs/review_v3/extra_predictions.csv), lấy 10 ảnh mỗi giống thuộc 15 giống từ khối 1 của bộ mus4towa. Trước khi gọi Flask, [mã chọn mẫu](../tools/check_extra_cats.py) duyệt theo SHA-256, loại ID trùng, nội dung trùng và ảnh có mã băm cảm nhận 63 bit cách mẫu đã dùng tối đa 8 bit. [Danh sách đã chốt](../runs/review_v3/extra_cats.csv) dùng nhãn thư mục. Mẫu cùng nguồn và có thể còn ảnh cùng cá thể. Đây là phép thử bổ sung, không đủ để suy rộng sang ảnh điện thoại độc lập. Trong 24 ảnh quen không trả đúng giống, Persian chiếm 6, British Shorthair và Siamese mỗi giống 5.

**Hiệu chuẩn Softmax.** Chọn nhiệt độ bằng cách tối thiểu hóa log loss trên 886 ảnh `val_model` với 201 giá trị cách đều trên thang log từ 0,05 đến 20. Chỉ thay điểm Softmax trước bộ lọc trong thí nghiệm ngoại tuyến. ECE là trung bình có trọng số theo số ảnh của chênh lệch tuyệt đối giữa độ chính xác và điểm trung bình trong 10 khoảng rộng 0,1. Khoảng chứa biên phải. Xem [số ảnh từng khoảng](../runs/review_v3/confidence_bins.csv).

| Oxford test, 1.099 ảnh | Log loss | ECE | Top-1 |
| --- | ---: | ---: | ---: |
| Gốc, T = 1 | 0,19212 | 1,52% | 95,36% |
| T = 0,88707 | 0,19035 | 1,62% | 95,36% |

![Điểm trung bình và tỷ lệ đúng theo khoảng trên Oxford](figures/33_reliability.png)

*Hình 5.16. Đường đứt biểu thị hiệu chuẩn lý tưởng trên 1.099 ảnh Oxford test trước bộ lọc. Một số khoảng điểm thấp có rất ít ảnh.*

Log loss giảm nhẹ trong khi ECE tăng. Cả 1.099 dự đoán đứng đầu trên CPU khớp với lượt T4. Demo V3/V3.1 giữ nguyên điểm gốc và ngưỡng từ chối. Ảnh Boxer ở thư viện minh họa một dự đoán sai dù điểm đạt 99,04%.

**Giới hạn.** Với giả định các ảnh độc lập, khoảng Wilson 95% của tỷ lệ từ chối chó lai (6/9) là 35,42–87,94%, còn ảnh không phải chó mèo (13/13) là 77,19–100%. Cần thêm dữ liệu từ nguồn mới. [Kế hoạch đánh giá độc lập](KIEM_TRA_V3.md) tách lượt kiểm tra tiếp theo khỏi các vòng đã quan sát.

<a id="v31"></a>

### 5.18. V3.1 dùng nhãn người cho mảng lông trắng

[Mã huấn luyện](../tools/train_v31.py) đối chiếu 407 mã ảnh, nhãn và trạng thái duyệt mù với biên bản gốc. Giữ phép chia theo nhóm của V3 `c91e31`. Dùng 280/285 ảnh train có nhãn rõ, gồm 6 ảnh đã mở gợi ý. Chỉ huấn luyện hồi quy logistic L2 với C = 10 trên đặc trưng ResNet-50 đã chuẩn hóa. Giữ nguyên bộ trích đặc trưng, nhận diện giống, bộ lọc, dáng tai và độ dài lông.

**Chọn ngưỡng.** Trên 59/61 ảnh validation có nhãn rõ và được duyệt mù, xét [sáu ngưỡng](../runs/v3_1/validation.csv) từ 0,55 đến 0,80. Chỉ xét ngưỡng cho phép trả lời ít nhất 80% số ảnh trước bộ lọc. Ưu tiên Macro-F1 cao, sau đó số ảnh trả lời nhiều hơn và cuối cùng ngưỡng thấp hơn. Ngưỡng **0,70** cho 49/59 câu trả lời rõ (83,05%) và Macro-F1 90,99%. [Cấu hình và mã băm](../runs/v3_1/selection.json) được ghi trước khi tính kết quả test trong lần chạy này.

**Kết quả trên cùng 57 ảnh.** Trong 61 ảnh test, giữ 57 ảnh duyệt mù có nhãn rõ, gồm 38 ảnh “Có” và 19 ảnh “Không”. [Bảng dự đoán](../runs/v3_1/predictions.csv) lưu cả 61 ảnh. [Bảng chỉ số](../runs/v3_1/metrics.csv) tách dự đoán nhị phân, quyết định đủ chắc và kết quả trên giao diện.

| Chỉ số mảng trắng | V3 | V3.1 |
| --- | ---: | ---: |
| Đúng khi buộc trả lời nhị phân trước lọc | 42/57 | 49/57 |
| Macro-F1 nhị phân trên đủ 57 ảnh | 73,16% | 84,21% |
| Số câu trả lời rõ trước lọc | 48/57 | 50/57 |
| Sau lọc, số ảnh trả lời rõ | 46/57 (80,70%) | 48/57 (84,21%) |
| Đúng / sai / chưa đủ chắc / bị từ chối | 36 / 10 / 9 / 2 | 44 / 4 / 7 / 2 |
| Đúng sau lọc trên toàn bộ 57 ảnh | **63,16%** | **77,19%** |
| Đúng sau lọc khi nhãn người là “Có” | 21/38 | 31/38 |
| Đúng sau lọc khi nhãn người là “Không” | 15/19 | 13/19 |
| Macro-F1 trên các câu trả lời rõ sau lọc | 77,88% | 90,30% |

V3.1 trả lời đúng thêm 10 ảnh có mảng trắng và giảm 2 ảnh đúng ở nhóm không có mảng trắng. Hai giá trị Macro-F1 sau lọc dùng các tập con khác nhau. Trên **42 ảnh cả hai cùng trả lời rõ**, V3 đúng 33, V3.1 đúng 40. Tập test này đã được xem trong thí nghiệm ở mục 5.16. Khoảng tin cậy cho chênh lệch Macro-F1 nhị phân còn chứa 0. Chưa thể khẳng định mức tăng trên ảnh từ nguồn mới.

**Kiểm tra vận hành.** [Chương trình đối chiếu](../tools/verify_v31.py) chạy hai tiến trình Flask với cùng dữ liệu đầu vào. [Kết quả từng tệp](../runs/v3_1/flask_check.csv) gồm ảnh test đã duyệt, các ca đối chiếu cũ, ảnh demo và [20 ảnh mèo bổ sung](../runs/v3_1/extra_cats.csv) từ khối 1 của cùng bộ mus4towa. Với 20 ảnh này, chọn hai ảnh mỗi giống, loại mã và SHA-256 trùng, loại ảnh cách ảnh cũ hoặc ảnh vừa chọn tối đa 8 bit theo mã băm cảm nhận 63 bit, kể cả lượt 150 ảnh ở mục 5.17. Trong 20 ảnh này, 15 ảnh được nhận và 5 ảnh bị từ chối. Hai bản cho kết quả mảng trắng khác nhau trên 2 ảnh. Chưa có nhãn mảng trắng của người duyệt cho 20 ảnh nên không dùng để tính độ chính xác.

Trên tổng số **131 tệp** (có cả bản gốc và bản thu nhỏ của một số ảnh), hai phiên bản cùng nhận 104 và từ chối 27. Toàn bộ trường ngoài mảng trắng và thời gian đều khớp. Dòng đối chiếu V3 trên 104 tệp được nhận khớp V3 chạy riêng. Mảng trắng thay đổi trên 33 tệp. Cả hai phiên bản trả HTTP 400 với tệp hỏng hoặc thiếu ảnh và HTTP 413 khi vượt giới hạn tải lên.

<a id="petlens37"></a>

### 5.19. Phân loại trực tiếp 37 giống và hiệu chỉnh nhiệt độ (PetLens 37)

Cấu hình mặc định **PetLens 37** ([notebook CPU](../notebooks/archive/PetLens_Training_37.ipynb), [mã huấn luyện](../tools/breed37.py)) giữ nguyên bộ trích đặc trưng ResNet-50 của `c91e31` để chạy hoàn toàn trên CPU mà không cần tải CLIP hay SigLIP2. Toàn bộ **5.130 ảnh Oxford train** (bổ sung 185 ảnh trước đó dành cho `gate_fit`) được dùng để học hồi quy Softmax mới cho bốn giá trị `C ∈ {1, 10, 100, 1.000}` với hai chế độ suy luận (ảnh gốc và trung bình hai hướng lật ngang), so với đầu phân loại V3 nguyên bản.

Trên **886 ảnh `val_model`** ([validation.csv](../runs/breed37/validation.csv)), quy tắc ưu tiên số ảnh đúng → Macro-F1 → log loss → một hướng ảnh chọn cấu hình **`Oxford, C = 1.000, flip = True`** đúng **842/886** ảnh (+1 ảnh so với `C = 100` hai hướng, +7 ảnh so với V3 một hướng). Nhiệt độ toàn cục **`T = 1,1273`** được khớp riêng trên **213 ảnh `gate_calibration`** theo log loss ([calibration.csv](../runs/breed37/calibration.csv)). Cấu hình được khóa trong [selection.json](../runs/breed37/selection.json) trước khi chấm trên cùng **1.099 ảnh Oxford test**.

| Cùng 1.099 ảnh Oxford test | Đúng | Top-1 | Top-3 | Macro-F1 | Log loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V3 gốc (`T = 1`, trước lọc) | 1.048 | 95,36% | 99,09% | 95,37% | 0,19212 | 1,52% |
| **Demo PetLens 37** (V3 trực tiếp, 1 hướng, `T = 0,8871` trên 886 val) | 1.048 | 95,36% | 99,09% | 95,37% | 0,19035 | 1,62% |
| Ứng viên trước hiệu chỉnh (`C = 1.000`, 2 hướng, `T = 1`) | 1.045 | 95,09% | 98,73% | 95,09% | 0,24345 | 2,89% |
| Ứng viên sau hiệu chỉnh (`C = 1.000`, 2 hướng, `T = 1,1273`) | 1.045 | 95,09% | 98,73% | 95,09% | 0,22407 | 2,45% |

Nguồn: [metrics.csv ứng viên](../runs/breed37/metrics.csv) và [metrics.csv demo](../runs/breed37/demo/metrics.csv). So theo từng ảnh, ứng viên sửa được 5 lỗi của V3 nhưng phát sinh 8 lỗi mới (chênh lệch ròng **−3 ảnh**, khoảng bootstrap 95% theo cặp `[-0,91, +0,36]` điểm %, chứa 0). Do chưa có bằng chứng vượt V3 và để tránh gấp đôi chi phí suy luận khi lật ảnh, bản demo mặc định giữ nguyên hệ số V3 một hướng kết hợp nhiệt độ `T = 0,8871` tái lập từ Mục 5.17. Đây là quyết định triển khai sau khi quan sát tập test, chưa phải xác nhận độc lập trên nguồn ảnh mới.

## Chương 6. Triển khai và kiểm thử

[Flask](../petlens/app.py) nạp hai tệp từ **lượt gốc** `c91e31`: `models/clean.pt` lưu mạng trích đặc trưng và thứ tự 37 lớp; `models/appearance/heads.npz` lưu hệ số, tâm giống và ngưỡng. Không thay tệp này bằng `csv_heads.npz` của bản nộp. Ở chế độ V3.1, [bộ nạp](../petlens/v31.py) kiểm tra mã băm và chỉ thay hệ số, hệ số chặn và ngưỡng của mảng trắng trong bộ nhớ. Đặt `PETLENS_MODELS=models` để chạy riêng V3. Với mỗi yêu cầu `POST /predict`, ảnh được đưa về RGB, qua mạng và các bộ phân loại. Nếu bị từ chối, API ẩn cả giống lẫn đặc điểm. Nếu được nhận, API trả ba giống đứng đầu và từng đặc điểm hoặc trạng thái chưa đủ chắc. Flask không cần kết nối Colab.

### 6.1. Kiểm tra gói mô hình mới

[Gói ZIP của phiên T4](../runs/gpu_70_15_15_20261231_083006_36f643/petlens_gpu_70_15_15_20261231_083006_36f643.zip) gồm 51 tệp, dung lượng 97.257.902 byte. Mã SHA-256 của ZIP là `6137b30f27f178f84fda9fd56f2b0f2c72bc1cae6c29e1cc1a26944f5db6f423`. Gói đã qua kiểm tra CRC và đối chiếu 5 mục trong [lock.json](../runs/gpu_70_15_15_20261231_083006_36f643/lock.json). Danh sách phát triển có 6.429 ảnh và danh sách dự đoán có 1.249 ảnh, rời nhau theo ID. Hai bên cùng khớp [phép chia](../runs/gpu_70_15_15_20261231_083006_36f643/splits.csv). Kiểm tra mã băm giúp phát hiện sai tệp trong lượt chạy.

[Biên bản Colab](../runs/gpu_70_15_15_20261231_083006_36f643/verification.json) ghi nhận 320 tensor của mạng và 20 trường trong tệp bộ phân loại khớp chính xác sau khi giải nén. Cả hai lần cố ý làm sai một trọng số trên bản sao đều bị phát hiện. Notebook xuất 22 hình, gồm 18 hình từ phân chia đến tiền xử lý và 4 hình huấn luyện, đánh giá.

### 6.2. Kiểm tra lại trên Windows

Dùng bản sao mã Flask đặt riêng với đúng hai tệp vừa tải. Bản demo trong thư mục gốc giữ nguyên. Chạy suy luận CPU bằng PyTorch 2.13.0 trên tất cả 1.249 ảnh test, áp dụng cùng ngưỡng đã khóa. Nhãn giống đứng đầu trước lọc, quyết định nhận hoặc từ chối và các trường ngoại hình trên ảnh được nhận khớp với bảng dự đoán của Colab. Độ lệch tuyệt đối lớn nhất của điểm bộ lọc so với giá trị ghi trong CSV là 0,00436. Không ảnh nào đổi quyết định. Việc kiểm tra này chỉ đối chiếu triển khai, không tạo thêm một tập test độc lập.

| Kiểm thử API Flask | Colab | Windows |
| --- | ---: | ---: |
| Ảnh thật gửi qua `POST /predict` | 33 | 33 |
| Nhận ảnh, khớp ba giống đứng đầu và các đặc điểm | 21 | 21 |
| Trong số ảnh nhận, có ít nhất một đặc điểm chưa chắc | 12 | 12 |
| Từ chối, ẩn giống và đặc điểm | 12 | 12 |
| Tệp không hợp lệ | HTTP 400 | HTTP 400 |

Các ca kiểm thử được chọn để bao phủ nhánh nhận, từ chối và chưa đủ chắc. Không mô phỏng ngưỡng. Đây là kiểm tra hợp đồng API bằng Flask test client, không dùng tỷ lệ 21/33 để ước lượng độ phủ trên dữ liệu thực. Bộ kiểm thử tự động cục bộ cũng đạt 10/10 ca.

---

### 6.3. Kiểm tra riêng bộ lọc CLIP

[Mã hiệu chỉnh](../petlens/clip_gate.py) lưu cấu hình trước khi đọc ảnh test. [Kết quả theo ảnh](../runs/gate_clip_36f643/test.csv) ghi điểm, ngưỡng và quyết định. Với từng tổ hợp nhóm ảnh, nguồn và quyết định có dữ liệu, chọn ảnh sát ngưỡng nhất để gọi Flask. [Cả 9 yêu cầu](../runs/gate_clip_36f643/flask_check.json) trả HTTP 200 và khớp quyết định chạy theo lô. Đây là kiểm tra triển khai trên mẫu. Bản demo gốc vẫn chạy độc lập.

### 6.4. Kiểm tra nhánh mèo

Trong [bảng dự đoán](../runs/gate_cat_36f643/test.csv), 397/400 ảnh mèo đi qua bộ lọc mới. Cả 836 ảnh chó, gồm 9 ảnh lai, giữ nguyên điểm và quyết định so với mục 5.8. Bộ lọc tiếp tục từ chối 6/9 ảnh lai và 13/13 ảnh ngoài chó mèo. Các xác suất giống và dự đoán đặc điểm trước lọc khớp ở cả 1.249 ảnh. Trên Oxford, 987/1.023 ảnh được nhận có giống đúng (96,48%), tương ứng 987/1.099 ảnh tính cả từ chối (89,81%). [11 yêu cầu Flask](../runs/gate_cat_36f643/flask_check.json) đều khớp quyết định chạy theo lô, bao gồm ảnh chó bị ResNet xếp nhầm vào một giống mèo.

### 6.5. Kiểm thử bản tích hợp trong notebook

[Gói tích hợp](../runs/integrated_36f643/petlens_integrated_36f643.zip) dùng checkpoint epoch 4 của lượt T4 36f643. Khi chạy lại trên CPU từ đặc trưng đã lưu, cả 1.249 nhãn giống đứng đầu, đường đi qua bộ lọc và quyết định đều khớp bản mục 5.9. [Bảng chỉ số](../runs/integrated_36f643/results/metrics.csv) và [ngưỡng theo ảnh](../runs/integrated_36f643/results/gate_predictions.csv) tách riêng việc mở cổng khỏi độ chính xác giống.

Sau giải nén, [biên bản](../runs/integrated_36f643/verification.json) ghi nhận 320 tensor, 28 trường, 24 hình và hai phép thử sửa trọng số bị phát hiện. Flask khớp 34 ảnh thật, gồm 22 ảnh nhận và 12 ảnh từ chối. Tệp hỏng trả HTTP 400. Cần cài thêm thư viện và hai bộ trọng số CLIP, SigLIP2 theo [hướng dẫn](../README.md). Mặt nạ Oxford chỉ dùng cho EDA. Website vẫn nhận ảnh RGB.

Lượt CPU này chỉ kiểm tra kỹ thuật trên tập phát triển. Mục 6.7 ghi lượt GPU của notebook gốc. Bản nộp hai notebook trên T4 được đối chiếu ở [phần kết quả từ CSV](#kết-quả-bản-nộp-từ-csv).

### 6.6. Kiểm thử hai gói mèo ngoài Oxford

Thử độc lập qua Flask với [gói vòng 1](../runs/gate_external_v2/flask_check.json) và [gói vòng 2](../runs/gate_external_v3/flask_check.json). Lần lượt 12 và 15 ảnh thật khớp quyết định dự đoán theo lô, tên giống đứng đầu cũng khớp khi nhận. Tệp hỏng trả HTTP 400. Đối chiếu toàn bộ 836 ảnh chó bằng suy luận theo lô cho thấy điểm và quyết định giữ nguyên. Kết luận này giới hạn ở ảnh đã kiểm tra vì trên ảnh mới hai mô hình có thể cùng nhận nhầm chó là mèo.

### 6.7. Tái lập hoàn chỉnh V3 trên Colab T4 (`c91e31`) và đồng bộ Flask mặc định

Sau khi đồng bộ trực tiếp Mục 10.3b, 11.3 và 11.4 vào [notebook V3](../notebooks/archive/PetLens_Training_c91e31.ipynb), đã chạy lại toàn bộ notebook trên **Google Colab Tesla T4** (gói đầu vào [petlens-colab-v3-c91e31.zip](../runs/gpu_v3_20261231_171536_c91e31/petlens-colab-v3-c91e31.zip), `INPUT_HASH=11bc330576c047af76a704c7a1b5679179bcdece26c869386d2d23431c847874`).

- **Gói kết quả:** [`runs/gpu_v3_20261231_171536_c91e31/petlens_gpu_70_15_15_20261231_171536_c91e31.zip`](../runs/gpu_v3_20261231_171536_c91e31/petlens_gpu_70_15_15_20261231_171536_c91e31.zip) — 85 tệp, 100.840.899 byte, SHA-256 `b0bb67aab9b8a41ee623839958d0ba794dd99cd802717ea590e9ab3d56d938dd`. Kiểm tra CRC và **12/12 mục** trong [lock.json](../runs/gpu_v3_20261231_171536_c91e31/lock.json) đều khớp chính xác sau giải nén.
- **Biên bản kiểm thử Colab ([verification.json](../runs/gpu_v3_20261231_171536_c91e31/verification.json)):** 320 tensor encoder, 27 trường trong `heads.npz`, 2/2 phép thử cố ý sửa trọng số bị phát hiện, 29 hình, **34/34 ảnh thật qua `POST /predict`** (22 nhận, 12 từ chối, 12 có đặc điểm `unclear`, không cần mô phỏng) và tệp hỏng trả HTTP 400.
- **Đồng bộ Flask mặc định & kịch bản demo:** `models/clean.pt` và `models/appearance/heads.npz` đã được nâng cấp thẳng lên checkpoint `c91e31`. Kiểm tra đối chiếu Flask CPU Windows ([windows_flask_check.json](../runs/gpu_v3_20261231_171536_c91e31/windows_flask_check.json)) đạt **34/34 ca thật (0 lệch quyết định, nhãn giống lẫn đặc điểm so với Colab T4, tệp hỏng HTTP 400)**. Toàn bộ 6 ảnh mẫu gallery ([results/examples.csv](../results/examples.csv)) và 14 ca demo/phản ví dụ đều lấy ngoài `train_model`, hướng dẫn bảo vệ chi tiết tại [KICH_BAN_DEMO.md](KICH_BAN_DEMO.md).

### 6.8. Bản đóng gói sau lượt T4

Gói mới đồng bộ mã tổng hợp chỉ số, chuẩn hóa xuống dòng và dùng bộ nhớ đệm riêng theo lượt chạy. [Bảng SHA-256](../notebooks/colab-input.json) và notebook cùng chỉ tới gói mới. Mã băm ở Mục 6.7 mô tả gói lịch sử. Các kiểm tra CPU bổ sung không phải một lần huấn luyện T4 mới.

<a id="verify37"></a>

### 6.9. Kiểm thử chế độ mặc định PetLens 37 trên CPU

Ở chế độ mặc định (`python -X utf8 -B app.py`, khi chưa đặt `PETLENS_MODELS`), [bộ nạp `petlens/breed37.py`](../petlens/breed37.py) đối chiếu SHA-256 của `softmax.npz`, `validation.csv`, `calibration.csv`, `models/clean.pt` và `splits.csv` với [selection.json](../runs/breed37/demo/selection.json) và [lock.json](../runs/gpu_v3_20261231_171536_c91e31/lock.json), đồng thời kiểm tra thứ tự 37 lớp và miền giá trị nhiệt độ `[0,05; 20]` trước khi phục vụ Flask.

- **Kiểm chứng đầu cuối (`tools/verify_37.py`):** đối chiếu khớp xác suất Top-3 với bảng dự đoán đã lưu trên 4 JPEG gốc Oxford (`american_bulldog_104`, `Abyssinian_133`, `Bengal_149`, `boxer_59`), thử nghiệm thêm 4 ảnh thu nhỏ trong thư viện, tải ảnh định dạng PNG và WebP, cùng 4 ca lỗi đầu vào (thiếu tệp HTTP 400, tệp hỏng HTTP 400, vượt 12 MiB HTTP 413 và vượt 25 MP HTTP 400).
- **Bộ kiểm thử tự động (`python -X utf8 -B -m unittest discover -s tests -v`):** đạt **58/58** ca kiểm thử, bao gồm kiểm tra khóa trước khi đọc test, phát hiện sửa đổi SHA-256, đối chiếu `petlens-37-input.zip` và `petlens-colab-v3.zip`, kiểm chứng toàn vẹn CSV bàn giao, cùng nhánh V3.1 và chế độ trực tiếp PetLens 37.

## Chương 7. Kết luận và hướng phát triển

Trên cùng phép chia Oxford 5.130 / 1.099 / 1.099 và lượt tái lập Colab T4 V3 **`c91e31`**, Macro-F1 trước lọc là **95,37%** (3-seed GPU ResNet-50: **94,78% ± 0,71%** Top-1). So với mốc T4 ban đầu, V3 tăng số ảnh Oxford hiển thị đúng từ **849 lên 997/1.099 (77,25% → 90,72%)**, đạt mục tiêu trên test chính (93,64% quen / 93,68% lạ), và nâng mạnh trên 324 ảnh mèo ngoài Oxford gộp so với V5.9 (**86,75% / 93,04%** so với 81,93% / 77,85%). Không ảnh nào trong 836 ảnh chó thay đổi quyết định.

Ở [V3.1](#v31), số dự đoán mảng trắng đúng được hiển thị tăng từ 36 lên 44 trên 57 ảnh test mù có nhãn rõ. Lợi ích tập trung ở nhóm có mảng trắng. Nhóm không có mảng trắng giảm từ 15 xuống 13 ảnh đúng trên 19 ảnh.

Song song đó, hai cấu hình triển khai bổ trợ rõ ràng cho nhau: **PetLens V3.1** (`PETLENS_MODELS=v3.1`) giải quyết đầy đủ 3 bài toán con kèm cổng từ chối OOD cho môi trường có đủ trọng số CLIP/SigLIP2, còn **PetLens 37** (mặc định `python app.py`) cung cấp bản trình diễn thuần CPU gọn nhẹ không cần tải 2,15 GB VLM, giữ nguyên độ chính xác Top-1 **95,36%** trên Oxford kèm hiệu chỉnh nhiệt độ (`T = 0,8871`) và 3 đặc điểm V3.1.

Tuy nhiên, các thí nghiệm mở rộng cũng chỉ ra ba hạn chế thực tế cần giải quyết tiếp:
1. **Giống mèo hoàn toàn chưa gặp:** Trên 41 ảnh/10 giống chưa gặp V3 đạt **80,49%** (CI 95%: [68,57%, 90,63%]), và trong kiểm tra chéo `Leave-Breeds-Out` vector ảnh làm V3 giảm xuống **68,39%** (kém mốc margin-only V2 79,27%). Hướng cải tiến là kết hợp cơ chế phát hiện lệch phân phối theo khoảng cách/ngữ nghĩa thuần hoặc thu thập thêm đa dạng giống mèo âm.
2. **Độ tin cậy nhãn ngoại hình.** Đã kiểm chứng 407 ảnh. Mảng trắng có mức đồng thuận thấp nhất. Cần thống nhất quy tắc phân biệt mảng trắng với lông màu kem, lông toàn thân trắng và vùng sáng do phản chiếu, rồi nhờ người thứ hai chấm độc lập.
3. **Miền dữ liệu thực tế:** Kết quả 23 ảnh Wikimedia (55,56% / 71,43%) và thời gian suy luận nhánh mèo trên CPU (~1,2–2,0s) vẫn cần tập kiểm tra mù chụp bằng điện thoại ngoài đời và tối ưu tốc độ suy luận (ONNX/FP16).

---

## Phụ lục · Đối chiếu với tiêu chí chấm và câu hỏi bảo vệ

Đối chiếu theo [rubric của đồ án](RUBRIC_CHAM_DIEM.md). Các mục dưới đây chỉ dẫn tới minh chứng trong [notebook nộp V3 đọc CSV](../notebooks/PetLens_Training.ipynb), [notebook PetLens 37](../notebooks/archive/PetLens_Training_37.ipynb) (tái lập CPU), [notebook V3 gốc](../notebooks/archive/PetLens_Training_c91e31.ipynb) (huấn luyện ResNet-50 & cổng OOD trên Colab T4) và [báo cáo cuối kỳ PDF](BaoCaoCuoiKy_MachineLearning.pdf).

| Tiêu chí | Minh chứng | Điều cần trình bày |
|---|---|---|
| 1. Bài toán | Chương 1, bước 1–2 | Phân biệt phân loại giống, dự đoán ngoại hình, quyết định từ chối và hai chế độ triển khai |
| 2. Dữ liệu | Chương 3, bước 3–6 và 10.2 | Phép chia theo nhóm, ngoại lệ, ảnh gần trùng, trimap và lệch nguồn |
| 3. Mô hình | Chương 4, Mục 5.19, bước 7–10 | ResNet-50, Softmax, Logistic, chọn C, hiệu chỉnh nhiệt độ T và ngưỡng trên dữ liệu phát triển |
| 4. Thực nghiệm | Chương 5 (5.1–5.19), bước 11–12 | Ma trận nhầm lẫn, mẫu số, so sánh theo loài/nguồn và đối chứng ứng viên PetLens 37 |
| 5. Demo | Bước 13 và Chương 6 | Dự đoán từ CSV theo mã ảnh; kiểm thử Flask với tệp ảnh là thí nghiệm riêng |
| 6. Thảo luận | Mục 5.11, 5.13, 5.19 và Chương 7 | Giải thích mức giảm trên Wikimedia, giống chưa gặp, quyết định sau test và giới hạn cỡ mẫu |
| 7. Báo cáo | Bảy chương, 23 hình (3.1–3.7, 5.1–5.16) và tài liệu tham khảo | Gắn bảng, hình, mã băm và kết quả với đúng lượt chạy |
| 8. Phần mở rộng | Mục 5.8–5.19 và 6.7–6.9 (tóm lược tại Mục 4.6.8 PDF) | Kiểm tra nhánh chó, giống mèo chưa gặp, ablation, đa seed & bootstrap 95% CI, kiểm chứng 407 nhãn, 58 unit test |

**Vì sao đúng 95,36% mà website chỉ trả lời đúng 90,72% trên Oxford (lượt `c91e31`)?** Trước lọc có 1.048 ảnh đúng. Bộ lọc V3 chỉ còn ẩn 51 dự đoán đúng, còn **997 ảnh đúng được hiển thị** trên 1.099 ảnh đầu vào (so với 849 ở mốc T4 ban đầu và 987 ở mốc V5.9).

**Vì sao V3 đạt 98,48% loại lạ ở đợt 2 nhưng chỉ đạt 80,49% trên 41 ảnh giống mèo chưa gặp?** Ở đợt 2, cả 5 giống lạ đều đã có mẫu âm khi học V3. Khi tách 10 giống hoàn toàn chưa gặp (41 ảnh) và chạy `Leave-Breeds-Out CV`, vector ảnh làm giảm khả năng tổng quát hóa sang giống lạ mới hoàn toàn — xem Mục 5.13.

**Mỗi thành phần có thực sự đóng góp không?** Có — xem Mục 5.14: bỏ SigLIP2 làm tụt 17,08 điểm % trên 41 giống chưa gặp; bỏ margin làm tụt 12,20 điểm %; tinh chỉnh ResNet-50 tăng +1,46 điểm % so với đóng băng ImageNet V2; chuẩn hóa $L_2$ giảm val log-loss từ 0,3055 xuống 0,1822.

**Vì sao chưa thể kết luận đã đạt 90% cho mèo?** Điểm chung chịu ảnh hưởng của số lượng ảnh chó. Ở bản V3 (`c91e31`/CSV), riêng mèo quen trên tập test 1.249 đã đạt `351/371 (94,61%)` (tăng từ `333/371` ở mốc V5.9), nhưng mèo lạ mới đạt `26/29 (89,66%)`. Trên 324 ảnh mèo ngoài Oxford gộp hai đợt, nhận quen đạt `144/166 (86,75%)`, còn 23 ảnh Wikimedia mới chỉ đạt `55,56% / 71,43%`.

**Website có dùng nhãn thật hay mặt nạ để chọn nhánh không?** Khi có ảnh RGB, ResNet-50 và CLIP cùng dự đoán mèo thì hệ thống mới tính điểm riêng cho mèo. Nhãn thật dùng để kiểm tra sau dự đoán. Mặt nạ chỉ dùng khi phân tích dữ liệu.

**Phần nào thuộc thuật toán đã học?** Softmax phân loại giống, Logistic dự đoán đặc điểm và học bộ lọc. Cây quyết định và Bernoulli Naive Bayes là các mốc so sánh. CLIP và SigLIP2 chỉ trích đặc trưng cố định. ResNet-50 đã được tinh chỉnh ở lượt T4.

## Tài liệu tham khảo
1. Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). *Cats and Dogs*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). [Liên kết](https://robots.ox.ac.uk/~vgg/publications/2012/parkhi12a/)
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. IEEE CVPR. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
3. Hendrycks, D., & Gimpel, K. (2016). *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks*. ICLR 2017. [arXiv:1610.02136](https://arxiv.org/abs/1610.02136)
4. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. Proceedings of the 34th International Conference on Machine Learning (ICML). [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
5. Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., và cộng sự. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
6. Cherti, M., Beaumont, R., Wightman, R., Wortsman, M., Ilharco, G., Gordon, C., và cộng sự. (2023). *Reproducible scaling laws for contrastive language-image learning* (OpenCLIP / LAION-2B). IEEE/CVF CVPR. [arXiv:2212.07143](https://arxiv.org/abs/2212.07143) · [Checkpoint LAION CLIP ViT-B/32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/tree/1a25a446712ba5ee05982a381eed697ef9b435cf)
7. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). *Sigmoid Loss for Language Image Pre-Training*. IEEE/CVF ICCV. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
8. Tschannen, M., Gritsenko, A., Wang, X., Naeem, M. F., Alabdulmohsin, I., Parthasarathy, N., và cộng sự. (2025). *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features*. [arXiv:2502.14786](https://arxiv.org/abs/2502.14786) · [Checkpoint SigLIP2 Base](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2)
9. Cohen, J. (1960). *A Coefficient of Agreement for Nominal Scales*. Educational and Psychological Measurement, 20(1), 37–46. [DOI:10.1177/001316446002000104](https://doi.org/10.1177/001316446002000104)
10. Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O’Reilly Media. Tài liệu hướng dẫn đồ án: [Quy trình thực hiện đề tài học máy](Quy_trinh_thuc_hien_de_tai_hoc_may.md) và [Rubric chấm điểm](RUBRIC_CHAM_DIEM.md).
