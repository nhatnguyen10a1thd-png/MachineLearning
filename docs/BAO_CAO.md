# Nhận diện 37 giống chó mèo và phân đoạn thú cưng bằng học đa nhiệm

> Báo cáo này ghi nhận thí nghiệm phân đoạn trước đây. Demo hiện tại nhận diện giống, đặc điểm ngoại hình và có thể từ chối ảnh ngoài phạm vi. Xem [phương pháp và bộ dữ liệu mới](KE_HOACH_NHAN_DIEN_DAC_DIEM.md) và [bảng đánh giá mới](../results/appearance/metrics.csv).

## 1. Bài toán

PetLens nhận một ảnh RGB có một con chó hoặc mèo thuộc 37 giống trong Oxford-IIIT Pet. Sản phẩm trả ba dự đoán giống có xác suất cao nhất và một mặt nạ nhị phân để tách thú cưng. Hai đầu ra có thể dùng khi lập danh mục ảnh thú cưng. Mục tiêu chính là **Top-1 Accuracy trên 90%** trên tập test chính thức.

Ba câu hỏi thực nghiệm gồm tác động của việc học chung hai nhiệm vụ, hiệu quả của việc dùng mặt nạ khi con vật nhỏ và lợi ích của việc kết hợp hai mạng so với chi phí suy luận.

## 2. Cơ sở lý thuyết

Parkhi và cộng sự nghiên cứu phân biệt giống bằng hình dáng và đặc điểm bộ lông. Trong đồ án, ResNet học đặc trưng ảnh, còn FCN kết hợp các tầng có độ phân giải khác nhau để định vị từng vùng. Các kết nối tắt của ResNet cho phép một khối học phần hiệu chỉnh rồi cộng với đầu vào đã căn chỉnh kích thước. [Parkhi và cộng sự, 2012](https://robots.ox.ac.uk/~vgg/publications/2012/parkhi12a/) · [He và cộng sự, 2016](https://arxiv.org/abs/1512.03385) · [Long và cộng sự, 2015](https://arxiv.org/abs/1411.4038)

| Kiến thức học trên lớp | Áp dụng trong đồ án |
|---|---|
| [Buổi 2, khám phá và tiền xử lý dữ liệu](<Tailieu/Học tập trên lớp và BTVN/Buoi2/24110288_Buoi2.ipynb>) | Lập bảng mô tả từng ảnh train, kiểm tra nhãn, dùng IQR và phân vị để tìm ảnh cần xem, phân tích tương quan và kiểm tra phép chuẩn hóa. |
| [Buổi 7, Logistic Regression](<Tailieu/Học tập trên lớp và BTVN/Buoi7/24110288_BTVN_Buoi7.ipynb>) | Điểm phân đoạn tại vị trí có đặc trưng h là z = wᵀh + b. Xác suất thuộc thú cưng là σ(z) = 1/(1 + exp(−z)). Mặt nạ lấy ngưỡng 0,5. |
| [Buổi 8, Softmax Regression](<Tailieu/Học tập trên lớp và BTVN/Buoi8/24110288_BTVN_Buoi8.ipynb>) | Với 37 điểm z, xác suất giống k bằng exp(zₖ) chia cho tổng exp(zⱼ). Lớp có xác suất cao nhất là dự đoán Top-1. |
| [Slide CNN, trang 74](Tailieu/GiaoTrinh/L7-CNNs_NT.pdf) | ResNet-50 và ResNet-101 dùng trọng số ImageNet V2. Đặc trưng cuối có 2.048 kênh. |
| [Géron, Chương 14, Semantic Segmentation](<Tailieu/GiaoTrinh/Géron 2022 Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow.pdf>) | Dùng các lớp tích chập 1×1 để tính điểm theo vị trí, nội suy và cộng điểm từ nhiều tầng trước khi dự đoán mặt nạ. |

### 2.1. Hai cách cài đặt theo Bước 9

[Notebook Buổi 7–8](../notebooks/Buoi7_8_DoiChieu.ipynb) tách phần tự cài đặt hai mô hình tuyến tính khỏi phần trích đặc trưng bằng ResNet-50. Cả hai dùng Z = XW + b. Logistic dùng một cột nhãn nhị phân, Softmax dùng 37 cột one-hot. Với m mẫu, P là xác suất dự đoán.

| Thành phần | Logistic Regression | Softmax Regression |
|---|---|---|
| Một mẫu | Một vị trí trên ảnh | Một ảnh |
| Xác suất | Sigmoid của z | Softmax theo hàng, trừ điểm lớn nhất trước khi lấy hàm mũ |
| Loss | −Σᵢ [yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ)] / m | −Σᵢ Σₖ Yᵢₖ log Pᵢₖ / m |
| Dự đoán | p ≥ 0,5 là thú cưng | Lấy chỉ số của xác suất lớn nhất |

[Bản tự viết](../petlens/manual.py) dùng cùng mã giả cho cả hai hàm mất mát.

    Khởi tạo W và b bằng 0
    Với mỗi epoch
        P ← sigmoid hoặc softmax của XW + b
        dW ← Xᵀ(P − Y) / m
        db ← trung bình từng cột của P − Y
        W ← W − η dW
        b ← b − η db
        Lưu W và b sau cập nhật
    Trên validation, tính loss của từng bộ trọng số rồi chọn cặp tốc độ học và epoch
    Dự đoán bằng W và b đã lưu

Kiểm tra trước trên hai mẫu (1, 2) và (3, 0). Với nhãn nhị phân 1 và 0, hai xác suất ban đầu đều bằng 0,5. Gradient dW có hai phần tử 0,5 và −0,5, db bằng 0. Bước học 0,1 cho W mới bằng (−0,05 và 0,05). Hàm `check_by_hand` kiểm tra bằng số cả trường hợp trên và trường hợp Softmax ba lớp.

[Bản thư viện](../petlens/library.py) gọi `LogisticRegression.fit` và `predict_proba` của scikit-learn. Với L-BFGS, hai lớp dùng sigmoid, 37 lớp dùng Softmax đa lớp. Cả hai cách đều bỏ phạt trọng số. Để kiểm chứng riêng công thức dự đoán, thay W và b của scikit-learn vào bản tự viết rồi so xác suất. Để kiểm chứng thêm gradient Softmax, [thí nghiệm 200 bước](../petlens/softmax.py) dùng PyTorch autograd với cùng khởi tạo và tốc độ học, gộp b vào W qua một cột toàn số 1.

## 3. Dữ liệu

Bộ Oxford-IIIT Pet gồm 7.349 ảnh. Bản tải từ fast.ai có danh sách trainval, test và nội dung các tệp mặt nạ khớp với bản Oxford khi đối chiếu bằng SHA-256. Có 7.346 ảnh RGB và 3 ảnh RGBA. Toàn bộ ảnh đọc thành công, chuyển về RGB và co giãn về 256×256. 7.349 ảnh sau xử lý có mã băm khác nhau. [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) · [Bản phân phối fast.ai](https://docs.fast.ai/data.external.html) · [Danh sách ảnh](../results/split.csv)

| Tập | Số ảnh | Mèo | Chó | Ảnh mỗi giống | Vai trò |
|---|---:|---:|---:|---:|---|
| Train | 3.128 | 1.010 | 2.118 | 79–85 | Học tham số |
| Validation | 552 | 178 | 374 | 14–15 | Chọn epoch và cấu hình |
| Test | 3.669 | 1.183 | 2.486 | 88–100 | Đánh giá cuối |

Chia phân tầng theo giống trên 3.680 ảnh trainval với seed 42. Tập test theo danh sách Oxford. Ảnh train có chiều rộng 114–3.264 px và chiều cao 108–2.606 px. Trung vị diện tích vùng thú cưng là 27,95%. Phép co giãn ảnh về hình vuông có thể làm biến dạng các ảnh quá dài. Dùng nội suy gần nhất cho mặt nạ để bảo toàn giá trị nhãn.

### 3.1. Khám phá dữ liệu train theo Buổi 2

Trong [notebook riêng của Bước 0](../notebooks/Buoc0_Pet37.ipynb), mỗi dòng của [bảng phân tích](../results/eda/train_descriptors.csv) ứng với một ảnh train. Các thống kê dưới đây được tính sau khi tách validation. Khi phân tích diện tích theo loài hoặc tương quan với diện tích thú cưng, chỉ dùng 3.121 ảnh có nhãn vùng thú cưng.

| Câu hỏi | Kết quả trên train | Quyết định |
|---|---|---|
| Có cần cân bằng các giống? | [Số ảnh mỗi giống](../results/eda/breed_counts.csv) nằm trong khoảng 79–85. Chó có 25 giống, mèo có 12 giống. | Giữ số mẫu gốc của mỗi giống. |
| Có nên xóa ảnh nằm ngoài ngưỡng IQR? | [Bảng IQR](../results/eda/iqr.csv) đánh dấu 852 ảnh ở ít nhất một trong tám biến. 735 ảnh bị đánh dấu theo số pixel. [Các ảnh cực trị](../results/eda/extremes.png) cho thấy khác biệt về ánh sáng và góc chụp. | Giữ ảnh có nhãn hợp lệ. Kiểm tra trực tiếp nhãn rỗng vì cận dưới IQR của tỷ lệ thú cưng là −16,21%. |
| Có thể dùng kích thước ảnh để nhận biết thú cưng nhỏ? | [Pearson và Spearman](../results/eda/correlations.csv) giữa số megapixel và tỷ lệ thú cưng lần lượt là 0,011 và 0,043. | Phân nhóm lỗi theo diện tích nhãn thật. Không dùng tỷ lệ lấy từ mặt nạ làm đầu vào dự đoán. |
| Nhóm nào thường có thú cưng nhỏ? | [Tỷ lệ ảnh có vùng thú cưng dưới 25%](../results/eda/area_by_species.csv) là 45,93% với chó và 37,34% với mèo. | Báo cáo kết quả riêng cho nhóm thú cưng nhỏ. |

[VIF](../results/eda/vif.csv) của giá trị xanh lá trung bình là 8,21 khi có cả ba giá trị trung bình RGB. Dùng độ sáng thay ba giá trị này giúp bảng mô tả gọn hơn. [So sánh các phép biến đổi](../results/eda/scaling.png) cho thấy lấy log diện tích làm giảm độ lệch phải. Hai phép thử chỉ phục vụ phân tích. Mô hình vẫn dùng ba kênh RGB chuẩn hóa theo ImageNet.

![Phân bố giống](../results/distribution.png)

![Kích thước và diện tích thú cưng](../results/data.png)

### 3.2. Đối chiếu ảnh và mặt nạ

![Ảnh có vùng thú cưng nhỏ, mặt nạ rỗng và ảnh cận cảnh](../results/eda/mask_audit.png)

Đối chiếu từng PNG gốc với JPG tương ứng cho thấy cả 3.128 cặp đều khớp kích thước. [Bảy ảnh cần xem lại](../results/eda/empty_masks.png) có mặt nạ chỉ chứa nhãn nền từ trước khi thu nhỏ. [Bảng đếm pixel gốc](../results/eda/empty_masks.csv) ghi riêng số pixel của mỗi mã nhãn. Không có mặt nạ nào mất toàn bộ vùng thú cưng sau [phép đổi kích thước](../results/eda/resize.png).

Ảnh Egyptian_Mau_162 có chiều rộng lớn nhất tập train. Ảnh cho thấy một con mèo nhưng mọi pixel của mặt nạ đều mang nhãn nền. Kiểm tra toàn bộ train phát hiện bảy trường hợp tương tự về mã nhãn. Giữ nhãn giống và bỏ qua phần huấn luyện phân đoạn của bảy ảnh này trong thí nghiệm Logistic và cấu hình clean. Cách xử lý dựa trên nội dung nhãn, vì kích thước lớn tự nó chưa đủ căn cứ để loại ảnh.

Trimap gốc quy ước 1 là thú cưng, 2 là nền và 3 là vùng chưa xác định. Khi tính Binary Cross-Entropy và IoU, bỏ qua nhãn 3. Có 7 mặt nạ train và 7 mặt nạ test chỉ chứa nhãn 2. Cấu hình `clean` bỏ qua phần mất mát phân đoạn của 7 mẫu train này và vẫn học nhãn giống. Kết quả chính giữ đủ 3.669 ảnh test. Báo cáo thêm IoU trên 3.662 ảnh có vùng thú cưng.

## 4. Phương pháp và thiết lập

### 4.1. So sánh thuật toán trên đặc trưng cố định

[Mã thực nghiệm](../petlens/compare.py) trích đặc trưng ResNet-50 ImageNet V2 một lần. Cả hai bản dùng cùng hàng dữ liệu. Với mỗi nhiệm vụ, trừ vector trung bình tính trên train rồi chuẩn hóa từng vector về độ dài 1.

- **Buổi 7.** Mỗi ảnh có lưới 16×16 từ layer3, mỗi ô có 1.024 đặc trưng. Lấy ngẫu nhiên 16 ô khác nhau mỗi ảnh, đọc nhãn tại tâm, bỏ nhãn 3 và bỏ qua 7 mặt nạ train trống. Còn 44.429 vị trí train và 7.845 vị trí validation. Lúc test dùng đủ 256 ô, nội suy điểm số lên 256×256 rồi lấy sigmoid.
- **Buổi 8.** Lấy trung bình không gian ở layer4 được 2.048 đặc trưng mỗi ảnh. Dùng đủ 3.128 ảnh train và 552 ảnh validation.

**Train.** Bản tự viết chạy gradient descent toàn tập riêng cho hai tốc độ học 0,1 và 5,0. Mỗi lần khởi tạo W, b bằng 0. Lưu trọng số sau từng epoch, 1.000 epoch cho Logistic và 5.000 cho Softmax. Bản thư viện dừng sau 34 và 40 vòng L-BFGS. Một vòng L-BFGS có thể cần nhiều lần tính gradient.

**Validation.** Với mỗi tốc độ học, tìm epoch có loss thấp nhất trên validation. So sánh hai dòng theo loss và giữ bộ trọng số tương ứng. Tất cả các cột điểm dưới đây thuộc validation. Accuracy của Logistic tính tại các vị trí lấy mẫu. [Logistic](../results/compare/logistic_search.csv) · [Softmax](../results/compare/softmax_search.csv)

| Thuật toán | Tốc độ học | Epoch tốt nhất | Loss | Accuracy |
|---|---:|---:|---:|---:|
| Logistic | 0,1 | 1.000 | 0,4141 | 88,26% |
| **Logistic** | **5,0** | **1.000** | **0,0832** | **97,59%** |
| Softmax | 0,1 | 5.000 | 0,8321 | 91,30% |
| **Softmax** | **5,0** | **5.000** | **0,1790** | **94,20%** |

Cả hai đạt loss validation thấp nhất ở epoch cuối trong phạm vi đã thử. Phần 5.1 mô tả thêm cách chọn T cho sklearn. [Quyết định đã lưu trước test](../results/compare/selection.json)

**Test.** Kiểm tra W, b, trung bình đặc trưng và thứ tự lớp với các tệp đã lưu. Chỉ sau đó mới mở ảnh và nhãn test. Ba danh sách [train](../results/splits/train.csv), [validation](../results/splits/validation.csv) và [test](../results/splits/test.csv) rời nhau theo mã ảnh và mã băm ảnh đã đổi kích thước.

Thời gian fit trong bảng 5.1 tính riêng cho lần train đã chọn, chưa gồm trích đặc trưng, chạy tốc độ còn lại và validation. Hai cách dùng thiết bị khác nhau. [Cấu hình Logistic](../results/compare/logistic.json) · [Cấu hình Softmax](../results/compare/softmax.json) · [Trọng số](../models/compare)

### 4.2. Tinh chỉnh mô hình đa nhiệm cho ứng dụng

1. Cắt ngẫu nhiên từ 78% đến 100% chiều mỗi cạnh, lật ngang đồng bộ ảnh và nhãn, thay đổi độ sáng tối đa 10% trên train. Chuẩn hóa RGB theo ImageNet cho mọi tập.
2. Cố định trọng số đến hết layer2 và dùng thống kê BatchNorm đã học. Tinh chỉnh layer3, layer4 và các đầu ra. Nhánh phân đoạn lấy đặc trưng 32×32, 16×16 và 8×8 rồi khôi phục mặt nạ 256×256.
3. Mạng đa nhiệm cơ sở lấy trung bình đặc trưng 8×8. Bản cải tiến dùng trung bình có trọng số 0,5 + xác suất thú cưng do mạng dự đoán trên từng ô. Hệ số 0,5 giữ một phần thông tin nền khi mặt nạ sai.
4. Tối ưu L = CE(giống) + λ × BCE(vùng thú cưng). Cả hai thành phần truyền gradient qua các tầng ResNet được tinh chỉnh. Mỗi mô hình đơn nhiệm chỉ dùng loss tương ứng.
5. Dùng Tesla T4 trên Google Colab, AdamW, weight decay 0,01, batch 48, 8 epoch, mixed precision và OneCycleLR. Tốc độ học cực đại của layer3 bằng nửa layer4. Các đầu mới dùng 0,003. Mỗi lần chạy khởi tạo lại từ ImageNet V2 và đặt seed 42. [Cấu hình chạy](../results/run.json) · [Mã huấn luyện](../petlens/train.py)

| Cấu hình | Backbone | Tốc độ cực đại layer4 | λ | Khác biệt |
|---|---|---:|---:|---|
| breed | ResNet-50 | 0,0001 | 0 | Chỉ phân loại |
| mask | ResNet-50 | 0,0001 | 1 | Chỉ phân đoạn |
| joint | ResNet-50 | 0,0001 | 1 | Hai nhiệm vụ, lấy trung bình đều |
| guided | ResNet-50 | 0,0001 | 1 | Lấy trung bình theo mặt nạ dự đoán |
| tuned | ResNet-50 | 0,00006 | 0,5 | Điều chỉnh đồng thời tốc độ học và λ |
| deep | ResNet-101 | 0,00006 | 0,5 | Tăng độ sâu từ tuned |
| clean | ResNet-50 | 0,00006 | 0,5 | Xử lý mặt nạ trống từ tuned |

Trong notebook hiện tại, train lưu checkpoint theo epoch. Validation đọc lần lượt các checkpoint ở chế độ đánh giá, không dùng optimizer. Các điểm ResNet trong báo cáo lấy từ lần huấn luyện đầy đủ trước đó. Đã kiểm tra quy trình tách bước trên mẫu nhỏ và chấm lại các checkpoint đầy đủ đã chọn trên validation. Chọn checkpoint đơn nhiệm theo chỉ số tương ứng. Với đa nhiệm, tối đa hóa 0,75 × Accuracy + 0,25 × IoU trên validation. So sánh thêm hai ensemble ghép deep với tuned hoặc clean, lấy trung bình xác suất 50/50 cho mỗi đầu. Tập test chỉ tham gia sau khi ghi cấu hình được chọn. Vì tuned đổi hai siêu tham số cùng lúc, chỉ kết luận về hiệu quả kết hợp của hai thay đổi.

## 5. Kết quả và thảo luận

### 5.1. Tính tay và thư viện

| Mô hình trên tập test | Accuracy | Precision | Recall | F1 | IoU | Thời gian fit |
|---|---:|---:|---:|---:|---:|---:|
| Logistic tự viết · T4 | 97,47% | 96,88% | 95,67% | 96,27% | 92,06% | 1,93 s |
| Logistic sklearn · CPU | 97,74% | 96,89% | 96,49% | 96,69% | 92,88% | 2,99 s |
| Softmax tự viết · T4 | 92,61% | 92,78% | 92,59% | 92,50% | — | 5,44 s |
| Softmax sklearn · CPU | 92,40% | 92,49% | 92,35% | 92,28% | — | 6,34 s |

Với Logistic, Accuracy tính trên 210.899.866 pixel hợp lệ, Precision, Recall và F1 tính cho lớp thú cưng. IoU lấy trung bình từng ảnh. Với Softmax, Accuracy tính trên 3.669 ảnh, ba chỉ số còn lại lấy trung bình macro. [Bảng test](../results/compare/test.csv) · [Dự đoán từng ảnh](../results/compare/predictions.csv) · [Train và validation Logistic](../results/compare/logistic_fit.csv) · [Train và validation Softmax](../results/compare/softmax_fit.csv)

Mốc luôn chọn giống phổ biến nhất trên train là Abyssinian, đúng 98/3.669 ảnh test (2,67%). Mốc chỉ đoán nền đúng 66,54% vị trí validation nhưng IoU thú cưng bằng 0. [Mốc theo giống](../results/compare/majority.csv) · [Xác suất 10 ảnh đầu](../results/compare/first10.csv)

Train ghi loss và Accuracy trước mỗi cập nhật. Sau khi hoàn tất train, validation đo lại từng bộ trọng số sau cập nhật, giữ đúng thứ tự epoch. Lưu đủ [1.000 epoch Logistic](../results/compare/logistic_history.csv) và [5.000 epoch Softmax](../results/compare/softmax_history.csv). Có thể kiểm tra W mới = W cũ − 5 × dW và b mới = b cũ − 5 × db từ ba epoch đầu của [Logistic](../results/compare/logistic_trace.csv) và [Softmax](../results/compare/softmax_trace.csv).

![Đường loss và Accuracy so sánh hai cách học](../results/compare/learning.png)

Đường ngang nét đứt là loss cuối của scikit-learn. Với cùng trọng số thư viện, sai số xác suất tối đa trên validation dưới 10⁻¹⁵ cho cả hai thuật toán. Khi học riêng, Softmax sklearn đạt 94,57% Accuracy validation, nhỉnh hơn 94,20% của bản tự viết. Tuy nhiên, loss validation của sklearn là 0,907 so với 0,179. Các dự đoán sai có xác suất rất thấp cho lớp thật bị phạt mạnh. Phép tính loss Softmax chặn xác suất tối thiểu ở 10⁻¹⁵ theo bài trên lớp.

Trên test, hai bản đoán cùng giống ở 3.585 ảnh. Bản tự viết đúng 3.398 ảnh, bản thư viện đúng 3.390 ảnh. Chênh lệch 8 ảnh trong một lần chạy chưa đủ để kết luận thuật toán tối ưu nào tốt hơn. Ở phân đoạn, sklearn bỏ sót ít hơn 590.177 pixel thú cưng, tăng Recall và IoU. [Ma trận nhầm lẫn Logistic tự viết](../results/compare/logistic_manual_cm.csv) · [Logistic sklearn](../results/compare/logistic_sklearn_cm.csv) · [Softmax tự viết](../results/compare/softmax_manual_cm.csv) · [Softmax sklearn](../results/compare/softmax_sklearn_cm.csv) · [Thứ tự 37 giống](../results/compare/classes.json)

![Hai ví dụ đối chiếu cả hai nhiệm vụ](../results/compare/examples.png)

Vùng xám ở cột nhãn thật được bỏ qua khi chấm. Với ảnh american_bulldog_20, bản tự viết nhận diện đúng giống. Bản thư viện đoán Boxer nhưng đạt IoU cao hơn 2,73 điểm phần trăm. Hai ví dụ được chọn sau đánh giá để minh họa.

#### Vì sao scikit-learn đoán đúng nhiều hơn trên validation nhưng loss cao?

Trên 552 ảnh validation, scikit-learn đoán sai 30 ảnh, trong đó 27 lần gán trên 99% cho giống sai. Bản tự viết có 1 trường hợp như vậy trong 32 lỗi. Để thấy mức phạt của các lỗi cực đoan, tính thêm negative log-likelihood (NLL) trực tiếp từ logits, không chặn xác suất ở 10⁻¹⁵. NLL validation của thư viện là 1,010. [Chẩn đoán trên validation](../results/compare/confidence_val.csv)

Giữ nguyên W và b, tính softmax(z/T). T dương bảo toàn thứ tự các lớp. Chia validation thành hai nửa phân tầng theo giống, seed 42. Chọn T = 12 theo NLL thấp nhất trên 276 ảnh đầu. Trên 276 ảnh còn lại, NLL giảm từ 1,107 xuống 0,190. Cả hai nửa đều thuộc validation đã dùng khi chẩn đoán. [Các giá trị T đã thử](../results/compare/temperature_search.csv) · [Kiểm tra nửa còn lại](../results/compare/temperature_check.csv)

![Hiệu chỉnh Softmax bằng nhiệt độ](../results/compare/temperature.png)

| Softmax sklearn trên 3.669 ảnh test | NLL | Accuracy | Tổng số lỗi | Lỗi có xác suất cao nhất trên 99% |
|---|---:|---:|---:|---:|
| Gốc, T = 1 | 1,601 | 92,40% | 279 | 217 |
| Hiệu chỉnh, T = 12 | 0,231 | 92,40% | 279 | 3 |

Hiệu chỉnh làm giảm mức tự tin ở các dự đoán sai. Cả 279 ảnh sai vẫn giữ nguyên nhãn dự đoán. Thí nghiệm bổ sung này dùng lại test chính thức đã được đánh giá ở lần chạy trước. T chỉ được chọn bằng validation và chỉ áp dụng cho Softmax sklearn. Ứng dụng vẫn dùng ensemble gốc. [Kết quả đối chiếu](../results/compare/confidence_test.csv)

### 5.2. Chọn cấu hình đa nhiệm

Softmax tự viết và PyTorch cùng đạt 92,93% Accuracy trên validation sau 200 bước. Chênh lệch tuyệt đối lớn nhất giữa hai ma trận trọng số là 9,54 × 10⁻⁷. Điều này kiểm chứng cách tính gradient trên cùng đặc trưng đầu vào. [Lịch sử Softmax](../results/softmax.csv)

| Cấu hình | Epoch được chọn | Accuracy validation | IoU validation | Thời gian 8 epoch |
|---|---:|---:|---:|---:|
| breed | 8 | 96,01% | — | 83,5 s |
| mask | 8 | — | 97,15% | 87,0 s |
| joint | 4 | 95,11% | 95,16% | 79,6 s |
| guided | 6 | 94,93% | 95,70% | 84,0 s |
| tuned | 8 | 96,56% | 95,53% | 87,3 s |
| deep | 6 | 96,92% | 95,89% | 169,9 s |
| clean | 8 | 96,56% | 95,68% | 87,7 s |
| tuned + deep | 8 và 6 | 97,28% | 96,59% | Dùng lại trọng số |
| **clean + deep** | **8 và 6** | **97,28%** | **96,63%** | Dùng lại trọng số |

Hai ensemble có cùng Accuracy trên validation. IoU của clean + deep nhỉnh hơn 0,04 điểm phần trăm nên được chọn theo quy tắc đã đặt. Khoảng cách nhỏ này cần kiểm tra thêm qua nhiều lần chạy. Ở cuối quá trình, Accuracy train của cả hai mạng xấp xỉ 100% còn validation ở khoảng 96–97%, cho thấy mô hình đã bắt đầu khớp sát dữ liệu huấn luyện. [Điểm validation](../results/validation.csv) · [Cấu hình chọn](../results/selected.json)

![Đường học của hai mạng đã chọn](../results/learning.png)

### 5.3. Đánh giá độc lập

**Cấu hình đã chọn dự đoán đúng 3.453/3.669 ảnh, đạt 94,11% Top-1 Accuracy.** Khoảng tin cậy Wilson 95% cho tỷ lệ này là 93,30–94,83% nếu xem các ảnh là độc lập. Accuracy đo tỷ lệ đúng nhãn đầu tiên. Macro-F1 là trung bình F1 của 37 giống. IoU là diện tích giao chia diện tích hợp của hai vùng thú cưng, tính riêng từng ảnh rồi lấy trung bình. Nếu hợp rỗng, quy ước IoU bằng 0.

| Cấu hình | Accuracy | Macro-F1 | IoU toàn bộ | IoU có nhãn thú cưng | ms/ảnh trên T4 |
|---|---:|---:|---:|---:|---:|
| Softmax trên ResNet cố định, kiểm tra 200 bước | 91,58% | 91,42% | — | — | — |
| breed | 93,05% | 92,92% | — | — | 1,544 |
| mask | — | — | 97,16% | 97,35% | 1,591 |
| joint | 92,37% | 92,07% | 95,04% | 95,23% | 1,616 |
| guided | 93,43% | 93,32% | 95,49% | 95,67% | 1,634 |
| tuned | 93,32% | 93,23% | 95,57% | 95,76% | 1,635 |
| deep | 93,32% | 93,15% | 95,77% | 95,96% | 2,511 |
| clean | 93,54% | 93,45% | 95,63% | 95,81% | 1,599 |
| tuned + deep | 94,11% | 94,00% | 96,42% | 96,61% | 3,992 |
| **clean + deep** | **94,11%** | **93,99%** | **96,48%** | **96,66%** | **3,971** |

Đo theo lô 48 trên GPU sau lượt làm nóng, gồm chuẩn hóa, dự đoán và tính giao/hợp khi có mặt nạ. Ảnh đã nằm trong bộ nhớ GPU khi bắt đầu đo. [Kết quả test](../results/test.csv) · [Dự đoán từng ảnh](../results/predictions.csv)

- **Học đa nhiệm.** So với hai mạng đơn nhiệm, joint thấp hơn 0,68 điểm phần trăm Accuracy và 2,12 điểm IoU. Đổi lại, mô hình tạo cùng lúc hai đầu ra trong 1,616 ms/ảnh. Chạy tuần tự hai mạng đơn nhiệm tốn tổng cộng 3,135 ms/ảnh trong phép đo này.
- **Dùng mặt nạ.** Guided đoán đúng thêm 39 ảnh so với joint. Trên 1.617 ảnh có vùng thú cưng dưới 25% diện tích, Accuracy tăng từ 91,90% lên 92,89%. Trên 2.045 ảnh còn lại có nhãn vùng thú cưng, chỉ số tăng từ 92,76% lên 93,84%. Lợi ích xuất hiện ở cả hai nhóm với mức tăng gần nhau. [Phân tích theo diện tích](../results/by_area.csv)
- **Xử lý nhãn trống.** Clean tăng 0,22 điểm Accuracy và 0,06 điểm IoU so với tuned. Tác động nhỏ phù hợp với việc chỉ có 7 mặt nạ train trống.
- **Ensemble.** Clean + deep nhận diện đúng thêm 21 ảnh so với clean và tăng 0,84 điểm IoU. Thời gian theo lô tăng khoảng 2,48 lần. Nhánh chỉ phân đoạn vẫn có IoU cao nhất với 97,16%.

### 5.4. Độ tin cậy và lỗi

So sánh từng ảnh test với train và validation bằng sai số căn trung bình bình phương RGB trên ảnh thu nhỏ 16×16. Ngưỡng dưới 5 trên thang 0–255 đánh dấu 21 ảnh cần lưu ý, gồm 15 ảnh gần ảnh train và 6 ảnh gần ảnh validation. Đây là phép sàng lọc độ giống hình ảnh. Khi bỏ 21 ảnh này khỏi phép tính bổ sung, mô hình đúng 3.432/3.648 ảnh, tương đương **94,08%**. Vẫn có thể có ảnh cùng một con vật ở góc chụp khác. [Kết quả sàng lọc](../results/similarity.csv)

Trong 216 ảnh sai, có 23 ảnh American Pit Bull Terrier bị dự đoán thành Staffordshire Bull Terrier, 13 ảnh Staffordshire Bull Terrier thành American Bulldog, 11 ảnh Egyptian Mau thành Bengal và 11 ảnh Ragdoll thành Birman. Recall của American Pit Bull Terrier chỉ đạt 59%. Cần kiểm tra thêm ảnh có khuôn mặt bị che hoặc góc chụp làm mất các dấu hiệu phân biệt giữa các giống. [Chỉ số theo giống](../results/breeds.csv)

![Ma trận nhầm lẫn](../results/confusion.png)

## 6. Demo và đánh giá sau demo

Ứng dụng Flask nhận ảnh mới, hiển thị ba giống có điểm cao nhất và cho phép chuyển giữa ảnh gốc và ảnh đã tách nền. Chạy trên CPU với hai checkpoint tải từ Colab. Cả năm dự đoán giống trên máy khớp với đầu ra GPU. Trong một lượt đo năm ảnh, trung vị thời gian dự đoán trên CPU là 350 ms/ảnh. Thời gian thực tế dao động theo tải máy. Đã kiểm tra cả ảnh tải lên, ảnh mẫu và xử lý tệp lỗi. [Ảnh minh họa và nhãn](../results/examples.csv)

![Giao diện tách nền trên ảnh Bengal](../results/demo.png)

| Ảnh | Quan sát |
|---|---|
| Bengal_192 | Đúng giống với xác suất 98,54% trên T4, IoU 98,89%. Phần đuôi vẫn hiện trên kết quả tách nền. |
| samoyed_191 | Con vật chiếm 7,13% diện tích. Mô hình nhận diện đúng và đạt IoU 94,09%. |
| pug_193 | Đúng giống, IoU 98,93%. |
| boxer_59 | Mặt nạ đạt IoU 99,91% nhưng mô hình dự đoán American Bulldog với xác suất trên 99,99%. Điểm Softmax có thể rất cao ngay cả khi sai. |
| Maine_Coon_268 | Đúng giống với xác suất 52,31%, IoU bằng 0. Kiểm tra mặt nạ gốc cho thấy pixel ở mặt mèo mang nhãn nền và một vùng nền đen mang nhãn thú cưng. Đây là mẫu cần rà lại nhãn. |

Các ảnh trên được chọn có chủ đích để diễn giải kết quả. Chỉ số tổng hợp sử dụng toàn bộ test. Tập ảnh chưa có đánh giá riêng trên ảnh điện thoại do người dùng tự chụp.

## 7. Kết luận

Mô hình đa nhiệm kết hợp hai mạng đạt mục tiêu trên 90% Accuracy. Khi cần giảm thời gian dự đoán, clean là phương án một mạng có Accuracy 93,54%. Mức chênh giữa validation và test của ensemble là 3,17 điểm phần trăm. Kết quả phản ánh một lần chia dữ liệu và một seed. Hướng cải tiến gồm lặp lại với nhiều seed, hiệu chỉnh xác suất trên validation, kiểm tra nhãn nghi sai và đánh giá riêng trên ảnh chụp mới có giống lai hoặc nhiều thú cưng.
