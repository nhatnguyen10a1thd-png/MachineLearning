# Kế hoạch triển khai nhận diện đặc điểm ngoại hình cho PetLens

> Các số liệu và lệnh huấn luyện trong tài liệu này thuộc bản demo dùng phép chia cũ. Xem [báo cáo thực nghiệm 70/15/15](BAO_CAO.md) cho phiên bản mới.

**Trạng thái** · Đã triển khai và kiểm tra bằng API Flask. [Hướng dẫn chạy và tái lập](../README.md) · [Chỉ số](../results/appearance/metrics.csv) · [Dự đoán từng ảnh](../results/appearance/predictions.csv)

**Kết quả chính** · Trên tập test, PetLens từ chối 88/95 ảnh thuộc giống lạ và chấp nhận 2.621/3.702 ảnh thuộc 37 giống. Mục tiêu chấp nhận 90% ảnh trong tập còn thiếu 19,20 điểm phần trăm.

## 1. Phạm vi và hành vi sản phẩm

Thay chức năng tách nền trong demo bằng nhận diện ba đặc điểm ngoại hình. Người dùng xem ảnh gốc và ba dự đoán giống khi ảnh được chấp nhận. Bản này đã huấn luyện các bộ phân loại trên CPU. [Notebook chính Colab GPU](../notebooks/PetLens_Training.ipynb) triển khai độc lập đầy đủ 14 bước trên GPU T4 (xem thêm bản rút gọn cũ tại [PetLens_Appearance.ipynb](../notebooks/archive/PetLens_Appearance.ipynb)).

| Đầu vào | Kết quả hiển thị |
| --- | --- |
| Ảnh được mô hình đánh giá thuộc phạm vi 37 giống | Ba dự đoán giống và các đặc điểm có đủ độ tin cậy. Mỗi đặc điểm còn lại hiển thị “Chưa đủ chắc”. |
| Ảnh hợp lệ nhưng không qua bước kiểm tra phạm vi | “PetLens chưa thể xác nhận ảnh thuộc 37 giống đã học.” Xóa kết quả của ảnh trước và ẩn toàn bộ dự đoán giống, đặc điểm. |
| Tệp lỗi, định dạng hoặc kích thước vượt giới hạn hiện tại | Hiển thị lỗi nhập liệu để người dùng chọn ảnh khác. |

Phạm vi từ chối gồm chó mèo thuộc giống khác, ảnh giống lai có nguồn xác nhận và ảnh không có chó mèo. Bài toán của bản đầu là một thú cưng chính trong mỗi ảnh.

## 2. Nguồn dữ liệu và quy tắc gán nhãn

- **37 giống đã học.** Dùng 3.113 ảnh train, 546 ảnh validation và 3.669 ảnh test của Oxford-IIIT Pet. Bỏ 15 ảnh train và 6 ảnh validation gần trùng với test theo kết quả sàng lọc sẵn có. ResNet-50 trong `clean.pt` đã học từ tập train cũ và từng được chọn trên validation cũ. Khi diễn giải điểm, cần tính đến khả năng các ảnh gần trùng đã ảnh hưởng đến đặc trưng. [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) · [Sàng lọc](../results/similarity.csv)
- **Ảnh đối chứng.** Dùng danh mục Wikimedia Commons để lấy nhãn giống và rà soát trực quan. Loại hình minh họa, ảnh sai chủ đề và các bản sao nhận thấy. Nguồn, tác giả và giấy phép nằm ở từng dòng. Nhãn giống lai dựa theo mô tả hoặc danh mục ảnh, với số mẫu còn ít. [Danh sách ảnh](../data/appearance/images.csv) · [Wikimedia Commons](https://commons.wikimedia.org/wiki/Commons:Reuse)
- **Nhãn ngoại hình.** Trợ lý AI quan sát từng ảnh trong các bảng ảnh thu nhỏ, gán nhãn cho 407 ảnh Oxford theo các quy tắc dưới đây. Mỗi giống có 7 ảnh train, 2 ảnh validation và 2 ảnh test. Các nhãn cần thêm người đối chiếu, đặc biệt khi phân biệt màu trắng với lông sáng màu. [407 dòng nhãn](../data/appearance/attributes.csv)

| Vai trò | Oxford | Commons thuộc 37 giống | Giống ngoài tập | Chó lai | Ảnh khác |
| --- | ---: | ---: | ---: | ---: | ---: |
| Học giống và đặc điểm | 3.113 | 0 | 0 | 0 | 0 |
| Chọn mô hình giống và ngưỡng đặc điểm | 148 | 0 | 0 | 0 | 0 |
| Học bộ từ chối | 185 | 0 | 86 | 2 | 12 |
| Chọn ngưỡng từ chối | 213 | 0 | 87 | 4 | 9 |
| Kiểm tra cuối | 3.669 | 33 | 95 | 9 | 13 |

| Cột | Giá trị | Cách gán trên ảnh |
| --- | --- | --- |
| `ear_shape` | `upright`, `drooping`, `unclear` | Nhìn dáng tai. Tai bị che, quá mờ hoặc khó xếp vào một trong hai dạng thì ghi `unclear`. |
| `coat_length` | `short`, `long`, `unclear` | Nhìn độ dài lông ở thân hoặc cổ. Dáng lông trung gian hay vùng quan sát quá ít thì ghi `unclear`. |
| `white_patch` | `yes`, `no`, `unclear` | Ghi `yes` khi thấy một mảng trắng phân biệt được với phần lông màu khác. Ghi `no` cho bộ lông trắng đồng nhất nếu quan sát đủ. |

Người gán dựa vào ảnh. Nhãn `unclear` của một đặc điểm được bỏ qua khi huấn luyện và chấm đặc điểm đó. Ảnh chưa được gán nhãn vẫn dùng được cho bài toán giống nếu có nhãn giống.

## 3. Tệp đầu vào và đầu ra

Mỗi ảnh có một `image_id` dùng xuyên suốt từ dữ liệu gốc đến dự đoán. Đường dẫn trong CSV tính từ thư mục gốc dự án.

| Vai trò | Tệp hoặc thư mục | Nội dung chính |
| --- | --- | --- |
| Đầu vào ảnh | `data/oxford-iiit-pet/images/`, `data/appearance/external/` | Ảnh Oxford và ảnh bổ sung có nguồn xác minh. |
| Đầu vào mô tả | `data/appearance/images.csv` | `image_id, raw_path, source, source_ref, creator, license, species, breed, scope, split, gate_split, group_id, download_url, raw_sha256`. Hai cột cuối dành cho Commons. `scope` nhận `known`, `unknown_breed`, `mixed`, `non_pet`. |
| Đầu vào nhãn ngoại hình | `data/appearance/attributes.csv` | `image_id, ear_shape, coat_length, white_patch`. Mỗi dòng là một ảnh đã được xem và gán nhãn. |
| Đầu ra xử lý ảnh | `data/appearance/processed/images/<image_id>.png` | Ảnh RGB 256 × 256, đã xoay theo EXIF và đệm để giữ tỷ lệ. |
| Đầu ra đối soát | `data/appearance/processed/manifest.csv` | `image_id, processed_path, original_width, original_height, sha256, status, error`. Có dòng cho mỗi ảnh đầu vào. Nếu xử lý lỗi, ghi nguyên nhân và để trống đường dẫn đầu ra. |
| Đầu vào các mô hình Logistic Regression | `data/appearance/features/<split>.npz` | `image_id`, ma trận đặc trưng `X` từ ResNet và xác suất giống lớn nhất `max_breed_score`. Ghép nhãn theo `image_id`. |
| Đầu ra huấn luyện | `models/appearance/`, `results/appearance/selection.json` | Checkpoint, trọng số các mô hình, cấu hình tiền xử lý, phiên bản mô hình và ngưỡng đã chọn trên validation. |
| Đầu ra dự đoán | `results/appearance/predictions.csv` | `image_id, split, gate_split, source, scope_true, breed_true, status, acceptance_score, breed_pred` và một cặp cột `_true`, `_pred` cho từng đặc điểm. Dòng bị từ chối để trống dự đoán giống và đặc điểm. |
| Đầu ra chỉ số | `results/appearance/metrics.csv` | `split, group, task, metric, n, value`. |

`split` có giá trị `train`, `val` hoặc `test`. `gate_split` có giá trị `fit`, `calibration`, `test` hoặc để trống. Cột `group_id` dùng chung cho các ảnh đã xác định chụp cùng một thú cưng hoặc có nội dung gần trùng để giữ chúng trong cùng tập. Với ảnh giống lai hoặc ảnh không có chó mèo, để trống `breed`.

Ví dụ từ bảng nhãn có thể tra qua ID [beagle_155](../data/appearance/processed/images/beagle_155.png).

```csv
image_id,ear_shape,coat_length,white_patch
beagle_155,drooping,short,yes
```

Pipeline huấn luyện và demo dùng cùng phép xử lý ảnh. Các tệp ảnh PNG là đầu ra của chạy theo lô trên bộ dữ liệu. Ảnh người dùng tải lên demo được xử lý trong bộ nhớ và trả kết quả dưới dạng JSON.

## 4. Huấn luyện và kiểm tra phạm vi

1. **Mô hình giống.** Giữ cố định các tầng trích đặc trưng của ResNet-50 từ `models/clean.pt`, tính trung bình theo không gian và chuẩn hóa vector 2.048 chiều về độ dài 1. Huấn luyện lại đầu Softmax cho 37 giống. Chọn C trong 10, 100, 1.000 theo log loss trên validation. Trọng số các đầu và ngưỡng nằm trong `models/appearance/heads.npz`.
2. **Đặc điểm.** Huấn luyện một Logistic Regression nhị phân cho mỗi đặc điểm trên vector ảnh. Chọn ngưỡng hiển thị riêng từng đặc điểm trên validation. So với mốc tra đặc điểm phổ biến theo giống dự đoán, thống kê từ tập train. Kiểm tra riêng các ảnh cùng giống nhưng có đặc điểm khác nhau.
3. **Quyết định từ chối.** Dùng Logistic Regression với hai đầu vào gồm log-odds của điểm Softmax lớn nhất và độ tương đồng cosine cao nhất với 37 tâm giống tính trên train. Chuẩn hóa hai đầu vào theo phần `fit`. Chọn ngưỡng thấp nhất đủ từ chối ít nhất 90% ảnh thuộc giống lạ trong phần `calibration`, lấy trung điểm giữa hai điểm liên tiếp tại ranh giới. Cố định ngưỡng trước khi đo test. Mốc đối chứng dùng riêng điểm Softmax lớn nhất với cùng quy tắc chọn ngưỡng. [Mốc Softmax cho phát hiện ảnh ngoài phân phối](https://arxiv.org/abs/1610.02136)
4. **Chia dữ liệu.** Giữ tập test Oxford chính thức. Chia validation Oxford thành các phần rời nhau để chọn checkpoint và ngưỡng đặc điểm, học bộ từ chối và chọn ngưỡng từ chối. Với ảnh ngoài danh sách, giữ nguyên cả một giống trong cùng một tập để test có giống chưa gặp khi học và chọn ngưỡng. Rà trùng ảnh, ảnh gần trùng và tên giống đồng nghĩa trước khi chốt các tập.

## 5. Tiêu chí kiểm tra và bàn giao

| Hạng mục | Cách kiểm tra |
| --- | --- |
| Dữ liệu | Truy từ một dòng dự đoán về ảnh đã xử lý, ảnh gốc và nhãn. Kiểm tra ảnh PNG đúng kích thước, nối được nhãn qua ID và có trạng thái rõ ràng cho ảnh lỗi. |
| Nhận diện giống | Báo Top-1 trên toàn bộ ảnh thuộc 37 giống, tính cả ảnh bị từ chối là chưa nhận diện đúng. Báo thêm Top-1 trên ảnh được chấp nhận và đối chiếu với [kết quả hiện tại](../results/test.csv). |
| Đặc điểm ngoại hình | Báo Macro-F1, số mẫu mỗi giá trị và tỷ lệ “Chưa đủ chắc” cho từng đặc điểm. Tính riêng chất lượng mô hình trên ảnh có nhãn rõ và tỷ lệ ảnh được hiển thị đặc điểm trong demo. |
| Từ chối | Mốc đề xuất trên validation là từ chối ít nhất 90% ảnh chó mèo thuộc giống ngoài tập và chấp nhận ít nhất 90% ảnh thuộc 37 giống. Báo lại cả hai tỷ lệ trên test, kèm số mẫu và kết quả từng nhóm. Nếu chưa đạt đồng thời hai mốc, ưu tiên giảm số ảnh ngoài tập bị chấp nhận và trình bày mức đánh đổi trước khi đưa vào demo. |
| Demo | Kiểm tra tải ảnh hợp lệ, ảnh bị từ chối, tệp lỗi và tải ảnh mới ngay sau ảnh đã có dự đoán. API trả `accepted` kèm `top` và `attributes`, hoặc `rejected` kèm thông báo. |

Mốc từ chối đo được trên tập kiểm tra đã xác minh. Ảnh một giống chưa học có ngoại hình rất giống một giống đã học vẫn có thể bị chấp nhận. Ảnh của giống đã học bị che khuất hoặc quá mờ cũng có thể bị từ chối.

## 6. Đọc kết quả

Trong [bảng chỉ số](../results/appearance/metrics.csv), lọc `split=test` để xem kết quả cuối. Với từng đặc điểm, nhóm `clear` đo trên nhãn rõ, `breed_baseline` dùng giá trị phổ biến theo giống, `within_breed` đo trên nhóm có hai giá trị trong cùng giống và `displayed` đo trên các dự đoán thực sự được hiển thị có nhãn rõ. Mẫu số của từng phép đo nằm trong cột `n`.

Trong [bảng dự đoán](../results/appearance/predictions.csv), ô nhãn thật trống nghĩa là ảnh chưa được gán nhãn. Giá trị `unclear` ở nhãn thật cho biết đặc điểm khó quan sát. Ở cột dự đoán, giá trị này cho biết điểm của mô hình chưa đạt ngưỡng hiển thị đã chọn trên validation. Các cột dự đoán để trống khi ảnh bị từ chối.

## 7. Kết quả thực nghiệm

### Kiểm tra phạm vi

Trên phần hiệu chỉnh, hai cách cùng từ chối 79/87 ảnh giống lạ. Mô hình Logistic Regression chấp nhận 161/213 ảnh thuộc 37 giống, còn mốc Softmax chấp nhận 160/213. Chọn Logistic Regression và cố định ngưỡng 0,7943 trước khi chấm test. [Cấu hình và ngưỡng đầy đủ](../results/appearance/selection.json)

| Hành vi trên test | Logistic Regression | Mốc Softmax |
| --- | ---: | ---: |
| Chấp nhận ảnh thuộc 37 giống | 70,80% (2.621/3.702) | 70,66% |
| Từ chối giống lạ | 92,63% (88/95) | 95,79% |
| Từ chối chó lai | 88,89% (8/9) | 77,78% |
| Từ chối ảnh không có chó mèo | 100% (13/13) | 100% |

Trên test, mốc Softmax loại được thêm 3 ảnh giống lạ. Logistic Regression loại được thêm 1 ảnh chó lai. Trong 7 ảnh giống lạ được nhận nhầm, 4 ảnh là mèo Ocicat, gồm 3 ảnh được gán Bengal và 1 ảnh được gán Egyptian Mau. Cỡ mẫu chó lai và ảnh khác còn nhỏ. Tỷ lệ chấp nhận các giống đã học trên Wikimedia Commons là 17/33, thấp hơn tỷ lệ 2.604/3.669 trên Oxford.

### Nhận diện giống trên Oxford

Trước khi lọc, độ chính xác Top-1 là 93,13%. Thí nghiệm đa nhiệm trước đây đạt 94,11% với hai mạng. Phiên bản mới từ chối 1.065 ảnh Oxford, đoán đúng 2.564 ảnh và đoán sai 40 ảnh. Top-1 đạt 98,46% trong 2.604 ảnh được chấp nhận và 69,88% khi tính trên cả 3.669 ảnh. [Kết quả từng phương pháp](../results/appearance/metrics.csv) · [Thí nghiệm trước](../results/test.csv)

### Đặc điểm ngoại hình

Các điểm dưới đây tính trên ảnh test có nhãn rõ của từng đặc điểm, trước khi áp dụng ngưỡng hiển thị và từ chối. Mốc tra theo giống dùng giống dự đoán cùng thống kê nhãn trên train.

| Đặc điểm | Số ảnh có nhãn rõ | Macro-F1 đọc ảnh | Macro-F1 tra theo giống | Ngưỡng hiển thị |
| --- | ---: | ---: | ---: | ---: |
| Dáng tai | 69 | 100,00% | 98,53% | 0,75 |
| Độ dài lông | 66 | 100,00% | 100,00% | 0,55 |
| Mảng lông trắng | 65 | 90,59% | 90,59% | 0,70 |

Chỉ có 2 ảnh trong nhóm cùng giống nhưng khác dáng tai và 2 ảnh trong nhóm khác độ dài lông. Với mảng trắng, nhóm này có 8 ảnh, mô hình đọc ảnh đạt Macro-F1 61,90% và mốc tra theo giống đạt 46,67%. Cần thêm ảnh cùng giống có ngoại hình khác nhau để kiểm tra khả năng tổng quát hóa.

### Thử qua Flask

| ID | Kết quả của `POST /predict` |
| --- | --- |
| `Bengal_192` | Chấp nhận, đoán Bengal, tai dựng, lông ngắn, không thấy mảng lông trắng. |
| `samoyed_191` | Chấp nhận, đoán Samoyed, lông dài. Dáng tai hiện “Chưa đủ chắc”. |
| `boxer_59` | Chấp nhận nhưng đoán nhầm American Bulldog. |
| `Maine_Coon_268` | Từ chối nhầm ảnh thuộc 37 giống. |
| `commons_30820462`, `commons_57529349`, `commons_34928622` | Từ chối ảnh Great Dane, Cockapoo và ảnh trái cây. Phản hồi chỉ có trạng thái, thông báo và thời gian. |
