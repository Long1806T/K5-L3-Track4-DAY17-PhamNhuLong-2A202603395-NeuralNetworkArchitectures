# Báo cáo Day 17 · MLP, CNN và cải tiến

Mọi lượt chạy dùng `n_train = 55000`, 2 epoch, trên CPU. Số liệu lấy từ `results.csv`. Accuracy được ghi dưới dạng tỉ lệ.

## 1. MLP và CNN: số tham số và `val_acc`

| Model | params | val_acc (3 seed) | test_acc (3 seed) |
|---|---|---|---|
| raw_mlp `default` | 50,890 | 0.9523 ± 0.0041 | 0.9583 |
| cnn `w8-flatten` | 9,098 | 0.9809 ± 0.0012 | 0.9847 ± 0.0011 |

CNN có ít tham số hơn MLP khoảng 5.6 lần nhưng `val_acc` cao hơn khoảng 2.9 điểm phần trăm.

Lý do nằm ở việc dùng chung kernel. Mỗi lớp conv chỉ học một bộ kernel 3×3 rồi áp dụng bộ kernel đó cho mọi vị trí trong ảnh, vì `unfold` biến mỗi ô 3×3 thành một cột và cùng một ma trận `w` nhân với tất cả các cột. Nhờ vậy:

- Số tham số không phụ thuộc kích thước ảnh.
- Một nét gạch học được ở góc trái cũng dùng lại được ở góc phải.

Ngược lại, MLP cần một trọng số riêng cho mỗi cặp (pixel, neuron), nên tốn nhiều tham số hơn mà vẫn phải học lại cùng một nét ở từng vị trí.

## 2. Xáo pixel (seed 0)

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Thay đổi |
|---|---|---|---|
| raw_mlp | 0.9482 | 0.9528 | +0.46 điểm (không đổi đáng kể) |
| cnn w8-flatten | 0.9818 | 0.9456 | −3.62 điểm |

Với MLP, phép xáo chỉ đổi thứ tự các đầu vào của lớp fully-connected đầu tiên. MLP vốn không dùng thông tin láng giềng, nên một hoán vị cố định là tương đương về mặt mô hình và độ chính xác gần như giữ nguyên (chênh 0.46 điểm nằm trong dao động giữa các seed).

CNN thì giả định các pixel gần nhau có liên quan. Kernel 3×3 và max-pool khai thác chính vị trí tương đối đó. Khi xáo pixel, các ô 3×3 chỉ còn là những pixel ngẫu nhiên xa nhau, cấu trúc cục bộ mất đi, nên CNN giảm 3.6 điểm và còn kém cả MLP (0.9456 so với 0.9528). Như vậy lợi thế của CNN đến từ thiên kiến cục bộ (inductive bias), không phải từ việc có nhiều tham số hơn.

## 3. Các thay đổi ở seed 0

Mốc so sánh là CNN gốc ở seed 0 với `val_acc = 0.9818`, nên ngưỡng giữ lại là `0.9818 − 0.005 = 0.9768`.

| Cấu hình (seed 0) | val_acc | val_shift4 | params | p95_ms | train_s | Qua ngưỡng? |
|---|---|---|---|---|---|---|
| cnn w8-flatten (gốc) | 0.9818 | 0.6140 | 9,098 | 0.631 | 16.6 | mốc |
| cnn `--augment 2` | 0.9802 | **0.9094** | 9,098 | 0.339 | 16.5 | có |
| cnn `--bn` | 0.9816 | 0.6416 | 9,146 | 0.523 | 17.6 | có |
| cnn `--head gap` | 0.6614 | 0.6486 | 1,418 | 0.178 | 16.0 | không |
| lstm (kiến trúc khác) | 0.9698 | 0.4982 | 24,714 | 0.259 | 7.3 | không |
| cnn_attn (kiến trúc khác) | 0.9782 | 0.8680 | 15,306 | 0.928 | 23.8 | có |

**Đánh đổi giữa các kiến trúc khác với CNN gốc:**

- **LSTM** đọc ảnh theo 28 hàng. Nó train nhanh hơn CNN (7.3 s so với 16.6 s) vì chỉ có 28 bước tuần tự với phép nhân ma trận lớn. Tuy vậy, LSTM có gấp khoảng 2.7 lần tham số, `val_acc` thấp hơn 1.2 điểm và `val_shift4` chỉ còn 0.498. Lý do là mỗi hàng được nhân với một ma trận cố định theo cột, nên khi dịch ngang 4 pixel thì đầu vào của mọi bước đều thay đổi.
- **cnn_attn** (conv stem rồi self-attention trên 49 vị trí) chịu dịch tốt hơn hẳn CNN gốc: `val_shift4` 0.868 so với 0.614, vì attention gộp thông tin theo nội dung chứ không gắn chặt với vị trí như lớp flatten. Cái giá là tham số gấp 1.7 lần, p95 chậm hơn khoảng 1.5 lần (0.93 ms) và thời gian train dài hơn 43%.

**Về các thay đổi Hướng A:**

- **`--head gap`** mất quá nhiều thông tin: chỉ còn 16 kênh trung bình, khoảng 1.4k tham số, nên `val_acc` chỉ đạt 0.66 sau 2 epoch.
- **`--bn`** gần như không đổi so với CNN gốc.
- **`--augment 2`** giữ nguyên số tham số và độ trễ nhưng tăng `val_shift4` lên gần 30 điểm, vì model được thấy chữ số lệch ngay trong lúc train.

## 4. Cấu hình chọn và rủi ro

**Cấu hình chọn: `cnn` với config `w8-flatten-aug2`** (lệnh `python train.py --model cnn --augment 2`).

**Lý do chọn:** trong ba cấu hình qua ngưỡng `val_acc ≥ 0.9768` (aug2, bn, cnn_attn), cấu hình này có `val_shift4` cao nhất (0.9094). Việc chọn chỉ dựa trên tập val; số đo test bên dưới chỉ dùng để báo cáo.

Số đo qua 3 seed (0, 1, 2), dạng trung bình ± độ lệch chuẩn, đơn vị %:

| | val_acc | val_shift4 | test_acc | shift2_acc | shift4_acc |
|---|---|---|---|---|---|
| CNN gốc `w8-flatten` | 98.09 ± 0.12 | 60.33 ± 1.40 | 98.47 ± 0.11 | 95.29 ± 0.66 | 62.82 ± 1.45 |
| **CNN `w8-flatten-aug2`** | 97.91 ± 0.10 | 90.11 ± 0.74 | **98.50 ± 0.08** | **97.73 ± 0.09** | **91.05 ± 0.60** |

So cùng seed, `val_acc` giảm khoảng 0.2 điểm (từ 98.09 xuống 97.91). Mức giảm này lớn hơn độ lệch chuẩn một chút nhưng vẫn trong ngưỡng 0.5 điểm, và `test_acc` gần như không đổi (98.50 so với 98.47).

Đổi lại, độ chính xác trên ảnh dịch 4 pixel ở test tăng từ 62.8% lên 91.1% (+28 điểm), lớn hơn rất nhiều so với độ lệch chuẩn. Số tham số (9,098), độ trễ dự đoán (p95 khoảng 0.34–0.41 ms) và thời gian train (khoảng 17 s) không đổi, vì augmentation chỉ tác động lúc train.

**Rủi ro khi dùng thực tế:** augmentation chỉ dịch tối đa ±2 pixel theo cả hai trục. Thực tế còn có dịch lớn hơn, xoay, thay đổi tỉ lệ, nét dày hoặc mảnh, nền không đen, hay ảnh chụp từ camera. Ngay ở mức dịch 4 pixel, độ chính xác vẫn thấp hơn ảnh gốc khoảng 7.5 điểm. Với dữ liệu lệch phân phối như vậy, model có thể sai mà vẫn tự tin. Cần kiểm thử trên dữ liệu thật và cân nhắc chuẩn hoá ảnh (căn giữa theo khối lượng) hoặc augmentation rộng hơn.

## Bonus · Diffusion (TinyUNet, 349,633 tham số, 3 epoch, GPU)

| Số lần gọi mạng | Giây cho 64 ảnh | ms mỗi lần gọi | Ảnh |
|---|---|---|---|
| 200 | 1.64 | 8.2 | `samples_200.png`: nét rõ, phần lớn đọc được là chữ số |
| 20 | 0.20 | 9.8 | `samples_20.png` |
| 5 | 0.03 | 5.4 | `samples_5.png`: mờ, nhoè, nhiều nét đứt |

Thời gian sinh ảnh tỉ lệ gần tuyến tính với số lần gọi mạng: 200 lần gọi chậm hơn 20 lần gọi khoảng 8 lần, vì mỗi bước là một lượt forward U-Net, còn chi phí mỗi lần gọi gần như không đổi. Giảm số bước giúp sinh ảnh nhanh hơn nhưng làm chất lượng giảm rõ ở 5 bước.
