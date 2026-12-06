# Huấn luyện mô hình tách nền riêng

Ứng dụng **Tách Nền AI** chạy hoàn toàn offline và có thể dùng thêm mô hình ONNX
do bạn tự huấn luyện. Thư mục này chứa pipeline PyTorch tối giản để:

1. Huấn luyện mô hình tách nền trên ảnh thực tế của doanh nghiệp.
2. Xuất sang ONNX + tạo manifest.
3. Cài trực tiếp vào ứng dụng (hoặc nhập thủ công qua giao diện).

Mô hình mặc định trong repo là **U²-Net / IS-Net** (giấy phép Apache-2.0) chạy
bằng ONNX Runtime. Bạn chỉ cần huấn luyện thêm khi ảnh đầu vào có đặc thù riêng
(ví dụ: sản phẩm trên nền studio, túi xách, giày, linh kiện, ảnh chụp từ điện thoại
của cửa hàng…).

---

## 1. Chuẩn bị môi trường

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r training/requirements.txt
```

Nếu có GPU NVIDIA, cài bản PyTorch CUDA tương ứng từ
<https://pytorch.org/get-started/locally/> để huấn luyện nhanh hơn nhiều.

- GPU 6 GB: `--size 512 --batch 4`
- GPU 8 GB trở lên: `--size 512 --batch 8` hoặc `--size 768 --batch 4`
- Chỉ có CPU: giảm `--size 384 --batch 4 --epochs 30`, mỗi epoch sẽ lâu hơn.

Khuyến nghị **100–500 cặp ảnh** cho một dạng sản phẩm/ánh sáng ổn định. Có thể
bắt đầu với 30–50 ảnh để thử quy trình, sau đó bổ sung ảnh sai (false positive /
false negative) và huấn luyện tiếp bằng `--resume`.

---

## 2. Cấu trúc dữ liệu

```
dataset/
  train/
    images/
      sp-001.jpg
      sp-002.png
      ...
    masks/
      sp-001.png     ← cùng tên với ảnh
      sp-002.png
  val/               ← không bắt buộc; nếu thiếu sẽ tự chia 90/10
    images/
    masks/
```

Mask là ảnh **xám 8-bit cùng kích thước** với ảnh gốc:

- trắng (255) = chủ thể cần giữ
- đen (0) = nền cần xoá
- xám (1–254) = alpha bán phần (tóc, lông, khói, thuỷ tinh…)

> Nếu ảnh gốc là JPG nhưng mask là PNG vẫn được; chỉ cần **tên tệp không tính
> phần mở rộng** trùng nhau.

### Cách tạo mask nhanh

1. Dùng chính ứng dụng Tách Nền AI xuất PNG trong suốt.
2. Mở PNG trong GIMP / Photoshop / Photopea, sửa các vùng sai bằng cọ trắng/đen.
3. Xuất mask thành PNG (nền đen, chủ thể trắng) — hoặc giữ nguyên alpha PNG.

Khi sửa mask, ưu tiên đúng **vùng viền** và các chi tiết mảnh; vùng nền phẳng có
thể xử lý nhanh bằng công cụ chọn màu.

---

## 3. Huấn luyện

```powershell
python training/train.py --data dataset --output runs/san-pham-01 --epochs 40 --size 512 --batch 8 --lr 0.001 --workers 4
```

Kết quả trong `runs/san-pham-01/`:

- `best.pt` — checkpoint có `val dice` tốt nhất
- `last.pt` — checkpoint epoch cuối
- `training-log.csv` — loss/dice/iou theo epoch
- `training-config.json` — kích thước + chuẩn hoá để xuất ONNX

Các tham số đáng chú ý:

| Tham số | Ý nghĩa |
| --- | --- |
| `--size` | Độ phân giải huấn luyện; 512 là cân bằng tốc độ/chất lượng |
| `--batch` | Số ảnh mỗi bước; giảm nếu hết VRAM |
| `--lr` | 1e-3 với AdamW; dùng 2e-4 khi `--resume` |
| `--patience` | Dừng sớm khi val dice không tăng sau N epoch |
| `--no-pretrained` | Không tải trọng số ImageNet (dùng khi offline hoàn toàn) |

Tiếp tục huấn luyện từ checkpoint:

```bash
python training/train.py --data dataset --output runs/san-pham-01 --resume runs/san-pham-01/best.pt --epochs 20 --lr 0.0002
```

**Mẹo:** thêm ảnh vào đúng thư mục `train/images` + `train/masks` rồi chạy lại
`--resume` sẽ cải thiện các trường hợp mô hình còn sai. Không cần huấn luyện lại
từ đầu.

---

## 4. Xuất ONNX và cài vào ứng dụng

```powershell
python training/export_onnx.py --checkpoint runs/san-pham-01/best.pt --output runs/san-pham-01/export --name "Mô hình sản phẩm 01" --install
```

`--install` chép `model.onnx` + `model.json` vào:

```
%LOCALAPPDATA%\RemoveBg\models\custom\<id>\
```

Mở lại ứng dụng Rust + egui, mô hình sẽ xuất hiện trong danh sách **Mô hình AI**.
Mô hình được lưu ở `%LOCALAPPDATA%\RemoveBg\models`.

Nếu triển khai máy khác (kể cả máy offline), chỉ cần copy thư mục chứa
`model.onnx` + `model.json` vào đúng đường dẫn trên, hoặc dùng nút
**“Nhập mô hình ONNX”** trong ứng dụng.

### Manifest

```json
{
  "Id": "mo-hinh-san-pham-01",
  "Name": "Mô hình sản phẩm 01",
  "FileName": "model.onnx",
  "InputWidth": 512,
  "InputHeight": 512,
  "Mean": [0.485, 0.456, 0.406],
  "Std": [0.229, 0.224, 0.225],
  "PostProcess": "MinMax",
  "OutputName": "mask",
  "Invert": false
}
```

`PostProcess` nhận một trong các giá trị:

- `MinMax` — chuẩn hoá min-max (U²-Net, IS-Net, mô hình trong repo này)
- `Sigmoid` — đầu ra là logits
- `SigmoidMinMax` — sigmoid rồi min-max (BiRefNet)
- `None` — đầu ra đã nằm trong 0..1

---

## 5. Dùng mô hình ONNX khác

Ứng dụng có thể nhập bất kỳ mô hình segmentation ONNX nào có:

- 1 input `float32` dạng NCHW, kích thước tĩnh (ví dụ 320×320, 512×512, 1024×1024)
- 1 output mask 2 chiều (ví dụ `1×1×H×W`)
- đầu ra là xác suất 0..1 hoặc logits (chọn đúng hậu xử lý)

Khi nhập qua giao diện, chọn:

- **Chuẩn hoá**: ImageNet / nửa khoảng (trừ 0.5) / 0..1 / [-1, 1]
- **Hậu xử lý**: theo mô hình gốc
- **Tên output**: bỏ trống nếu mô hình chỉ có một output

---

## 6. Lưu ý pháp lý & dữ liệu

- U²-Net và IS-Net/DIS: giấy phép **Apache-2.0** (xem link trong ứng dụng).
- Mô hình bạn tự huấn luyện thuộc quyền của bạn; hãy kiểm tra quyền sử dụng của
  ảnh huấn luyện.
- Toàn bộ quá trình huấn luyện và suy luận chạy cục bộ; không gửi ảnh ra dịch vụ
  đám mây.
- Nếu dữ liệu là ảnh khách hàng, nên có thoả thuận cho phép dùng để cải thiện
  mô hình nội bộ.
