# removeBG Tách Nền AI — Rust + egui

Ứng dụng Windows tự động tách nền ảnh, viết bằng **Rust + egui**, suy luận
**ONNX Runtime cục bộ**. Không gọi API AI, không gửi ảnh ra ngoài, phù hợp doanh
nghiệp siêu nhỏ cần xử lý ảnh sản phẩm và giữ dữ liệu tại Việt Nam.


![Chọn object và sửa bằng cọ](docs/screenshot-selection.png)

![Zoom và di chuyển vùng xem](docs/screenshot-zoom.png)

![Chọn định dạng xuất PNG/JPG/PSD/PDF](docs/screenshot-export.png)

![Banner quảng cáo đầu cột xem](docs/screenshot-banner.png)

![Đường bo ngoài object](docs/screenshot-rust.png)

## Tính năng

- Giao diện tối tiếng Việt, kéo-thả ảnh/thư mục, thư viện ảnh.
- Tách nền hàng loạt bằng **U²-Net Lite / U²-Net / IS-Net** (ONNX).
- Tải model một lần, kiểm tra MD5; sau đó chạy hoàn toàn offline.
- Xem **Kết quả / So sánh / Ảnh gốc**.
- **Zoom / di chuyển vùng xem**:
  - `Click trái` (công cụ **Zoom**): zoom vào quanh điểm bấm.
  - `Ctrl+click trái`: thu nhỏ dần.
  - Giữ `Space` + kéo chuột: di chuyển vùng đang xem.
  - Nút `−` / `+` / **Vừa khung** và phần trăm zoom trên thanh xem.
- **Vùng chọn object**:
  - Bấm **Chọn object**, click vào object để tạo vùng chọn theo component liên thông.
  - `Shift+click` để cộng thêm object/vùng khác.
  - **Chọn tất cả**, **Bỏ chọn**, **Đảo vùng chọn**.
  - Vùng chọn hiển thị bằng viền cyan + nền tint nhẹ.
- **Sửa thủ công bằng cọ** như Photoshop:
  - **Xóa nền** vùng AI còn sót.
  - **Khôi phục gốc** vùng bị xoá nhầm.
  - Kích thước cọ + độ cứng cọ.
  - Khi có vùng chọn, cọ **chỉ tác dụng trong vùng chọn**; đảo vùng chọn để làm việc ngoài object.
  - `Ctrl+Z` hoàn tác, `Ctrl+Y`/`Ctrl+Shift+Z` làm lại.
- **Đường bo ngoài chủ thể**:
  - Bật/tắt, chọn màu.
  - **Khoảng cách** giữa object và đường bo (0–150 px).
  - **Độ dày** đường bo (1–60 px).
  - Đường bo tự cập nhật khi sửa cọ và khi xuất ảnh.
- **Tăng chất lượng ảnh** (công cụ riêng, tách biệt với tách nền):
  - Siêu phân giải **Real-ESRGAN General ×4** (ONNX), chạy CPU theo từng ô.
  - Làm nét, giảm nhiễu và vỡ khối JPEG cho ảnh chất lượng thấp.
  - Xem **Kết quả / So sánh / Ảnh gốc**, zoom/pan, lưu PNG hoặc JPG.
- **Banner quảng cáo** đầu cột xem, đọc từ `banner.json`; click mở website,
  có nút ẩn/hiện và hỗ trợ ảnh cục bộ hoặc URL.
- Tinh chỉnh: ngưỡng alpha, làm mềm viền, co/giãn, guided-filter refine.
- Xuất **PNG / JPG / PSD / PDF**, nền trong suốt / màu / ảnh.
  - **PSD**: một layer RGBA, giữ vùng trong suốt để mở lại trong Photoshop.
  - **PDF**: một trang A4, ảnh canh giữa; nền trong suốt được giữ bằng alpha mask.
- Nhập mô hình ONNX tự huấn luyện; dùng chung manifest với pipeline Python.
- Lưu cấu hình; cache kết quả tạm, tự xoá khi thoát.

## Chạy ngay

Bản build sẵn nằm trong `rust/publish/`:

```powershell
.\rust\publish\reMoveBG.exe
```

Mở ảnh và xử lý ngay:

```powershell
.\rust\publish\reMoveBG.exe "D:\anh\san-pham.jpg" --process
```

Tùy chọn tự động cho demo/automation: `--select-all` chọn toàn bộ object sau khi xử lý.

```powershell
.\rust\publish\reMoveBG.exe "D:\anh\san-pham.jpg" --process --select-all
```

Yêu cầu: Windows 10/11 x64. Không cần .NET, không cần đăng ký tài khoản.
Bản publish có kèm **`vc_redist.x64.exe`**; nếu máy thiếu Visual C++ Runtime,
ứng dụng hiện nút **Cài VC++ Runtime** để chạy bộ cài này (cần UAC).

## Build

Xem chi tiết [`rust/README.md`](rust/README.md). Tóm tắt môi trường đã kiểm tra:

- Rustup + toolchain `stable-x86_64-pc-windows-gnu`
- MinGW-w64 (WinLibs) **trong đường dẫn không có dấu cách**, ví dụ
  `D:\Apps\removeBg\tools\mingw64\bin` hoặc `D:\mingw64\bin`
  (bản WinGet nằm trong `C:\Users\...` thường có dấu cách và gây lỗi `ld`)
- `onnxruntime.dll` (Windows x64, API 1.24+) cạnh file exe
- `cargo build --release`
- `cargo test --release`
- `powershell -File rust/build.ps1` (tự dò MinGW, dừng app đang chạy, ghi `rust/build.log`)
- `powershell -File rust/publish.ps1 -MingwPath "D:\mingw64\bin"`

Các DLL cần thiết (`onnxruntime.dll`, `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`)
đã có trong `rust/publish`.

## Cấu trúc

```
rust/                 Ứng dụng Rust + egui
rust/src/app.rs       giao diện, preview, zoom/pan, banner, cọ vẽ, đường bo
rust/src/banner.rs    đọc JSON/ảnh banner, cache, mở link quảng cáo
rust/src/worker.rs    luồng nền xử lý ảnh / tải model / xuất ảnh
rust/src/segmentation.rs ONNX Runtime + tiền/hậu xử lý mask
rust/src/enhance.rs   siêu phân giải ảnh (Real-ESRGAN), chia ô + ghép
rust/src/outline.rs   đường bo ngoài (distance transform)
rust/src/brush.rs     cọ alpha, undo/redo, cache
rust/src/imageops.rs  đọc/ghi ảnh, resize, orientation, nền
rust/src/model.rs     catalog + tải + manifest
training/             PyTorch: dataset, train, export ONNX
scripts/              Tải sẵn model cho máy offline
docs/                 Ảnh giao diện, hướng dẫn triển khai
```

## Dữ liệu & offline

| Dữ liệu | Vị trí |
| --- | --- |
| Mô hình | `%LOCALAPPDATA%\RemoveBg\models` |
| Cấu hình | `%LOCALAPPDATA%\RemoveBgRust\settings.json` |
| Cache kết quả | `%TEMP%\RemoveBgRust\session-…` |
| Cache banner | `%LOCALAPPDATA%\RemoveBgRust\banner-cache` |
| Log lỗi | không gửi telemetry; lỗi hiển thị trong ứng dụng |

- Mặc định banner dùng file cục bộ nên vẫn chạy offline. Ứng dụng chỉ dùng
  Internet khi tải mô hình hoặc khi bạn cấu hình banner bằng URL.
- Triển khai offline 100%:
  ```powershell
  powershell -File scripts/download-models.ps1
  ```
  rồi chép `%LOCALAPPDATA%\RemoveBg\models` sang máy đích cùng đường dẫn.
- Hướng dẫn triển khai: [`docs/trien-khai-noi-bo.md`](docs/trien-khai-noi-bo.md).

## Huấn luyện thêm

```powershell
pip install -r training/requirements.txt
python training/train.py --data dataset --output runs/san-pham --epochs 40 --size 512 --batch 8
python training/export_onnx.py --checkpoint runs/san-pham/best.pt --output runs/san-pham/export --name "Mô hình sản phẩm" --install
```

Mô hình mới xuất hiện trong danh sách **Mô hình AI** của ứng dụng Rust.

## Zoom & di chuyển — cách dùng

1. Chọn ảnh, thanh xem hiển thị phần trăm zoom hiện tại.
2. Chọn công cụ **Zoom** (mặc định) rồi `click trái` vào vùng cần xem kỹ.
   Ảnh phóng to dần quanh đúng điểm bấm.
3. `Ctrl+click trái` để thu nhỏ dần; về 100% thì ảnh tự vừa khung.
4. Giữ `Space` + kéo chuột để di chuyển vùng xem khi đang phóng to.
5. Bấm **Vừa khung** (hoặc nút `−` đến 100%) để trở lại toàn ảnh.

Zoom áp dụng cho cả **Kết quả / So sánh / Ảnh gốc**. Khi đang dùng cọ hoặc
chọn object, thao tác chuột vẫn theo công cụ đó; giữ `Space` để tạm chuyển sang
di chuyển vùng xem.

## Vùng chọn object — cách dùng

1. Chọn ảnh đã tách nền.
2. Bấm **Chọn object**, sau đó click vào phần object đục trên ảnh kết quả.
3. `Shift+click` để cộng thêm vùng/object khác; hoặc bấm **Chọn tất cả**.
4. Bấm **Xóa nền** hoặc **Khôi phục gốc**; cọ chỉ tác dụng bên trong vùng chọn.
5. **Đảo vùng chọn** để chuyển sang làm việc ngoài object (ví dụ xoá nền còn sót).
6. **Bỏ chọn** để cọ tác dụng trên toàn ảnh như trước.

Vùng chọn không được lưu vào cache/ảnh xuất; nó chỉ là mặt nạ giới hạn thao tác
trong phiên sửa hiện tại.

## Định dạng xuất — PSD & PDF

Chọn định dạng trong mục **XUẤT ẢNH**:

| Định dạng | Nội dung |
| --- | --- |
| **PNG** | Ảnh RGBA, giữ nền trong suốt khi tắt đường bo. |
| **JPG** | Ảnh làm phẳng, chất lượng chỉnh bằng slider. |
| **PSD** | Một layer RGBA đúng kích thước ảnh; mở lại bằng Photoshop vẫn còn vùng trong suốt. |
| **PDF** | Một trang A4 (dọc/ngang theo ảnh), ảnh canh giữa, giữ alpha bằng SMask. |

- **Lưu ảnh đang chọn**: hộp thoại có bộ lọc PNG / JPEG / PSD / PDF; phần mở rộng
  tệp quyết định định dạng thực tế.
- **Xuất tất cả ảnh**: dùng định dạng đang chọn, mỗi ảnh tạo một tệp riêng
  (`tên_nobg.psd`, `tên_nobg.pdf`, …) trong thư mục xuất.
- Đường bo ngoài và nền màu/ảnh vẫn được áp dụng trước khi ghi PSD/PDF.

## Đường bo ngoài — cách dùng

1. Chọn ảnh đã tách nền.
2. Mục **ĐƯỜNG BO NGOÀI**: bật “Tạo đường bo quanh chủ thể”.
3. Chỉnh **Khoảng cách** (ô trống giữa object và đường bo) và **Độ dày**.
4. Chọn màu đường bo (trắng/đen/teal/cam hoặc nhập mã hex).
5. Preview và ảnh xuất cập nhật ngay; đường bo được tính lại sau mỗi nét cọ.

Đường bo dùng **distance transform** (khoảng cách Euclid) nên bo tròn tự nhiên
quanh object, không bị vuông như phép giãn mask thông thường.

## Tăng chất lượng ảnh — cách dùng

Công cụ này **tách biệt** với tách nền: bấm nút **Tăng chất lượng** trên thanh
tiêu đề để chuyển chế độ.

1. Bấm **Chọn ảnh** (hoặc kéo-thả ảnh vào cửa sổ).
2. Chọn mô hình **Real-ESRGAN General ×4**; nếu chưa có, bấm **Tải xuống** (4,9 MB).
3. Chọn **đầu ra ×2 / ×4** và **kích thước ô** (ô nhỏ = ít RAM, chậm hơn).
4. Bấm **Tăng chất lượng** và chờ; thanh tiến trình hiển thị tiến độ, có thể **Dừng**.
5. Xem **So sánh** (kéo thanh giữa) rồi **Lưu ảnh** (PNG/JPG).

Ảnh được phóng theo hệ số mô hình (mặc định ×4). Giới hạn kết quả là **8192 px**
mỗi cạnh để tránh tràn RAM trên CPU; ảnh lớn hơn cần giảm kích thước gốc.

## Giới hạn

- Chỉ CPU (ONNX Runtime). Chưa bật DirectML/CUDA.
- Tăng chất lượng ảnh ×4 chạy CPU: ảnh lớn có thể mất vài chục giây; kết quả
  giới hạn 8192 px mỗi cạnh.
- Định dạng: JPG, PNG, WebP, BMP, TIFF.
- Zoom bằng click/Ctrl+click và pan bằng `Space` + kéo; chưa hỗ trợ zoom bằng con lăn chuột.
- Banner mặc định dùng file cục bộ; nếu trỏ URL cần Internet cho lần tải đầu.
- Build Rust dùng GNU + MinGW; hướng dẫn trong `rust/README.md`.

## Giấy phép

Xem [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md). Mô hình U²-Net / IS-Net:
Apache-2.0; ONNX Runtime: MIT; egui/eframe: MIT.

## Liên hệ

- Website: [vtools.vn](https://vtools.vn)
- Ứng dụng: removeBG Tách Nền AI — Rust + egui