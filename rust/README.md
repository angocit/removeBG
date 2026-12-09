# Tách Nền AI — Rust + egui

Ứng dụng Windows native viết bằng **Rust + egui**, suy luận **ONNX Runtime**
(CPU) hoàn toàn cục bộ. Đây là phiên bản duy nhất trong repo sau khi bản WPF được
xoá.

![Chọn object và sửa bằng cọ](../docs/screenshot-selection.png)

![Zoom và di chuyển vùng xem](../docs/screenshot-zoom.png)

![Chọn định dạng xuất PNG/JPG/PSD/PDF](../docs/screenshot-export.png)

![Banner quảng cáo đầu cột xem](../docs/screenshot-banner.png)

![Đường bo ngoài](../docs/screenshot-rust.png)

## Tính năng

- Thư viện ảnh, kéo-thả ảnh/thư mục, xử lý hàng loạt.
- Model U²-Net Lite / U²-Net / IS-Net; tải có kiểm tra MD5, sau đó offline.
- **Tăng chất lượng ảnh** (công cụ riêng): siêu phân giải Real-ESRGAN General ×4
  (ONNX) chạy CPU theo từng ô, làm nét/giảm nhiễu; xem so sánh và lưu PNG/JPG.
- Xem **Kết quả / So sánh / Ảnh gốc** và kéo slider so sánh.
- **Zoom / pan**: `click trái` zoom vào quanh điểm bấm, `Ctrl+click` thu nhỏ,
  giữ `Space` + kéo để di chuyển; có nút `−`/`+`/`Vừa khung` và hiển thị %.
- **Vùng chọn object**:
  - Chọn object bằng click (theo component alpha liên thông), `Shift+click` để
    cộng thêm vùng.
  - **Chọn tất cả**, **Bỏ chọn**, **Đảo vùng chọn**.
  - Vùng chọn hiển thị bằng viền cyan + tint nhẹ.
- **Cọ sửa thủ công**: Xóa nền / Khôi phục gốc; kích thước + độ cứng;
  `Ctrl+Z`, `Ctrl+Y`. Khi có vùng chọn, cọ **chỉ tác dụng trong vùng chọn**.
- **Đường bo ngoài object**: bật/tắt, khoảng cách 0–150 px, độ dày 1–60 px,
  màu tùy chọn. Dùng distance transform nên bo tròn tự nhiên; tự cập nhật khi
  sửa cọ.
- **Banner quảng cáo** đầu cột xem: JSON + ảnh cục bộ/URL, cache offline, click
  mở website, nút ẩn/hiện và tải lại.
- Tinh chỉnh: ngưỡng alpha, làm mềm viền, co/giãn, guided-filter refine.
- Xuất **PNG / JPG / PSD / PDF**, nền trong suốt / màu / ảnh.
  - PSD: một layer RGBA, giữ alpha để mở lại trong Photoshop.
  - PDF: một trang A4, ảnh canh giữa, giữ alpha bằng SMask.
- Nhập mô hình ONNX tự huấn luyện.

## Kiến trúc

```
rust/src/main.rs          eframe entry point
rust/src/app.rs           giao diện egui, preview, zoom/pan, banner, tương tác chuột
rust/src/banner.rs        JSON/ảnh banner, cache, mở link quảng cáo
rust/src/worker.rs        luồng nền: load, suy luận, tải model, xuất
rust/src/segmentation.rs  ONNX Runtime + tiền/hậu xử lý mask
rust/src/enhance.rs       siêu phân giải ảnh (Real-ESRGAN), chia ô + ghép
rust/src/outline.rs       đường bo ngoài (distance transform)
rust/src/imageops.rs      decode/encode, resize, orientation, background
rust/src/brush.rs         cọ alpha + undo/redo + cache
rust/src/model.rs         catalog + download + manifest
rust/src/settings.rs      cấu hình JSON
rust/onnxruntime.dll      runtime ONNX (Windows x64)
```

Dữ liệu:

- Mô hình: `%LOCALAPPDATA%\RemoveBg\models`
- Cấu hình: `%LOCALAPPDATA%\RemoveBgRust\settings.json`
- Cache ảnh tạm: `%TEMP%\RemoveBgRust\session-…` (tự xoá khi thoát)
- Cache banner: `%LOCALAPPDATA%\RemoveBgRust\banner-cache`

## Yêu cầu build

Môi trường đã test dùng **Rust GNU toolchain + MinGW-w64** (không cần MSVC):

1. Cài Rustup: <https://rustup.rs>
2. Cài MinGW-w64 (WinLibs), nên đặt ở đường dẫn không có dấu cách:
   ```powershell
   winget install BrechtSanders.WinLibs.POSIX.UCRT
   ```
3. Cài toolchain/target GNU:
   ```powershell
   rustup toolchain install stable-x86_64-pc-windows-gnu
   rustup target add x86_64-pc-windows-gnu
   ```
4. Thêm MinGW vào `PATH`, ví dụ:
   ```powershell
   $env:Path = "D:\mingw64\bin;$env:Path"
   ```

Repo dùng `.cargo/config.toml` trỏ linker `x86_64-w64-mingw32-gcc` và
`rust-toolchain.toml` chọn toolchain GNU.

### ONNX Runtime DLL

Chép `onnxruntime.dll` (Windows x64, API 1.24+) cạnh exe. Repo có sẵn
`rust/onnxruntime.dll`; bản publish cũng đã đóng gói DLL này.

## Build / chạy / publish

```powershell
cd rust
$env:Path = "D:\mingw64\bin;$env:Path"
cargo build --release
cargo test --release

.\target\x86_64-pc-windows-gnu\release\reMoveBG.exe

# Cách nhanh: tự dò MinGW, dừng reMoveBG.exe đang chạy, ghi build.log
powershell -ExecutionPolicy Bypass -File .\build.ps1

# Nếu linker lỗi do cache cũ
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Clean

# Xuất bản kèm DLL + banner
powershell -ExecutionPolicy Bypass -File .\publish.ps1 -MingwPath "D:\mingw64\bin"
```

### Lỗi `linking with x86_64-w64-mingw32-gcc failed`

Dòng `exit code: 1` chỉ là kết quả cuối; nguyên nhân thật nằm ở các dòng
`ld:` / `collect2:` ngay phía trên. Kiểm tra theo thứ tự:

1. Đóng ứng dụng đang chạy (`reMoveBG.exe`) — file exe bị khoá sẽ làm linker lỗi.
2. Chạy `.\build.ps1` (script tự dừng app, dò MinGW và ghi `rust/build.log`).
3. Nếu vẫn lỗi, chạy `.\build.ps1 -Clean` để xoá cache build cũ.
4. Kiểm tra đúng toolchain:
   ```powershell
   Get-Command x86_64-w64-mingw32-gcc
   x86_64-w64-mingw32-gcc --version
   ```
   `x86_64-w64-mingw32-gcc-ar` phải nằm cùng thư mục `bin`.
5. Thêm loại trừ antivirus cho `rust\target` và `tools\mingw64` nếu file bị khoá.
6. Gửi 30 dòng cuối `rust/build.log` nếu vẫn lỗi.

#### Lỗi `Không nạp được onnxruntime.dll` / `LoadLibraryExW failed`

`LoadLibraryExW failed` là lỗi Windows, không phải lỗi model. Kiểm tra:

1. Tệp `onnxruntime.dll` phải nằm **cạnh `reMoveBG.exe`** và đúng kích thước
   khoảng **17 MB** (bản repo: 17.328.152 byte). Nếu thiếu/0 byte, chép lại từ
   `rust/publish/onnxruntime.dll`.
2. DLL phải là bản **Windows x64**. DLL 32-bit hoặc file hỏng sẽ báo mã 193.
3. Cài **Microsoft Visual C++ Redistributable 2015–2022 x64** nếu máy chưa có.
   ONNX Runtime cần `MSVCP140.dll`, `MSVCP140_1.dll`, `VCRUNTIME140.dll`,
   `VCRUNTIME140_1.dll`.
   Bản publish có kèm `vc_redist.x64.exe`; hộp thoại lỗi sẽ có nút
   **Cài VC++ Runtime** để chạy installer này (cài xong mở lại app).
4. Antivirus có thể chặn/quarantine DLL; thêm loại trừ cho thư mục app.
5. Có thể chỉ định đường dẫn DLL bằng biến môi trường:
   ```powershell
   $env:ORT_DYLIB_PATH = "D:\Apps\removeBg\rust\publish\onnxruntime.dll"
   ```
6. Chạy đúng bản đã publish, không chỉ copy mỗi file `.exe`.

Ứng dụng đã bổ sung chẩn đoán mã lỗi Windows (`2`, `126`, `193`, `1114`…) để
biết chính xác đang thiếu DLL phụ thuộc hay sai kiến trúc.

#### Lỗi `cannot find C:/Users/<tên>` / `default-manifest.o`

Đây là lỗi do **MinGW nằm trong đường dẫn có dấu cách** (thường là bản WinGet
cài dưới `C:\Users\...\AppData\Local\Microsoft\WinGet\...`). WinLibs gcc không
quote đường dẫn đó đúng cách khi gọi `ld`.

Cách xử lý:

- Dùng bản MinGW không có dấu cách, ví dụ
  `D:\Apps\removeBg\tools\mingw64\bin` (repo đã ưu tiên đường dẫn này), hoặc
  chép thư mục `mingw64` từ WinGet sang `D:\mingw64`.
- Chạy lại `.\build.ps1`; script sẽ ưu tiên `tools\mingw64\bin` và từ chối
  đường dẫn có dấu cách.
- Nếu đang dùng terminal riêng, đặt PATH thủ công:
  ```powershell
  $env:Path = "D:\Apps\removeBg\tools\mingw64\bin;$env:Path"
  cargo build --release
  ```

Script `publish.ps1` cũng tự dừng `reMoveBG.exe` trước khi build/copy.

Bản publish nằm ở `rust/publish/` và chạy trực tiếp:

```powershell
.\rust\publish\reMoveBG.exe
```

Mở ảnh trực tiếp:

```powershell
.\rust\publish\reMoveBG.exe "D:\anh\san-pham.jpg" --process
```

Tùy chọn demo/automation: `--select-all` tự chọn toàn bộ object sau khi xử lý.

```powershell
.\rust\publish\reMoveBG.exe "D:\anh\san-pham.jpg" --process --select-all
```

## Sử dụng

1. **Thêm ảnh** hoặc kéo-thả ảnh/thư mục.
2. Chọn model; nếu chưa có, bấm **Tải xuống** (hoặc bấm **Tách nền tất cả**,
   ứng dụng tự tải rồi xử lý tiếp).
3. Chọn **Kết quả / So sánh / Ảnh gốc**.
   - Công cụ **Zoom**: `click trái` phóng to quanh điểm bấm, `Ctrl+click` thu nhỏ.
   - Giữ `Space` + kéo chuột để di chuyển vùng xem; **Vừa khung** để về 100%.
4. Vùng chọn object:
   - Bấm **Chọn object**, click vào phần object đục trên ảnh kết quả.
   - `Shift+click` để cộng thêm vùng; **Chọn tất cả** để chọn toàn bộ object.
   - **Bỏ chọn** hoặc **Đảo vùng chọn**.
   - Khi có vùng chọn, cọ Xóa/Khôi phục chỉ tác dụng trong vùng chọn.
5. Sửa thủ công:
   - Chọn **Xóa nền** hoặc **Khôi phục gốc**.
   - Kéo chuột trên ảnh kết quả (vòng cọ đỏ/xanh).
   - Chỉnh kích thước/độ cứng cọ; `Ctrl+Z`/`Ctrl+Y`.
6. Đường bo ngoài:
   - Bật **Tạo đường bo quanh chủ thể**.
   - **Khoảng cách** = ô trống giữa object và đường bo.
   - **Độ dày** = nét vẽ; chọn màu hoặc nhập hex.
7. Xuất ảnh bằng **Lưu ảnh đang chọn** hoặc **Xuất tất cả**.
   - Định dạng: **PNG / JPG / PSD / PDF**.
   - PSD giữ vùng trong suốt trong một layer RGBA.
   - PDF xuất một trang A4, ảnh canh giữa, giữ alpha mask khi nền trong suốt.
   - Với **Xuất tất cả**, mỗi ảnh tạo một tệp theo định dạng đang chọn.

Lưu ý: đường bo không bị “nướng” vào cache; nó được tính lại từ alpha hiện tại
khi preview, sau mỗi nét cọ, và khi xuất ảnh.

## Tăng chất lượng ảnh

Chuyển chế độ bằng nút **Tăng chất lượng** ở thanh tiêu đề (tách biệt với tách nền):

1. **Chọn ảnh** hoặc kéo-thả ảnh vào cửa sổ.
2. Chọn model **Real-ESRGAN General ×4**; bấm **Tải xuống** nếu chưa có (4,9 MB).
3. Chỉnh **đầu ra ×2/×4** và **kích thước ô**; bấm **Tăng chất lượng**.
4. Xem **So sánh** rồi **Lưu ảnh** (PNG/JPG).

Model tăng chất lượng dùng chung thư mục `%LOCALAPPDATA%\RemoveBg\models\builtin`.
Có thể nhập model siêu phân giải ONNX khác qua **Nhập mô hình ONNX** và chọn tác vụ
“Tăng chất lượng (siêu phân giải)”. Đặt `Scale` trong manifest đúng hệ số mô hình.

## Huấn luyện thêm

Dùng chung pipeline Python ở [`../training`](../training/README.md). Mô hình
export ra `model.onnx` + `model.json`, cài vào:

```
%LOCALAPPDATA%\RemoveBg\models\custom\<id>\
```

Mở lại ứng dụng, mô hình xuất hiện trong danh sách. Manifest dùng đúng kiểu
PascalCase do `export_onnx.py` tạo.

## Kiểm thử

```powershell
cd rust
cargo test --release
```

Test hiện có: cọ alpha, undo/redo, cache PNG, resize, xuất PNG trong suốt, JPG
nền trắng, PSD giữ alpha, PDF có trang + alpha mask, tên tệp PSD/PDF, đường bo
có khoảng cách/độ dày/màu, xuất ảnh có đường bo, vùng chọn giới hạn cọ và đảo
vùng chọn, JSON banner + ảnh tương đối.

## Giới hạn

- CPU only (ONNX Runtime).
- Định dạng ảnh vào: JPG, PNG, WebP, BMP, TIFF.
- Zoom bằng click/Ctrl+click, pan bằng `Space` + kéo; chưa zoom bằng con lăn.
- Banner mặc định dùng file cục bộ; nếu trỏ URL thì cần Internet cho lần tải đầu.
- Giao diện tiếng Việt, Windows x64.

## Giấy phép

Mã nguồn dùng nội bộ. Thành phần bên thứ ba: egui/eframe (MIT), ONNX Runtime
(MIT), image (MIT/Apache), reqwest/rustls, rfd, MinGW-w64. Mô hình U²-Net /
IS-Net: Apache-2.0. Xem `../THIRD-PARTY-NOTICES.md`.
