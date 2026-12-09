# Triển khai nội bộ ứng dụng Tách Nền AI (Rust + egui)

Tài liệu này hướng dẫn đưa bản Rust + egui vào sử dụng tại doanh nghiệp nhỏ,
không cần server AI, không cần tích hợp POS/hóa đơn điện tử.

## 1. Kiến trúc

```
Máy nhân viên (Windows x64)
  ├─ reMoveBG.exe
  ├─ onnxruntime.dll + runtime MinGW
  ├─ banner.json + assets/banner.png (banner quảng cáo, có thể thay)
  ├─ Mô hình ONNX (u2net / isnet / mô hình riêng)
  └─ Ảnh: đọc/ghi trên ổ đĩa cục bộ hoặc thư mục mạng nội bộ
```

- Không backend, không tài khoản, không API AI đám mây.
- Ảnh không rời khỏi máy đang đăng nhập Windows.
- Banner mặc định là file cục bộ; nếu cấu hình URL thì chỉ tải banner đó.
- Không phát hành hoá đơn, không kết nối POS; là công cụ xử lý ảnh độc lập.

## 2. Cài đặt

1. Copy toàn bộ thư mục `rust/publish/` vào máy đích.
2. Chạy `reMoveBG.exe`.
3. Không cần .NET Runtime. Máy chưa có **Visual C++ Redistributable 2015–2022
   x64** thì bấm **Cài VC++ Runtime** trong hộp thoại lỗi; app sẽ chạy
   `vc_redist.x64.exe` đi kèm (cần UAC). Cài xong mở lại app.
4. Không chạy chỉ mỗi `reMoveBG.exe`; phải giữ `onnxruntime.dll`,
   `vc_redist.x64.exe` và các DLL runtime cạnh exe.

Nếu tự build:

```powershell
cd rust
$env:Path = "D:\mingw64\bin;$env:Path"
powershell -ExecutionPolicy Bypass -File .\publish.ps1 -MingwPath "D:\mingw64\bin"
```

`publish.ps1` tự copy `onnxruntime.dll`, `libgcc_s_seh-1.dll`,
`libwinpthread-1.dll`, `banner.json`, `assets/banner.png` và
`vc_redist.x64.exe` cạnh exe.

### Offline 100%

Trên máy có Internet:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/download-models.ps1
```

Copy `%LOCALAPPDATA%\RemoveBg\models\` sang máy đích cùng đường dẫn, hoặc dùng
nút **Nhập mô hình ONNX** để nạp file `.onnx` từ USB.

Ứng dụng không gọi mạng khi xử lý ảnh; chỉ tải model bằng HTTPS khi cần.
Nếu banner dùng URL từ xa, lần tải đầu cần Internet; sau đó ảnh/JSON được cache
và vẫn hiển thị offline.

## 3. Dữ liệu & quyền riêng tư

| Dữ liệu | Vị trí |
| --- | --- |
| Ảnh nguồn | Người dùng tự chọn, không bị di chuyển |
| Kết quả tạm | `%TEMP%\RemoveBgRust\session-…` — xoá khi thoát |
| Mô hình | `%LOCALAPPDATA%\RemoveBg\models` |
| Cấu hình | `%LOCALAPPDATA%\RemoveBgRust\settings.json` |
| Cache banner | `%LOCALAPPDATA%\RemoveBgRust\banner-cache` |

- Không telemetry, không crash reporting ra ngoài.
- Có thể chặn outbound của `reMoveBG.exe` sau khi đã tải sẵn model.
- Với ảnh khách hàng nhạy cảm, dùng tài khoản Windows riêng và tránh thư mục
  đồng bộ đám mây.

## 4. Quy trình làm việc gợi ý

1. Chụp ảnh sản phẩm, đặt vào thư mục dự án.
2. Mở ứng dụng, kéo-thả cả thư mục ảnh.
3. Chọn **U²-Net**, bấm **Tách nền tất cả**.
4. Kiểm tra bằng **So sánh**; click trái để zoom quanh điểm bấm, `Ctrl+click`
   thu nhỏ, giữ `Space` + kéo để di chuyển vùng xem. Dùng cọ
   **Xóa nền / Khôi phục gốc** để sửa.
5. Với ảnh có nhiều object hoặc cần giới hạn vùng sửa: bấm **Chọn object**,
   click object, `Shift+click` để cộng thêm, rồi **Đảo vùng chọn** nếu cần làm
   ngoài object. Cọ chỉ tác dụng trong vùng chọn.
6. Nếu cần viền ngoài sản phẩm: bật **ĐƯỜNG BO NGOÀI**, chỉnh khoảng cách
   (ô trống) và độ dày, chọn màu.
7. **Xuất tất cả ảnh** (PNG/JPG/PSD/PDF, nền trong suốt/màu/ảnh) vào thư mục
   đăng bán. PSD giữ alpha trong một layer RGBA; PDF tạo một trang A4 cho mỗi ảnh.
8. Banner quảng cáo: sửa `banner.json` cạnh exe (hoặc nhập URL trong mục
   **BANNER QUẢNG CÁO**) để đổi ảnh/link; có nút ẩn/hiện và tải lại.
9. Ảnh sai nhiều có thể dùng làm dữ liệu huấn luyện thêm
   (`training/README.md`), xuất ONNX và nhập lại.

## 5. Hiệu năng & phần cứng

- CPU phổ thông: khoảng 0,5–3 giây/ảnh tuỳ model và kích thước.
- RAM khuyến nghị 8 GB nếu xử lý ảnh > 3000 px hoặc dùng IS-Net.
- Chỉ CPU; GPU DirectML/CUDA chưa bật trong bản Rust.
- Cache tự xoá khi thoát, không tích luỹ dung lượng.
- Đường bo dùng distance transform ở độ phân giải gốc; ảnh rất lớn có thể tốn
  thêm RAM khi xuất.

## 6. Bảo trì

- Cập nhật ứng dụng: thay thư mục `rust/publish`, giữ nguyên `%LOCALAPPDATA%`.
- Sao lưu mô hình tự huấn luyện: copy `%LOCALAPPDATA%\RemoveBg\models\custom`.
- Xoá dữ liệu: đóng ứng dụng, xoá `%LOCALAPPDATA%\RemoveBg` và
  `%LOCALAPPDATA%\RemoveBgRust`, `%TEMP%\RemoveBgRust`.
- Lỗi hiển thị trong ứng dụng; không gửi log ra ngoài.
