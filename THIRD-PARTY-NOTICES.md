# Third-party notices

Ứng dụng Tách Nền AI (Rust + egui) sử dụng các thành phần sau. Giữ các thông báo
bản quyền khi phân phối lại.

## ONNX Runtime
- Package/runtime: `onnxruntime.dll` (Windows x64)
- License: MIT
- https://github.com/microsoft/onnxruntime

## eframe / egui
- License: MIT OR Apache-2.0
- https://github.com/emilk/egui

## image
- License: MIT OR Apache-2.0
- https://github.com/image-rs/image

## reqwest / rustls
- reqwest: MIT OR Apache-2.0 — https://github.com/seanmonstar/reqwest
- rustls: Apache-2.0 OR ISC OR MIT — https://github.com/rustls/rustls

## rfd
- License: MIT
- https://github.com/PolyMeilex/rfd

## Microsoft Visual C++ Redistributable
- File: `vc_redist.x64.exe` (bộ cài runtime đi kèm ứng dụng)
- Copyright Microsoft Corporation
- Phân phối theo điều khoản redistributable của Microsoft Visual Studio
- https://learn.microsoft.com/visualstudio/releases/2022/redistribution

## ag-psd
- Package: `ag-psd` (ghi PSD một layer RGBA)
- License: MIT
- https://github.com/Vasyanator/ag-psd-rs

## flate2
- Package: `flate2` (nén zlib cho luồng ảnh PDF)
- License: MIT OR Apache-2.0
- https://github.com/rust-lang/flate2-rs

## MinGW-w64 runtime
- `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`
- WinLibs / MinGW-w64: ZPL / public-domain-style
- https://www.mingw-w64.org

## U²-Net
- Tác giả: Xuebin Qin và cộng sự
- License: Apache-2.0
- https://github.com/xuebinqin/U-2-Net
- Mô hình `u2netp.onnx` / `u2net.onnx` phân phối bởi rembg:
  https://github.com/danielgatis/rembg

## DIS / IS-Net
- Tác giả: Xuebin Qin và cộng sự
- License: Apache-2.0
- https://github.com/xuebinqin/DIS
- Mô hình `isnet-general-use.onnx` phân phối bởi rembg:
  https://github.com/danielgatis/rembg

## Real-ESRGAN (tăng chất lượng ảnh)
- Tác giả: Xintao Wang và cộng sự
- License: BSD-3-Clause
- https://github.com/xinntao/Real-ESRGAN
- Mô hình `realesr-general-x4v3.onnx` (bản ONNX của `realesr-general-x4v3.pth`,
  release v0.2.5.0) do bên thứ ba chuyển đổi và phân phối:
  https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx

## PyTorch / Torchvision (chỉ dùng khi huấn luyện)
- License: BSD-style
- https://pytorch.org
- https://github.com/pytorch/vision
