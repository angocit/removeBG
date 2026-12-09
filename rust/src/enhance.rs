use anyhow::{Context, Result};
use image::imageops::FilterType;
use image::{GrayImage, RgbaImage as ImgRgba};
use ort::session::Session;
use ort::value::ValueType;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::imageops::RgbaImage;
use crate::model::Model;
use crate::segmentation::ensure_runtime;

/// Lề ngữ cảnh (px nguồn) quanh mỗi ô để tránh đường ghép.
const PAD: u32 = 16;
/// Kích thước ô mặc định khi mô hình có kích thước động.
pub const DEFAULT_TILE: u32 = 256;
/// Giới hạn kết quả (mỗi cạnh) để tránh tràn bộ nhớ trên CPU.
pub const MAX_OUTPUT_DIM: u32 = 8192;

#[derive(Debug, Clone, Copy)]
pub struct EnhanceOptions {
    /// Tỉ lệ đầu ra mong muốn (2 hoặc 4). Bị giới hạn theo hệ số gốc của mô hình.
    pub scale: u32,
    /// Kích thước ô suy luận (px nguồn, mỗi cạnh).
    pub tile: u32,
}

impl Default for EnhanceOptions {
    fn default() -> Self {
        Self {
            scale: 4,
            tile: DEFAULT_TILE,
        }
    }
}

pub struct EnhanceResult {
    pub image: RgbaImage,
    pub elapsed_ms: u64,
    pub provider: String,
}

pub struct Enhancer {
    _env: ort::environment::Environment,
    session: Session,
    key: String,
    input_name: String,
    output_name: String,
    tile: u32,
    native_scale: u32,
    mean: [f32; 3],
    std: [f32; 3],
}

impl Enhancer {
    pub fn new(model: &Model, tile: u32) -> Result<Self> {
        let path = model.path();
        if !path.is_file() {
            anyhow::bail!("Chưa có tệp mô hình tăng chất lượng. Hãy tải mô hình trước.");
        }

        ensure_runtime()?;
        let env = ort::init()
            .with_name("RemoveBgEnhance")
            .build()
            .context("Không khởi tạo được ONNX Runtime")?;
        let session = Session::builder(&env)?
            .commit_from_file(&path)
            .with_context(|| format!("Không nạp được mô hình {}", path.display()))?;

        let input = session
            .inputs()
            .first()
            .ok_or_else(|| anyhow::anyhow!("Mô hình ONNX không có input."))?;
        let input_name = input.name().to_string();

        // Kích thước ô: ưu tiên kích thước tĩnh của mô hình nếu có.
        let mut tile = tile.clamp(64, 1024);
        if let ValueType::Tensor { shape, .. } = input.dtype() {
            let dims: &[i64] = shape;
            if dims.len() == 4 {
                if dims[2] > 1 {
                    tile = dims[2] as u32;
                }
                if dims[3] > 1 {
                    tile = dims[3] as u32;
                }
            }
        }

        let output_name = model
            .manifest
            .output_name
            .clone()
            .filter(|name| !name.is_empty() && session.outputs().iter().any(|o| o.name() == name))
            .unwrap_or_else(|| {
                session
                    .outputs()
                    .first()
                    .map(|o| o.name().to_string())
                    .unwrap_or_default()
            });
        if output_name.is_empty() {
            anyhow::bail!("Mô hình ONNX không có output.");
        }

        let mean = &model.manifest.mean;
        let std = &model.manifest.std;
        Ok(Self {
            _env: env,
            session,
            key: path.to_string_lossy().to_string(),
            input_name,
            output_name,
            tile,
            native_scale: model.manifest.scale.max(1),
            mean: [
                mean.first().copied().unwrap_or(0.0),
                mean.get(1).copied().unwrap_or(0.0),
                mean.get(2).copied().unwrap_or(0.0),
            ],
            std: [
                std.first().copied().unwrap_or(1.0).abs().max(1e-6),
                std.get(1).copied().unwrap_or(1.0).abs().max(1e-6),
                std.get(2).copied().unwrap_or(1.0).abs().max(1e-6),
            ],
        })
    }

    pub fn key(&self) -> &str {
        &self.key
    }

    /// Chạy siêu phân giải có chia ô. Trả về ảnh RGBA cùng alpha (được phóng bằng Lanczos).
    pub fn enhance(
        &mut self,
        source: &RgbaImage,
        options: &EnhanceOptions,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(f32, &str),
    ) -> Result<EnhanceResult> {
        let started = Instant::now();
        if source.width == 0 || source.height == 0 {
            anyhow::bail!("Ảnh rỗng.");
        }

        let native = self.native_scale as usize;
        let out_w = source.width as usize * native;
        let out_h = source.height as usize * native;
        if out_w as u32 > MAX_OUTPUT_DIM || out_h as u32 > MAX_OUTPUT_DIM {
            anyhow::bail!(
                "Ảnh quá lớn để tăng chất lượng ×{native}: kết quả {out_w}×{out_h}px vượt giới hạn {MAX_OUTPUT_DIM}px mỗi cạnh. Hãy dùng ảnh gốc nhỏ hơn."
            );
        }

        let mut output = vec![0u8; out_w * out_h * 4];
        let step = self.tile.saturating_sub(PAD * 2).max(1);
        let tiles_x = source.width.div_ceil(step);
        let tiles_y = source.height.div_ceil(step);
        let total_tiles = (tiles_x * tiles_y).max(1);
        let mut done = 0u32;

        let mut ty = 0u32;
        while ty < source.height {
            let span_y = step.min(source.height - ty);
            let region_y = region_start(ty, span_y, self.tile, source.height);
            let region_h = self.tile.min(source.height);

            let mut tx = 0u32;
            while tx < source.width {
                if cancel.load(Ordering::Relaxed) {
                    anyhow::bail!("Đã huỷ tăng chất lượng.");
                }
                let span_x = step.min(source.width - tx);
                let region_x = region_start(tx, span_x, self.tile, source.width);
                let region_w = self.tile.min(source.width);

                let tile_rgb = self.run_tile(source, region_x, region_y, region_w, region_h)?;

                let shift_x = (tx - region_x) as usize * native;
                let shift_y = (ty - region_y) as usize * native;
                let tile_row = region_w as usize * native;
                let copy_w = span_x as usize * native;
                let copy_h = span_y as usize * native;

                for row in 0..copy_h {
                    let src = (shift_y + row) * tile_row + shift_x;
                    let dst_y = ty as usize * native + row;
                    let mut dst = dst_y * out_w * 4 + tx as usize * native * 4;
                    for col in 0..copy_w {
                        let s = (src + col) * 3;
                        output[dst] = tile_rgb[s];
                        output[dst + 1] = tile_rgb[s + 1];
                        output[dst + 2] = tile_rgb[s + 2];
                        output[dst + 3] = 255;
                        dst += 4;
                    }
                }

                done += 1;
                on_progress(done as f32 / total_tiles as f32, "Đang tăng chất lượng…");
                tx += step;
            }
            ty += step;
        }

        if cancel.load(Ordering::Relaxed) {
            anyhow::bail!("Đã huỷ tăng chất lượng.");
        }

        // Alpha: giữ vùng trong suốt nếu ảnh gốc có.
        fill_alpha(source, out_w as u32, out_h as u32, &mut output);

        // Nếu người dùng chọn tỉ lệ nhỏ hơn hệ số gốc, thu về bằng Lanczos.
        let target = options.scale.clamp(1, self.native_scale) as usize;
        if target < native {
            let (tw, th) = (source.width as usize * target, source.height as usize * target);
            let img = ImgRgba::from_raw(out_w as u32, out_h as u32, output)
                .expect("buffer RGBA hợp lệ");
            let resized = image::imageops::resize(&img, tw as u32, th as u32, FilterType::Lanczos3);
            return Ok(EnhanceResult {
                image: RgbaImage::from_raw(tw as u32, th as u32, resized.into_raw()),
                elapsed_ms: started.elapsed().as_millis() as u64,
                provider: format!("Real-ESRGAN ×{target} (CPU)"),
            });
        }

        Ok(EnhanceResult {
            image: RgbaImage::from_raw(out_w as u32, out_h as u32, output),
            elapsed_ms: started.elapsed().as_millis() as u64,
            provider: format!("Real-ESRGAN ×{native} (CPU)"),
        })
    }

    fn run_tile(
        &mut self,
        source: &RgbaImage,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        let count = (width as usize) * (height as usize);
        let mut tensor = vec![0.0_f32; count * 3];
        let stride = source.width as usize;

        for row in 0..height as usize {
            for col in 0..width as usize {
                let si = ((y as usize + row) * stride + (x as usize + col)) * 4;
                let i = row * width as usize + col;
                tensor[i] = (source.data[si] as f32 / 255.0 - self.mean[0]) / self.std[0];
                tensor[count + i] =
                    (source.data[si + 1] as f32 / 255.0 - self.mean[1]) / self.std[1];
                tensor[count * 2 + i] =
                    (source.data[si + 2] as f32 / 255.0 - self.mean[2]) / self.std[2];
            }
        }

        let input = ort::value::Tensor::from_array((
            [1_usize, 3, height as usize, width as usize],
            tensor.into_boxed_slice(),
        ))
        .context("Không tạo được tensor đầu vào")?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input])
            .context("Lỗi khi chạy mô hình tăng chất lượng")?;
        let output = outputs
            .get(self.output_name.as_str())
            .ok_or_else(|| anyhow::anyhow!("Không thấy output '{}'", self.output_name))?;
        let (shape, values) = output
            .try_extract_tensor::<f32>()
            .context("Output của mô hình không phải tensor float32")?;
        let dims: &[i64] = shape;
        if dims.len() < 4 {
            anyhow::bail!("Output của mô hình tăng chất lượng không phải ảnh NCHW.");
        }
        let channels = dims[dims.len() - 3].max(1) as usize;
        let out_h = dims[dims.len() - 2].max(1) as usize;
        let out_w = dims[dims.len() - 1].max(1) as usize;
        if channels < 3 {
            anyhow::bail!("Mô hình tăng chất lượng phải trả về ảnh RGB.");
        }
        let expect_w = width as usize * self.native_scale as usize;
        let expect_h = height as usize * self.native_scale as usize;
        if out_w != expect_w || out_h != expect_h {
            anyhow::bail!(
                "Mô hình trả về {out_w}×{out_h}px nhưng manifest khai báo hệ số ×{}. \
                 Hãy sửa trường Scale trong model.json.",
                self.native_scale
            );
        }

        let plane = out_h * out_w;
        let mut rgb = vec![0u8; plane * 3];
        for i in 0..plane {
            for c in 0..3 {
                let value = values[c * plane + i].clamp(0.0, 1.0);
                rgb[i * 3 + c] = (value * 255.0).round() as u8;
            }
        }
        Ok(rgb)
    }
}

/// Vị trí bắt đầu vùng ô sao cho vùng chứa trọn `span` và nằm trong ảnh.
fn region_start(pos: u32, span: u32, region: u32, total: u32) -> u32 {
    if total <= region {
        return 0;
    }
    let center = pos + span / 2;
    center
        .saturating_sub(region / 2)
        .min(total - region)
}

/// Phóng kênh alpha gốc lên đúng kích thước kết quả bằng Lanczos.
fn fill_alpha(source: &RgbaImage, out_w: u32, out_h: u32, output: &mut [u8]) {
    let src_px = source.pixel_count();
    let all_opaque = source.data.chunks_exact(4).all(|pixel| pixel[3] == 255);
    if all_opaque {
        for pixel in output.chunks_exact_mut(4) {
            pixel[3] = 255;
        }
        return;
    }

    let alpha: Vec<u8> = source.data.chunks_exact(4).map(|pixel| pixel[3]).collect();
    let Some(gray) = GrayImage::from_raw(source.width, source.height, alpha) else {
        for pixel in output.chunks_exact_mut(4) {
            pixel[3] = 255;
        }
        return;
    };
    let _ = src_px;
    let resized = image::imageops::resize(&gray, out_w, out_h, FilterType::Lanczos3);
    for (index, value) in resized.as_raw().iter().enumerate() {
        output[index * 4 + 3] = *value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_start_contains_span_inside_bounds() {
        // Ảnh 1000px, ô 256px, bước 200px.
        let region = 256;
        let total = 1000;
        for pos in (0..total).step_by(200) {
            let span = 200.min(total - pos);
            let start = region_start(pos, span, region, total);
            assert!(start + region <= total);
            assert!(start <= pos);
            assert!(start + region >= pos + span);
        }
    }

    #[test]
    fn region_start_handles_small_image() {
        assert_eq!(region_start(0, 40, 256, 40), 0);
        assert_eq!(region_start(0, 256, 256, 256), 0);
    }

    /// Smoke test thật với ONNX Runtime. Chạy thủ công:
    ///   $env:REMOVEBG_ENHANCE_MODEL = "đường/dẫn/model.onnx"
    ///   $env:ORT_DYLIB_PATH = "đường/dẫn/onnxruntime.dll"
    ///   cargo test --release enhance_smoke -- --nocapture
    /// Bỏ qua (pass) nếu không đặt biến môi trường.
    #[test]
    fn enhance_smoke_runs_onnx() {
        let Ok(path) = std::env::var("REMOVEBG_ENHANCE_MODEL") else {
            return;
        };
        let path = std::path::PathBuf::from(path);
        if !path.is_file() {
            eprintln!("Bỏ qua: không thấy {}", path.display());
            return;
        }
        let model = Model {
            manifest: crate::model::ModelManifest {
                id: "smoke".into(),
                name: "smoke".into(),
                file_name: path.file_name().unwrap().to_string_lossy().to_string(),
                input_width: 64,
                input_height: 64,
                mean: vec![0.0, 0.0, 0.0],
                std: vec![1.0, 1.0, 1.0],
                post_process: crate::model::PostProcess::None,
                output_name: Some("output".into()),
                invert: false,
                task: crate::model::ModelTask::Enhance,
                scale: 4,
                ..Default::default()
            },
            base_dir: path.parent().unwrap().to_path_buf(),
            is_builtin: false,
        };

        let mut enhancer = Enhancer::new(&model, 64).expect("khởi tạo enhancer");
        let (src_w, src_h) = (200u32, 150u32);
        let mut source = RgbaImage::new(src_w, src_h);
        for y in 0..src_h {
            for x in 0..src_w {
                let index = (y * src_w + x) as usize * 4;
                source.data[index] = ((x + y) % 256) as u8;
                source.data[index + 1] = (y % 256) as u8;
                source.data[index + 2] = 128;
                source.data[index + 3] = 200;
            }
        }
        let cancel = AtomicBool::new(false);
        let result = enhancer
            .enhance(&source, &EnhanceOptions { scale: 4, tile: 64 }, &cancel, &mut |_, _| {})
            .expect("chạy enhance");
        assert_eq!(result.image.width, src_w * 4);
        assert_eq!(result.image.height, src_h * 4);
        // Alpha phải được giữ (200 → ~200 sau Lanczos).
        let alpha = result.image.data[3];
        assert!(alpha > 180 && alpha < 220, "alpha = {alpha}");
        // Không được có ô trống (kiểm tra vài điểm rải rác giữa ảnh).
        for &(x, y) in &[(0u32, 0u32), (400, 300), (799, 599), (123, 456)] {
            let index = (y * result.image.width + x) as usize * 4;
            assert!(
                result.image.data[index] > 0
                    || result.image.data[index + 1] > 0
                    || result.image.data[index + 2] > 0,
                "pixel ({x},{y}) rỗng"
            );
        }
        eprintln!("OK: {}×{} trong {}ms", result.image.width, result.image.height, result.elapsed_ms);
    }
}
