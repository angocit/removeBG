use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::ValueType;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use crate::imageops::{resize_mask, RgbaImage};
use crate::model::{Model, PostProcess};

#[derive(Debug, Clone)]
pub struct SegmentationOptions {
    pub threshold: f64,
    pub feather_radius: f64,
    pub shrink_pixels: i32,
    pub refine_edges: bool,
    pub refine_strength: f64,
    pub working_max_dimension: u32,
}

impl From<&crate::settings::Settings> for SegmentationOptions {
    fn from(settings: &crate::settings::Settings) -> Self {
        Self {
            threshold: settings.threshold as f64,
            feather_radius: settings.feather_radius as f64,
            shrink_pixels: settings.shrink_pixels,
            refine_edges: settings.refine_edges,
            refine_strength: settings.refine_strength as f64,
            working_max_dimension: settings.working_max_dimension.max(256),
        }
    }
}

pub struct ProcessResult {
    pub image: RgbaImage,
    pub coverage: f32,
    pub elapsed_ms: u64,
    pub provider: String,
}

pub struct Predictor {
    _env: ort::environment::Environment,
    session: Session,
    key: String,
    input_name: String,
    output_name: String,
    input_width: u32,
    input_height: u32,
}

impl Predictor {
    pub fn new(model: &Model) -> Result<Self> {
        let path = model.path();
        if !path.is_file() {
            anyhow::bail!("Chưa có tệp mô hình. Hãy tải mô hình trước.");
        }

        ensure_runtime()?;
        let env = ort::init()
            .with_name("TachNenEgui")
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
        let mut input_width = model.manifest.input_width;
        let mut input_height = model.manifest.input_height;

        if let ValueType::Tensor { shape, .. } = input.dtype() {
            let dims: &[i64] = shape;
            if dims.len() == 4 {
                if dims[3] > 1 {
                    input_width = dims[3] as u32;
                }
                if dims[2] > 1 {
                    input_height = dims[2] as u32;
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

        Ok(Self {
            _env: env,
            session,
            key: path.to_string_lossy().to_string(),
            input_name,
            output_name,
            input_width: if input_width < 64 { 320 } else { input_width },
            input_height: if input_height < 64 { 320 } else { input_height },
        })
    }

    pub fn key(&self) -> &str {
        &self.key
    }

    pub fn process(
        &mut self,
        path: &Path,
        model: &Model,
        options: &SegmentationOptions,
        on_stage: &mut dyn FnMut(&str),
    ) -> Result<ProcessResult> {
        let started = Instant::now();

        on_stage("Đang đọc ảnh…");
        let source = crate::imageops::load(path)?;

        on_stage("Đang chuẩn bị dữ liệu…");
        let resized = source.resize(self.input_width, self.input_height);
        let count = resized.pixel_count();
        let mut tensor = vec![0.0_f32; count * 3];
        let mean = &model.manifest.mean;
        let std = &model.manifest.std;
        let mean = [
            mean.first().copied().unwrap_or(0.485),
            mean.get(1).copied().unwrap_or(0.456),
            mean.get(2).copied().unwrap_or(0.406),
        ];
        let std = [
            std.first().copied().unwrap_or(0.229).abs().max(1e-6),
            std.get(1).copied().unwrap_or(0.224).abs().max(1e-6),
            std.get(2).copied().unwrap_or(0.225).abs().max(1e-6),
        ];

        for (index, pixel) in resized.data.chunks_exact(4).enumerate() {
            tensor[index] = (pixel[0] as f32 / 255.0 - mean[0]) / std[0];
            tensor[count + index] = (pixel[1] as f32 / 255.0 - mean[1]) / std[1];
            tensor[count * 2 + index] = (pixel[2] as f32 / 255.0 - mean[2]) / std[2];
        }

        on_stage("AI đang tách nền…");
        let input = ort::value::Tensor::from_array((
            [1_usize, 3, self.input_height as usize, self.input_width as usize],
            tensor.into_boxed_slice(),
        ))
        .context("Không tạo được tensor đầu vào")?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input])
            .context("Lỗi khi chạy mô hình ONNX")?;
        let output = outputs
            .get(self.output_name.as_str())
            .ok_or_else(|| anyhow::anyhow!("Không thấy output '{}'", self.output_name))?;
        let (shape, values) = output
            .try_extract_tensor::<f32>()
            .context("Output của mô hình không phải tensor float32")?;
        let dims: &[i64] = shape;
        if dims.len() < 2 {
            anyhow::bail!("Output của mô hình không phải mask 2 chiều.");
        }
        let mask_height = dims[dims.len() - 2].max(1) as usize;
        let mask_width = dims[dims.len() - 1].max(1) as usize;
        let mut raw = values[..values.len().min(mask_width * mask_height)].to_vec();
        if raw.len() < mask_width * mask_height {
            anyhow::bail!("Dữ liệu output của mô hình không hợp lệ.");
        }
        drop(outputs);

        let mut mask = post_process(&raw, model.manifest.post_process, model.manifest.invert);
        raw.clear();

        let (work_width, work_height) = crate::imageops::fit_within(
            source.width,
            source.height,
            options.working_max_dimension,
        );
        let scale = work_width as f64 / source.width as f64;
        let mut alpha = resize_mask(
            &mask,
            mask_width,
            mask_height,
            work_width as usize,
            work_height as usize,
        );
        mask.clear();

        soft_threshold(&mut alpha, options.threshold);
        if options.refine_edges && options.refine_strength > 0.0 {
            on_stage("Đang tinh chỉnh viền…");
            let working_image = source.resize(work_width, work_height);
            let guide = grayscale(&working_image);
            let radius = (8.0 * scale).round().clamp(2.0, 40.0) as usize;
            let refined = guided_filter(
                &guide,
                &alpha,
                work_width as usize,
                work_height as usize,
                radius,
                1e-4,
            );
            blend(&mut alpha, &refined, options.refine_strength);
        }

        let shrink_radius = (options.shrink_pixels as f64 * scale).round() as i32;
        if shrink_radius > 0 {
            alpha = morphology(&alpha, work_width as usize, work_height as usize, shrink_radius as usize, true);
        } else if shrink_radius < 0 {
            alpha = morphology(&alpha, work_width as usize, work_height as usize, (-shrink_radius) as usize, false);
        }

        let feather_radius = if options.feather_radius > 0.0 {
            ((options.feather_radius * scale).round() as usize).max(1)
        } else {
            0
        };
        if feather_radius > 0 {
            alpha = box_blur(&alpha, work_width as usize, work_height as usize, feather_radius);
        }

        on_stage("Đang hoàn thiện ảnh…");
        let final_alpha = resize_mask(
            &alpha,
            work_width as usize,
            work_height as usize,
            source.width as usize,
            source.height as usize,
        );

        let mut output = source;
        let pixel_count = output.pixel_count();
        let mut alpha_sum: u64 = 0;
        for index in 0..pixel_count {
            let mask_value = (final_alpha[index].clamp(0.0, 1.0) * 255.0).round() as u8;
            let source_alpha = output.data[index * 4 + 3];
            let alpha = ((mask_value as u16 * source_alpha as u16 + 127) / 255) as u8;
            output.data[index * 4 + 3] = alpha;
            alpha_sum += alpha as u64;
        }
        let coverage = if pixel_count > 0 {
            alpha_sum as f32 / (pixel_count as f32 * 255.0)
        } else {
            0.0
        };

        Ok(ProcessResult {
            image: output,
            coverage,
            elapsed_ms: started.elapsed().as_millis() as u64,
            provider: "CPU (ONNX Runtime)".to_string(),
        })
    }
}

static RUNTIME: OnceLock<Result<(), String>> = OnceLock::new();

pub(crate) fn ensure_runtime() -> Result<()> {
    let result = RUNTIME.get_or_init(|| {
        let Some(path) = find_runtime_dll() else {
            return Err(
                "Thiếu onnxruntime.dll. Hãy chép tệp này cạnh RemoveBG.exe (xem rust/README.md)."
                    .to_string(),
            );
        };
        if let Some(detail) = probe_runtime_dll(&path) {
            return Err(format!(
                "Không nạp được onnxruntime.dll ({}): {detail}. \
                 Kiểm tra tệp DLL đúng bản x64 và đã cài Visual C++ Redistributable 2015-2022 x64.",
                path.display()
            ));
        }
        ort::init_from(&path)
            .map(|_| ())
            .map_err(|error| format!("Không nạp được onnxruntime.dll ({}): {error}", path.display()))
    });

    match result {
        Ok(()) => Ok(()),
        Err(message) => anyhow::bail!(message.clone()),
    }
}

fn find_runtime_dll() -> Option<PathBuf> {
    let candidates = [
        std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        std::env::current_exe()
            .ok()
            .and_then(|path| path.parent().map(|dir| dir.join("onnxruntime.dll"))),
        Some(PathBuf::from("onnxruntime.dll")),
        std::env::var_os("LOCALAPPDATA")
            .map(|dir| PathBuf::from(dir).join("RemoveBgRust").join("onnxruntime.dll")),
    ];

    candidates.into_iter().flatten().find(|path| path.is_file())
}

#[cfg(target_os = "windows")]
fn probe_runtime_dll(path: &Path) -> Option<String> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(
            file_name: *const u16,
            file: *mut c_void,
            flags: u32,
        ) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

    let resolved = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let wide: Vec<u16> = resolved
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let module = unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            std::ptr::null_mut(),
            LOAD_WITH_ALTERED_SEARCH_PATH,
        )
    };
    if module.is_null() {
        let code = unsafe { GetLastError() };
        Some(format!("Windows error {code} ({})", win32_error_hint(code)))
    } else {
        unsafe {
            FreeLibrary(module);
        }
        None
    }
}

#[cfg(not(target_os = "windows"))]
fn probe_runtime_dll(_path: &Path) -> Option<String> {
    None
}

#[cfg(target_os = "windows")]
fn win32_error_hint(code: u32) -> &'static str {
    match code {
        2 => "không tìm thấy onnxruntime.dll hoặc DLL phụ thuộc",
        3 => "không tìm thấy đường dẫn",
        5 => "bị chặn quyền truy cập — kiểm tra antivirus/quyền đọc tệp",
        32 => "tệp đang bị process khác khoá",
        126 => "không tìm thấy DLL phụ thuộc — thường thiếu Visual C++ Redistributable",
        127 => "không tìm thấy hàm trong DLL phụ thuộc",
        193 => "sai kiến trúc 32/64-bit hoặc tệp DLL bị hỏng",
        1114 => "DLL chạy hàm khởi tạo thất bại",
        _ => "lỗi nạp thư viện",
    }
}

fn post_process(raw: &[f32], mode: PostProcess, invert: bool) -> Vec<f32> {
    let mut values: Vec<f32> = match mode {
        PostProcess::MinMax => raw.to_vec(),
        PostProcess::Sigmoid => raw.iter().map(|v| sigmoid(*v)).collect(),
        PostProcess::SigmoidMinMax => raw.iter().map(|v| sigmoid(*v)).collect(),
        PostProcess::None => raw.iter().map(|v| v.clamp(0.0, 1.0)).collect(),
    };

    if matches!(mode, PostProcess::MinMax | PostProcess::SigmoidMinMax) {
        normalize_min_max(&mut values);
    }
    if invert {
        for value in &mut values {
            *value = 1.0 - *value;
        }
    }
    values
}

fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let z = value.exp();
        z / (1.0 + z)
    }
}

fn normalize_min_max(values: &mut [f32]) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for value in values.iter().copied() {
        if value.is_finite() {
            min = min.min(value);
            max = max.max(value);
        }
    }
    if !min.is_finite() || !max.is_finite() || max - min < 1e-9 {
        values.fill(0.0);
        return;
    }
    let range = max - min;
    for value in values.iter_mut() {
        *value = ((*value - min) / range).clamp(0.0, 1.0);
    }
}

fn soft_threshold(alpha: &mut [f32], threshold: f64) {
    if threshold <= 0.0 {
        return;
    }
    let threshold = threshold.min(0.95) as f32;
    let scale = 1.0 / (1.0 - threshold);
    for value in alpha.iter_mut() {
        *value = ((*value - threshold) * scale).clamp(0.0, 1.0);
    }
}

fn blend(target: &mut [f32], refined: &[f32], strength: f64) {
    let strength = strength.clamp(0.0, 1.0) as f32;
    let inverse = 1.0 - strength;
    for (target, refined) in target.iter_mut().zip(refined.iter()) {
        *target = *target * inverse + *refined * strength;
    }
}

fn grayscale(image: &RgbaImage) -> Vec<f32> {
    image
        .data
        .chunks_exact(4)
        .map(|pixel| {
            0.299 * pixel[0] as f32 / 255.0
                + 0.587 * pixel[1] as f32 / 255.0
                + 0.114 * pixel[2] as f32 / 255.0
        })
        .collect()
}

fn box_blur(source: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    if radius == 0 {
        return source.to_vec();
    }
    let mut temp = vec![0.0_f32; width * height];
    let mut output = vec![0.0_f32; width * height];
    let window = (2 * radius + 1) as f32;

    for y in 0..height {
        let row = y * width;
        let mut sum = 0.0_f32;
        for k in -(radius as isize)..=(radius as isize) {
            let x = k.clamp(0, width as isize - 1) as usize;
            sum += source[row + x];
        }
        for x in 0..width {
            temp[row + x] = sum / window;
            let remove = (x as isize - radius as isize).clamp(0, width as isize - 1) as usize;
            let add = (x as isize + radius as isize + 1).clamp(0, width as isize - 1) as usize;
            sum += source[row + add] - source[row + remove];
        }
    }

    for x in 0..width {
        let mut sum = 0.0_f32;
        for k in -(radius as isize)..=(radius as isize) {
            let y = k.clamp(0, height as isize - 1) as usize;
            sum += temp[y * width + x];
        }
        for y in 0..height {
            output[y * width + x] = sum / window;
            let remove = (y as isize - radius as isize).clamp(0, height as isize - 1) as usize;
            let add = (y as isize + radius as isize + 1).clamp(0, height as isize - 1) as usize;
            sum += temp[add * width + x] - temp[remove * width + x];
        }
    }

    output
}

fn guided_filter(
    guide: &[f32],
    source: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    epsilon: f64,
) -> Vec<f32> {
    let count = width * height;
    let mean_guide = box_blur(guide, width, height, radius);
    let mean_source = box_blur(source, width, height, radius);

    let mut product = vec![0.0_f32; count];
    for i in 0..count {
        product[i] = guide[i] * guide[i];
    }
    let var_guide = box_blur(&product, width, height, radius);
    for i in 0..count {
        product[i] = guide[i] * source[i];
    }
    let cov = box_blur(&product, width, height, radius);

    let mut a = vec![0.0_f32; count];
    let mut b = vec![0.0_f32; count];
    for i in 0..count {
        let variance = var_guide[i] - mean_guide[i] * mean_guide[i];
        let covariance = cov[i] - mean_guide[i] * mean_source[i];
        let ai = covariance / (variance + epsilon as f32);
        a[i] = ai;
        b[i] = mean_source[i] - ai * mean_guide[i];
    }

    let a = box_blur(&a, width, height, radius);
    let b = box_blur(&b, width, height, radius);
    let mut output = vec![0.0_f32; count];
    for i in 0..count {
        output[i] = (a[i] * guide[i] + b[i]).clamp(0.0, 1.0);
    }
    output
}

fn morphology(source: &[f32], width: usize, height: usize, radius: usize, minimum: bool) -> Vec<f32> {
    if radius == 0 {
        return source.to_vec();
    }
    let mut temp = vec![0.0_f32; width * height];
    let mut output = vec![0.0_f32; width * height];

    for y in 0..height {
        for x in 0..width {
            let mut value = if minimum { 1.0_f32 } else { 0.0_f32 };
            for k in -(radius as isize)..=(radius as isize) {
                let sx = (x as isize + k).clamp(0, width as isize - 1) as usize;
                let candidate = source[y * width + sx];
                if minimum {
                    value = value.min(candidate);
                } else {
                    value = value.max(candidate);
                }
            }
            temp[y * width + x] = value;
        }
    }
    for y in 0..height {
        for x in 0..width {
            let mut value = if minimum { 1.0_f32 } else { 0.0_f32 };
            for k in -(radius as isize)..=(radius as isize) {
                let sy = (y as isize + k).clamp(0, height as isize - 1) as usize;
                let candidate = temp[sy * width + x];
                if minimum {
                    value = value.min(candidate);
                } else {
                    value = value.max(candidate);
                }
            }
            output[y * width + x] = value;
        }
    }
    output
}
