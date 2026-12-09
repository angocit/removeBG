use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::settings;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PostProcess {
    MinMax,
    Sigmoid,
    SigmoidMinMax,
    None,
}

impl Default for PostProcess {
    fn default() -> Self {
        Self::MinMax
    }
}

/// Loại tác vụ của mô hình ONNX.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelTask {
    /// Tách nền: trả về mask 1 kênh.
    Segment,
    /// Tăng chất lượng: siêu phân giải ảnh RGB (ví dụ Real-ESRGAN).
    Enhance,
}

impl Default for ModelTask {
    fn default() -> Self {
        Self::Segment
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
pub struct ModelManifest {
    pub id: String,
    pub name: String,
    pub description: String,
    pub file_name: String,
    pub input_width: u32,
    pub input_height: u32,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub post_process: PostProcess,
    pub output_name: Option<String>,
    pub invert: bool,
    pub task: ModelTask,
    /// Hệ số phóng đại gốc của mô hình tăng chất lượng (thường là 4).
    pub scale: u32,
    pub download_url: Option<String>,
    pub md5: Option<String>,
    pub size_bytes: u64,
    pub license: Option<String>,
    pub license_url: Option<String>,
    pub source_url: Option<String>,
}

impl Default for ModelManifest {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            description: String::new(),
            file_name: "model.onnx".to_string(),
            input_width: 320,
            input_height: 320,
            mean: vec![0.485, 0.456, 0.406],
            std: vec![0.229, 0.224, 0.225],
            post_process: PostProcess::MinMax,
            output_name: None,
            invert: false,
            task: ModelTask::Segment,
            scale: 4,
            download_url: None,
            md5: None,
            size_bytes: 0,
            license: None,
            license_url: None,
            source_url: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Model {
    pub manifest: ModelManifest,
    pub base_dir: PathBuf,
    pub is_builtin: bool,
}

impl Model {
    pub fn path(&self) -> PathBuf {
        self.base_dir.join(&self.manifest.file_name)
    }

    pub fn is_downloaded(&self) -> bool {
        self.path().is_file()
    }

    pub fn size_label(&self) -> String {
        if self.manifest.size_bytes == 0 {
            "—".to_string()
        } else {
            format!("{:.1} MB", self.manifest.size_bytes as f64 / 1_048_576.0)
        }
    }

    pub fn source_label(&self) -> String {
        if self.is_builtin {
            "Mô hình có sẵn".to_string()
        } else {
            "Mô hình cá nhân".to_string()
        }
    }
}

pub fn builtin_models() -> Vec<Model> {
    const REMBG: &str = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/";
    let base = settings::builtin_models_dir();

    let mut models = Vec::new();

    models.push(Model {
        manifest: ModelManifest {
            id: "u2netp".into(),
            name: "U2-Net Lite (nhanh, nhẹ)".into(),
            description: "Chỉ 4,4 MB, chạy CPU rất nhanh; phù hợp khi cần thử nhanh hoặc máy yếu. Viền mềm hơn U2-Net đầy đủ.".into(),
            file_name: "u2netp.onnx".into(),
            input_width: 320,
            input_height: 320,
            post_process: PostProcess::MinMax,
            download_url: Some(format!("{REMBG}u2netp.onnx")),
            md5: Some("8e83ca70e441ab06c318d82300c84806".into()),
            size_bytes: 4_574_861,
            license: Some("Apache-2.0 (U²-Net)".into()),
            license_url: Some("https://github.com/xuebinqin/U-2-Net".into()),
            source_url: Some("https://github.com/danielgatis/rembg".into()),
            ..Default::default()
        },
        base_dir: base.clone(),
        is_builtin: true,
    });

    models.push(Model {
        manifest: ModelManifest {
            id: "u2net".into(),
            name: "U2-Net (cân bằng)".into(),
            description: "Bản U²-Net đầy đủ, viền mượt hơn Lite. Tải một lần 168 MB, sau đó chạy hoàn toàn offline.".into(),
            file_name: "u2net.onnx".into(),
            input_width: 320,
            input_height: 320,
            post_process: PostProcess::MinMax,
            download_url: Some(format!("{REMBG}u2net.onnx")),
            md5: Some("60024c5c889badc19c04ad937298a77b".into()),
            size_bytes: 175_997_641,
            license: Some("Apache-2.0 (U²-Net)".into()),
            license_url: Some("https://github.com/xuebinqin/U-2-Net".into()),
            source_url: Some("https://github.com/danielgatis/rembg".into()),
            ..Default::default()
        },
        base_dir: base.clone(),
        is_builtin: true,
    });

    models.push(Model {
        manifest: ModelManifest {
            id: "isnet-general-use".into(),
            name: "IS-Net (chất lượng cao)".into(),
            description: "Đầu vào 1024 px, giữ tóc và chi tiết nhỏ tốt hơn. Tải một lần 170 MB, chậm hơn trên CPU.".into(),
            file_name: "isnet-general-use.onnx".into(),
            input_width: 1024,
            input_height: 1024,
            mean: vec![0.5, 0.5, 0.5],
            std: vec![1.0, 1.0, 1.0],
            post_process: PostProcess::MinMax,
            download_url: Some(format!("{REMBG}isnet-general-use.onnx")),
            md5: Some("fc16ebd8b0c10d971d3513d564d01e29".into()),
            size_bytes: 178_648_008,
            license: Some("Apache-2.0 (DIS)".into()),
            license_url: Some("https://github.com/xuebinqin/DIS".into()),
            source_url: Some("https://github.com/danielgatis/rembg".into()),
            ..Default::default()
        },
        base_dir: base.clone(),
        is_builtin: true,
    });

    models.push(Model {
        manifest: ModelManifest {
            id: "realesr-general-x4v3".into(),
            name: "Real-ESRGAN General ×4".into(),
            description: "Tăng chất lượng ảnh ×4: làm nét, giảm nhiễu và vỡ khối JPEG. Phù hợp ảnh sản phẩm/đời thường; chạy CPU theo từng ô nhỏ. Chỉ 4,9 MB.".into(),
            file_name: "realesr-general-x4v3.onnx".into(),
            input_width: 256,
            input_height: 256,
            mean: vec![0.0, 0.0, 0.0],
            std: vec![1.0, 1.0, 1.0],
            post_process: PostProcess::None,
            output_name: Some("output".into()),
            invert: false,
            task: ModelTask::Enhance,
            scale: 4,
            download_url: Some("https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx".into()),
            md5: Some("6a42e217b2fef9d39078fa811c8427c6".into()),
            size_bytes: 4_866_420,
            license: Some("BSD-3-Clause (Real-ESRGAN)".into()),
            license_url: Some("https://github.com/xinntao/Real-ESRGAN".into()),
            source_url: Some("https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx".into()),
        },
        base_dir: base,
        is_builtin: true,
    });

    models
}

pub fn load_all() -> Vec<Model> {
    let mut models = builtin_models();
    models.extend(load_custom_models());
    models
}

pub fn load_custom_models() -> Vec<Model> {
    let dir = settings::custom_models_dir();
    let mut result = Vec::new();
    let Ok(entries) = fs::read_dir(&dir) else {
        return result;
    };

    for entry in entries.flatten() {
        let manifest_path = entry.path().join("model.json");
        if !manifest_path.is_file() {
            continue;
        }
        let Ok(text) = fs::read_to_string(&manifest_path) else {
            continue;
        };
        let Ok(mut manifest) = serde_json::from_str::<ModelManifest>(&text) else {
            continue;
        };
        if manifest.id.trim().is_empty() {
            manifest.id = entry.file_name().to_string_lossy().to_string();
        }
        if manifest.name.trim().is_empty() {
            manifest.name = manifest.id.clone();
        }
        if manifest.mean.len() != 3 {
            manifest.mean = vec![0.485, 0.456, 0.406];
        }
        if manifest.std.len() != 3 {
            manifest.std = vec![0.229, 0.224, 0.225];
        }
        if manifest.input_width < 64 {
            manifest.input_width = 320;
        }
        if manifest.input_height < 64 {
            manifest.input_height = 320;
        }
        let base_dir = entry.path();
        result.push(Model {
            manifest,
            base_dir,
            is_builtin: false,
        });
    }

    result.sort_by(|a, b| a.manifest.name.cmp(&b.manifest.name));
    result
}

pub fn import_custom_model(
    source_onnx: &Path,
    manifest: ModelManifest,
) -> anyhow::Result<Model> {
    if !source_onnx.is_file() {
        anyhow::bail!("Không tìm thấy tệp ONNX.");
    }

    let id = normalize_id(&manifest.id);
    let id = if id.is_empty() {
        format!(
            "custom-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        )
    } else {
        id
    };

    let folder = settings::custom_models_dir().join(&id);
    fs::create_dir_all(&folder)?;

    let file_name = source_onnx
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.onnx")
        .to_string();
    let target = folder.join(&file_name);
    if source_onnx != target {
        fs::copy(source_onnx, &target)?;
    }

    let mut manifest = manifest;
    manifest.id = id.clone();
    manifest.file_name = file_name;
    manifest.name = if manifest.name.trim().is_empty() {
        id.clone()
    } else {
        manifest.name
    };
    manifest.download_url = None;
    manifest.md5 = None;
    manifest.size_bytes = target.metadata().map(|m| m.len()).unwrap_or(0);
    if manifest.description.trim().is_empty() {
        manifest.description = "Mô hình cá nhân (ONNX).".to_string();
    }
    if manifest.license.is_none() {
        manifest.license = Some("Mô hình cá nhân".to_string());
    }

    let json = serde_json::to_string_pretty(&manifest)?;
    fs::write(folder.join("model.json"), json)?;

    Ok(Model {
        manifest,
        base_dir: folder,
        is_builtin: false,
    })
}

pub fn normalize_id(value: &str) -> String {
    let mut text = value.trim().to_lowercase();
    if let Some(dot) = text.find('.') {
        if text[dot..].chars().all(|c| c == '.' || c.is_ascii_digit()) {
            text.truncate(dot);
        }
    }
    let mut result = String::new();
    let mut last_dash = false;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            result.push(ch);
            last_dash = false;
        } else if ch == '-' || ch == '_' || ch.is_whitespace() {
            if !last_dash && !result.is_empty() {
                result.push('-');
                last_dash = true;
            }
        }
    }
    result.trim_matches('-').chars().take(60).collect()
}

pub fn download_model(
    model: &Model,
    mut progress: impl FnMut(u64, u64, f64),
    cancel: &AtomicBool,
) -> anyhow::Result<()> {
    let url = model
        .manifest
        .download_url
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("Mô hình này không có liên kết tải xuống."))?;

    fs::create_dir_all(model.base_dir.clone())?;
    let target = model.path();
    let partial = target.with_extension("onnx.part");

    let response = reqwest::blocking::get(url)?;
    let response = response.error_for_status()?;
    let total = response.content_length().unwrap_or(model.manifest.size_bytes);
    let mut reader = response;
    let mut file = fs::File::create(&partial)?;

    let mut received: u64 = 0;
    let mut buffer = vec![0_u8; 128 * 1024];
    let started = std::time::Instant::now();
    let mut last_report = 0_u64;

    loop {
        if cancel.load(Ordering::Relaxed) {
            anyhow::bail!("Đã huỷ tải mô hình.");
        }
        let read = std::io::Read::read(&mut reader, &mut buffer)?;
        if read == 0 {
            break;
        }
        std::io::Write::write_all(&mut file, &buffer[..read])?;
        received += read as u64;
        if received - last_report > 256 * 1024 || received == total {
            last_report = received;
            let elapsed = started.elapsed().as_secs_f64().max(0.001);
            progress(received, total, received as f64 / elapsed);
        }
    }

    drop(file);

    if total > 0 && received != total {
        anyhow::bail!("Tải xuống chưa đầy đủ ({received}/{total} byte).");
    }

    if let Some(expected) = model.manifest.md5.as_deref() {
        let actual = md5_file(&partial)?;
        if !actual.eq_ignore_ascii_case(expected) {
            let _ = fs::remove_file(&partial);
            anyhow::bail!("Checksum mô hình không khớp. Vui lòng thử lại.");
        }
    }

    fs::rename(&partial, &target)?;
    progress(received, total.max(received), 0.0);
    Ok(())
}

fn md5_file(path: &Path) -> anyhow::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut ctx = md5::Context::new();
    let mut buffer = vec![0_u8; 256 * 1024];
    loop {
        let read = std::io::Read::read(&mut file, &mut buffer)?;
        if read == 0 {
            break;
        }
        ctx.consume(&buffer[..read]);
    }
    Ok(format!("{:x}", ctx.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tải thử mô hình tăng chất lượng qua đúng client `reqwest` của ứng dụng.
    /// Chạy thủ công: `$env:REMOVEBG_DOWNLOAD_TEST = "1"; cargo test --release download_smoke -- --nocapture`
    #[test]
    fn download_smoke_fetches_enhance_model() {
        if std::env::var("REMOVEBG_DOWNLOAD_TEST").is_err() {
            return;
        }
        let mut model = builtin_models()
            .into_iter()
            .find(|m| m.manifest.id == "realesr-general-x4v3")
            .expect("có mô hình tăng chất lượng");
        let dir = std::env::temp_dir().join(format!("removebg-dl-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        model.base_dir = dir.clone();

        let cancel = AtomicBool::new(false);
        let result = download_model(&model, |_, _, _| {}, &cancel);
        assert!(result.is_ok(), "tải thất bại: {:?}", result.err());
        assert!(model.path().is_file());
        let size = fs::metadata(model.path()).unwrap().len();
        assert_eq!(size, model.manifest.size_bytes);
        let _ = fs::remove_dir_all(&dir);
    }
}
