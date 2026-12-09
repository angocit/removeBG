use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackgroundMode {
    Transparent,
    Color,
    Image,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportFormat {
    Png,
    Jpeg,
    Psd,
    Pdf,
}

impl ExportFormat {
    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Png => "png",
            ExportFormat::Jpeg => "jpg",
            ExportFormat::Psd => "psd",
            ExportFormat::Pdf => "pdf",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub model_id: String,
    pub threshold: f32,
    pub feather_radius: f32,
    pub shrink_pixels: i32,
    pub refine_edges: bool,
    pub refine_strength: f32,
    pub working_max_dimension: u32,
    pub brush_size: f32,
    pub brush_hardness: f32,
    pub outline_enabled: bool,
    pub outline_distance: f32,
    pub outline_width: f32,
    pub outline_color: String,
    pub background_mode: BackgroundMode,
    pub background_color: String,
    pub background_image: Option<PathBuf>,
    pub export_format: ExportFormat,
    pub jpeg_quality: u8,
    pub output_suffix: String,
    pub export_folder: PathBuf,
    pub banner_enabled: bool,
    pub banner_json_url: String,
    pub enhance_model_id: String,
    pub enhance_scale: u32,
    pub enhance_tile: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model_id: "u2net".to_string(),
            threshold: 0.10,
            feather_radius: 0.0,
            shrink_pixels: 0,
            refine_edges: false,
            refine_strength: 0.6,
            working_max_dimension: 2048,
            brush_size: 60.0,
            brush_hardness: 0.85,
            outline_enabled: false,
            outline_distance: 8.0,
            outline_width: 4.0,
            outline_color: "#FFFFFFFF".to_string(),
            background_mode: BackgroundMode::Transparent,
            background_color: "#FFFFFFFF".to_string(),
            background_image: None,
            export_format: ExportFormat::Png,
            jpeg_quality: 92,
            output_suffix: "_nobg".to_string(),
            export_folder: default_export_folder(),
            banner_enabled: true,
            banner_json_url: "https://data.vtools.vn/ads/banner.json".to_string(),
            enhance_model_id: "realesr-general-x4v3".to_string(),
            enhance_scale: 4,
            enhance_tile: 256,
        }
    }
}

fn default_export_folder() -> PathBuf {
    let pictures = std::env::var_os("USERPROFILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Pictures");
    pictures.join("TachNen")
}

pub fn data_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("RemoveBgRust")
}

/// Dùng chung thư mục mô hình với bản WPF để không phải tải lại.
pub fn models_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("RemoveBg")
        .join("models")
}

pub fn builtin_models_dir() -> PathBuf {
    models_dir().join("builtin")
}

pub fn custom_models_dir() -> PathBuf {
    models_dir().join("custom")
}

pub fn settings_path() -> PathBuf {
    data_dir().join("settings.json")
}

impl Settings {
    pub fn load() -> Self {
        let path = settings_path();
        let Ok(text) = fs::read_to_string(&path) else {
            return Self::default();
        };
        serde_json::from_str(&text).unwrap_or_default()
    }

    pub fn save(&self) {
        let path = settings_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let temp = path.with_extension("json.tmp");
            if fs::write(&temp, json).is_ok() {
                let _ = fs::rename(temp, path);
            }
        }
    }
}

pub fn ensure_dirs() -> std::io::Result<()> {
    fs::create_dir_all(data_dir())?;
    fs::create_dir_all(builtin_models_dir())?;
    fs::create_dir_all(custom_models_dir())?;
    fs::create_dir_all(data_dir().join("logs"))?;
    Ok(())
}

pub fn cache_dir() -> PathBuf {
    std::env::temp_dir()
        .join("RemoveBgRust")
        .join(format!(
            "session-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ))
}

pub fn parse_color_hex(text: &str) -> Option<[u8; 4]> {
    let mut value = text.trim();
    if let Some(stripped) = value.strip_prefix('#') {
        value = stripped;
    }
    let bytes = match value.len() {
        6 => {
            let r = u8::from_str_radix(&value[0..2], 16).ok()?;
            let g = u8::from_str_radix(&value[2..4], 16).ok()?;
            let b = u8::from_str_radix(&value[4..6], 16).ok()?;
            [r, g, b, 255]
        }
        8 => {
            let a = u8::from_str_radix(&value[0..2], 16).ok()?;
            let r = u8::from_str_radix(&value[2..4], 16).ok()?;
            let g = u8::from_str_radix(&value[4..6], 16).ok()?;
            let b = u8::from_str_radix(&value[6..8], 16).ok()?;
            [r, g, b, a]
        }
        _ => return None,
    };
    Some(bytes)
}

pub fn sanitize_file_name(value: &str) -> String {
    value
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect::<String>()
        .trim()
        .to_string()
}

pub fn export_target(
    folder: &Path,
    source_name: &str,
    suffix: &str,
    format: ExportFormat,
    source_path: Option<&Path>,
) -> PathBuf {
    let _ = fs::create_dir_all(folder);
    let base = sanitize_file_name(
        Path::new(source_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("image"),
    );
    let suffix = sanitize_file_name(suffix);
    let extension = format.extension();
    let mut candidate = folder.join(format!("{base}{suffix}.{extension}"));

    if let Some(source) = source_path {
        if same_path(&candidate, source) {
            candidate = folder.join(format!("{base}{suffix} (1).{extension}"));
        }
    }

    let mut index = 1;
    while candidate.exists() {
        candidate = folder.join(format!("{base}{suffix} ({index}).{extension}"));
        index += 1;
    }
    candidate
}

fn same_path(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a.to_string_lossy().eq_ignore_ascii_case(&b.to_string_lossy()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_target_uses_psd_and_pdf_extensions() {
        let dir = std::env::temp_dir().join(format!(
            "removebg-rust-settings-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        for (format, extension) in [
            (ExportFormat::Psd, "psd"),
            (ExportFormat::Pdf, "pdf"),
        ] {
            let target = export_target(&dir, "anh-san-pham.jpg", "_nobg", format, None);
            assert_eq!(
                target.extension().and_then(|value| value.to_str()),
                Some(extension)
            );
            assert!(target.to_string_lossy().contains("anh-san-pham_nobg"));
        }
        let _ = fs::remove_dir_all(dir);
    }
}
