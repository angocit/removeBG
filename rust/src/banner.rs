//! Banner quảng cáo trang chủ: đọc JSON + ảnh từ file cục bộ hoặc URL,
//! cache lại để lần mở sau hiển thị ngay.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::imageops::RgbaImage;
use crate::settings;

const MAX_IMAGE_BYTES: usize = 12 * 1024 * 1024;

pub type FetchResult = Result<Option<BannerPayload>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BannerFit {
    Cover,
    Contain,
}

impl Default for BannerFit {
    fn default() -> Self {
        Self::Cover
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BannerConfig {
    pub image: String,
    pub url: String,
    pub alt: String,
    pub enabled: bool,
    pub fit: BannerFit,
}

impl Default for BannerConfig {
    fn default() -> Self {
        Self {
            image: String::new(),
            url: String::new(),
            alt: String::new(),
            enabled: true,
            fit: BannerFit::Cover,
        }
    }
}

impl BannerConfig {
    pub fn is_valid(&self) -> bool {
        self.enabled
            && !self.image.trim().is_empty()
            && is_web_url(self.url.trim())
    }
}

#[derive(Debug, Clone)]
pub enum BannerSource {
    Local(PathBuf),
    Remote(String),
}

impl BannerSource {
    pub fn key(&self) -> String {
        match self {
            BannerSource::Local(path) => format!("file:{}", path.display()),
            BannerSource::Remote(url) => format!("url:{url}"),
        }
    }

    pub fn label(&self) -> String {
        match self {
            BannerSource::Local(path) => path.display().to_string(),
            BannerSource::Remote(url) => url.clone(),
        }
    }
}

pub struct BannerPayload {
    pub config: BannerConfig,
    pub image: RgbaImage,
}

pub fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn local_candidates() -> Vec<PathBuf> {
    vec![
        exe_dir().join("banner.json"),
        settings::data_dir().join("banner.json"),
    ]
}

fn resolve_local_path(value: &str) -> PathBuf {
    let path = PathBuf::from(value);
    if path.is_absolute() {
        return path;
    }
    let beside_exe = exe_dir().join(&path);
    if beside_exe.exists() {
        beside_exe
    } else {
        path
    }
}

/// `banner_json_url` rỗng => tự tìm `banner.json` cạnh exe, rồi trong
/// `%LOCALAPPDATA%\RemoveBgRust`. Có thể nhập URL hoặc đường dẫn file.
pub fn resolve_source(value: &str) -> Option<BannerSource> {
    let value = value.trim();
    if !value.is_empty() {
        if is_web_url(value) {
            return Some(BannerSource::Remote(value.to_string()));
        }
        return Some(BannerSource::Local(resolve_local_path(value)));
    }

    local_candidates()
        .into_iter()
        .find(|path| path.is_file())
        .map(BannerSource::Local)
}

/// Ảnh/texture hiển thị ngay khi mở app: file cục bộ hoặc cache lần trước.
pub fn load_initial(source: &BannerSource) -> Option<BannerPayload> {
    match source {
        BannerSource::Local(path) => {
            let config = read_config_file(path).ok()?;
            if !config.is_valid() {
                return None;
            }
            if is_web_url(config.image.trim()) {
                let (cached_config, image) = load_cache(&source.key())?;
                if cached_config.image.trim() == config.image.trim() {
                    return Some(BannerPayload { config, image });
                }
                None
            } else {
                let image = load_local_image(path.parent(), &config.image).ok()?;
                Some(BannerPayload { config, image })
            }
        }
        BannerSource::Remote(url) => {
            let (config, image) = load_cache(&format!("url:{url}"))?;
            if config.is_valid() {
                Some(BannerPayload { config, image })
            } else {
                None
            }
        }
    }
}

/// Tải mới JSON + ảnh. Trả `Ok(None)` khi banner bị tắt hoặc cấu hình rỗng.
pub fn fetch(source: &BannerSource) -> FetchResult {
    let (config, config_dir, remote_base) = match source {
        BannerSource::Local(path) => {
            let config = read_config_file(path)?;
            (config, path.parent().map(Path::to_path_buf), None)
        }
        BannerSource::Remote(url) => {
            let text = http_text(url)?;
            let config = serde_json::from_str::<BannerConfig>(&text)
                .with_context(|| format!("JSON banner không hợp lệ: {url}"))?;
            (config, None, Some(url.clone()))
        }
    };

    if !config.enabled {
        return Ok(None);
    }
    if config.image.trim().is_empty() {
        anyhow::bail!("Banner thiếu trường image.");
    }
    if !is_web_url(config.url.trim()) {
        anyhow::bail!("Banner có URL không hợp lệ.");
    }

    let image_bytes = if is_web_url(config.image.trim()) {
        http_bytes(config.image.trim())?
    } else if let Some(base) = remote_base.as_deref() {
        let joined = reqwest::Url::parse(base)
            .and_then(|url| url.join(config.image.trim()))
            .with_context(|| format!("Đường dẫn ảnh banner không hợp lệ: {}", config.image))?;
        http_bytes(joined.as_str())?
    } else {
        let path = resolve_image_path(config_dir.as_deref(), &config.image);
        fs::read(&path).with_context(|| format!("Không đọc được ảnh banner: {}", path.display()))?
    };
    if image_bytes.len() > MAX_IMAGE_BYTES {
        anyhow::bail!("Ảnh banner quá lớn (giới hạn 12 MB).");
    }
    let image = decode_image(&image_bytes)?;

    // Cache lỗi không nên làm hỏng banner đang hiển thị.
    let _ = save_cache(&source.key(), &config, &image_bytes);

    Ok(Some(BannerPayload { config, image }))
}

pub fn open_url(url: &str) -> bool {
    let url = url.trim();
    if !is_web_url(url) {
        return false;
    }
    open_url_platform(url)
}

#[cfg(target_os = "windows")]
fn open_url_platform(url: &str) -> bool {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    Command::new("rundll32.exe")
        .args(["url.dll,FileProtocolHandler", url])
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .is_ok()
}

#[cfg(not(target_os = "windows"))]
fn open_url_platform(url: &str) -> bool {
    use std::process::Command;
    Command::new("xdg-open").arg(url).spawn().is_ok()
}

fn read_config_file(path: &Path) -> Result<BannerConfig> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("Không đọc được JSON banner: {}", path.display()))?;
    serde_json::from_str(&text)
        .with_context(|| format!("JSON banner không hợp lệ: {}", path.display()))
}

fn resolve_image_path(base_dir: Option<&Path>, image: &str) -> PathBuf {
    let image = PathBuf::from(image.trim());
    if image.is_absolute() {
        return image;
    }

    let mut candidates = Vec::new();
    if let Some(base) = base_dir {
        candidates.push(base.join(&image));
    }
    candidates.push(exe_dir().join(&image));
    candidates.push(settings::data_dir().join(&image));
    if let Ok(current) = std::env::current_dir() {
        candidates.push(current.join(&image));
    }

    candidates
        .iter()
        .find(|candidate| candidate.is_file())
        .cloned()
        .unwrap_or_else(|| candidates.into_iter().next().unwrap_or(image))
}

fn load_local_image(base_dir: Option<&Path>, image: &str) -> Result<RgbaImage> {
    let path = resolve_image_path(base_dir, image);
    let bytes = fs::read(&path)
        .with_context(|| format!("Không đọc được ảnh banner: {}", path.display()))?;
    decode_image(&bytes)
}

fn decode_image(bytes: &[u8]) -> Result<RgbaImage> {
    let decoded = image::load_from_memory(bytes).context("Không giải mã được ảnh banner")?;
    let rgba = decoded.to_rgba8();
    let (width, height) = rgba.dimensions();
    if width == 0 || height == 0 {
        anyhow::bail!("Ảnh banner rỗng.");
    }
    Ok(RgbaImage::from_raw(width, height, rgba.into_raw()))
}

fn is_web_url(value: &str) -> bool {
    reqwest::Url::parse(value)
        .map(|url| matches!(url.scheme(), "http" | "https") && url.host_str().is_some())
        .unwrap_or(false)
}

fn http_client() -> Result<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(12))
        .user_agent("reMoveBG/1.0 (+https://vtools.vn)")
        .build()
        .context("Không tạo được HTTP client cho banner")
}

fn http_text(url: &str) -> Result<String> {
    let client = http_client()?;
    let response = client
        .get(url)
        .send()
        .with_context(|| format!("Không tải được JSON banner: {url}"))?
        .error_for_status()
        .with_context(|| format!("Máy chủ JSON banner trả lỗi: {url}"))?;
    response
        .text()
        .context("Không đọc được nội dung JSON banner")
}

fn http_bytes(url: &str) -> Result<Vec<u8>> {
    let client = http_client()?;
    let response = client
        .get(url)
        .send()
        .with_context(|| format!("Không tải được ảnh banner: {url}"))?
        .error_for_status()
        .with_context(|| format!("Máy chủ ảnh banner trả lỗi: {url}"))?;
    let bytes = response
        .bytes()
        .context("Không đọc được dữ liệu ảnh banner")?
        .to_vec();
    if bytes.len() > MAX_IMAGE_BYTES {
        anyhow::bail!("Ảnh banner quá lớn (giới hạn 12 MB).");
    }
    Ok(bytes)
}

#[derive(Serialize, Deserialize)]
struct CacheMeta {
    source: String,
    config: BannerConfig,
}

fn cache_paths() -> (PathBuf, PathBuf) {
    let dir = settings::data_dir().join("banner-cache");
    (dir.join("banner.json"), dir.join("banner.img"))
}

fn load_cache(source_key: &str) -> Option<(BannerConfig, RgbaImage)> {
    let (meta_path, image_path) = cache_paths();
    let meta: CacheMeta = serde_json::from_str(&fs::read_to_string(meta_path).ok()?).ok()?;
    if meta.source != source_key {
        return None;
    }
    let bytes = fs::read(image_path).ok()?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return None;
    }
    let image = decode_image(&bytes).ok()?;
    Some((meta.config, image))
}

fn save_cache(source_key: &str, config: &BannerConfig, image_bytes: &[u8]) -> Result<()> {
    let (meta_path, image_path) = cache_paths();
    if let Some(parent) = image_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&image_path, image_bytes)?;
    let meta = CacheMeta {
        source: source_key.to_string(),
        config: config.clone(),
    };
    let meta_text = serde_json::to_string_pretty(&meta)?;
    fs::write(meta_path, meta_text)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_json_defaults_to_enabled_cover() {
        let config: BannerConfig =
            serde_json::from_str(r#"{"image":"banner.png","url":"https://vtools.vn"}"#).unwrap();
        assert!(config.enabled);
        assert_eq!(config.fit, BannerFit::Cover);
        assert!(config.is_valid());
    }

    #[test]
    fn disabled_flag_is_respected() {
        let config: BannerConfig = serde_json::from_str(
            r#"{"image":"banner.png","url":"https://vtools.vn","enabled":false}"#,
        )
        .unwrap();
        assert!(!config.enabled);
        assert!(!config.is_valid());
    }

    #[test]
    fn local_image_resolves_relative_to_json() {
        let dir = std::env::temp_dir().join(format!(
            "removebg-rust-banner-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image = image::RgbaImage::from_pixel(4, 2, image::Rgba([10, 20, 30, 255]));
        image.save(dir.join("banner.png")).unwrap();
        let loaded = load_local_image(Some(&dir), "banner.png").unwrap();
        assert_eq!((loaded.width, loaded.height), (4, 2));
        let _ = fs::remove_dir_all(dir);
    }
}
