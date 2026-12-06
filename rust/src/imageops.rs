use anyhow::{Context, Result};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::imageops::FilterType;
use image::{ExtendedColorType, GrayImage, ImageEncoder, RgbaImage as ImgRgba};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use crate::outline::{self, OutlineOptions};
use crate::settings::{BackgroundMode, Settings};

#[derive(Clone, Debug)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbaImage {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0; width as usize * height as usize * 4],
        }
    }

    pub fn from_raw(width: u32, height: u32, data: Vec<u8>) -> Self {
        Self {
            width,
            height,
            data,
        }
    }

    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn alpha(&self, index: usize) -> u8 {
        self.data[index * 4 + 3]
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn set_alpha(&mut self, index: usize, value: u8) {
        self.data[index * 4 + 3] = value;
    }

    pub fn clone_image(&self) -> Self {
        Self {
            width: self.width,
            height: self.height,
            data: self.data.clone(),
        }
    }

    pub fn resize(&self, width: u32, height: u32) -> Self {
        if self.width == width && self.height == height {
            return self.clone_image();
        }
        let source = ImgRgba::from_raw(self.width, self.height, self.data.clone())
            .expect("valid image buffer");
        let resized = image::imageops::resize(&source, width, height, FilterType::Triangle);
        Self::from_raw(width, height, resized.into_raw())
    }

    pub fn preview(&self, max_dimension: u32) -> Self {
        let (width, height) = fit_within(self.width, self.height, max_dimension);
        self.resize(width, height)
    }

    pub fn to_color_image(&self) -> egui::ColorImage {
        egui::ColorImage::from_rgba_unmultiplied(
            [self.width as usize, self.height as usize],
            &self.data,
        )
    }
}

pub fn fit_within(width: u32, height: u32, max_dimension: u32) -> (u32, u32) {
    if max_dimension == 0 || (width <= max_dimension && height <= max_dimension) {
        return (width.max(1), height.max(1));
    }
    let scale = max_dimension as f32 / width.max(height) as f32;
    (
        (width as f32 * scale).round().max(1.0) as u32,
        (height as f32 * scale).round().max(1.0) as u32,
    )
}

pub fn load(path: &Path) -> Result<RgbaImage> {
    let reader = image::ImageReader::open(path)
        .with_context(|| format!("Không mở được ảnh: {}", path.display()))?
        .with_guessed_format()
        .context("Không nhận diện được định dạng ảnh")?;
    let decoded = reader.decode().context("Không giải mã được ảnh")?;
    let mut image = decoded.to_rgba8();
    let orientation = read_orientation(path).unwrap_or(1);
    if orientation > 1 {
        image = apply_orientation(&image, orientation);
    }
    let (w, h) = image.dimensions();
    Ok(RgbaImage::from_raw(w, h, image.into_raw()))
}

fn read_orientation(path: &Path) -> Option<u16> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let exif = exif::Reader::new().read_from_container(&mut reader).ok()?;
    let field = exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY)?;
    match field.value {
        exif::Value::Short(ref values) => values.first().copied(),
        _ => None,
    }
}

fn apply_orientation(source: &ImgRgba, orientation: u16) -> ImgRgba {
    let (sw, sh) = source.dimensions();
    let rotated = matches!(orientation, 5 | 6 | 7 | 8);
    let (dw, dh) = if rotated { (sh, sw) } else { (sw, sh) };
    let mut target = ImgRgba::from_pixel(dw, dh, image::Rgba([0, 0, 0, 0]));

    for y in 0..dh {
        for x in 0..dw {
            let (sx, sy) = match orientation {
                2 => (sw - 1 - x, y),
                3 => (sw - 1 - x, sh - 1 - y),
                4 => (x, sh - 1 - y),
                5 => (y, x),
                6 => (y, sh - 1 - x),
                7 => (sw - 1 - y, sh - 1 - x),
                8 => (sw - 1 - y, x),
                _ => (x, y),
            };
            target.put_pixel(x, y, *source.get_pixel(sx, sy));
        }
    }

    target
}

pub fn resize_mask(
    mask: &[f32],
    source_width: usize,
    source_height: usize,
    target_width: usize,
    target_height: usize,
) -> Vec<f32> {
    if source_width == target_width && source_height == target_height {
        return mask.to_vec();
    }
    let bytes: Vec<u8> = mask
        .iter()
        .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let Some(gray) = GrayImage::from_raw(source_width as u32, source_height as u32, bytes) else {
        return vec![0.0; target_width * target_height];
    };
    let resized = image::imageops::resize(
        &gray,
        target_width as u32,
        target_height as u32,
        FilterType::Triangle,
    );
    resized
        .as_raw()
        .iter()
        .map(|value| *value as f32 / 255.0)
        .collect()
}

pub fn save_png(image: &RgbaImage, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path).with_context(|| format!("Không tạo được {}", path.display()))?;
    let encoder = PngEncoder::new(file);
    encoder.write_image(
        &image.data,
        image.width,
        image.height,
        ExtendedColorType::Rgba8,
    )?;
    Ok(())
}

pub fn save_jpeg(image: &RgbaImage, path: &Path, quality: u8) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let flat = flatten(image, [255, 255, 255, 255]);
    let mut rgb = Vec::with_capacity(flat.pixel_count() * 3);
    for pixel in flat.data.chunks_exact(4) {
        rgb.extend_from_slice(&pixel[..3]);
    }
    let file = File::create(path).with_context(|| format!("Không tạo được {}", path.display()))?;
    let encoder = JpegEncoder::new_with_quality(file, quality.clamp(10, 100));
    encoder.write_image(
        &rgb,
        image.width,
        image.height,
        ExtendedColorType::Rgb8,
    )?;
    Ok(())
}

/// PSD một layer RGBA: giữ nguyên vùng trong suốt để mở lại trong Photoshop.
pub fn save_psd(image: &RgbaImage, path: &Path) -> Result<()> {
    if image.width == 0 || image.height == 0 {
        anyhow::bail!("Ảnh rỗng, không thể xuất PSD.");
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    use ag_psd::psd::{
        BlendMode, ColorMode, Layer, LayerAdditionalInfo, PixelData, Psd, WriteOptions,
    };
    use ag_psd::write_psd;

    let width = image.width as f64;
    let height = image.height as f64;
    let pixels = PixelData {
        width: image.width,
        height: image.height,
        data: image.data.clone(),
    };

    let mut layer = Layer::default();
    layer.top = Some(0.0);
    layer.left = Some(0.0);
    layer.bottom = Some(height);
    layer.right = Some(width);
    layer.blend_mode = Some(BlendMode::Normal);
    layer.opacity = Some(1.0);
    layer.image_data = Some(pixels.clone());
    layer.additional_info = LayerAdditionalInfo {
        name: Some("Layer 1".to_string()),
        ..Default::default()
    };

    let mut psd = Psd::default();
    psd.width = width;
    psd.height = height;
    psd.channels = Some(4.0);
    psd.bits_per_channel = Some(8.0);
    psd.color_mode = Some(ColorMode::Rgb);
    psd.image_data = Some(pixels);
    psd.children = Some(vec![layer]);

    let options = WriteOptions {
        no_background: Some(true),
        compress: Some(true),
        generate_thumbnail: Some(false),
        ..Default::default()
    };
    let bytes = write_psd(&psd, &options);
    std::fs::write(path, bytes)
        .with_context(|| format!("Không tạo được {}", path.display()))?;
    Ok(())
}

fn pdf_flate(data: &[u8]) -> Result<Vec<u8>> {
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data)?;
    Ok(encoder.finish()?)
}

/// PDF một trang A4, ảnh canh giữa; giữ vùng trong suốt bằng SMask.
pub fn save_pdf(image: &RgbaImage, path: &Path) -> Result<()> {
    if image.width == 0 || image.height == 0 {
        anyhow::bail!("Ảnh rỗng, không thể xuất PDF.");
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut rgb = Vec::with_capacity(image.width as usize * image.height as usize * 3);
    let mut alpha = Vec::with_capacity(image.width as usize * image.height as usize);
    let mut has_alpha = false;
    for pixel in image.data.chunks_exact(4) {
        rgb.extend_from_slice(&pixel[..3]);
        alpha.push(pixel[3]);
        has_alpha |= pixel[3] != 255;
    }
    let rgb_stream = pdf_flate(&rgb)?;
    let alpha_stream = if has_alpha {
        Some(pdf_flate(&alpha)?)
    } else {
        None
    };

    // A4 portrait/landscape, chừa lề 24 pt.
    let (page_w, page_h) = if image.width > image.height {
        (841.89_f64, 595.28_f64)
    } else {
        (595.28_f64, 841.89_f64)
    };
    let margin = 24.0_f64;
    let scale = ((page_w - margin * 2.0) / image.width as f64)
        .min((page_h - margin * 2.0) / image.height as f64);
    let draw_w = image.width as f64 * scale;
    let draw_h = image.height as f64 * scale;
    let draw_x = (page_w - draw_w) / 2.0;
    let draw_y = (page_h - draw_h) / 2.0;

    let content = format!(
        "q\n{draw_w:.3} 0 0 {draw_h:.3} {draw_x:.3} {draw_y:.3} cm\n/Im0 Do\nQ\n"
    );
    let content_id = if alpha_stream.is_some() { 6 } else { 5 };
    let smask_id = 5;

    let mut objects: Vec<Vec<u8>> = Vec::new();
    objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    objects.push(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec());
    objects.push(
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.2} {page_h:.2}] \
             /Resources << /XObject << /Im0 4 0 R >> >> /Contents {content_id} 0 R >>"
        )
        .into_bytes(),
    );

    let mut image_object = Vec::new();
    image_object.extend_from_slice(
        format!(
            "<< /Type /XObject /Subtype /Image /Width {} /Height {} \
             /ColorSpace /DeviceRGB /BitsPerComponent 8 /Interpolate true \
             /Filter /FlateDecode /Length {} ",
            image.width,
            image.height,
            rgb_stream.len()
        )
        .as_bytes(),
    );
    if alpha_stream.is_some() {
        image_object.extend_from_slice(format!("/SMask {smask_id} 0 R ").as_bytes());
    }
    image_object.extend_from_slice(b">>\nstream\n");
    image_object.extend_from_slice(&rgb_stream);
    image_object.extend_from_slice(b"\nendstream");
    objects.push(image_object);

    if let Some(alpha_stream) = alpha_stream {
        let mut alpha_object = Vec::new();
        alpha_object.extend_from_slice(
            format!(
                "<< /Type /XObject /Subtype /Image /Width {} /Height {} \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 \
                 /Filter /FlateDecode /Length {} >>\nstream\n",
                image.width,
                image.height,
                alpha_stream.len()
            )
            .as_bytes(),
        );
        alpha_object.extend_from_slice(&alpha_stream);
        alpha_object.extend_from_slice(b"\nendstream");
        objects.push(alpha_object);
    }

    let mut content_object = Vec::new();
    content_object.extend_from_slice(
        format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
    );
    content_object.extend_from_slice(content.as_bytes());
    content_object.extend_from_slice(b"\nendstream");
    objects.push(content_object);

    let mut output = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len());
    for (index, object) in objects.iter().enumerate() {
        offsets.push(output.len());
        output.extend_from_slice(format!("{} 0 obj\n", index + 1).as_bytes());
        output.extend_from_slice(object);
        output.extend_from_slice(b"\nendobj\n");
    }

    let xref_offset = output.len();
    output.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        output.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    output.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );

    std::fs::write(path, output)
        .with_context(|| format!("Không tạo được {}", path.display()))?;
    Ok(())
}

pub fn flatten(image: &RgbaImage, background: [u8; 4]) -> RgbaImage {
    let mut output = RgbaImage::new(image.width, image.height);
    for (index, (src, dst)) in image
        .data
        .chunks_exact(4)
        .zip(output.data.chunks_exact_mut(4))
        .enumerate()
    {
        let alpha = src[3] as u32;
        let inverse = 255 - alpha;
        for channel in 0..3 {
            dst[channel] = ((src[channel] as u32 * alpha
                + background[channel] as u32 * inverse
                + 127)
                / 255) as u8;
        }
        dst[3] = 255;
        let _ = index;
    }
    output
}

pub fn composite_cover(foreground: &RgbaImage, background: &RgbaImage) -> RgbaImage {
    let scale = (foreground.width as f32 / background.width as f32)
        .max(foreground.height as f32 / background.height as f32);
    let target_w = (background.width as f32 * scale).ceil().max(foreground.width as f32) as u32;
    let target_h = (background.height as f32 * scale).ceil().max(foreground.height as f32) as u32;
    let resized = background.resize(target_w, target_h);
    let offset_x = ((target_w - foreground.width) / 2) as usize;
    let offset_y = ((target_h - foreground.height) / 2) as usize;

    let mut output = RgbaImage::new(foreground.width, foreground.height);
    let row_bytes = foreground.width as usize * 4;
    for y in 0..foreground.height as usize {
        let src_start = (y + offset_y) * target_w as usize * 4 + offset_x * 4;
        let dst_start = y * row_bytes;
        output.data[dst_start..dst_start + row_bytes]
            .copy_from_slice(&resized.data[src_start..src_start + row_bytes]);
    }
    composite(foreground, &output)
}

pub fn composite(foreground: &RgbaImage, background: &RgbaImage) -> RgbaImage {
    let mut output = RgbaImage::new(foreground.width, foreground.height);
    for ((fg, bg), dst) in foreground
        .data
        .chunks_exact(4)
        .zip(background.data.chunks_exact(4))
        .zip(output.data.chunks_exact_mut(4))
    {
        let alpha = fg[3] as u32;
        let inverse = 255 - alpha;
        for channel in 0..3 {
            dst[channel] =
                ((fg[channel] as u32 * alpha + bg[channel] as u32 * inverse + 127) / 255) as u8;
        }
        dst[3] = 255;
    }
    output
}

pub fn apply_export_background(image: &RgbaImage, settings: &Settings) -> Result<RgbaImage> {
    match settings.background_mode {
        BackgroundMode::Transparent => Ok(image.clone_image()),
        BackgroundMode::Color => {
            let color = crate::settings::parse_color_hex(&settings.background_color)
                .unwrap_or([255, 255, 255, 255]);
            Ok(flatten(image, color))
        }
        BackgroundMode::Image => {
            let Some(path) = settings.background_image.as_ref() else {
                anyhow::bail!("Chưa chọn ảnh nền.");
            };
            if !path.is_file() {
                anyhow::bail!("Không tìm thấy ảnh nền: {}", path.display());
            }
            let background = load(path)?;
            let cover = composite_cover(image, &background);
            Ok(flatten(&cover, [255, 255, 255, 255]))
        }
    }
}

pub fn export_cached(
    cache_path: &Path,
    target_path: &Path,
    settings: &Settings,
) -> Result<()> {
    let outline_options = OutlineOptions::from_settings(settings);
    let outline_active = outline_options.is_active();
    let mut image = load(cache_path)?;

    if outline_active {
        outline::apply_outline(&mut image, outline_options, 1.0);
    }

    let mut output = apply_export_background(&image, settings)?;

    let format = match target_path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg") | Some("jpeg") => crate::settings::ExportFormat::Jpeg,
        Some("psd") => crate::settings::ExportFormat::Psd,
        Some("pdf") => crate::settings::ExportFormat::Pdf,
        Some("png") => crate::settings::ExportFormat::Png,
        _ => settings.export_format,
    };

    match format {
        crate::settings::ExportFormat::Png => {
            if settings.background_mode == BackgroundMode::Transparent && !outline_active {
                if let Some(parent) = target_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::copy(cache_path, target_path)?;
                return Ok(());
            }
            if settings.background_mode != BackgroundMode::Transparent {
                output = flatten(&output, [255, 255, 255, 255]);
            }
            save_png(&output, target_path)
        }
        crate::settings::ExportFormat::Jpeg => {
            save_jpeg(&output, target_path, settings.jpeg_quality)
        }
        crate::settings::ExportFormat::Psd => save_psd(&output, target_path),
        crate::settings::ExportFormat::Pdf => save_pdf(&output, target_path),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::ExportFormat;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "removebg-rust-image-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resize_preserves_dimensions() {
        let image = RgbaImage::from_raw(2, 2, vec![255; 16]);
        let resized = image.resize(4, 4);
        assert_eq!(resized.width, 4);
        assert_eq!(resized.height, 4);
    }

    #[test]
    fn transparent_png_export_copies_cache() {
        let dir = temp_dir("transparent");
        let cache = dir.join("cache.png");
        let target = dir.join("out.png");
        let mut image = RgbaImage::new(8, 8);
        image.data[3] = 255;
        save_png(&image, &cache).unwrap();
        let settings = Settings::default();
        export_cached(&cache, &target, &settings).unwrap();
        assert!(target.is_file());
        let loaded = load(&target).unwrap();
        assert_eq!(loaded.data[3], 255);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn export_applies_outline_with_gap() {
        let dir = temp_dir("outline-export");
        let cache = dir.join("cache.png");
        let target = dir.join("out.png");
        let mut image = RgbaImage::new(100, 100);
        for y in 0..100 {
            for x in 0..100 {
                let dx = x as f32 + 0.5 - 50.0;
                let dy = y as f32 + 0.5 - 50.0;
                if dx * dx + dy * dy <= 20.0 * 20.0 {
                    let index = (y * 100 + x) as usize * 4;
                    image.data[index] = 200;
                    image.data[index + 3] = 255;
                }
            }
        }
        save_png(&image, &cache).unwrap();

        let mut settings = Settings::default();
        settings.outline_enabled = true;
        settings.outline_distance = 5.0;
        settings.outline_width = 3.0;
        settings.outline_color = "#FFFF0000".to_string();
        export_cached(&cache, &target, &settings).unwrap();

        let outlined = load(&target).unwrap();
        let gap = (50 * 100 + 73) as usize * 4;
        assert_eq!(outlined.data[gap + 3], 0);
        let band = (50 * 100 + 77) as usize * 4;
        assert_eq!(outlined.data[band], 255);
        assert_eq!(outlined.data[band + 1], 0);
        assert!(outlined.data[band + 3] > 100);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn psd_export_keeps_transparent_layer() {
        let dir = temp_dir("psd");
        let cache = dir.join("cache.png");
        let target = dir.join("out.psd");
        let mut image = RgbaImage::new(4, 4);
        image.data[4..8].copy_from_slice(&[10, 20, 30, 255]);
        save_png(&image, &cache).unwrap();

        let settings = Settings::default();
        export_cached(&cache, &target, &settings).unwrap();

        let bytes = std::fs::read(&target).unwrap();
        assert!(bytes.starts_with(b"8BPS"));
        let options = ag_psd::psd::ReadOptions {
            use_image_data: Some(true),
            ..Default::default()
        };
        let psd = ag_psd::read_psd(&bytes, &options).unwrap();
        assert_eq!(psd.width, 4.0);
        assert_eq!(psd.height, 4.0);
        let composite = psd.image_data.as_ref().expect("composite RGBA");
        assert_eq!(composite.data[3], 0);
        let layer = psd
            .children
            .as_ref()
            .and_then(|children| children.first())
            .expect("subject layer");
        let layer_pixels = layer.image_data.as_ref().expect("layer RGBA");
        assert_eq!(layer_pixels.data[3], 0);
        assert_eq!(&layer_pixels.data[4..8], &[10, 20, 30, 255]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn pdf_export_has_page_and_alpha_mask() {
        let dir = temp_dir("pdf");
        let cache = dir.join("cache.png");
        let target = dir.join("out.pdf");
        let mut image = RgbaImage::new(8, 8);
        image.data[0..4].copy_from_slice(&[255, 0, 0, 255]);
        save_png(&image, &cache).unwrap();

        let settings = Settings::default();
        export_cached(&cache, &target, &settings).unwrap();

        let bytes = std::fs::read(&target).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.starts_with("%PDF-1.4"));
        assert!(text.contains("/Type /Page"));
        assert!(text.contains("/Subtype /Image"));
        assert!(text.contains("/SMask 5 0 R"));
        let start = text.rfind("startxref").expect("startxref");
        let offset: usize = text[start + "startxref".len()..]
            .trim_start()
            .split_whitespace()
            .next()
            .and_then(|value| value.parse().ok())
            .expect("xref offset");
        assert!(offset < bytes.len());
        assert!(bytes[offset..].starts_with(b"xref"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn jpeg_export_flattens_on_white() {
        let dir = temp_dir("jpeg");
        let cache = dir.join("cache.png");
        let target = dir.join("out.jpg");
        let mut image = RgbaImage::new(8, 8);
        image.data[0] = 0;
        image.data[1] = 0;
        image.data[2] = 0;
        image.data[3] = 0;
        save_png(&image, &cache).unwrap();
        let mut settings = Settings::default();
        settings.export_format = ExportFormat::Jpeg;
        export_cached(&cache, &target, &settings).unwrap();
        let loaded = load(&target).unwrap();
        assert_eq!(loaded.data[3], 255);
        assert!(loaded.data[0] > 240);
        let _ = std::fs::remove_dir_all(dir);
    }
}
