use crate::imageops::RgbaImage;
use crate::settings::{self, Settings};

#[derive(Debug, Clone, Copy)]
pub struct OutlineOptions {
    pub enabled: bool,
    pub distance: f32,
    pub width: f32,
    pub color: [u8; 4],
}

impl OutlineOptions {
    pub fn from_settings(settings: &Settings) -> Self {
        Self {
            enabled: settings.outline_enabled,
            distance: settings.outline_distance.max(0.0),
            width: settings.outline_width.max(0.0),
            color: settings::parse_color_hex(&settings.outline_color)
                .unwrap_or([255, 255, 255, 255]),
        }
    }

    pub fn is_active(&self) -> bool {
        self.enabled && (self.distance + self.width) > 0.01 && self.color[3] > 0
    }
}

/// Vẽ đường bo bên ngoài chủ thể. Khoảng cách và độ dày tính bằng pixel của
/// ảnh đang xử lý; khi áp dụng lên preview, truyền `scale` để quy đổi.
pub fn apply_outline(image: &mut RgbaImage, options: OutlineOptions, scale: f32) {
    if !options.is_active() {
        return;
    }

    let width = image.width as usize;
    let height = image.height as usize;
    let count = width * height;
    let distance = options.distance as f64 * scale as f64;
    let thickness = (options.width as f64 * scale as f64).max(0.35);

    let mut mask = vec![false; count];
    let mut has_subject = false;
    for i in 0..count {
        let alpha = image.data[i * 4 + 3];
        if alpha >= 128 {
            mask[i] = true;
            has_subject = true;
        }
    }
    if !has_subject {
        return;
    }

    let squared = distance_transform(&mask, width, height);
    let color = options.color;

    for index in 0..count {
        if mask[index] {
            continue;
        }

        // Khoảng cách tới tâm pixel chủ thể gần nhất; trừ 0.5 để quy về mép object.
        let d = (squared[index].sqrt() - 0.5).max(0.0);
        if !d.is_finite() || d < distance || d > distance + thickness + 1.0 {
            continue;
        }

        let inner = (d - distance + 0.5).clamp(0.0, 1.0);
        let outer = (distance + thickness + 0.5 - d).clamp(0.0, 1.0);
        let coverage = inner.min(outer) * color[3] as f64 / 255.0;
        if coverage <= 0.005 {
            continue;
        }

        let alpha = (coverage * 255.0).round() as u8;
        let index4 = index * 4;
        image.data[index4] = color[0];
        image.data[index4 + 1] = color[1];
        image.data[index4 + 2] = color[2];
        image.data[index4 + 3] = alpha.max(image.data[index4 + 3]);
    }
}

fn distance_transform(mask: &[bool], width: usize, height: usize) -> Vec<f64> {
    const FAR: f64 = 1.0e20;
    let count = width * height;
    let mut grid = vec![FAR; count];
    for (index, is_subject) in mask.iter().copied().enumerate() {
        if is_subject {
            grid[index] = 0.0;
        }
    }

    let max_side = width.max(height);
    let mut f = vec![0.0_f64; max_side];
    let mut d = vec![0.0_f64; max_side];

    for y in 0..height {
        let row = y * width;
        f[..width].copy_from_slice(&grid[row..row + width]);
        dt1d(&f[..width], &mut d[..width]);
        grid[row..row + width].copy_from_slice(&d[..width]);
    }

    for x in 0..width {
        for y in 0..height {
            f[y] = grid[y * width + x];
        }
        dt1d(&f[..height], &mut d[..height]);
        for y in 0..height {
            grid[y * width + x] = d[y];
        }
    }

    grid
}

/// Khoảng cách bình phương 1 chiều (Felzenszwalb & Huttenlocher).
fn dt1d(f: &[f64], out: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }

    let mut v = vec![0_i32; n];
    let mut z = vec![0.0_f64; n + 1];
    let mut k = 0_usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let qf = q as f64;
        let mut s = ((f[q] + qf * qf) - (f[v[k] as usize] + (v[k] as f64) * (v[k] as f64)))
            / (2.0 * qf - 2.0 * v[k] as f64);
        while s <= z[k] {
            if k == 0 {
                break;
            }
            k -= 1;
            s = ((f[q] + qf * qf) - (f[v[k] as usize] + (v[k] as f64) * (v[k] as f64)))
                / (2.0 * qf - 2.0 * v[k] as f64);
        }
        k += 1;
        v[k] = q as i32;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }

    k = 0;
    for q in 0..n {
        let qf = q as f64;
        while z[k + 1] < qf {
            k += 1;
        }
        let delta = qf - v[k] as f64;
        out[q] = delta * delta + f[v[k] as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circle_image(size: u32, radius: f32) -> RgbaImage {
        let mut image = RgbaImage::new(size, size);
        let center = size as f32 / 2.0;
        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 + 0.5 - center;
                let dy = y as f32 + 0.5 - center;
                if dx * dx + dy * dy <= radius * radius {
                    let index = (y * size + x) as usize * 4;
                    image.data[index] = 200;
                    image.data[index + 1] = 100;
                    image.data[index + 2] = 50;
                    image.data[index + 3] = 255;
                }
            }
        }
        image
    }

    #[test]
    fn outline_has_gap_and_colored_band() {
        let mut image = circle_image(100, 20.0);
        let options = OutlineOptions {
            enabled: true,
            distance: 5.0,
            width: 3.0,
            color: [255, 0, 0, 255],
        };
        apply_outline(&mut image, options, 1.0);

        // Cách tâm 23 px: nằm trong khoảng trống (20..25): vẫn trong suốt.
        let gap_index = (50 * 100 + 73) as usize * 4;
        assert_eq!(image.data[gap_index + 3], 0);

        // Cách tâm 27 px: nằm trong dải 25..28: đỏ.
        let band_index = (50 * 100 + 77) as usize * 4;
        assert_eq!(image.data[band_index], 255);
        assert_eq!(image.data[band_index + 1], 0);
        assert!(image.data[band_index + 3] > 100);

        // Xa hơn nữa vẫn trong suốt.
        let far_index = (50 * 100 + 90) as usize * 4;
        assert_eq!(image.data[far_index + 3], 0);
    }

    #[test]
    fn disabled_outline_does_not_change_image() {
        let mut image = circle_image(64, 10.0);
        let before = image.data.clone();
        apply_outline(
            &mut image,
            OutlineOptions {
                enabled: false,
                distance: 8.0,
                width: 4.0,
                color: [0, 0, 0, 255],
            },
            1.0,
        );
        assert_eq!(before, image.data);
    }
}
