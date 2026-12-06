use anyhow::Result;
use std::path::{Path, PathBuf};

use crate::imageops::{resize_mask, RgbaImage};

pub fn interpolate_dabs(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    spacing: f64,
) -> Vec<(f64, f64)> {
    let spacing = spacing.max(0.5);
    let distance = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
    let steps = (distance / spacing).ceil().max(1.0) as usize;
    let mut points = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        points.push((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t));
    }
    points
}

#[allow(clippy::too_many_arguments)]
pub fn paint_circle(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    center_x: f64,
    center_y: f64,
    radius: f64,
    hardness: f64,
    restore: bool,
    original_alpha: Option<&[u8]>,
    selection: Option<&[u8]>,
) -> bool {
    if radius <= 0.0 || width == 0 || height == 0 {
        return false;
    }

    let hardness = hardness.clamp(0.0, 1.0);
    let min_x = (center_x - radius).floor().max(0.0) as usize;
    let max_x = ((center_x + radius).floor() as usize).min(width.saturating_sub(1));
    let min_y = (center_y - radius).floor().max(0.0) as usize;
    let max_y = ((center_y + radius).floor() as usize).min(height.saturating_sub(1));
    let radius_sq = radius * radius;
    let has_original = original_alpha
        .map(|a| a.len() >= width * height)
        .unwrap_or(false);
    let mut changed = false;

    for y in min_y..=max_y {
        let dy = y as f64 + 0.5 - center_y;
        for x in min_x..=max_x {
            let dx = x as f64 + 0.5 - center_x;
            let distance_sq = dx * dx + dy * dy;
            if distance_sq > radius_sq {
                continue;
            }
            let distance = distance_sq.sqrt();
            let weight = compute_weight(distance, radius, hardness);
            if weight <= 0.0 {
                continue;
            }

            let index = y * width + x;
            let weight = if let Some(mask) = selection {
                if mask.len() >= width * height {
                    weight * (mask[index] as f64 / 255.0)
                } else {
                    weight
                }
            } else {
                weight
            };
            if weight <= 0.0 {
                continue;
            }

            let old_alpha = pixels[index * 4 + 3];
            let target = if restore {
                original_alpha
                    .filter(|_| has_original)
                    .map(|a| a[index])
                    .unwrap_or(255)
            } else {
                0
            };
            let new_alpha =
                (old_alpha as f64 + (target as f64 - old_alpha as f64) * weight).round() as i32;
            let new_alpha = new_alpha.clamp(0, 255) as u8;
            if new_alpha != old_alpha {
                pixels[index * 4 + 3] = new_alpha;
                changed = true;
            }
        }
    }

    changed
}

fn compute_weight(distance: f64, radius: f64, hardness: f64) -> f64 {
    let t = distance / radius;
    if t >= 1.0 {
        return 0.0;
    }
    if hardness >= 0.999 {
        return (radius - distance).min(1.0);
    }
    if t <= hardness {
        return 1.0;
    }
    let u = ((t - hardness) / (1.0 - hardness)).clamp(0.0, 1.0);
    1.0 - (u * u * (3.0 - 2.0 * u))
}

pub struct EditSession {
    pub item_id: u64,
    pub result: RgbaImage,
    pub preview: RgbaImage,
    pub cache_path: PathBuf,
    original_alpha: Option<Vec<u8>>,
    original_alpha_preview: Option<Vec<u8>>,
    selection_full: Option<Vec<u8>>,
    selection_preview: Option<Vec<u8>>,
    selection_area: f32,
    preview_scale_x: f64,
    preview_scale_y: f64,
    snapshot: Option<Vec<u8>>,
    stroke_changed: bool,
    last_point: Option<(f64, f64)>,
    undo: Vec<Vec<u8>>,
    redo: Vec<Vec<u8>>,
    undo_bytes: usize,
    redo_bytes: usize,
    pub dirty: bool,
}

impl EditSession {
    pub fn load(
        item_id: u64,
        source_path: &Path,
        cache_path: &Path,
        preview_max: u32,
    ) -> Result<Self> {
        let result = crate::imageops::load(cache_path)?;
        let preview = result.preview(preview_max);
        let original = crate::imageops::load(source_path).ok();
        let original_alpha = original.as_ref().and_then(extract_transparent_alpha);
        let original_alpha_preview = original_alpha.as_ref().map(|alpha| {
            resize_mask(
                &alpha.iter().map(|v| *v as f32 / 255.0).collect::<Vec<_>>(),
                result.width as usize,
                result.height as usize,
                preview.width as usize,
                preview.height as usize,
            )
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
        });

        let preview_scale_x = preview.width as f64 / result.width as f64;
        let preview_scale_y = preview.height as f64 / result.height as f64;

        Ok(Self {
            item_id,
            result,
            preview,
            cache_path: cache_path.to_path_buf(),
            original_alpha,
            original_alpha_preview,
            selection_full: None,
            selection_preview: None,
            selection_area: 0.0,
            preview_scale_x,
            preview_scale_y,
            snapshot: None,
            stroke_changed: false,
            last_point: None,
            undo: Vec::new(),
            redo: Vec::new(),
            undo_bytes: 0,
            redo_bytes: 0,
            dirty: false,
        })
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn begin_stroke(
        &mut self,
        x: f64,
        y: f64,
        radius: f64,
        hardness: f64,
        restore: bool,
    ) -> bool {
        self.snapshot = Some(self.capture_alpha());
        self.stroke_changed = false;
        self.last_point = Some((x, y));
        let changed = self.paint_segment(x, y, x, y, radius, hardness, restore);
        self.stroke_changed |= changed;
        changed
    }

    pub fn continue_stroke(
        &mut self,
        x: f64,
        y: f64,
        radius: f64,
        hardness: f64,
        restore: bool,
    ) -> bool {
        let Some((last_x, last_y)) = self.last_point else {
            return false;
        };
        let changed = self.paint_segment(last_x, last_y, x, y, radius, hardness, restore);
        self.last_point = Some((x, y));
        self.stroke_changed |= changed;
        changed
    }

    pub fn end_stroke(&mut self) -> bool {
        self.last_point = None;
        let Some(snapshot) = self.snapshot.take() else {
            return false;
        };
        if !self.stroke_changed {
            return false;
        }

        self.undo_bytes += snapshot.len();
        self.undo.push(snapshot);
        self.redo.clear();
        self.redo_bytes = 0;
        self.trim_undo();
        self.dirty = true;
        true
    }

    pub fn undo(&mut self) -> bool {
        let Some(snapshot) = self.undo.pop() else {
            return false;
        };
        self.undo_bytes = self.undo_bytes.saturating_sub(snapshot.len());
        let current = self.capture_alpha();
        self.redo_bytes += current.len();
        self.redo.push(current);
        self.trim_redo();
        self.apply_alpha(&snapshot);
        self.rebuild_preview();
        self.dirty = true;
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(snapshot) = self.redo.pop() else {
            return false;
        };
        self.redo_bytes = self.redo_bytes.saturating_sub(snapshot.len());
        let current = self.capture_alpha();
        self.undo_bytes += current.len();
        self.undo.push(current);
        self.trim_undo();
        self.apply_alpha(&snapshot);
        self.rebuild_preview();
        self.dirty = true;
        true
    }

    pub fn has_selection(&self) -> bool {
        self.selection_full.is_some()
    }

    pub fn selection_preview(&self) -> Option<&[u8]> {
        self.selection_preview.as_deref()
    }

    pub fn selection_area_fraction(&self) -> f32 {
        self.selection_area
    }

    /// Chọn component object (alpha >= 128) tại điểm bấm.
    /// `add` = Shift+click để cộng thêm vào vùng chọn hiện tại.
    pub fn select_object_at(&mut self, x: f64, y: f64, add: bool) -> bool {
        let width = self.result.width as usize;
        let height = self.result.height as usize;
        if width == 0 || height == 0 {
            return false;
        }

        let px = (x.floor() as isize).clamp(0, width as isize - 1) as usize;
        let py = (y.floor() as isize).clamp(0, height as isize - 1) as usize;
        let start = py * width + px;
        if self.result.data[start * 4 + 3] < 128 {
            return false;
        }

        let count = width * height;
        let mut mask = if add {
            self.selection_full
                .take()
                .filter(|mask| mask.len() == count)
                .unwrap_or_else(|| vec![0; count])
        } else {
            vec![0; count]
        };

        let mut visited = vec![false; count];
        let mut stack: Vec<u32> = Vec::with_capacity(1024);
        visited[start] = true;
        stack.push(start as u32);

        while let Some(value) = stack.pop() {
            let index = value as usize;
            // Bao gồm cả pixel alpha mềm ở mép (tóc/lông) để cọ còn tác dụng.
            if self.result.data[index * 4 + 3] < 16 {
                continue;
            }
            mask[index] = 255;

            let x = index % width;
            let y = index / width;
            if x > 0 {
                let next = index - 1;
                if !visited[next] {
                    visited[next] = true;
                    stack.push(next as u32);
                }
            }
            if x + 1 < width {
                let next = index + 1;
                if !visited[next] {
                    visited[next] = true;
                    stack.push(next as u32);
                }
            }
            if y > 0 {
                let next = index - width;
                if !visited[next] {
                    visited[next] = true;
                    stack.push(next as u32);
                }
            }
            if y + 1 < height {
                let next = index + width;
                if !visited[next] {
                    visited[next] = true;
                    stack.push(next as u32);
                }
            }
        }

        self.selection_full = Some(mask);
        self.refresh_selection_preview();
        true
    }

    pub fn select_all_subject(&mut self) -> bool {
        let width = self.result.width as usize;
        let height = self.result.height as usize;
        let count = width * height;
        let mut mask = vec![0_u8; count];
        let mut any = false;
        for i in 0..count {
            if self.result.data[i * 4 + 3] >= 16 {
                mask[i] = 255;
                any = true;
            }
        }
        if !any {
            return false;
        }
        self.selection_full = Some(mask);
        self.refresh_selection_preview();
        true
    }

    pub fn clear_selection(&mut self) {
        self.selection_full = None;
        self.selection_preview = None;
        self.selection_area = 0.0;
    }

    pub fn invert_selection(&mut self) -> bool {
        let Some(mask) = self.selection_full.as_mut() else {
            return false;
        };
        for value in mask.iter_mut() {
            *value = 255 - *value;
        }
        self.refresh_selection_preview();
        true
    }

    fn refresh_selection_preview(&mut self) {
        let Some(mask) = self.selection_full.as_ref() else {
            self.selection_preview = None;
            self.selection_area = 0.0;
            return;
        };

        let count = mask.len();
        let selected: u64 = mask.iter().map(|value| *value as u64).sum();
        self.selection_area = if count > 0 {
            selected as f32 / (count as f32 * 255.0)
        } else {
            0.0
        };

        let float_mask: Vec<f32> = mask.iter().map(|value| *value as f32 / 255.0).collect();
        let preview = resize_mask(
            &float_mask,
            self.result.width as usize,
            self.result.height as usize,
            self.preview.width as usize,
            self.preview.height as usize,
        );
        self.selection_preview = Some(
            preview
                .iter()
                .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect(),
        );
    }

    pub fn save_cache(&mut self) -> Result<()> {
        let temp = self
            .cache_path
            .with_file_name(format!("edit-{}.png", std::process::id()));
        crate::imageops::save_png(&self.result, &temp)?;
        std::fs::rename(&temp, &self.cache_path)?;
        self.dirty = false;
        Ok(())
    }

    fn paint_segment(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        radius: f64,
        hardness: f64,
        restore: bool,
    ) -> bool {
        let spacing = (radius * 0.25).max(1.0);
        let dabs = interpolate_dabs(x0, y0, x1, y1, spacing);
        let preview_radius = (radius * self.preview_scale_x).max(0.5);
        let preview_spacing = (preview_radius * 0.25).max(0.5);
        let preview_dabs = interpolate_dabs(
            x0 * self.preview_scale_x,
            y0 * self.preview_scale_y,
            x1 * self.preview_scale_x,
            y1 * self.preview_scale_y,
            preview_spacing,
        );
        let mut changed = false;

        for (x, y) in dabs {
            if paint_circle(
                &mut self.result.data,
                self.result.width as usize,
                self.result.height as usize,
                x,
                y,
                radius,
                hardness,
                restore,
                self.original_alpha.as_deref(),
                self.selection_full.as_deref(),
            ) {
                changed = true;
            }
        }

        for (x, y) in preview_dabs {
            paint_circle(
                &mut self.preview.data,
                self.preview.width as usize,
                self.preview.height as usize,
                x,
                y,
                preview_radius,
                hardness,
                restore,
                self.original_alpha_preview.as_deref(),
                self.selection_preview.as_deref(),
            );
        }

        changed
    }

    fn capture_alpha(&self) -> Vec<u8> {
        self.result
            .data
            .chunks_exact(4)
            .map(|pixel| pixel[3])
            .collect()
    }

    fn apply_alpha(&mut self, alpha: &[u8]) {
        for (index, value) in alpha.iter().enumerate() {
            if index < self.result.pixel_count() {
                self.result.data[index * 4 + 3] = *value;
            }
        }
    }

    fn rebuild_preview(&mut self) {
        self.preview = self.result.preview(self.preview.width.max(self.preview.height));
        self.preview_scale_x = self.preview.width as f64 / self.result.width as f64;
        self.preview_scale_y = self.preview.height as f64 / self.result.height as f64;
    }

    fn trim_undo(&mut self) {
        const MAX_BYTES: usize = 96 * 1024 * 1024;
        while self.undo.len() > 10 || (self.undo_bytes > MAX_BYTES && self.undo.len() > 1) {
            if let Some(first) = self.undo.first() {
                self.undo_bytes = self.undo_bytes.saturating_sub(first.len());
            }
            self.undo.remove(0);
        }
    }

    fn trim_redo(&mut self) {
        const MAX_BYTES: usize = 96 * 1024 * 1024;
        while self.redo.len() > 10 || (self.redo_bytes > MAX_BYTES && self.redo.len() > 1) {
            if let Some(first) = self.redo.first() {
                self.redo_bytes = self.redo_bytes.saturating_sub(first.len());
            }
            self.redo.remove(0);
        }
    }
}

fn extract_transparent_alpha(image: &RgbaImage) -> Option<Vec<u8>> {
    let mut alpha = Vec::with_capacity(image.pixel_count());
    let mut has_transparency = false;
    for pixel in image.data.chunks_exact(4) {
        alpha.push(pixel[3]);
        if pixel[3] != 255 {
            has_transparency = true;
        }
    }
    has_transparency.then_some(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "removebg-rust-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn synthetic_images(dir: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
        let mut source = RgbaImage::new(200, 200);
        let mut result = RgbaImage::new(200, 200);
        for y in 0..200 {
            for x in 0..200 {
                let inside = (x as i32 - 100).pow(2) + (y as i32 - 100).pow(2) < 60 * 60;
                let i = (y * 200 + x) as usize;
                source.data[i * 4] = if inside { 220 } else { 20 };
                source.data[i * 4 + 1] = if inside { 60 } else { 200 };
                source.data[i * 4 + 2] = if inside { 60 } else { 20 };
                source.data[i * 4 + 3] = 255;
                result.data[i * 4] = source.data[i * 4];
                result.data[i * 4 + 1] = source.data[i * 4 + 1];
                result.data[i * 4 + 2] = source.data[i * 4 + 2];
                result.data[i * 4 + 3] = if inside { 255 } else { 0 };
            }
        }
        let source_path = dir.join("source.png");
        let cache_path = dir.join("result.png");
        crate::imageops::save_png(&source, &source_path).unwrap();
        crate::imageops::save_png(&result, &cache_path).unwrap();
        (source_path, cache_path)
    }

    #[test]
    fn erase_and_undo_change_cache() {
        let dir = temp_dir("erase-undo");
        let (source_path, cache_path) = synthetic_images(&dir);
        let mut session = EditSession::load(1, &source_path, &cache_path, 200).unwrap();

        session.begin_stroke(100.0, 100.0, 20.0, 0.9, false);
        session.end_stroke();
        session.save_cache().unwrap();

        let erased = crate::imageops::load(&cache_path).unwrap();
        assert_eq!(erased.alpha(100 * 200 + 100), 0);
        assert!(session.can_undo());

        assert!(session.undo());
        session.save_cache().unwrap();
        let undone = crate::imageops::load(&cache_path).unwrap();
        assert_eq!(undone.alpha(100 * 200 + 100), 255);

        assert!(session.redo());
        session.save_cache().unwrap();
        let redone = crate::imageops::load(&cache_path).unwrap();
        assert_eq!(redone.alpha(100 * 200 + 100), 0);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn restore_makes_background_opaque() {
        let dir = temp_dir("restore");
        let (source_path, cache_path) = synthetic_images(&dir);
        let mut session = EditSession::load(2, &source_path, &cache_path, 200).unwrap();
        session.begin_stroke(30.0, 30.0, 18.0, 0.8, true);
        session.end_stroke();
        session.save_cache().unwrap();
        let restored = crate::imageops::load(&cache_path).unwrap();
        assert_eq!(restored.alpha(30 * 200 + 30), 255);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn selection_restricts_brush_and_invert_reverses_it() {
        let dir = temp_dir("selection");
        let (source_path, cache_path) = synthetic_images(&dir);
        let mut session = EditSession::load(3, &source_path, &cache_path, 200).unwrap();

        assert!(!session.has_selection());
        assert!(session.select_object_at(100.0, 100.0, false));
        assert!(session.has_selection());
        let selected_area = session.selection_area_fraction();
        assert!(selected_area > 0.05 && selected_area < 0.5);

        // Khôi phục nền ngoài vùng chọn: không được thay đổi.
        session.begin_stroke(30.0, 30.0, 18.0, 0.9, true);
        assert!(!session.end_stroke());
        session.save_cache().unwrap();
        let restricted = crate::imageops::load(&cache_path).unwrap();
        assert_eq!(restricted.alpha(30 * 200 + 30), 0);

        // Đảo vùng chọn: nền nằm trong vùng chọn, khôi phục có tác dụng.
        assert!(session.invert_selection());
        let inverted_area = session.selection_area_fraction();
        assert!(inverted_area > 0.5);
        session.begin_stroke(30.0, 30.0, 18.0, 0.9, true);
        assert!(session.end_stroke());
        session.save_cache().unwrap();
        let restored = crate::imageops::load(&cache_path).unwrap();
        assert_eq!(restored.alpha(30 * 200 + 30), 255);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn hard_brush_covers_center_and_not_far_away() {
        let mut pixels = vec![255_u8; 64 * 64 * 4];
        let changed = paint_circle(&mut pixels, 64, 64, 32.0, 32.0, 8.0, 1.0, false, None, None);
        assert!(changed);
        assert_eq!(pixels[(32 * 64 + 32) * 4 + 3], 0);
        assert_eq!(pixels[(4 * 64 + 4) * 4 + 3], 255);
    }
}
