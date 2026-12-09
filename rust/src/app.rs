use eframe::egui;
use egui::{Color32, FontData, FontDefinitions, FontFamily, Rect, RichText, Sense, Stroke, TextureHandle, TextureOptions, Vec2};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::banner;
use crate::brush::EditSession;
use crate::enhance::EnhanceOptions;
use crate::imageops::RgbaImage;
use crate::model::{self, Model, ModelManifest, ModelTask, PostProcess};
use crate::outline::{self, OutlineOptions};
use crate::segmentation::SegmentationOptions;
use crate::settings::{
    self, BackgroundMode, ExportFormat, Settings,
};
use crate::worker::{self, ExportItem, Job, Msg};

const BG: Color32 = Color32::from_rgb(9, 13, 19);
const SURFACE: Color32 = Color32::from_rgb(16, 23, 32);
const SURFACE_ALT: Color32 = Color32::from_rgb(23, 33, 45);
const BORDER: Color32 = Color32::from_rgb(34, 48, 63);
const TEXT: Color32 = Color32::from_rgb(234, 241, 248);
const TEXT_DIM: Color32 = Color32::from_rgb(147, 166, 187);
const TEXT_MUTED: Color32 = Color32::from_rgb(99, 117, 139);
const ACCENT: Color32 = Color32::from_rgb(45, 212, 191);
const ACCENT_SOFT: Color32 = Color32::from_rgb(21, 59, 58);
const DANGER: Color32 = Color32::from_rgb(248, 113, 113);
const SUCCESS: Color32 = Color32::from_rgb(52, 211, 153);

const PREVIEW_MAX: u32 = 1200;
const TEXTURE_LINEAR: TextureOptions = TextureOptions::LINEAR;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tool {
    Zoom,
    Select,
    Erase,
    Restore,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    Result,
    Compare,
    Original,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppMode {
    RemoveBg,
    Enhance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemStatus {
    Pending,
    Processing,
    Done,
    Error,
}

struct ItemTextures {
    thumbnail: Option<TextureHandle>,
    original: Option<TextureHandle>,
    result: Option<TextureHandle>,
}

impl Default for ItemTextures {
    fn default() -> Self {
        Self {
            thumbnail: None,
            original: None,
            result: None,
        }
    }
}

struct ResultEntry {
    cache: PathBuf,
    coverage: f32,
    elapsed_ms: u64,
    provider: String,
    /// Preview không có đường bo, dùng để tạo lại texture khi đổi thiết lập.
    preview_base: RgbaImage,
}

struct Item {
    id: u64,
    path: PathBuf,
    name: String,
    width: u32,
    height: u32,
    file_size: u64,
    status: ItemStatus,
    error: Option<String>,
    textures: ItemTextures,
    result: Option<ResultEntry>,
}

struct DownloadState {
    model_id: String,
    fraction: f32,
    detail: String,
}

struct ImportState {
    source: PathBuf,
    name: String,
    id: String,
    input_width: u32,
    input_height: u32,
    norm_index: usize,
    post_index: usize,
    output_name: String,
    task_index: usize,
}

#[derive(Default)]
struct EnhanceState {
    source_path: Option<PathBuf>,
    source_name: String,
    source_size: (u32, u32),
    source_preview: Option<RgbaImage>,
    source_texture: Option<TextureHandle>,
    result_cache: Option<PathBuf>,
    result_texture: Option<TextureHandle>,
    result_size: (u32, u32),
    elapsed_ms: u64,
    provider: String,
}

struct PreviewSnapshot {
    width: u32,
    height: u32,
    original: Option<TextureHandle>,
    result: Option<TextureHandle>,
    status: ItemStatus,
}

struct BannerView {
    texture: TextureHandle,
    url: String,
    alt: String,
    fit: banner::BannerFit,
    image_size: Vec2,
}

pub struct TachNenApp {
    settings: Settings,
    settings_dirty: bool,
    last_settings_save: Instant,
    models: Vec<Model>,
    selected_model: usize,
    selected_enhance: usize,
    mode: AppMode,
    enhance: EnhanceState,
    pending_enhance: bool,
    items: Vec<Item>,
    selected: Option<u64>,
    next_id: u64,
    view_mode: ViewMode,
    compare_ratio: f32,
    tool: Tool,
    edit: Option<EditSession>,
    painting: bool,
    last_texture_update: Instant,
    last_edit_change: Option<Instant>,
    logo: TextureHandle,
    job_tx: Sender<Job>,
    msg_rx: Receiver<Msg>,
    cancel: Arc<AtomicBool>,
    cache_dir: PathBuf,
    busy: bool,
    busy_label: String,
    progress: f32,
    status: String,
    download: Option<DownloadState>,
    pending_process: Option<Vec<u64>>,
    error_message: Option<String>,
    import: Option<ImportState>,
    texture_counter: u64,
    outline_dirty: bool,
    selection_texture: Option<TextureHandle>,
    selection_click_latched: bool,
    select_all_on_start: bool,
    zoom: f32,
    pan: Vec2,
    pan_active: bool,
    pan_start_pointer: Option<egui::Pos2>,
    pan_start_offset: Vec2,
    zoom_click_latched: bool,
    banner: Option<BannerView>,
    banner_rx: Option<Receiver<banner::FetchResult>>,
    banner_error: Option<String>,
    banner_closed: bool,
}

impl TachNenApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let _ = settings::ensure_dirs();
        install_fonts(&cc.egui_ctx);
        apply_style(&cc.egui_ctx);

        let logo_bytes = include_bytes!("../assets/logo.png");
        let logo_image = image::load_from_memory(logo_bytes)
            .map(|image| RgbaImage::from_raw(image.width(), image.height(), image.to_rgba8().into_raw()))
            .ok();
        let logo = logo_image
            .as_ref()
            .map(|image| {
                cc.egui_ctx.load_texture(
                    "app-logo",
                    image.to_color_image(),
                    TextureOptions::LINEAR,
                )
            })
            .unwrap_or_else(|| {
                cc.egui_ctx.load_texture(
                    "app-logo-fallback",
                    egui::ColorImage::from_rgba_unmultiplied([1, 1], &[0, 0, 0, 0]),
                    TextureOptions::LINEAR,
                )
            });

        let settings = Settings::load();
        let models = model::load_all();
        let selected_model = models
            .iter()
            .position(|m| m.manifest.task == ModelTask::Segment && m.manifest.id == settings.model_id)
            .or_else(|| {
                models
                    .iter()
                    .position(|m| m.manifest.task == ModelTask::Segment)
            })
            .unwrap_or(0);
        let selected_enhance = models
            .iter()
            .position(|m| {
                m.manifest.task == ModelTask::Enhance && m.manifest.id == settings.enhance_model_id
            })
            .or_else(|| models.iter().position(|m| m.manifest.task == ModelTask::Enhance))
            .unwrap_or(0);

        let cache_dir = settings::cache_dir();
        let _ = std::fs::create_dir_all(&cache_dir);

        let (job_tx, job_rx) = std::sync::mpsc::channel();
        let (msg_tx, msg_rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        worker::spawn_worker(job_rx, msg_tx, cancel.clone());

        let mut app = Self {
            settings,
            settings_dirty: false,
            last_settings_save: Instant::now(),
            models,
            selected_model,
            selected_enhance,
            mode: AppMode::RemoveBg,
            enhance: EnhanceState::default(),
            pending_enhance: false,
            items: Vec::new(),
            selected: None,
            next_id: 1,
            view_mode: ViewMode::Result,
            compare_ratio: 0.5,
            tool: Tool::Zoom,
            edit: None,
            painting: false,
            last_texture_update: Instant::now(),
            last_edit_change: None,
            logo,
            job_tx,
            msg_rx,
            cancel,
            cache_dir,
            busy: false,
            busy_label: String::new(),
            progress: 0.0,
            status: "Sẵn sàng. Kéo thả ảnh hoặc bấm “Thêm ảnh”.".to_string(),
            download: None,
            pending_process: None,
            error_message: None,
            import: None,
            texture_counter: 0,
            outline_dirty: false,
            selection_texture: None,
            selection_click_latched: false,
            select_all_on_start: false,
            zoom: 1.0,
            pan: Vec2::ZERO,
            pan_active: false,
            pan_start_pointer: None,
            pan_start_offset: Vec2::ZERO,
            zoom_click_latched: false,
            banner: None,
            banner_rx: None,
            banner_error: None,
            banner_closed: false,
        };

        let args: Vec<String> = std::env::args().skip(1).collect();
        let files: Vec<PathBuf> = args
            .iter()
            .filter(|arg| !arg.starts_with("--"))
            .map(PathBuf::from)
            .filter(|path| path.is_file())
            .collect();
        let auto_process = args.iter().any(|arg| arg == "--process");
        app.select_all_on_start = args.iter().any(|arg| arg == "--select-all");

        if !files.is_empty() {
            app.add_paths(files);
            if auto_process {
                app.process_all();
            }
        }

        app.reload_banner(&cc.egui_ctx);

        app
    }

    fn selected_item(&self) -> Option<&Item> {
        let id = self.selected?;
        self.items.iter().find(|item| item.id == id)
    }

    fn selected_model(&self) -> Option<&Model> {
        self.models.get(self.selected_model)
    }

    fn selected_enhance_model(&self) -> Option<&Model> {
        let model = self.models.get(self.selected_enhance)?;
        if model.manifest.task == ModelTask::Enhance {
            Some(model)
        } else {
            None
        }
    }

    fn refresh_models(&mut self, preferred_id: Option<String>) {
        let preferred = preferred_id.unwrap_or_else(|| self.settings.model_id.clone());
        self.models = model::load_all();
        self.selected_model = self
            .models
            .iter()
            .position(|model| {
                model.manifest.task == ModelTask::Segment && model.manifest.id == preferred
            })
            .or_else(|| {
                self.models.iter().position(|model| {
                    model.manifest.task == ModelTask::Segment
                        && model.manifest.id == self.settings.model_id
                })
            })
            .or_else(|| {
                self.models
                    .iter()
                    .position(|model| model.manifest.task == ModelTask::Segment)
            })
            .unwrap_or(0);
        if let Some(model) = self.selected_model() {
            self.settings.model_id = model.manifest.id.clone();
            self.settings_dirty = true;
        }
        self.selected_enhance = self
            .models
            .iter()
            .position(|model| {
                model.manifest.task == ModelTask::Enhance
                    && model.manifest.id == self.settings.enhance_model_id
            })
            .or_else(|| {
                self.models
                    .iter()
                    .position(|model| model.manifest.task == ModelTask::Enhance)
            })
            .unwrap_or(0);
        if let Some(model) = self.selected_enhance_model() {
            self.settings.enhance_model_id = model.manifest.id.clone();
            self.settings_dirty = true;
        }
    }

    fn add_paths(&mut self, paths: Vec<PathBuf>) {
        let mut added = 0usize;
        for path in paths {
            let extension = path
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(
                extension.as_str(),
                "jpg" | "jpeg" | "png" | "webp" | "bmp" | "tif" | "tiff"
            ) {
                continue;
            }
            if self.items.iter().any(|item| paths_equal(&item.path, &path)) {
                continue;
            }

            let id = self.next_id;
            self.next_id += 1;
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("image")
                .to_string();
            self.items.push(Item {
                id,
                path: path.clone(),
                name,
                width: 0,
                height: 0,
                file_size: 0,
                status: ItemStatus::Pending,
                error: None,
                textures: ItemTextures::default(),
                result: None,
            });
            let _ = self.job_tx.send(Job::LoadItem { id, path });
            if self.selected.is_none() {
                self.selected = Some(id);
                self.reset_view();
            }
            added += 1;
        }

        if added > 0 {
            self.status = format!("Đã thêm {added} ảnh.");
        }
    }

    fn add_files_dialog(&mut self) {
        let files = rfd::FileDialog::new()
            .add_filter(
                "Ảnh",
                &[
                    "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff",
                ],
            )
            .pick_files();
        if let Some(files) = files {
            self.add_paths(files);
        }
    }

    fn remove_selected(&mut self) {
        let Some(id) = self.selected.take() else {
            return;
        };
        self.close_edit();
        if let Some(item) = self.items.iter().find(|item| item.id == id) {
            if let Some(result) = item.result.as_ref() {
                let _ = std::fs::remove_file(&result.cache);
            }
        }
        self.items.retain(|item| item.id != id);
        self.selected = self.items.first().map(|item| item.id);
        self.reset_view();
        self.status = "Đã xoá ảnh khỏi danh sách.".to_string();
    }

    fn clear_items(&mut self) {
        self.close_edit();
        for item in &self.items {
            if let Some(result) = item.result.as_ref() {
                let _ = std::fs::remove_file(&result.cache);
            }
        }
        self.items.clear();
        self.selected = None;
        self.reset_view();
        self.status = "Đã xoá toàn bộ danh sách.".to_string();
    }

    fn select_item(&mut self, id: u64) {
        if self.selected == Some(id) {
            return;
        }
        self.close_edit();
        self.selected = Some(id);
        self.reset_view();
        self.outline_dirty = true;
        self.status = self
            .selected_item()
            .map(|item| format!("Đã chọn: {}", item.name))
            .unwrap_or_else(|| "Sẵn sàng.".to_string());
    }

    fn close_edit(&mut self) {
        self.painting = false;
        self.selection_click_latched = false;
        self.selection_texture = None;
        if let Some(mut session) = self.edit.take() {
            if session.dirty {
                let _ = session.save_cache();
            }
        }
        self.tool = Tool::Zoom;
        self.painting = false;
        self.zoom_click_latched = false;
        self.pan_active = false;
        self.last_edit_change = None;
    }

    fn flush_edit(&mut self) {
        if let Some(session) = self.edit.as_mut() {
            if session.dirty {
                if let Err(error) = session.save_cache() {
                    self.error_message = Some(format!("Không lưu được chỉnh sửa: {error:#}"));
                } else {
                    self.status = "Đã lưu chỉnh sửa bằng cọ.".to_string();
                }
            }
        }
        self.last_edit_change = None;
    }

    fn activate_tool(&mut self, tool: Tool) {
        if tool == Tool::Zoom {
            // Chế độ xem/zoom: giữ phiên sửa (và vùng chọn) nếu đang có.
            self.tool = Tool::Zoom;
            self.painting = false;
            self.selection_click_latched = false;
            self.zoom_click_latched = false;
            return;
        }

        if self.busy {
            self.status = "Đang xử lý, chưa thể sửa bằng cọ.".to_string();
            return;
        }
        let Some((id, source_path, cache)) = self.selected_item().and_then(|item| {
            item.result.as_ref().map(|result| {
                (item.id, item.path.clone(), result.cache.clone())
            })
        }) else {
            self.status = "Hãy tách nền ảnh trước khi sửa bằng cọ.".to_string();
            return;
        };
        if self.tool == tool && self.edit.is_some() {
            return;
        }

        self.view_mode = ViewMode::Result;
        if self.edit.as_ref().map(|session| session.item_id) != Some(id) {
            self.close_edit();
            match EditSession::load(id, &source_path, &cache, PREVIEW_MAX) {
                Ok(session) => {
                    self.edit = Some(session);
                    self.status = "Đã sẵn sàng sửa bằng cọ.".to_string();
                }
                Err(error) => {
                    self.error_message = Some(format!("Không mở được công cụ sửa: {error:#}"));
                    self.tool = Tool::Zoom;
                    return;
                }
            }
        }
        self.tool = tool;
    }

    /// Về chế độ vừa khung (zoom 1.0, không dịch).
    fn reset_view(&mut self) {
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
        self.pan_active = false;
        self.pan_start_pointer = None;
        self.zoom_click_latched = false;
    }

    /// Zoom quanh tâm khung xem (dùng cho nút +/-).
    fn zoom_by(&mut self, factor: f32) {
        let old = self.zoom.max(f32::EPSILON);
        let new_zoom = (old * factor).clamp(1.0, 16.0);
        let k = new_zoom / old;
        self.zoom = new_zoom;
        if self.zoom <= 1.0001 {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        } else {
            self.pan *= k;
        }
    }

    /// Zoom quanh điểm bấm để vùng dưới con trỏ giữ nguyên vị trí.
    fn zoom_at(&mut self, pointer: egui::Pos2, center: egui::Pos2, factor: f32) {
        let old = self.zoom.max(f32::EPSILON);
        let new_zoom = (old * factor).clamp(1.0, 16.0);
        let k = new_zoom / old;
        self.pan = self.pan * k + (pointer - center) * (1.0 - k);
        self.zoom = new_zoom;
        if self.zoom <= 1.0001 {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        }
    }

    /// Giữ ảnh luôn phủ vùng vừa khung, tránh kéo ảnh ra khỏi màn hình.
    fn clamp_pan(&mut self, base_size: Vec2) {
        if self.zoom <= 1.0001 {
            self.pan = Vec2::ZERO;
            return;
        }
        let half = Vec2::new(
            (base_size.x * self.zoom - base_size.x).max(0.0) / 2.0,
            (base_size.y * self.zoom - base_size.y).max(0.0) / 2.0,
        );
        self.pan.x = self.pan.x.clamp(-half.x, half.x);
        self.pan.y = self.pan.y.clamp(-half.y, half.y);
    }

    fn reload_banner(&mut self, ctx: &egui::Context) {
        self.banner_closed = false;
        self.banner_rx = None;
        self.banner_error = None;

        if !self.settings.banner_enabled {
            self.banner = None;
            return;
        }

        let Some(source) = banner::resolve_source(&self.settings.banner_json_url) else {
            self.banner = None;
            return;
        };

        if let Some(payload) = banner::load_initial(&source) {
            self.set_banner(payload, ctx);
        }

        let (tx, rx) = std::sync::mpsc::channel();
        self.banner_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(banner::fetch(&source));
        });
    }

    fn set_banner(&mut self, payload: banner::BannerPayload, ctx: &egui::Context) {
        let banner::BannerPayload { config, image } = payload;
        let image = if image.width > 2400 {
            let height = ((image.height as f64 * 2400.0 / image.width as f64).round() as u32).max(1);
            image.resize(2400, height)
        } else {
            image
        };

        self.texture_counter += 1;
        let texture = ctx.load_texture(
            format!("banner-{}", self.texture_counter),
            image.to_color_image(),
            TEXTURE_LINEAR,
        );
        self.banner = Some(BannerView {
            texture,
            url: config.url,
            alt: config.alt,
            fit: config.fit,
            image_size: Vec2::new(image.width as f32, image.height as f32),
        });
    }

    fn handle_banner_messages(&mut self, ctx: &egui::Context) {
        if self.banner_rx.is_none() {
            return;
        }

        let mut finished = false;
        let mut message = None;
        if let Some(rx) = self.banner_rx.as_ref() {
            match rx.try_recv() {
                Ok(value) => {
                    message = Some(value);
                    finished = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    finished = true;
                }
            }
        }

        match message {
            Some(Ok(Some(payload))) => {
                self.banner_error = None;
                self.set_banner(payload, ctx);
            }
            Some(Ok(None)) => {
                self.banner_error = None;
                self.banner = None;
            }
            Some(Err(error)) => {
                // Giữ banner cache cũ nếu có; lỗi mạng không làm hỏng giao diện.
                self.banner_error = Some(format!("{error:#}"));
            }
            None => {}
        }

        if finished {
            self.banner_rx = None;
        }
    }

    fn draw_banner(&mut self, ui: &mut egui::Ui) {
        if !self.settings.banner_enabled || self.banner_closed {
            return;
        }
        let Some(view) = self.banner.as_ref() else {
            return;
        };
        let texture = view.texture.clone();
        let image_size = view.image_size;
        let fit = view.fit;
        let url = view.url.clone();
        let alt = view.alt.clone();

        let width = ui.available_width().max(1.0);
        let height = (width / 13.0).clamp(56.0, 72.0);
        let target = Vec2::new(width, height);

        let mut image = egui::Image::new(&texture)
            .fit_to_exact_size(target)
            .rounding(10.0)
            .sense(Sense::click())
            .bg_fill(SURFACE);
        if fit == banner::BannerFit::Cover {
            image = image
                .uv(banner_cover_uv(image_size, target))
                .maintain_aspect_ratio(false);
        } else {
            image = image.maintain_aspect_ratio(true);
        }

        let hover = if alt.trim().is_empty() {
            "Mở liên kết quảng cáo".to_string()
        } else {
            alt
        };
        let response = ui
            .add(image)
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(hover);
        let rect = response.rect;

        let painter = ui.painter();
        painter.rect_stroke(
            rect,
            10.0,
            Stroke::new(
                1.0_f32,
                if response.hovered() { ACCENT } else { BORDER },
            ),
        );

        let badge = Rect::from_min_size(
            rect.min + Vec2::new(10.0, 10.0),
            Vec2::new(64.0, 19.0),
        );
        painter.rect_filled(badge, 9.0, Color32::from_rgba_unmultiplied(0, 0, 0, 140));
        painter.text(
            badge.center(),
            egui::Align2::CENTER_CENTER,
            "Quảng cáo",
            egui::FontId::proportional(9.5),
            Color32::WHITE,
        );

        let close_rect = Rect::from_center_size(
            egui::pos2(rect.right() - 16.0, rect.top() + 16.0),
            Vec2::splat(24.0),
        );
        let close_response = ui.interact(close_rect, ui.id().with("banner-close"), Sense::click());
        if close_response.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            painter.circle_filled(
                close_rect.center(),
                11.0,
                Color32::from_rgba_unmultiplied(0, 0, 0, 190),
            );
        } else {
            painter.circle_filled(
                close_rect.center(),
                10.0,
                Color32::from_rgba_unmultiplied(0, 0, 0, 140),
            );
        }
        painter.text(
            close_rect.center(),
            egui::Align2::CENTER_CENTER,
            "×",
            egui::FontId::proportional(15.0),
            Color32::WHITE,
        );

        if close_response.clicked() {
            self.banner_closed = true;
            self.status = "Đã ẩn banner quảng cáo.".to_string();
        } else if response.clicked() {
            if banner::open_url(&url) {
                self.status = format!("Đã mở liên kết quảng cáo: {url}");
            } else {
                self.error_message = Some(format!("Không mở được liên kết: {url}"));
            }
        }
    }

    fn update_edit_texture(&mut self, ctx: &egui::Context) {
        let Some(session) = self.edit.as_ref() else {
            return;
        };
        let id = session.item_id;
        let mut display = session.preview.clone_image();
        let scale = if session.result.width > 0 {
            display.width as f32 / session.result.width as f32
        } else {
            1.0
        };
        outline::apply_outline(
            &mut display,
            OutlineOptions::from_settings(&self.settings),
            scale,
        );
        let color = display.to_color_image();
        self.texture_counter += 1;
        let name = format!("result-{id}-{}", self.texture_counter);
        if let Some(item) = self.items.iter_mut().find(|item| item.id == id) {
            if let Some(texture) = item.textures.result.as_mut() {
                texture.set(color, TEXTURE_LINEAR);
            } else {
                let texture = ctx.load_texture(name, color, TEXTURE_LINEAR);
                item.textures.result = Some(texture);
            }
        }
    }

    fn refresh_selection_texture(&mut self, ctx: &egui::Context) {
        let Some(session) = self.edit.as_ref() else {
            self.selection_texture = None;
            return;
        };
        let Some(mask) = session.selection_preview() else {
            self.selection_texture = None;
            return;
        };
        let width = session.preview.width as usize;
        let height = session.preview.height as usize;
        if mask.len() < width * height {
            self.selection_texture = None;
            return;
        }

        let mut pixels = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                let selected = mask[index] > 127;
                if !selected {
                    pixels.extend_from_slice(&[45, 212, 191, 0]);
                    continue;
                }

                let boundary = x == 0
                    || y == 0
                    || x + 1 == width
                    || y + 1 == height
                    || mask[index - 1] <= 127
                    || mask[index + 1] <= 127
                    || mask[index - width] <= 127
                    || mask[index + width] <= 127;

                // Viền cyan đậm + nền rất nhạt để không che vùng đã xoá.
                let alpha = if boundary { 235 } else { 18 };
                pixels.extend_from_slice(&[45, 212, 191, alpha]);
            }
        }
        let image = egui::ColorImage::from_rgba_unmultiplied([width, height], &pixels);
        self.texture_counter += 1;
        let texture = ctx.load_texture(
            format!("selection-{}", self.texture_counter),
            image,
            TEXTURE_LINEAR,
        );
        self.selection_texture = Some(texture);
    }

    fn select_object(&mut self, x: f64, y: f64, add: bool, ctx: &egui::Context) {
        let selected = self
            .edit
            .as_mut()
            .map(|session| session.select_object_at(x, y, add))
            .unwrap_or(false);
        if selected {
            self.refresh_selection_texture(ctx);
            let area = self
                .edit
                .as_ref()
                .map(|session| session.selection_area_fraction())
                .unwrap_or(0.0);
            self.status = format!("Đã chọn object · vùng chọn {:.0}% ảnh.", area * 100.0);
        } else {
            self.status = "Bấm trúng phần object đục để chọn (không bấm nền trong suốt).".to_string();
        }
    }

    fn select_all_subject(&mut self, ctx: &egui::Context) {
        let selected = self
            .edit
            .as_mut()
            .map(|session| session.select_all_subject())
            .unwrap_or(false);
        if selected {
            self.refresh_selection_texture(ctx);
            self.status = "Đã chọn toàn bộ object.".to_string();
        }
    }

    fn invert_selection(&mut self, ctx: &egui::Context) {
        let inverted = self
            .edit
            .as_mut()
            .map(|session| session.invert_selection())
            .unwrap_or(false);
        if inverted {
            self.refresh_selection_texture(ctx);
            let area = self
                .edit
                .as_ref()
                .map(|session| session.selection_area_fraction())
                .unwrap_or(0.0);
            self.status = format!("Đã đảo vùng chọn · {:.0}% ảnh.", area * 100.0);
        }
    }

    fn clear_selection(&mut self) {
        if let Some(session) = self.edit.as_mut() {
            session.clear_selection();
            self.selection_texture = None;
            self.status = "Đã bỏ vùng chọn. Cọ tác dụng trên toàn ảnh.".to_string();
        }
    }

    fn refresh_selected_outline(&mut self, ctx: &egui::Context) {
        if self.edit.is_some() {
            self.update_edit_texture(ctx);
            return;
        }

        let Some(id) = self.selected else {
            return;
        };
        let Some((base, full_width)) = self
            .items
            .iter()
            .find(|item| item.id == id)
            .and_then(|item| {
                item.result
                    .as_ref()
                    .map(|result| (result.preview_base.clone_image(), item.width))
            })
        else {
            return;
        };

        let display = outlined_preview(&base, full_width, &self.settings);
        let color = display.to_color_image();
        self.texture_counter += 1;
        let name = format!("result-{id}-{}", self.texture_counter);
        if let Some(item) = self.items.iter_mut().find(|item| item.id == id) {
            if let Some(texture) = item.textures.result.as_mut() {
                texture.set(color, TEXTURE_LINEAR);
            } else {
                item.textures.result = Some(ctx.load_texture(name, color, TEXTURE_LINEAR));
            }
        }
    }

    fn process_all(&mut self) {
        if self.busy || self.items.is_empty() {
            return;
        }
        let pending: Vec<u64> = self
            .items
            .iter()
            .filter(|item| item.result.is_none())
            .map(|item| item.id)
            .collect();
        let ids = if pending.is_empty() {
            self.items.iter().map(|item| item.id).collect()
        } else {
            pending
        };
        self.begin_process(ids);
    }

    fn process_selected(&mut self) {
        if let Some(id) = self.selected {
            self.begin_process(vec![id]);
        }
    }

    fn begin_process(&mut self, ids: Vec<u64>) {
        if self.busy || ids.is_empty() {
            return;
        }
        let Some(model) = self.selected_model().cloned() else {
            self.error_message = Some("Chưa chọn mô hình AI.".to_string());
            return;
        };
        if !model.is_downloaded() {
            if model.manifest.download_url.is_some() {
                self.pending_process = Some(ids);
                self.start_download(model);
                return;
            }
            self.error_message = Some("Mô hình chưa có tệp ONNX.".to_string());
            return;
        }

        self.close_edit();
        let items: Vec<(u64, PathBuf)> = self
            .items
            .iter()
            .filter(|item| ids.contains(&item.id))
            .map(|item| (item.id, item.path.clone()))
            .collect();
        if items.is_empty() {
            return;
        }

        for item in self.items.iter_mut() {
            if ids.contains(&item.id) {
                item.status = ItemStatus::Processing;
                item.error = None;
            }
        }

        self.busy = true;
        self.busy_label = "Đang chuẩn bị xử lý…".to_string();
        self.progress = 0.0;
        self.status = format!("Đang xử lý {} ảnh…", items.len());
        self.cancel.store(false, Ordering::Relaxed);
        let options = SegmentationOptions::from(&self.settings);
        let _ = self.job_tx.send(Job::Process {
            items,
            model,
            options,
            cache_dir: self.cache_dir.clone(),
        });
    }

    fn start_download(&mut self, model: Model) {
        if self.busy {
            return;
        }
        let id = model.manifest.id.clone();
        self.busy = true;
        self.busy_label = format!(
            "Đang tải mô hình {} ({})…",
            model.manifest.name,
            model.size_label()
        );
        self.progress = 0.0;
        self.download = Some(DownloadState {
            model_id: id.clone(),
            fraction: 0.0,
            detail: "Đang kết nối…".to_string(),
        });
        self.cancel.store(false, Ordering::Relaxed);
        let _ = self.job_tx.send(Job::Download { model });
        self.status = format!("Đang tải mô hình {id}…");
    }

    fn delete_model(&mut self) {
        let Some(model) = self.selected_model().cloned() else {
            return;
        };
        if !model.is_downloaded() {
            return;
        }
        if model.is_builtin {
            let _ = std::fs::remove_file(model.path());
        } else {
            let _ = std::fs::remove_dir_all(&model.base_dir);
        }
        let preferred = model.manifest.id;
        self.refresh_models(Some(preferred));
        self.status = "Đã xoá tệp mô hình.".to_string();
    }

    fn set_enhance_source(&mut self, path: PathBuf, ctx: &egui::Context) {
        match crate::imageops::load(&path) {
            Ok(image) => {
                self.texture_counter += 1;
                let name = format!("enhance-source-{}", self.texture_counter);
                let preview = image.preview(PREVIEW_MAX);
                let texture = ctx.load_texture(name, preview.to_color_image(), TEXTURE_LINEAR);
                self.enhance.source_name = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("image")
                    .to_string();
                self.enhance.source_size = (image.width, image.height);
                self.enhance.source_preview = Some(preview);
                self.enhance.source_texture = Some(texture);
                self.enhance.source_path = Some(path);
                self.enhance.result_cache = None;
                self.enhance.result_texture = None;
                self.enhance.result_size = (0, 0);
                self.enhance.elapsed_ms = 0;
                self.enhance.provider.clear();
                self.reset_view();
                self.status = "Đã chọn ảnh để tăng chất lượng.".to_string();
            }
            Err(error) => {
                self.error_message = Some(format!("Không mở được ảnh: {error:#}"));
            }
        }
    }

    fn pick_enhance_source(&mut self, ctx: &egui::Context) {
        let files = rfd::FileDialog::new()
            .add_filter("Ảnh", &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"])
            .pick_file();
        if let Some(path) = files {
            self.set_enhance_source(path, ctx);
        }
    }

    fn begin_enhance(&mut self) {
        if self.busy {
            return;
        }
        let Some(source) = self.enhance.source_path.clone() else {
            self.error_message = Some("Hãy chọn một ảnh để tăng chất lượng.".to_string());
            return;
        };
        let Some(model) = self.selected_enhance_model().cloned() else {
            self.error_message = Some("Chưa chọn mô hình tăng chất lượng.".to_string());
            return;
        };
        if !model.is_downloaded() {
            if model.manifest.download_url.is_some() {
                self.pending_enhance = true;
                self.start_download(model);
                return;
            }
            self.error_message = Some("Mô hình chưa có tệp ONNX.".to_string());
            return;
        }

        self.busy = true;
        self.busy_label = "Đang chuẩn bị tăng chất lượng…".to_string();
        self.progress = 0.0;
        self.status = "Đang tăng chất lượng ảnh…".to_string();
        self.cancel.store(false, Ordering::Relaxed);
        let options = EnhanceOptions {
            scale: self.settings.enhance_scale,
            tile: self.settings.enhance_tile,
        };
        let cache_dir = self.cache_dir.join("enhance");
        let _ = std::fs::create_dir_all(&cache_dir);
        let _ = self.job_tx.send(Job::Enhance {
            source,
            model,
            options,
            cache_dir,
        });
    }

    fn export_enhance(&mut self) {
        if self.busy {
            return;
        }
        let Some(cache) = self.enhance.result_cache.clone() else {
            self.error_message = Some("Chưa có kết quả tăng chất lượng.".to_string());
            return;
        };
        let stem = Path::new(&self.enhance.source_name)
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("image");
        let suggested = format!("{stem}_x{}.png", self.settings.enhance_scale);
        let Some(target) = rfd::FileDialog::new()
            .set_file_name(&suggested)
            .set_directory(&self.settings.export_folder)
            .add_filter("PNG", &["png"])
            .add_filter("JPEG", &["jpg", "jpeg"])
            .save_file()
        else {
            return;
        };

        let extension = target
            .extension()
            .and_then(|value| value.to_str())
            .map(|value| value.to_ascii_lowercase())
            .unwrap_or_else(|| "png".to_string());
        let result = if matches!(extension.as_str(), "jpg" | "jpeg") {
            crate::imageops::load(&cache).and_then(|image| {
                crate::imageops::save_jpeg(&image, &target, self.settings.jpeg_quality)
            })
        } else {
            std::fs::copy(&cache, &target)
                .map(|_| ())
                .map_err(|error| anyhow::anyhow!(error))
        };

        match result {
            Ok(()) => {
                self.status = format!("Đã lưu ảnh tăng chất lượng: {}", target.display());
            }
            Err(error) => {
                self.error_message = Some(format!("Không lưu được ảnh: {error:#}"));
            }
        }
    }

    fn export_all(&mut self) {
        self.flush_edit();
        self.close_edit();
        if self.busy {
            return;
        }
        let items: Vec<ExportItem> = self
            .items
            .iter()
            .filter_map(|item| {
                item.result.as_ref().map(|result| ExportItem {
                    cache: result.cache.clone(),
                    source_name: item.name.clone(),
                    source_path: item.path.clone(),
                })
            })
            .collect();
        if items.is_empty() {
            self.error_message = Some("Chưa có ảnh nào được tách nền.".to_string());
            return;
        }

        let folder = self.settings.export_folder.clone();
        let _ = std::fs::create_dir_all(&folder);
        self.busy = true;
        self.busy_label = "Đang xuất ảnh…".to_string();
        self.progress = 0.0;
        self.cancel.store(false, Ordering::Relaxed);
        let settings = self.settings.clone();
        let _ = self.job_tx.send(Job::ExportAll {
            items,
            folder,
            settings,
        });
        self.status = "Đang xuất tất cả ảnh…".to_string();
    }

    fn export_selected(&mut self) {
        self.flush_edit();
        self.close_edit();
        if self.busy {
            return;
        }
        let Some((cache, item_name)) = self.selected_item().and_then(|item| {
            item.result
                .as_ref()
                .map(|result| (result.cache.clone(), item.name.clone()))
        }) else {
            self.error_message = Some("Ảnh chưa có kết quả tách nền.".to_string());
            return;
        };

        let source_stem = Path::new(&item_name)
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("image");
        let suggested = format!(
            "{}{}.{}",
            source_stem,
            self.settings.output_suffix,
            self.settings.export_format.extension()
        );
        let initial = self.settings.export_folder.clone();
        let mut dialog = rfd::FileDialog::new()
            .set_file_name(&suggested)
            .set_directory(&initial);
        let filters: [(ExportFormat, &str, &[&str]); 4] = [
            (ExportFormat::Png, "PNG", &["png"]),
            (ExportFormat::Jpeg, "JPEG", &["jpg", "jpeg"]),
            (ExportFormat::Psd, "Photoshop PSD", &["psd"]),
            (ExportFormat::Pdf, "PDF", &["pdf"]),
        ];
        for pass in 0..2 {
            for &(format, label, extensions) in filters.iter() {
                if (pass == 0) == (format == self.settings.export_format) {
                    dialog = dialog.add_filter(label, extensions);
                }
            }
        }
        let path = dialog.save_file();
        let Some(mut target) = path else {
            return;
        };

        let mut settings = self.settings.clone();
        match target
            .extension()
            .and_then(|extension| extension.to_str())
            .map(|extension| extension.to_ascii_lowercase())
            .as_deref()
        {
            Some("jpg") | Some("jpeg") => settings.export_format = ExportFormat::Jpeg,
            Some("psd") => settings.export_format = ExportFormat::Psd,
            Some("pdf") => settings.export_format = ExportFormat::Pdf,
            Some("png") => settings.export_format = ExportFormat::Png,
            _ => {
                settings.export_format = self.settings.export_format;
                target.set_extension(settings.export_format.extension());
            }
        }

        self.busy = true;
        self.busy_label = "Đang lưu tệp…".to_string();
        self.status = "Đang lưu tệp…".to_string();
        let _ = self.job_tx.send(Job::ExportOne {
            cache,
            target,
            settings,
        });
    }

    fn handle_messages(&mut self, ctx: &egui::Context) {
        while let Ok(message) = self.msg_rx.try_recv() {
            match message {
                Msg::ItemLoaded {
                    id,
                    width,
                    height,
                    file_size,
                    thumbnail,
                    original,
                } => {
                    self.texture_counter += 1;
                    let thumb_name = format!("thumb-{id}-{}", self.texture_counter);
                    let thumb_texture =
                        ctx.load_texture(thumb_name, thumbnail.to_color_image(), TEXTURE_LINEAR);
                    self.texture_counter += 1;
                    let original_name = format!("original-{id}-{}", self.texture_counter);
                    let original_texture =
                        ctx.load_texture(original_name, original.to_color_image(), TEXTURE_LINEAR);
                    if let Some(item) = self.items.iter_mut().find(|item| item.id == id) {
                        item.width = width;
                        item.height = height;
                        item.file_size = file_size;
                        item.textures.thumbnail = Some(thumb_texture);
                        item.textures.original = Some(original_texture);
                        if item.status == ItemStatus::Pending {
                            item.status = if item.result.is_some() {
                                ItemStatus::Done
                            } else {
                                ItemStatus::Pending
                            };
                        }
                    }
                }
                Msg::ItemLoadFailed { id, error } => {
                    if let Some(item) = self.items.iter_mut().find(|item| item.id == id) {
                        item.status = ItemStatus::Error;
                        item.error = Some(error.clone());
                    }
                    self.status = format!("Không đọc được ảnh: {error}");
                }
                Msg::Stage { text, fraction } => {
                    self.busy_label = text;
                    self.progress = fraction;
                }
                Msg::ItemProcessed {
                    id,
                    cache,
                    preview,
                    coverage,
                    elapsed_ms,
                    provider,
                } => {
                    let full_width = self
                        .items
                        .iter()
                        .find(|item| item.id == id)
                        .map(|item| item.width)
                        .unwrap_or(preview.width);
                    let base = preview.clone_image();
                    let display = outlined_preview(&base, full_width, &self.settings);
                    self.texture_counter += 1;
                    let name = format!("result-{id}-{}", self.texture_counter);
                    let texture =
                        ctx.load_texture(name, display.to_color_image(), TEXTURE_LINEAR);
                    if let Some(item) = self.items.iter_mut().find(|item| item.id == id) {
                        item.status = ItemStatus::Done;
                        item.error = None;
                        item.result = Some(ResultEntry {
                            cache,
                            coverage,
                            elapsed_ms,
                            provider,
                            preview_base: base,
                        });
                        item.textures.result = Some(texture);
                    }
                    self.status = "Đã xử lý xong một ảnh.".to_string();
                }
                Msg::ItemFailed { id, error } => {
                    if let Some(item) = self.items.iter_mut().find(|item| item.id == id) {
                        item.status = ItemStatus::Error;
                        item.error = Some(error.clone());
                    }
                    self.status = format!("Không xử lý được ảnh: {error}");
                }
                Msg::ProcessDone {
                    success,
                    failed,
                    cancelled,
                } => {
                    self.busy = false;
                    self.progress = 0.0;
                    self.busy_label.clear();
                    if cancelled {
                        self.status = "Đã dừng xử lý.".to_string();
                    } else if failed > 0 {
                        self.status = format!("Hoàn tất: {success} thành công, {failed} lỗi.");
                    } else {
                        self.status = format!("Đã xử lý xong {success} ảnh.");
                    }
                    self.cancel.store(false, Ordering::Relaxed);
                    if self.select_all_on_start {
                        self.select_all_on_start = false;
                        if self.selected_item().map(|item| item.result.is_some()).unwrap_or(false) {
                            self.activate_tool(Tool::Select);
                            self.select_all_subject(ctx);
                        }
                    }
                }
                Msg::DownloadProgress {
                    model_id,
                    received,
                    total,
                    speed,
                    fraction,
                } => {
                    let detail = format!(
                        "{:.1} / {:.1} MB{}",
                        received as f64 / 1_048_576.0,
                        total as f64 / 1_048_576.0,
                        if speed > 0.0 {
                            format!(" · {:.1} MB/s", speed / 1_048_576.0)
                        } else {
                            String::new()
                        }
                    );
                    self.progress = fraction;
                    if let Some(state) = self.download.as_mut() {
                        if state.model_id == model_id {
                            state.fraction = fraction;
                            state.detail = detail;
                        }
                    }
                }
                Msg::DownloadDone { model_id, error } => {
                    self.busy = false;
                    self.busy_label.clear();
                    self.progress = 0.0;
                    self.download = None;
                    self.refresh_models(Some(model_id.clone()));
                    if let Some(error) = error {
                        self.status = format!("Không tải được mô hình: {error}");
                        self.error_message = Some(self.status.clone());
                    } else {
                        self.status = "Đã tải mô hình.".to_string();
                        if self.pending_enhance {
                            self.pending_enhance = false;
                            self.begin_enhance();
                        } else if let Some(pending) = self.pending_process.take() {
                            self.begin_process(pending);
                        }
                    }
                }
                Msg::ExportDone {
                    folder,
                    exported,
                    failed,
                    target,
                } => {
                    self.busy = false;
                    self.busy_label.clear();
                    self.progress = 0.0;
                    if let Some(target) = target {
                        self.status = format!("Đã lưu ảnh: {}", target.display());
                    } else {
                        self.status = if failed > 0 {
                            format!("Đã xuất {exported} ảnh, {failed} lỗi.")
                        } else {
                            format!("Đã xuất {exported} ảnh vào {}", folder.display())
                        };
                    }
                }
                Msg::Enhanced {
                    cache,
                    preview,
                    width,
                    height,
                    elapsed_ms,
                    provider,
                } => {
                    self.busy = false;
                    self.progress = 0.0;
                    self.busy_label.clear();
                    self.texture_counter += 1;
                    let name = format!("enhance-result-{}", self.texture_counter);
                    let texture =
                        ctx.load_texture(name, preview.to_color_image(), TEXTURE_LINEAR);
                    self.enhance.result_cache = Some(cache);
                    self.enhance.result_texture = Some(texture);
                    self.enhance.result_size = (width, height);
                    self.enhance.elapsed_ms = elapsed_ms;
                    self.enhance.provider = provider;
                    self.view_mode = ViewMode::Compare;
                    self.reset_view();
                    self.status = format!(
                        "Đã tăng chất lượng lên {width} × {height}px ({:.1}s).",
                        elapsed_ms as f32 / 1000.0
                    );
                }
                Msg::EnhanceFailed(error) => {
                    self.busy = false;
                    self.progress = 0.0;
                    self.busy_label.clear();
                    self.cancel.store(false, Ordering::Relaxed);
                    self.status = format!("Lỗi tăng chất lượng: {error}");
                    self.error_message = Some(self.status.clone());
                }
                Msg::JobError(error) => {
                    self.error_message = Some(error.clone());
                    self.status = error;
                }
            }
        }
    }

    fn begin_edit_stroke(&mut self, x: f64, y: f64) {
        let (radius, hardness, restore) = self.brush_params();
        if let Some(session) = self.edit.as_mut() {
            session.begin_stroke(x, y, radius, hardness, restore);
        }
        self.painting = true;
        self.last_texture_update = Instant::now() - Duration::from_millis(200);
    }

    fn continue_edit_stroke(&mut self, x: f64, y: f64) {
        let (radius, hardness, restore) = self.brush_params();
        if let Some(session) = self.edit.as_mut() {
            session.continue_stroke(x, y, radius, hardness, restore);
        }
    }

    fn end_edit_stroke(&mut self) {
        let changed = self
            .edit
            .as_mut()
            .map(|session| session.end_stroke())
            .unwrap_or(false);
        self.painting = false;
        if changed {
            self.last_edit_change = Some(Instant::now());
            self.status = "Đang chỉnh sửa bằng cọ…".to_string();
        }
        self.last_texture_update = Instant::now() - Duration::from_millis(200);
    }

    fn brush_params(&self) -> (f64, f64, bool) {
        (
            self.settings.brush_size as f64,
            self.settings.brush_hardness as f64,
            self.tool == Tool::Restore,
        )
    }

    fn undo_edit(&mut self) {
        let changed = self.edit.as_mut().map(|session| session.undo()).unwrap_or(false);
        if changed {
            self.last_edit_change = Some(Instant::now());
            self.status = "Đã hoàn tác nét cọ.".to_string();
        }
    }

    fn redo_edit(&mut self) {
        let changed = self.edit.as_mut().map(|session| session.redo()).unwrap_or(false);
        if changed {
            self.last_edit_change = Some(Instant::now());
            self.status = "Đã làm lại nét cọ.".to_string();
        }
    }

    fn save_settings_if_due(&mut self) {
        if self.settings_dirty && self.last_settings_save.elapsed() > Duration::from_secs(1) {
            self.settings.save();
            self.settings_dirty = false;
            self.last_settings_save = Instant::now();
        }
    }

    fn save_edit_if_due(&mut self) {
        let Some(changed) = self.last_edit_change else {
            return;
        };
        if changed.elapsed() < Duration::from_millis(850) {
            return;
        }
        self.last_edit_change = None;
        if let Some(session) = self.edit.as_mut() {
            if session.dirty {
                match session.save_cache() {
                    Ok(()) => {
                        self.status = "Đã lưu chỉnh sửa bằng cọ.".to_string();
                    }
                    Err(error) => {
                        self.error_message = Some(format!("Không lưu được chỉnh sửa: {error:#}"));
                    }
                }
            }
        }
    }

    fn selected_preview(&self) -> Option<PreviewSnapshot> {
        let id = self.selected?;
        let item = self.items.iter().find(|item| item.id == id)?;
        Some(PreviewSnapshot {
            width: item.width,
            height: item.height,
            original: item.textures.original.clone(),
            result: item.textures.result.clone(),
            status: item.status,
        })
    }

    fn open_folder(path: &Path) {
        #[cfg(target_os = "windows")]
        {
            let _ = std::process::Command::new("explorer").arg(path).spawn();
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = std::process::Command::new("xdg-open").arg(path).spawn();
        }
    }

    fn vc_redist_path() -> Option<PathBuf> {
        let beside_exe = std::env::current_exe()
            .ok()
            .and_then(|path| path.parent().map(|dir| dir.join("vc_redist.x64.exe")));
        let current = PathBuf::from("vc_redist.x64.exe");
        [beside_exe, Some(current)]
            .into_iter()
            .flatten()
            .find(|path| path.is_file())
    }

    fn install_vc_runtime(&mut self) {
        let Some(path) = Self::vc_redist_path() else {
            self.error_message = Some(
                "Không tìm thấy vc_redist.x64.exe cạnh ứng dụng. Hãy tải bản cài Visual C++ \
                 Redistributable 2015-2022 x64 từ Microsoft."
                    .to_string(),
            );
            return;
        };

        let result = std::process::Command::new(&path)
            .args(["/install", "/passive", "/norestart"])
            .current_dir(path.parent().unwrap_or_else(|| Path::new(".")))
            .spawn();

        match result {
            Ok(_) => {
                self.status = "Đã mở bộ cài Visual C++ Runtime. Cài xong hãy mở lại ứng dụng."
                    .to_string();
                self.error_message = Some(
                    "Đã mở bộ cài Visual C++ Runtime (cần quyền quản trị). \
                     Cài xong hãy khởi động lại reMoveBG.exe."
                        .to_string(),
                );
            }
            Err(error) => {
                self.error_message = Some(format!(
                    "Không chạy được {}: {error}",
                    path.display()
                ));
            }
        }
    }

    fn import_onnx_dialog(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("ONNX", &["onnx"])
            .pick_file()
        else {
            return;
        };
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("model")
            .to_string();
        self.import = Some(ImportState {
            source: path,
            name: stem.clone(),
            id: model::normalize_id(&stem),
            input_width: 320,
            input_height: 320,
            norm_index: 0,
            post_index: 0,
            output_name: String::new(),
            task_index: 0,
        });
    }

    fn finish_import(&mut self) {
        let Some(import) = self.import.take() else {
            return;
        };
        let (mean, std) = match import.norm_index {
            0 => (vec![0.485, 0.456, 0.406], vec![0.229, 0.224, 0.225]),
            1 => (vec![0.5, 0.5, 0.5], vec![1.0, 1.0, 1.0]),
            2 => (vec![0.0, 0.0, 0.0], vec![1.0, 1.0, 1.0]),
            _ => (vec![0.5, 0.5, 0.5], vec![0.5, 0.5, 0.5]),
        };
        let post_process = match import.post_index {
            1 => PostProcess::Sigmoid,
            2 => PostProcess::SigmoidMinMax,
            3 => PostProcess::None,
            _ => PostProcess::MinMax,
        };
        let task = if import.task_index == 1 {
            ModelTask::Enhance
        } else {
            ModelTask::Segment
        };
        let manifest = ModelManifest {
            id: import.id,
            name: import.name,
            description: "Mô hình cá nhân (ONNX).".to_string(),
            file_name: String::new(),
            input_width: import.input_width,
            input_height: import.input_height,
            mean,
            std,
            post_process,
            output_name: if import.output_name.trim().is_empty() {
                None
            } else {
                Some(import.output_name.trim().to_string())
            },
            task,
            license: Some("Mô hình cá nhân".to_string()),
            ..Default::default()
        };
        match model::import_custom_model(&import.source, manifest) {
            Ok(imported) => {
                let id = imported.manifest.id.clone();
                self.refresh_models(Some(id));
                self.status = format!("Đã nhập mô hình {}.", imported.manifest.name);
            }
            Err(error) => {
                self.error_message = Some(format!("Không nhập được mô hình: {error:#}"));
            }
        }
    }

    fn draw_ui(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("header")
            .exact_height(64.0)
            .frame(egui::Frame::none().fill(Color32::from_rgb(12, 18, 26)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.add(egui::Image::new(egui::load::SizedTexture::new(
                        self.logo.id(),
                        Vec2::splat(38.0),
                    )));
                    ui.add_space(10.0);
                    ui.vertical(|ui| {
                        let title = match self.mode {
                            AppMode::RemoveBg => "Tách Nền AI",
                            AppMode::Enhance => "Tăng Chất Lượng Ảnh",
                        };
                        ui.label(RichText::new(title).size(20.0).strong().color(TEXT));
                        ui.label(
                            RichText::new("Xử lý ảnh offline trên máy")
                                .size(10.5)
                                .color(TEXT_DIM),
                        );
                    });

                    ui.add_space(18.0);
                    ui.horizontal(|ui| {
                        let mut switch = None;
                        if ui
                            .selectable_label(self.mode == AppMode::RemoveBg, "Tách nền")
                            .clicked()
                        {
                            switch = Some(AppMode::RemoveBg);
                        }
                        if ui
                            .selectable_label(self.mode == AppMode::Enhance, "Tăng chất lượng")
                            .clicked()
                        {
                            switch = Some(AppMode::Enhance);
                        }
                        if let Some(mode) = switch {
                            self.switch_mode(mode);
                        }
                    });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (label, action) = match self.mode {
                            AppMode::RemoveBg => ("＋  Thêm ảnh", true),
                            AppMode::Enhance => ("＋  Chọn ảnh", false),
                        };
                        if ui
                            .add_enabled(
                                !self.busy,
                                egui::Button::new(
                                    RichText::new(label).strong().color(Color32::from_rgb(4, 32, 29)),
                                )
                                .fill(ACCENT)
                                .rounding(9.0),
                            )
                            .clicked()
                        {
                            if action {
                                self.add_files_dialog();
                            } else {
                                let ctx = ui.ctx().clone();
                                self.pick_enhance_source(&ctx);
                            }
                        }
                        ui.add_space(10.0);
                        egui::Frame::none()
                            .fill(SURFACE_ALT)
                            .rounding(20.0)
                            .inner_margin(egui::Margin::symmetric(12.0, 6.0))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.colored_label(SUCCESS, "●");
                                    ui.label(RichText::new("OFFLINE · CPU").size(10.5).color(TEXT_DIM));
                                });
                            });
                    });
                });
            });

        egui::TopBottomPanel::bottom("footer")
            .exact_height(44.0)
            .frame(egui::Frame::none().fill(Color32::from_rgb(12, 18, 26)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.colored_label(if self.busy { ACCENT } else { SUCCESS }, "●");
                    ui.add_space(6.0);
                    ui.label(RichText::new(&self.status).size(11.0).color(TEXT_DIM));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if self.busy {
                            if ui.small_button("Dừng").clicked() {
                                self.cancel.store(true, Ordering::Relaxed);
                                self.status = "Đang dừng…".to_string();
                            }
                            let progress = egui::ProgressBar::new(self.progress)
                                .desired_width(150.0)
                                .show_percentage();
                            ui.add(progress);
                            ui.label(
                                RichText::new(&self.busy_label)
                                    .size(10.5)
                                    .color(TEXT_MUTED),
                            );
                        } else {
                            let summary = match self.mode {
                                AppMode::RemoveBg => format!(
                                    "{} ảnh · {} đã xử lý",
                                    self.items.len(),
                                    self.items.iter().filter(|item| item.result.is_some()).count()
                                ),
                                AppMode::Enhance => {
                                    let (w, h) = self.enhance.result_size;
                                    if w > 0 {
                                        format!("Kết quả {w} × {h}px")
                                    } else {
                                        "Chế độ tăng chất lượng".to_string()
                                    }
                                }
                            };
                            ui.label(RichText::new(summary).size(10.5).color(TEXT_MUTED));
                        }
                    });
                });
            });

        egui::SidePanel::left("library")
            .exact_width(304.0)
            .resizable(false)
            .frame(card_frame(12.0))
            .show(ctx, |ui| match self.mode {
                AppMode::RemoveBg => self.draw_library(ui),
                AppMode::Enhance => self.draw_enhance_side(ui),
            });

        egui::SidePanel::right("controls")
            .exact_width(364.0)
            .resizable(false)
            .frame(card_frame(12.0))
            .show(ctx, |ui| match self.mode {
                AppMode::RemoveBg => self.draw_controls(ui),
                AppMode::Enhance => self.draw_enhance_controls(ui),
            });

        egui::CentralPanel::default()
            .frame(card_frame(10.0))
            .show(ctx, |ui| match self.mode {
                AppMode::RemoveBg => self.draw_preview(ui),
                AppMode::Enhance => self.draw_enhance_preview(ui),
            });
    }

    fn switch_mode(&mut self, mode: AppMode) {
        if self.mode == mode {
            return;
        }
        self.close_edit();
        self.mode = mode;
        self.reset_view();
        self.view_mode = match mode {
            AppMode::RemoveBg => ViewMode::Result,
            AppMode::Enhance => ViewMode::Compare,
        };
        self.status = match mode {
            AppMode::RemoveBg => format!("Chế độ tách nền · {} ảnh.", self.items.len()),
            AppMode::Enhance => {
                "Chế độ tăng chất lượng ảnh · chọn ảnh rồi bấm Tăng chất lượng.".to_string()
            }
        };
    }

    fn draw_enhance_side(&mut self, ui: &mut egui::Ui) {
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Ảnh đầu vào").size(14.0).strong().color(TEXT));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(!self.busy, egui::Button::new("Chọn ảnh").small())
                    .clicked()
                {
                    let ctx = ui.ctx().clone();
                    self.pick_enhance_source(&ctx);
                }
            });
        });
        ui.label(
            RichText::new("Kéo thả ảnh vào cửa sổ hoặc bấm “Chọn ảnh”.")
                .size(11.0)
                .color(TEXT_MUTED),
        );
        ui.add_space(6.0);

        let side = ui.available_width();
        let (rect, _) = ui.allocate_exact_size(Vec2::new(side, side), Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 10.0, Color32::from_rgb(10, 15, 21));
        draw_checkerboard(&painter, rect.shrink(1.0));
        if let Some(texture) = self.enhance.source_texture.as_ref() {
            let size = texture.size_vec2();
            let fit = fit_size(size, rect.shrink(8.0).size());
            let image_rect = Rect::from_center_size(rect.center(), fit);
            let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
            painter.image(texture.id(), image_rect, uv, Color32::WHITE);
        } else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Chưa chọn ảnh",
                egui::FontId::proportional(14.0),
                TEXT_DIM,
            );
        }
        painter.rect_stroke(rect, 10.0, Stroke::new(1.0_f32, BORDER));

        ui.add_space(8.0);
        if let Some(path) = self.enhance.source_path.as_ref() {
            ui.label(
                RichText::new(truncate(&self.enhance.source_name, 34))
                    .size(12.0)
                    .strong()
                    .color(TEXT),
            );
            let (width, height) = self.enhance.source_size;
            ui.label(
                RichText::new(format!("Ảnh gốc: {width} × {height}px"))
                    .size(10.5)
                    .color(TEXT_DIM),
            );
            let scale = self.settings.enhance_scale.max(1);
            ui.label(
                RichText::new(format!("Dự kiến: {} × {}px", width * scale, height * scale))
                    .size(10.5)
                    .color(TEXT_DIM),
            );
            if let Ok(meta) = std::fs::metadata(path) {
                ui.label(
                    RichText::new(format!("{} · {}", format_size(meta.len()), path.to_string_lossy()))
                        .size(9.5)
                        .color(TEXT_MUTED),
                );
            }
        } else {
            ui.label(
                RichText::new("Chưa có ảnh nào được chọn.")
                    .size(11.0)
                    .color(TEXT_MUTED),
            );
        }

        if self.enhance.result_cache.is_some() {
            ui.add_space(8.0);
            ui.separator();
            section_title(ui, "KẾT QUẢ");
            let (width, height) = self.enhance.result_size;
            ui.label(
                RichText::new(format!("{width} × {height}px"))
                    .size(12.0)
                    .strong()
                    .color(SUCCESS),
            );
            ui.label(
                RichText::new(format!(
                    "{:.1}s · {}",
                    self.enhance.elapsed_ms as f32 / 1000.0,
                    self.enhance.provider
                ))
                .size(10.0)
                .color(TEXT_MUTED),
            );
            if ui
                .add_enabled(
                    !self.busy,
                    egui::Button::new(RichText::new("Lưu kết quả").strong())
                        .fill(ACCENT)
                        .rounding(8.0),
                )
                .clicked()
            {
                self.export_enhance();
            }
        }

        ui.add_space(8.0);
        ui.separator();
        section_title(ui, "THƯ MỤC XUẤT");
        ui.horizontal(|ui| {
            if ui.button("Chọn thư mục…").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .set_directory(&self.settings.export_folder)
                    .pick_folder()
                {
                    self.settings.export_folder = path;
                    self.settings_dirty = true;
                }
            }
            if ui.small_button("Mở").clicked() {
                Self::open_folder(&self.settings.export_folder);
            }
        });
        ui.label(
            RichText::new(self.settings.export_folder.to_string_lossy())
                .size(10.0)
                .color(TEXT_MUTED),
        );
    }

    fn draw_enhance_controls(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("enhance-scroll")
            .auto_shrink([false, false])
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
            .show(ui, |ui| {
                ui.add_space(8.0);
                section_title(ui, "MÔ HÌNH TĂNG CHẤT LƯỢNG");

                let enhance_indices: Vec<usize> = self
                    .models
                    .iter()
                    .enumerate()
                    .filter(|(_, model)| model.manifest.task == ModelTask::Enhance)
                    .map(|(index, _)| index)
                    .collect();

                if enhance_indices.is_empty() {
                    ui.label(
                        RichText::new("Chưa có mô hình tăng chất lượng. Hãy nhập tệp ONNX siêu phân giải.")
                            .size(11.0)
                            .color(DANGER),
                    );
                }

                let selected_name = self
                    .selected_enhance_model()
                    .map(|model| model.manifest.name.clone())
                    .unwrap_or_else(|| "—".to_string());
                let mut new_selection = None;
                egui::ComboBox::from_id_salt("enhance-model-combo")
                    .width(ui.available_width())
                    .selected_text(selected_name)
                    .show_ui(ui, |ui| {
                        for &index in &enhance_indices {
                            let model = &self.models[index];
                            if ui
                                .selectable_label(self.selected_enhance == index, &model.manifest.name)
                                .clicked()
                            {
                                new_selection = Some(index);
                            }
                        }
                    });
                if let Some(index) = new_selection {
                    self.selected_enhance = index;
                    if let Some(model) = self.selected_enhance_model() {
                        self.settings.enhance_model_id = model.manifest.id.clone();
                        self.settings_dirty = true;
                    }
                }

                if let Some(model) = self.selected_enhance_model().cloned() {
                    ui.label(
                        RichText::new(&model.manifest.description)
                            .size(11.0)
                            .color(TEXT_DIM),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "{} · hệ số ×{} · ô {} px",
                            model.size_label(),
                            model.manifest.scale.max(1),
                            model.manifest.input_width
                        ))
                        .size(10.0)
                        .color(TEXT_MUTED),
                    );
                    if let Some(license) = model.manifest.license.as_ref() {
                        ui.label(RichText::new(license).size(10.0).color(TEXT_MUTED));
                    }

                    if !model.is_downloaded() {
                        if ui
                            .add_enabled(
                                !self.busy && model.manifest.download_url.is_some(),
                                egui::Button::new("Tải xuống").rounding(8.0),
                            )
                            .clicked()
                        {
                            self.start_download(model.clone());
                        }
                    } else if ui
                        .add_enabled(!self.busy, egui::Button::new("Xoá tệp mô hình").small())
                        .clicked()
                    {
                        let preferred = model.manifest.id.clone();
                        if model.is_builtin {
                            let _ = std::fs::remove_file(model.path());
                        } else {
                            let _ = std::fs::remove_dir_all(&model.base_dir);
                        }
                        self.refresh_models(Some(preferred));
                        self.status = "Đã xoá tệp mô hình.".to_string();
                    }
                    if let Some(download) = self.download.as_ref() {
                        if download.model_id == model.manifest.id {
                            ui.add(
                                egui::ProgressBar::new(download.fraction)
                                    .desired_width(ui.available_width()),
                            );
                            ui.label(RichText::new(&download.detail).size(10.0).color(TEXT_MUTED));
                        }
                    }
                }

                if ui
                    .add_enabled(!self.busy, egui::Button::new("Nhập mô hình ONNX").small())
                    .clicked()
                {
                    self.import_onnx_dialog();
                }

                ui.add_space(8.0);
                ui.separator();
                section_title(ui, "TÙY CHỌN");
                let native = self
                    .selected_enhance_model()
                    .map(|model| model.manifest.scale.max(1))
                    .unwrap_or(4);
                let mut scale = self.settings.enhance_scale;
                egui::ComboBox::from_id_salt("enhance-scale-combo")
                    .width(ui.available_width())
                    .selected_text(format!("Đầu ra ×{scale}"))
                    .show_ui(ui, |ui| {
                        for candidate in [2_u32, 4_u32] {
                            if candidate <= native {
                                ui.selectable_value(
                                    &mut scale,
                                    candidate,
                                    format!("×{candidate}"),
                                );
                            }
                        }
                    });
                if scale != self.settings.enhance_scale {
                    self.settings.enhance_scale = scale;
                    self.settings_dirty = true;
                }

                let mut tile = self.settings.enhance_tile;
                if ui
                    .add(
                        egui::Slider::new(&mut tile, 96..=512)
                            .step_by(32.0)
                            .text("Kích thước ô (px)"),
                    )
                    .changed()
                {
                    self.settings.enhance_tile = tile;
                    self.settings_dirty = true;
                }
                ui.label(
                    RichText::new(
                        "Ô nhỏ = ít RAM, chậm hơn; ô lớn = nhanh hơn nhưng tốn RAM. \
                         Chỉ CPU nên ảnh lớn sẽ mất vài chục giây.",
                    )
                    .size(10.0)
                    .color(TEXT_MUTED),
                );

                ui.add_space(10.0);
                let can_run = !self.busy && self.enhance.source_path.is_some();
                if ui
                    .add_enabled(
                        can_run,
                        egui::Button::new(RichText::new("Tăng chất lượng").strong())
                            .fill(ACCENT)
                            .rounding(8.0),
                    )
                    .clicked()
                {
                    self.begin_enhance();
                }
                if ui
                    .add_enabled(
                        !self.busy && self.enhance.result_cache.is_some(),
                        egui::Button::new("Lưu kết quả").rounding(8.0),
                    )
                    .clicked()
                {
                    self.export_enhance();
                }

                ui.add_space(8.0);
                ui.separator();
                section_title(ui, "HƯỚNG DẪN");
                ui.label(
                    RichText::new(
                        "1. Chọn ảnh cần làm nét.\n\
                         2. Chọn mô hình (mặc định Real-ESRGAN ×4).\n\
                         3. Bấm Tăng chất lượng, chờ trong lúc CPU chạy.\n\
                         4. Xem So sánh rồi Lưu kết quả.",
                    )
                    .size(10.5)
                    .color(TEXT_DIM),
                );
            });
    }

    fn draw_enhance_preview(&mut self, ui: &mut egui::Ui) {
        let has_result = self.enhance.result_texture.is_some();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let mut mode = self.view_mode;
            if ui.selectable_label(mode == ViewMode::Result, "Kết quả").clicked() {
                mode = ViewMode::Result;
            }
            if ui.selectable_label(mode == ViewMode::Compare, "So sánh").clicked() {
                mode = ViewMode::Compare;
            }
            if ui.selectable_label(mode == ViewMode::Original, "Ảnh gốc").clicked() {
                mode = ViewMode::Original;
            }
            if !has_result {
                mode = ViewMode::Original;
            }
            self.view_mode = mode;

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(
                        !self.busy && has_result,
                        egui::Button::new(RichText::new("Lưu ảnh").strong().color(Color32::from_rgb(4, 32, 29)))
                            .fill(ACCENT)
                            .rounding(8.0),
                    )
                    .clicked()
                {
                    self.export_enhance();
                }
                ui.separator();
                if ui
                    .add_enabled(self.zoom > 1.0001, egui::Button::new("Vừa khung").small())
                    .clicked()
                {
                    self.reset_view();
                }
                if ui
                    .add_enabled(self.zoom < 15.999, egui::Button::new("+").small())
                    .clicked()
                {
                    self.zoom_by(1.4);
                }
                ui.label(
                    RichText::new(format!("{:.0}%", self.zoom * 100.0))
                        .size(11.0)
                        .color(TEXT_DIM),
                );
                if ui
                    .add_enabled(self.zoom > 1.0001, egui::Button::new("−").small())
                    .clicked()
                {
                    self.zoom_by(1.0 / 1.4);
                }
            });
        });
        if self.view_mode == ViewMode::Compare && has_result {
            ui.horizontal(|ui| {
                ui.label(RichText::new("So sánh").size(10.5).color(TEXT_MUTED));
                ui.add(egui::Slider::new(&mut self.compare_ratio, 0.05..=0.95).show_value(false));
            });
        }

        ui.add_space(4.0);
        let available = ui.available_size();
        let (rect, _response) = ui.allocate_exact_size(available, Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 12.0, Color32::from_rgb(10, 15, 21));
        painter.rect_stroke(rect, 12.0, Stroke::new(1.0_f32, BORDER));

        let original = self.enhance.source_texture.clone();
        let result = self.enhance.result_texture.clone();
        if original.is_none() {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Kéo thả ảnh vào cửa sổ\nhoặc bấm “Chọn ảnh”",
                egui::FontId::proportional(18.0),
                TEXT_DIM,
            );
            return;
        }

        let dims = if result.is_some() {
            (self.enhance.result_size.0 as f32, self.enhance.result_size.1 as f32)
        } else {
            (self.enhance.source_size.0 as f32, self.enhance.source_size.1 as f32)
        };
        let base_fit = fit_size(
            Vec2::new(dims.0.max(1.0), dims.1.max(1.0)),
            rect.shrink2(Vec2::new(16.0, 12.0)).size(),
        );
        let base_center = rect.center();

        let space_down = ui.ctx().input(|i| i.key_down(egui::Key::Space))
            && !ui.ctx().wants_keyboard_input();
        let primary_down = ui.ctx().input(|i| i.pointer.primary_down());
        let hover_pos = ui.ctx().input(|i| i.pointer.hover_pos());

        if space_down && primary_down && self.zoom > 1.0001 {
            if !self.pan_active {
                if let Some(pointer) = hover_pos {
                    if rect.contains(pointer) {
                        self.pan_active = true;
                        self.pan_start_pointer = Some(pointer);
                        self.pan_start_offset = self.pan;
                    }
                }
            }
            if self.pan_active {
                if let (Some(pointer), Some(start)) = (hover_pos, self.pan_start_pointer) {
                    self.pan = self.pan_start_offset + (pointer - start);
                }
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            }
        } else {
            self.pan_active = false;
            self.pan_start_pointer = None;
        }

        if !primary_down {
            self.zoom_click_latched = false;
        }
        if !space_down && primary_down && !self.zoom_click_latched {
            if let Some(pointer) = hover_pos {
                if rect.contains(pointer) {
                    self.zoom_click_latched = true;
                    let ctrl = ui.ctx().input(|i| i.modifiers.ctrl);
                    let factor = if ctrl { 1.0 / 1.4 } else { 1.4 };
                    self.zoom_at(pointer, base_center, factor);
                }
            }
        }

        self.zoom = self.zoom.clamp(1.0, 16.0);
        if self.zoom <= 1.0001 {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        }
        self.clamp_pan(base_fit);

        if let Some(pointer) = hover_pos {
            if rect.contains(pointer) && !space_down {
                let ctrl = ui.ctx().input(|i| i.modifiers.ctrl);
                ui.ctx().set_cursor_icon(if ctrl {
                    egui::CursorIcon::ZoomOut
                } else {
                    egui::CursorIcon::ZoomIn
                });
            }
        }

        let image_rect = Rect::from_center_size(base_center + self.pan, base_fit * self.zoom);
        if image_rect.width() <= 2.0 {
            return;
        }
        draw_checkerboard(&painter, image_rect);
        let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));

        match self.view_mode {
            ViewMode::Result => {
                if let Some(texture) = result.as_ref() {
                    painter.image(texture.id(), image_rect, uv, Color32::WHITE);
                } else if let Some(texture) = original.as_ref() {
                    painter.image(texture.id(), image_rect, uv, Color32::WHITE);
                }
            }
            ViewMode::Original => {
                if let Some(texture) = original.as_ref() {
                    painter.image(texture.id(), image_rect, uv, Color32::WHITE);
                }
            }
            ViewMode::Compare => {
                if let (Some(result), Some(original)) = (result.as_ref(), original.as_ref()) {
                    let x = image_rect.left() + image_rect.width() * self.compare_ratio;
                    let left = Rect::from_min_max(image_rect.min, egui::pos2(x, image_rect.max.y));
                    let right = Rect::from_min_max(egui::pos2(x, image_rect.min.y), image_rect.max);
                    painter
                        .with_clip_rect(left)
                        .image(result.id(), image_rect, uv, Color32::WHITE);
                    painter
                        .with_clip_rect(right)
                        .image(original.id(), image_rect, uv, Color32::WHITE);
                    painter.line_segment(
                        [egui::pos2(x, image_rect.top()), egui::pos2(x, image_rect.bottom())],
                        Stroke::new(1.5_f32, Color32::from_rgb(235, 248, 246)),
                    );
                    painter.circle_filled(
                        egui::pos2(x, image_rect.center().y),
                        13.0,
                        Color32::from_rgb(10, 18, 28),
                    );
                    painter.circle_stroke(
                        egui::pos2(x, image_rect.center().y),
                        13.0,
                        Stroke::new(1.0_f32, Color32::WHITE),
                    );
                } else if let Some(texture) = result.as_ref() {
                    painter.image(texture.id(), image_rect, uv, Color32::WHITE);
                }
            }
        }

        painter.rect_stroke(
            image_rect,
            0.0,
            Stroke::new(1.0_f32, Color32::from_rgb(40, 55, 72)),
        );

        let status_line = {
            let mut parts = Vec::new();
            let (width, height) = self.enhance.source_size;
            if width > 0 {
                parts.push(format!("Ảnh gốc {width} × {height}px"));
            }
            let (rw, rh) = self.enhance.result_size;
            if rw > 0 {
                parts.push(format!("Kết quả {rw} × {rh}px"));
                parts.push(format!("{:.1}s", self.enhance.elapsed_ms as f32 / 1000.0));
            }
            parts.join("  ·  ")
        };
        painter.text(
            egui::pos2(rect.left() + 16.0, rect.bottom() - 14.0),
            egui::Align2::LEFT_BOTTOM,
            status_line,
            egui::FontId::proportional(11.0),
            TEXT_MUTED,
        );

        if !self.busy && self.enhance.result_cache.is_none() {
            painter.text(
                egui::pos2(rect.center().x, rect.bottom() - 54.0),
                egui::Align2::CENTER_CENTER,
                "Bấm “Tăng chất lượng” ở cột bên phải để bắt đầu.",
                egui::FontId::proportional(11.5),
                TEXT_DIM,
            );
        }
    }

    fn draw_library(&mut self, ui: &mut egui::Ui) {
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Thư viện ảnh").size(14.0).strong().color(TEXT));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(!self.busy && !self.items.is_empty(), egui::Button::new("Xoá hết").small())
                    .clicked()
                {
                    self.clear_items();
                }
            });
        });
        ui.label(
            RichText::new(format!(
                "{} ảnh · {} đã xử lý",
                self.items.len(),
                self.items.iter().filter(|item| item.result.is_some()).count()
            ))
            .size(11.0)
            .color(TEXT_MUTED),
        );
        ui.add_space(6.0);

        let selected = self.selected;
        let mut click_item = None;
        egui::ScrollArea::vertical()
            .id_salt("library-list")
            .auto_shrink([false, false])
            .max_height(ui.available_height() - 118.0)
            .show(ui, |ui| {
                if self.items.is_empty() {
                    ui.add_space(40.0);
                    ui.vertical_centered(|ui| {
                        ui.label(RichText::new("Kéo thả ảnh vào đây").size(14.0).strong());
                        ui.label(
                            RichText::new("hoặc bấm “Thêm ảnh”")
                                .size(11.0)
                                .color(TEXT_DIM),
                        );
                    });
                    return;
                }

                for item in &self.items {
                    let row_height = 58.0;
                    let (rect, response) =
                        ui.allocate_exact_size(Vec2::new(ui.available_width(), row_height), Sense::click());
                    let painter = ui.painter_at(rect);
                    let is_selected = selected == Some(item.id);
                    if is_selected {
                        painter.rect_filled(rect, 10.0, SURFACE_ALT);
                        painter.rect_stroke(rect, 10.0, Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(45, 212, 191, 90)));
                    } else if response.hovered() {
                        painter.rect_filled(rect, 10.0, Color32::from_rgb(26, 37, 50));
                    }

                    let thumb_rect = Rect::from_min_size(
                        rect.min + Vec2::new(8.0, 5.0),
                        Vec2::splat(48.0),
                    );
                    draw_checkerboard(&painter, thumb_rect.shrink(0.0));
                    if let Some(thumb) = item.textures.thumbnail.as_ref() {
                        let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                        painter.image(thumb.id(), thumb_rect, uv, Color32::WHITE);
                    }

                    let text_x = thumb_rect.right() + 10.0;
                    let name = truncate(&item.name, 24);
                    painter.text(
                        egui::pos2(text_x, rect.top() + 10.0),
                        egui::Align2::LEFT_TOP,
                        name,
                        egui::FontId::proportional(12.5),
                        TEXT,
                    );
                    let status_color = status_color(item.status);
                    painter.circle_filled(
                        egui::pos2(text_x + 4.0, rect.top() + 34.0),
                        3.5,
                        status_color,
                    );
                    painter.text(
                        egui::pos2(text_x + 12.0, rect.top() + 28.0),
                        egui::Align2::LEFT_TOP,
                        status_text(item.status),
                        egui::FontId::proportional(10.0),
                        TEXT_DIM,
                    );

                    let dims = if item.width > 0 {
                        format!("{} × {}", item.width, item.height)
                    } else {
                        String::new()
                    };
                    painter.text(
                        egui::pos2(rect.right() - 8.0, rect.top() + 9.0),
                        egui::Align2::RIGHT_TOP,
                        dims,
                        egui::FontId::proportional(10.0),
                        TEXT_MUTED,
                    );
                    if item.file_size > 0 {
                        painter.text(
                            egui::pos2(rect.right() - 8.0, rect.top() + 26.0),
                            egui::Align2::RIGHT_TOP,
                            format_size(item.file_size),
                            egui::FontId::proportional(9.5),
                            TEXT_MUTED,
                        );
                    }

                    let response = if let Some(error) = item.error.as_deref() {
                        response.on_hover_text(error)
                    } else {
                        response
                    };
                    if response.clicked() {
                        click_item = Some(item.id);
                    }
                    ui.add_space(2.0);
                }
            });

        if let Some(id) = click_item {
            self.select_item(id);
        }

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    !self.busy,
                    egui::Button::new("Thêm ảnh").fill(ACCENT).rounding(8.0),
                )
                .clicked()
            {
                self.add_files_dialog();
            }
            if ui
                .add_enabled(
                    !self.busy && self.selected.is_some(),
                    egui::Button::new("Xoá ảnh").rounding(8.0),
                )
                .clicked()
            {
                self.remove_selected();
            }
        });
        let has_pending = self.items.iter().any(|item| item.result.is_none());
        let label = if has_pending {
            "Tách nền tất cả"
        } else {
            "Xử lý lại tất cả"
        };
        if ui
            .add_enabled(
                !self.busy && !self.items.is_empty(),
                egui::Button::new(RichText::new(label).strong()).rounding(8.0),
            )
            .clicked()
        {
            self.process_all();
        }
        if ui
            .add_enabled(
                !self.busy && self.selected.is_some(),
                egui::Button::new("Xử lý lại ảnh đang chọn").rounding(8.0),
            )
            .clicked()
        {
            self.process_selected();
        }
    }

    fn draw_controls(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("controls-scroll")
            .auto_shrink([false, false])
            .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
            .show(ui, |ui| {
                ui.add_space(8.0);
                section_title(ui, "MÔ HÌNH AI");
                let selected_name = self
                    .selected_model()
                    .map(|model| model.manifest.name.clone())
                    .unwrap_or_else(|| "—".to_string());
                let mut new_model = None;
                egui::ComboBox::from_id_salt("model-combo")
                    .width(ui.available_width())
                    .selected_text(selected_name)
                    .show_ui(ui, |ui| {
                        for (index, model) in self.models.iter().enumerate() {
                            if ui
                                .selectable_label(self.selected_model == index, &model.manifest.name)
                                .clicked()
                            {
                                new_model = Some(index);
                            }
                        }
                    });
                if let Some(index) = new_model {
                    self.selected_model = index;
                    if let Some(model) = self.selected_model() {
                        self.settings.model_id = model.manifest.id.clone();
                        self.settings_dirty = true;
                    }
                }

                if let Some(model) = self.selected_model().cloned() {
                    ui.label(
                        RichText::new(&model.manifest.description)
                            .size(11.0)
                            .color(TEXT_DIM),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "{} · {} · đầu vào {} px",
                            model.size_label(),
                            model.source_label(),
                            model.manifest.input_width
                        ))
                        .size(10.0)
                        .color(TEXT_MUTED),
                    );
                    if let Some(license) = model.manifest.license.as_ref() {
                        ui.label(RichText::new(license).size(10.0).color(TEXT_MUTED));
                    }

                    if !model.is_downloaded() {
                        if ui
                            .add_enabled(
                                !self.busy && model.manifest.download_url.is_some(),
                                egui::Button::new("Tải xuống").rounding(8.0),
                            )
                            .clicked()
                        {
                            self.start_download(model.clone());
                        }
                    } else if ui
                        .add_enabled(!self.busy, egui::Button::new("Xoá tệp mô hình").small())
                        .clicked()
                    {
                        self.delete_model();
                    }
                    if let Some(download) = self.download.as_ref() {
                        if download.model_id == model.manifest.id {
                            ui.add(egui::ProgressBar::new(download.fraction).desired_width(ui.available_width()));
                            ui.label(RichText::new(&download.detail).size(10.0).color(TEXT_MUTED));
                        }
                    }
                }

                if ui
                    .add_enabled(!self.busy, egui::Button::new("Nhập mô hình ONNX").small())
                    .clicked()
                {
                    self.import_onnx_dialog();
                }

                ui.add_space(6.0);
                section_title(ui, "THIẾT BỊ XỬ LÝ");
                ui.label(RichText::new("CPU · ONNX Runtime (ổn định trên mọi máy)").size(11.0).color(TEXT_DIM));

                ui.add_space(10.0);
                ui.separator();
                section_title(ui, "SỬA THỦ CÔNG");
                let can_edit = !self.busy && self.selected_item().map(|item| item.result.is_some()).unwrap_or(false);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add(
                            egui::Button::new("Zoom")
                                .selected(self.tool == Tool::Zoom)
                                .rounding(8.0),
                        )
                        .clicked()
                    {
                        self.activate_tool(Tool::Zoom);
                    }
                    let select = ui.add_enabled(
                        can_edit,
                        egui::Button::new("Chọn object")
                            .selected(self.tool == Tool::Select)
                            .rounding(8.0),
                    );
                    if select.clicked() {
                        if self.tool == Tool::Select {
                            self.activate_tool(Tool::Zoom);
                        } else {
                            self.activate_tool(Tool::Select);
                        }
                    }
                    let erase = ui.add_enabled(
                        can_edit,
                        egui::Button::new("Xóa nền")
                            .selected(self.tool == Tool::Erase)
                            .rounding(8.0),
                    );
                    if erase.clicked() {
                        if self.tool == Tool::Erase {
                            self.activate_tool(Tool::Zoom);
                        } else {
                            self.activate_tool(Tool::Erase);
                        }
                    }
                    let restore = ui.add_enabled(
                        can_edit,
                        egui::Button::new("Khôi phục gốc")
                            .selected(self.tool == Tool::Restore)
                            .rounding(8.0),
                    );
                    if restore.clicked() {
                        if self.tool == Tool::Restore {
                            self.activate_tool(Tool::Zoom);
                        } else {
                            self.activate_tool(Tool::Restore);
                        }
                    }
                });

                let (has_selection, selection_area) = self
                    .edit
                    .as_ref()
                    .map(|session| (session.has_selection(), session.selection_area_fraction()))
                    .unwrap_or((false, 0.0));
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(can_edit && self.edit.is_some(), egui::Button::new("Chọn tất cả").small())
                        .clicked()
                    {
                        self.select_all_subject(ui.ctx());
                    }
                    if ui
                        .add_enabled(has_selection, egui::Button::new("Bỏ chọn").small())
                        .clicked()
                    {
                        self.clear_selection();
                    }
                    if ui
                        .add_enabled(has_selection, egui::Button::new("Đảo vùng chọn").small())
                        .clicked()
                    {
                        self.invert_selection(ui.ctx());
                    }
                });
                if has_selection {
                    ui.label(
                        RichText::new(format!(
                            "Vùng chọn: {:.0}% ảnh · cọ chỉ tác dụng trong vùng chọn.",
                            selection_area * 100.0
                        ))
                        .size(10.5)
                        .color(ACCENT),
                    );
                } else {
                    ui.label(
                        RichText::new("Chưa có vùng chọn — cọ tác dụng trên toàn ảnh.")
                            .size(10.5)
                            .color(TEXT_MUTED),
                    );
                }

                let hint = if !can_edit {
                    "Hãy tách nền ảnh trước khi sửa bằng cọ."
                } else {
                    match self.tool {
                        Tool::Zoom => "Click trái: zoom vào · Ctrl+click: thu nhỏ · Giữ Space + kéo: di chuyển vùng xem.",
                        Tool::Select => "Bấm vào object để tạo vùng chọn. Shift+click để cộng thêm vùng. Sau đó dùng Xóa nền/Khôi phục.",
                        Tool::Erase if has_selection => "Kéo chuột để xóa — chỉ trong vùng chọn. Ctrl+Z để hoàn tác.",
                        Tool::Restore if has_selection => "Kéo chuột để khôi phục — chỉ trong vùng chọn. Ctrl+Z để hoàn tác.",
                        Tool::Erase => "Kéo chuột để xóa vùng nền còn sót. Ctrl+Z để hoàn tác.",
                        Tool::Restore => "Kéo chuột để khôi phục lại ảnh gốc. Ctrl+Z để hoàn tác.",
                    }
                };
                ui.label(RichText::new(hint).size(10.5).color(TEXT_MUTED));

                let texture_ready = self.edit.is_some();
                let response = ui.add_enabled(
                    can_edit,
                    egui::Slider::new(&mut self.settings.brush_size, 5.0..=400.0)
                        .text("Kích thước cọ (px)"),
                );
                self.settings_dirty |= response.changed();
                let response = ui.add_enabled(
                    can_edit,
                    egui::Slider::new(&mut self.settings.brush_hardness, 0.0..=1.0)
                        .text("Độ cứng cọ"),
                );
                self.settings_dirty |= response.changed();
                ui.horizontal(|ui| {
                    let can_undo = texture_ready && self.edit.as_ref().map(|e| e.can_undo()).unwrap_or(false);
                    let can_redo = texture_ready && self.edit.as_ref().map(|e| e.can_redo()).unwrap_or(false);
                    if ui
                        .add_enabled(can_undo, egui::Button::new("Hoàn tác").small())
                        .clicked()
                    {
                        self.undo_edit();
                        self.update_edit_texture(ui.ctx());
                    }
                    if ui
                        .add_enabled(can_redo, egui::Button::new("Làm lại").small())
                        .clicked()
                    {
                        self.redo_edit();
                        self.update_edit_texture(ui.ctx());
                    }
                });

                ui.add_space(8.0);
                ui.separator();
                section_title(ui, "ĐƯỜNG BO NGOÀI");
                if ui
                    .checkbox(
                        &mut self.settings.outline_enabled,
                        "Tạo đường bo quanh chủ thể",
                    )
                    .changed()
                {
                    self.settings_dirty = true;
                    self.outline_dirty = true;
                }
                let outline_response = ui.add_enabled(
                    self.settings.outline_enabled,
                    egui::Slider::new(&mut self.settings.outline_distance, 0.0..=150.0)
                        .text("Khoảng cách (px)"),
                );
                if outline_response.changed() {
                    self.settings_dirty = true;
                    self.outline_dirty = true;
                }
                let outline_response = ui.add_enabled(
                    self.settings.outline_enabled,
                    egui::Slider::new(&mut self.settings.outline_width, 1.0..=60.0)
                        .text("Độ dày đường bo (px)"),
                );
                if outline_response.changed() {
                    self.settings_dirty = true;
                    self.outline_dirty = true;
                }
                if self.settings.outline_enabled {
                    ui.horizontal(|ui| {
                        for hex in ["#FFFFFFFF", "#FF0B0F14", "#FF2DD4BF", "#FFF59E0B"] {
                            let color = settings::parse_color_hex(hex)
                                .map(|c| Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3]))
                                .unwrap_or(Color32::WHITE);
                            let (rect, response) =
                                ui.allocate_exact_size(Vec2::splat(22.0), Sense::click());
                            ui.painter().rect_filled(rect, 5.0, color);
                            ui.painter()
                                .rect_stroke(rect, 5.0, Stroke::new(1.0_f32, BORDER));
                            if response.clicked() {
                                self.settings.outline_color = hex.to_string();
                                self.settings_dirty = true;
                                self.outline_dirty = true;
                            }
                        }
                    });
                    let response = ui.text_edit_singleline(&mut self.settings.outline_color);
                    if response.changed() {
                        self.settings_dirty = true;
                        self.outline_dirty = true;
                    }
                    ui.label(
                        RichText::new("Đường bo nằm ngoài object; khoảng cách là ô trống giữa object và đường bo.")
                            .size(10.0)
                            .color(TEXT_MUTED),
                    );
                }

                ui.add_space(8.0);
                ui.separator();
                section_title(ui, "TINH CHỈNH VIỀN");
                let response = ui.add(egui::Slider::new(&mut self.settings.threshold, 0.0..=0.5).text("Ngưỡng alpha"));
                self.settings_dirty |= response.changed();
                let response = ui.add(egui::Slider::new(&mut self.settings.feather_radius, 0.0..=8.0).text("Làm mềm viền"));
                self.settings_dirty |= response.changed();
                let response = ui.add(egui::Slider::new(&mut self.settings.shrink_pixels, -4..=4).text("Co / giãn vùng chọn"));
                self.settings_dirty |= response.changed();
                if ui.checkbox(&mut self.settings.refine_edges, "Tinh chỉnh viền theo ảnh gốc").changed() {
                    self.settings_dirty = true;
                }
                let response = ui.add_enabled(
                    self.settings.refine_edges,
                    egui::Slider::new(&mut self.settings.refine_strength, 0.0..=1.0).text("Độ mạnh tinh chỉnh"),
                );
                self.settings_dirty |= response.changed();

                ui.add_space(8.0);
                ui.separator();
                section_title(ui, "NỀN KHI XUẤT");
                let mut background = self.settings.background_mode;
                egui::ComboBox::from_id_salt("background-combo")
                    .width(ui.available_width())
                    .selected_text(background_label(background))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut background, BackgroundMode::Transparent, "Trong suốt");
                        ui.selectable_value(&mut background, BackgroundMode::Color, "Một màu");
                        ui.selectable_value(&mut background, BackgroundMode::Image, "Ảnh nền");
                    });
                if background != self.settings.background_mode {
                    self.settings.background_mode = background;
                    self.settings_dirty = true;
                }

                if self.settings.background_mode == BackgroundMode::Color {
                    ui.horizontal(|ui| {
                        for hex in ["#FFFFFFFF", "#FF0B0F14", "#FFF1F5F9", "#FFDCFCE7", "#FFFEF3C7", "#FF00FF00"] {
                            let color = settings::parse_color_hex(hex)
                                .map(|c| Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3]))
                                .unwrap_or(Color32::WHITE);
                            let (rect, response) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::click());
                            ui.painter().rect_filled(rect, 6.0, color);
                            ui.painter().rect_stroke(rect, 6.0, Stroke::new(1.0_f32, BORDER));
                            if response.clicked() {
                                self.settings.background_color = hex.to_string();
                                self.settings_dirty = true;
                            }
                        }
                    });
                    let response = ui.text_edit_singleline(&mut self.settings.background_color);
                    self.settings_dirty |= response.changed();
                } else if self.settings.background_mode == BackgroundMode::Image {
                    if ui.button("Chọn ảnh nền…").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Ảnh", &["jpg", "jpeg", "png", "webp", "bmp"])
                            .pick_file()
                        {
                            self.settings.background_image = Some(path);
                            self.settings_dirty = true;
                        }
                    }
                    if let Some(path) = self.settings.background_image.as_ref() {
                        ui.label(
                            RichText::new(path.file_name().and_then(|n| n.to_str()).unwrap_or(""))
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                    }
                }

                ui.add_space(8.0);
                ui.separator();
                section_title(ui, "XUẤT ẢNH");
                let mut format = self.settings.export_format;
                egui::ComboBox::from_id_salt("format-combo")
                    .width(ui.available_width())
                    .selected_text(match format {
                        ExportFormat::Png => "PNG · nền trong suốt",
                        ExportFormat::Jpeg => "JPG · nền liền",
                        ExportFormat::Psd => "PSD · layer trong suốt",
                        ExportFormat::Pdf => "PDF · 1 trang A4",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut format, ExportFormat::Png, "PNG · nền trong suốt");
                        ui.selectable_value(&mut format, ExportFormat::Jpeg, "JPG · nền liền");
                        ui.selectable_value(&mut format, ExportFormat::Psd, "PSD · layer trong suốt");
                        ui.selectable_value(&mut format, ExportFormat::Pdf, "PDF · 1 trang A4");
                    });
                if format != self.settings.export_format {
                    self.settings.export_format = format;
                    self.settings_dirty = true;
                }
                if self.settings.export_format == ExportFormat::Jpeg {
                    let response = ui.add(egui::Slider::new(&mut self.settings.jpeg_quality, 40..=100).text("Chất lượng JPG"));
                    self.settings_dirty |= response.changed();
                }
                let format_hint = match self.settings.export_format {
                    ExportFormat::Png => "PNG giữ nền trong suốt khi tắt đường bo.",
                    ExportFormat::Jpeg => "JPG luôn làm phẳng nền ra màu trắng.",
                    ExportFormat::Psd => "PSD một layer RGBA, mở lại bằng Photoshop và còn vùng trong suốt.",
                    ExportFormat::Pdf => "PDF một trang A4, ảnh canh giữa; nền trong suốt được giữ bằng alpha mask.",
                };
                ui.label(RichText::new(format_hint).size(10.0).color(TEXT_MUTED));

                ui.horizontal(|ui| {
                    ui.label("Hậu tố");
                    let response = ui.text_edit_singleline(&mut self.settings.output_suffix);
                    self.settings_dirty |= response.changed();
                });
                ui.horizontal(|ui| {
                    if ui.button("Thư mục xuất…").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_directory(&self.settings.export_folder)
                            .pick_folder()
                        {
                            self.settings.export_folder = path;
                            self.settings_dirty = true;
                        }
                    }
                    if ui.small_button("Mở").clicked() {
                        Self::open_folder(&self.settings.export_folder);
                    }
                });
                ui.label(
                    RichText::new(self.settings.export_folder.to_string_lossy())
                        .size(10.0)
                        .color(TEXT_MUTED),
                );

                if ui
                    .add_enabled(
                        !self.busy && self.items.iter().any(|item| item.result.is_some()),
                        egui::Button::new(RichText::new("Xuất tất cả ảnh").strong())
                            .fill(ACCENT)
                            .rounding(8.0),
                    )
                    .clicked()
                {
                    self.export_all();
                }
                if ui
                    .add_enabled(
                        !self.busy && self.selected_item().map(|item| item.result.is_some()).unwrap_or(false),
                        egui::Button::new("Lưu ảnh đang chọn").rounding(8.0),
                    )
                    .clicked()
                {
                    self.export_selected();
                }

                ui.add_space(8.0);
                ui.separator();
                section_title(ui, "BANNER QUẢNG CÁO");
                let mut reload_banner = false;
                if ui
                    .checkbox(&mut self.settings.banner_enabled, "Hiện banner trên trang chủ")
                    .changed()
                {
                    self.settings_dirty = true;
                    reload_banner = true;
                    if !self.settings.banner_enabled {
                        self.banner = None;
                        self.banner_rx = None;
                    }
                }
                if self.settings.banner_enabled {
                    ui.label(
                        RichText::new("Nguồn JSON (URL hoặc đường dẫn; để trống = banner.json cạnh exe)")
                            .size(10.0)
                            .color(TEXT_MUTED),
                    );
                    let response = ui.add(
                        egui::TextEdit::singleline(&mut self.settings.banner_json_url)
                            .hint_text("https://data.vtools.vn/ads/banner.json")
                            .desired_width(f32::INFINITY),
                    );
                    if response.changed() {
                        self.settings_dirty = true;
                    }
                    if ui.button("Tải lại banner").clicked() {
                        reload_banner = true;
                    }
                    if self.banner_closed && self.banner.is_some() && ui.button("Hiện lại banner").clicked() {
                        self.banner_closed = false;
                    }
                    let (state, color) = if let Some(error) = self.banner_error.as_ref() {
                        (
                            format!("Lỗi banner: {}", truncate(error, 110)),
                            DANGER,
                        )
                    } else if self.banner_rx.is_some() {
                        ("Đang tải banner…".to_string(), TEXT_MUTED)
                    } else if self.banner.is_some() {
                        ("Banner đang hiển thị.".to_string(), TEXT_MUTED)
                    } else {
                        ("Chưa tìm thấy banner.".to_string(), TEXT_MUTED)
                    };
                    ui.label(RichText::new(state).size(10.0).color(color));
                    let source = banner::resolve_source(&self.settings.banner_json_url)
                        .map(|source| source.label())
                        .unwrap_or_else(|| "Không có nguồn JSON".to_string());
                    ui.label(
                        RichText::new(truncate(&source, 70))
                            .size(9.5)
                            .color(TEXT_MUTED),
                    )
                    .on_hover_text(source);
                }
                if reload_banner {
                    self.reload_banner(ui.ctx());
                }
            });
    }

    fn draw_preview(&mut self, ui: &mut egui::Ui) {
        self.draw_banner(ui);
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let mut mode = self.view_mode;
            if ui.selectable_label(mode == ViewMode::Result, "Kết quả").clicked() {
                mode = ViewMode::Result;
            }
            if ui.selectable_label(mode == ViewMode::Compare, "So sánh").clicked() {
                mode = ViewMode::Compare;
            }
            if ui.selectable_label(mode == ViewMode::Original, "Ảnh gốc").clicked() {
                mode = ViewMode::Original;
            }
            if mode != self.view_mode {
                if mode != ViewMode::Result {
                    self.close_edit();
                }
                self.view_mode = mode;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(
                        !self.busy && self.selected_item().map(|item| item.result.is_some()).unwrap_or(false),
                        egui::Button::new(RichText::new("Lưu ảnh").strong().color(Color32::from_rgb(4, 32, 29)))
                            .fill(ACCENT)
                            .rounding(8.0),
                    )
                    .clicked()
                {
                    self.export_selected();
                }
                ui.separator();
                if ui
                    .add_enabled(self.zoom > 1.0001, egui::Button::new("Vừa khung").small())
                    .on_hover_text("Đưa ảnh về vừa khung xem (zoom 100%)")
                    .clicked()
                {
                    self.reset_view();
                }
                if ui
                    .add_enabled(self.zoom < 15.999, egui::Button::new("+").small())
                    .on_hover_text("Zoom vào quanh tâm")
                    .clicked()
                {
                    self.zoom_by(1.4);
                }
                ui.label(
                    RichText::new(format!("{:.0}%", self.zoom * 100.0))
                        .size(11.0)
                        .color(TEXT_DIM),
                );
                if ui
                    .add_enabled(self.zoom > 1.0001, egui::Button::new("−").small())
                    .on_hover_text("Thu nhỏ quanh tâm")
                    .clicked()
                {
                    self.zoom_by(1.0 / 1.4);
                }
            });
        });
        if self.view_mode == ViewMode::Compare {
            ui.horizontal(|ui| {
                ui.label(RichText::new("So sánh").size(10.5).color(TEXT_MUTED));
                ui.add(egui::Slider::new(&mut self.compare_ratio, 0.05..=0.95).show_value(false));
            });
        }

        ui.add_space(4.0);
        let available = ui.available_size();
        let (rect, _response) = ui.allocate_exact_size(available, Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 12.0, Color32::from_rgb(10, 15, 21));
        painter.rect_stroke(rect, 12.0, Stroke::new(1.0_f32, BORDER));

        let Some(preview) = self.selected_preview() else {
            if self.items.is_empty() {
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Kéo thả ảnh vào cửa sổ\nhoặc bấm “Thêm ảnh”",
                    egui::FontId::proportional(18.0),
                    TEXT_DIM,
                );
            } else {
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Chọn một ảnh trong thư viện",
                    egui::FontId::proportional(15.0),
                    TEXT_DIM,
                );
            }
            return;
        };

        let dims = if preview.width > 0 && preview.height > 0 {
            (preview.width as f32, preview.height as f32)
        } else if let Some(original) = preview.original.as_ref() {
            (original.size()[0] as f32, original.size()[1] as f32)
        } else {
            (1.0_f32, 1.0_f32)
        };
        let base_fit = fit_size(
            Vec2::new(dims.0, dims.1),
            rect.shrink2(Vec2::new(16.0, 12.0)).size(),
        );
        let base_center = rect.center();

        let space_down = ui.ctx().input(|i| i.key_down(egui::Key::Space))
            && !ui.ctx().wants_keyboard_input();
        let primary_down = ui.ctx().input(|i| i.pointer.primary_down());
        let hover_pos = ui.ctx().input(|i| i.pointer.hover_pos());

        // Space + kéo chuột: di chuyển vùng xem (chỉ khi đã zoom).
        if space_down && primary_down && self.zoom > 1.0001 {
            if !self.pan_active {
                if let Some(pointer) = hover_pos {
                    if rect.contains(pointer) {
                        self.pan_active = true;
                        self.pan_start_pointer = Some(pointer);
                        self.pan_start_offset = self.pan;
                    }
                }
            }
            if self.pan_active {
                if let (Some(pointer), Some(start)) = (hover_pos, self.pan_start_pointer) {
                    self.pan = self.pan_start_offset + (pointer - start);
                }
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            }
        } else {
            self.pan_active = false;
            self.pan_start_pointer = None;
        }

        // Click trái: zoom vào quanh điểm bấm; Ctrl+click: thu nhỏ dần.
        if !primary_down {
            self.zoom_click_latched = false;
        }
        if !space_down && self.tool == Tool::Zoom && primary_down && !self.zoom_click_latched {
            if let Some(pointer) = hover_pos {
                if rect.contains(pointer) {
                    self.zoom_click_latched = true;
                    let ctrl = ui.ctx().input(|i| i.modifiers.ctrl);
                    let factor = if ctrl { 1.0 / 1.4 } else { 1.4 };
                    self.zoom_at(pointer, base_center, factor);
                    self.status = if ctrl {
                        format!("Thu nhỏ: {:.0}%.", self.zoom * 100.0)
                    } else if self.zoom > 1.0001 {
                        format!("Zoom: {:.0}%. Giữ Space + kéo để di chuyển.", self.zoom * 100.0)
                    } else {
                        "Đã về vừa khung (100%).".to_string()
                    };
                }
            }
        }

        self.zoom = self.zoom.clamp(1.0, 16.0);
        if self.zoom <= 1.0001 {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        }
        self.clamp_pan(base_fit);

        let image_rect = Rect::from_center_size(base_center + self.pan, base_fit * self.zoom);

        if let Some(pointer) = hover_pos {
            if rect.contains(pointer) && !space_down && self.tool == Tool::Zoom {
                let ctrl = ui.ctx().input(|i| i.modifiers.ctrl);
                ui.ctx().set_cursor_icon(if ctrl {
                    egui::CursorIcon::ZoomOut
                } else {
                    egui::CursorIcon::ZoomIn
                });
            }
        }

        if image_rect.width() > 2.0 {
            draw_checkerboard(&painter, image_rect);
            let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));

            match self.view_mode {
                ViewMode::Result => {
                    if let Some(result) = preview.result.as_ref() {
                        painter.image(result.id(), image_rect, uv, Color32::WHITE);
                    } else if let Some(original) = preview.original.as_ref() {
                        painter.image(original.id(), image_rect, uv, Color32::WHITE);
                    }
                }
                ViewMode::Original => {
                    if let Some(original) = preview.original.as_ref() {
                        painter.image(original.id(), image_rect, uv, Color32::WHITE);
                    } else if let Some(result) = preview.result.as_ref() {
                        painter.image(result.id(), image_rect, uv, Color32::WHITE);
                    }
                }
                ViewMode::Compare => {
                    if let (Some(result), Some(original)) =
                        (preview.result.as_ref(), preview.original.as_ref())
                    {
                        let x = image_rect.left() + image_rect.width() * self.compare_ratio;
                        let left = Rect::from_min_max(image_rect.min, egui::pos2(x, image_rect.max.y));
                        let right = Rect::from_min_max(egui::pos2(x, image_rect.min.y), image_rect.max);
                        painter.with_clip_rect(left).image(result.id(), image_rect, uv, Color32::WHITE);
                        painter.with_clip_rect(right).image(original.id(), image_rect, uv, Color32::WHITE);
                        painter.line_segment(
                            [egui::pos2(x, image_rect.top()), egui::pos2(x, image_rect.bottom())],
                            Stroke::new(1.5_f32, Color32::from_rgb(235, 248, 246)),
                        );
                        painter.circle_filled(egui::pos2(x, image_rect.center().y), 13.0, Color32::from_rgb(10, 18, 28));
                        painter.circle_stroke(
                            egui::pos2(x, image_rect.center().y),
                            13.0,
                            Stroke::new(1.0_f32, Color32::WHITE),
                        );
                    } else if let Some(result) = preview.result.as_ref() {
                        painter.image(result.id(), image_rect, uv, Color32::WHITE);
                    }
                }
            }

            painter.rect_stroke(image_rect, 0.0, Stroke::new(1.0_f32, Color32::from_rgb(40, 55, 72)));

            if self.view_mode == ViewMode::Result {
                if let Some(selection) = self.selection_texture.as_ref() {
                    painter.image(selection.id(), image_rect, uv, Color32::WHITE);
                }
            }
        }

        if preview.status == ItemStatus::Processing {
            painter.text(
                image_rect.right_top() + Vec2::new(-150.0, 14.0),
                egui::Align2::LEFT_TOP,
                "Đang tách nền…",
                egui::FontId::proportional(11.0),
                TEXT_DIM,
            );
        }

        if !self.busy
            && self.tool != Tool::Zoom
            && !space_down
            && self.edit.is_some()
            && self.view_mode == ViewMode::Result
        {
            let primary_down = ui.ctx().input(|i| i.pointer.primary_down());
            if !primary_down {
                self.selection_click_latched = false;
                if self.painting {
                    self.end_edit_stroke();
                    self.update_edit_texture(ui.ctx());
                }
            }

            if let Some(pointer) = ui.ctx().input(|i| i.pointer.hover_pos()) {
                let inside = image_rect.contains(pointer);
                if inside {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                }

                if self.tool == Tool::Select {
                    if primary_down
                        && inside
                        && !self.selection_click_latched
                    {
                        let add = ui.ctx().input(|i| i.modifiers.shift);
                        let full_x =
                            ((pointer.x - image_rect.left()) / image_rect.width() * dims.0) as f64;
                        let full_y =
                            ((pointer.y - image_rect.top()) / image_rect.height() * dims.1) as f64;
                        self.selection_click_latched = true;
                        self.select_object(full_x, full_y, add, ui.ctx());
                    }
                } else if inside {
                    let scale = image_rect.width() / dims.0.max(1.0);
                    let radius = (self.settings.brush_size * scale).max(3.0);
                    let color = if self.tool == Tool::Erase {
                        Color32::from_rgb(248, 113, 113)
                    } else {
                        Color32::from_rgb(52, 211, 153)
                    };
                    painter.circle_filled(
                        pointer,
                        radius,
                        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 24),
                    );
                    painter.circle_stroke(pointer, radius, Stroke::new(1.5_f32, color));
                    let inner = radius * self.settings.brush_hardness;
                    if inner > 2.0 && inner < radius - 1.0 {
                        painter.circle_stroke(
                            pointer,
                            inner,
                            Stroke::new(
                                1.0_f32,
                                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 110),
                            ),
                        );
                    }

                    if primary_down {
                        let full_x =
                            ((pointer.x - image_rect.left()) / image_rect.width() * dims.0) as f64;
                        let full_y =
                            ((pointer.y - image_rect.top()) / image_rect.height() * dims.1) as f64;
                        if self.painting {
                            self.continue_edit_stroke(full_x, full_y);
                        } else {
                            self.begin_edit_stroke(full_x, full_y);
                        }
                        if self.last_texture_update.elapsed() > Duration::from_millis(70) {
                            self.update_edit_texture(ui.ctx());
                            self.last_texture_update = Instant::now();
                        }
                    }
                }
            }
        }

        let status_line = self
            .selected_item()
            .map(|item| {
                let mut parts = Vec::new();
                if item.width > 0 {
                    parts.push(format!("{} × {}", item.width, item.height));
                }
                if item.file_size > 0 {
                    parts.push(format_size(item.file_size));
                }
                if let Some(result) = item.result.as_ref() {
                    parts.push(format!("chủ thể {:.0}%", result.coverage * 100.0));
                    parts.push(format!("{:.1}s", result.elapsed_ms as f32 / 1000.0));
                    parts.push(result.provider.clone());
                }
                parts.join("  ·  ")
            })
            .unwrap_or_default();
        painter.text(
            egui::pos2(rect.left() + 16.0, rect.bottom() - 14.0),
            egui::Align2::LEFT_BOTTOM,
            status_line,
            egui::FontId::proportional(11.0),
            TEXT_MUTED,
        );

        if !self.busy && self.tool == Tool::Zoom && preview.result.is_none() && !self.items.is_empty() {
            painter.text(
                egui::pos2(rect.center().x, rect.bottom() - 54.0),
                egui::Align2::CENTER_CENTER,
                "Bấm “Tách nền tất cả” để xử lý ảnh đang chọn.",
                egui::FontId::proportional(11.5),
                TEXT_DIM,
            );
        }
    }
}

impl eframe::App for TachNenApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_messages(ctx);
        self.handle_banner_messages(ctx);
        self.save_edit_if_due();

        if self.busy || self.painting || self.banner_rx.is_some() {
            ctx.request_repaint_after(Duration::from_millis(80));
        }

        let dropped: Vec<PathBuf> = ctx.input(|input| {
            input
                .raw
                .dropped_files
                .iter()
                .filter_map(|file| file.path.clone())
                .collect()
        });
        if !dropped.is_empty() {
            if self.mode == AppMode::Enhance {
                if let Some(first) = dropped.into_iter().next() {
                    self.set_enhance_source(first, ctx);
                }
            } else {
                self.add_paths(dropped);
            }
        }

        if !ctx.wants_keyboard_input() && self.edit.is_some() {
            let undo = ctx.input(|input| {
                input.modifiers.ctrl
                    && !input.modifiers.shift
                    && input.key_pressed(egui::Key::Z)
            });
            let redo = ctx.input(|input| {
                (input.modifiers.ctrl && input.modifiers.shift && input.key_pressed(egui::Key::Z))
                    || (input.modifiers.ctrl && input.key_pressed(egui::Key::Y))
            });
            if undo {
                self.undo_edit();
                self.update_edit_texture(ctx);
            } else if redo {
                self.redo_edit();
                self.update_edit_texture(ctx);
            }
        }

        self.draw_ui(ctx);

        if self.outline_dirty {
            self.outline_dirty = false;
            self.refresh_selected_outline(ctx);
        }

        if !ctx.input(|input| input.raw.hovered_files.is_empty()) {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("drag-overlay"),
            ));
            let screen = ctx.screen_rect();
            painter.rect_filled(screen, 0.0, Color32::from_rgba_unmultiplied(7, 16, 25, 220));
            painter.text(
                screen.center(),
                egui::Align2::CENTER_CENTER,
                if self.mode == AppMode::Enhance {
                    "Thả ảnh để tăng chất lượng"
                } else {
                    "Thả ảnh để thêm vào thư viện"
                },
                egui::FontId::proportional(24.0),
                ACCENT,
            );
        }

        if let Some(import) = self.import.as_mut() {
            let mut close = false;
            let mut finish = false;
            egui::Window::new("Nhập mô hình ONNX")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(RichText::new("Nhập mô hình AI tự huấn luyện").size(18.0).strong());
                    ui.label(
                        RichText::new("Chọn tệp .onnx và cách chuẩn hoá dữ liệu vào.")
                            .size(11.0)
                            .color(TEXT_DIM),
                    );
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(import.source.to_string_lossy())
                            .size(10.0)
                            .color(TEXT_MUTED),
                    );
                    ui.horizontal(|ui| {
                        ui.label("Tên hiển thị");
                        ui.text_edit_singleline(&mut import.name);
                    });
                    ui.horizontal(|ui| {
                        ui.label("Mã mô hình");
                        ui.text_edit_singleline(&mut import.id);
                    });
                    ui.horizontal(|ui| {
                        ui.label("Đầu vào");
                        ui.add(egui::DragValue::new(&mut import.input_width).range(64..=4096));
                        ui.label("×");
                        ui.add(egui::DragValue::new(&mut import.input_height).range(64..=4096));
                        ui.label("px");
                    });
                    egui::ComboBox::from_id_salt("import-task")
                        .selected_text(match import.task_index {
                            1 => "Tăng chất lượng (siêu phân giải)",
                            _ => "Tách nền (segmentation)",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut import.task_index,
                                0,
                                "Tách nền (segmentation)",
                            );
                            ui.selectable_value(
                                &mut import.task_index,
                                1,
                                "Tăng chất lượng (siêu phân giải)",
                            );
                        });
                    egui::ComboBox::from_id_salt("import-norm")
                        .selected_text(match import.norm_index {
                            0 => "ImageNet",
                            1 => "Trừ 0.5",
                            2 => "0..1",
                            _ => "[-1, 1]",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut import.norm_index, 0, "ImageNet (0.485/0.456/0.406)");
                            ui.selectable_value(&mut import.norm_index, 1, "Nửa khoảng (trừ 0.5)");
                            ui.selectable_value(&mut import.norm_index, 2, "0..1");
                            ui.selectable_value(&mut import.norm_index, 3, "[-1, 1]");
                        });
                    egui::ComboBox::from_id_salt("import-post")
                        .selected_text(match import.post_index {
                            0 => "Min-max",
                            1 => "Sigmoid",
                            2 => "Sigmoid + min-max",
                            _ => "Đã chuẩn hoá 0..1",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut import.post_index, 0, "Min-max (U2-Net, IS-Net)");
                            ui.selectable_value(&mut import.post_index, 1, "Sigmoid (logits)");
                            ui.selectable_value(&mut import.post_index, 2, "Sigmoid + min-max (BiRefNet)");
                            ui.selectable_value(&mut import.post_index, 3, "Đã chuẩn hoá 0..1");
                        });
                    ui.horizontal(|ui| {
                        ui.label("Tên output");
                        ui.text_edit_singleline(&mut import.output_name);
                    });
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button("Huỷ").clicked() {
                            close = true;
                        }
                        if ui.button("Nhập mô hình").clicked() {
                            finish = true;
                        }
                    });
                });
            if close {
                self.import = None;
            }
            if finish {
                self.finish_import();
            }
        }

        if let Some(error) = self.error_message.clone() {
            let mut close = false;
            let mut install_runtime = false;
            let can_install_runtime = Self::vc_redist_path().is_some()
                && (error.contains("Windows error 126")
                    || error.contains("Windows error 1114")
                    || error.contains("không tìm thấy DLL phụ thuộc"));
            egui::Window::new("Có lỗi xảy ra")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(RichText::new(error).color(DANGER));
                    ui.horizontal(|ui| {
                        if can_install_runtime
                            && ui
                                .button(RichText::new("Cài VC++ Runtime").strong())
                                .clicked()
                        {
                            install_runtime = true;
                        }
                        if ui.button("Đóng").clicked() {
                            close = true;
                        }
                    });
                });
            if install_runtime {
                self.install_vc_runtime();
            }
            if close {
                self.error_message = None;
            }
        }

        self.save_settings_if_due();
    }
}

impl Drop for TachNenApp {
    fn drop(&mut self) {
        self.flush_edit();
        self.settings.save();
        let _ = std::fs::remove_dir_all(&self.cache_dir);
    }
}

fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    for path in [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
    ] {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("app-font".to_owned(), FontData::from_owned(bytes));
            for family in [FontFamily::Proportional, FontFamily::Monospace] {
                fonts
                    .families
                    .entry(family)
                    .or_default()
                    .insert(0, "app-font".to_owned());
            }
            break;
        }
    }
    ctx.set_fonts(fonts);
}

fn apply_style(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.override_text_color = Some(TEXT);
    visuals.panel_fill = BG;
    visuals.window_fill = SURFACE;
    visuals.extreme_bg_color = SURFACE_ALT;
    visuals.faint_bg_color = SURFACE_ALT;
    visuals.selection.bg_fill = ACCENT_SOFT;
    visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    visuals.widgets.noninteractive.bg_fill = SURFACE;
    visuals.widgets.noninteractive.weak_bg_fill = SURFACE;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_DIM);
    visuals.widgets.inactive.bg_fill = SURFACE_ALT;
    visuals.widgets.inactive.weak_bg_fill = SURFACE_ALT;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(29, 42, 57);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(29, 42, 57);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(51, 71, 94));
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT);
    visuals.widgets.active.bg_fill = Color32::from_rgb(34, 48, 63);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(34, 48, 63);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, TEXT);
    visuals.widgets.active.rounding = egui::Rounding::same(8.0);
    visuals.widgets.inactive.rounding = egui::Rounding::same(8.0);
    visuals.widgets.hovered.rounding = egui::Rounding::same(8.0);
    visuals.window_rounding = egui::Rounding::same(12.0);
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER);
    ctx.set_theme(egui::Theme::Dark);

    ctx.all_styles_mut(|style| {
        style.visuals = visuals.clone();
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(10.0, 5.0);
    });
}

fn card_frame(margin: f32) -> egui::Frame {
    egui::Frame::none()
        .fill(SURFACE)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .rounding(12.0)
        .inner_margin(egui::Margin::same(margin))
}

fn section_title(ui: &mut egui::Ui, text: &str) {
    ui.add_space(3.0);
    ui.label(
        RichText::new(text)
            .size(10.5)
            .strong()
            .color(TEXT_MUTED),
    );
    ui.add_space(2.0);
}

fn background_label(mode: BackgroundMode) -> &'static str {
    match mode {
        BackgroundMode::Transparent => "Trong suốt",
        BackgroundMode::Color => "Một màu",
        BackgroundMode::Image => "Ảnh nền",
    }
}

fn outlined_preview(base: &RgbaImage, full_width: u32, settings: &Settings) -> RgbaImage {
    let mut image = base.clone_image();
    let scale = if full_width > 0 {
        image.width as f32 / full_width as f32
    } else {
        1.0
    };
    outline::apply_outline(&mut image, OutlineOptions::from_settings(settings), scale);
    image
}

fn banner_cover_uv(image_size: Vec2, target_size: Vec2) -> Rect {
    let image_aspect = image_size.x / image_size.y.max(1.0);
    let target_aspect = target_size.x / target_size.y.max(1.0);
    if image_aspect > target_aspect {
        let visible = target_aspect / image_aspect;
        let left = (1.0 - visible) / 2.0;
        Rect::from_min_max(egui::pos2(left, 0.0), egui::pos2(left + visible, 1.0))
    } else {
        let visible = image_aspect / target_aspect;
        let top = (1.0 - visible) / 2.0;
        Rect::from_min_max(egui::pos2(0.0, top), egui::pos2(1.0, top + visible))
    }
}

fn fit_size(content: Vec2, available: Vec2) -> Vec2 {
    let scale = (available.x / content.x.max(1.0)).min(available.y / content.y.max(1.0));
    Vec2::new(
        (content.x * scale).max(1.0),
        (content.y * scale).max(1.0),
    )
}

fn draw_checkerboard(painter: &egui::Painter, rect: Rect) {
    painter.rect_filled(rect, 0.0, Color32::from_rgb(17, 24, 33));
    let cell = 20.0;
    let cols = (rect.width() / cell).ceil() as i32;
    let rows = (rect.height() / cell).ceil() as i32;
    for row in 0..rows {
        for col in 0..cols {
            if (row + col) % 2 == 0 {
                let min = rect.min + Vec2::new(col as f32 * cell, row as f32 * cell);
                let max = egui::pos2(
                    (min.x + cell).min(rect.max.x),
                    (min.y + cell).min(rect.max.y),
                );
                painter.rect_filled(Rect::from_min_max(min, max), 0.0, Color32::from_rgb(30, 42, 56));
            }
        }
    }
}

fn truncate(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        value.to_string()
    } else {
        let mut text: String = value.chars().take(max_chars.saturating_sub(3)).collect();
        text.push_str("...");
        text
    }
}

fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1_048_576 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / 1_048_576.0)
    }
}

fn status_color(status: ItemStatus) -> Color32 {
    match status {
        ItemStatus::Pending => Color32::from_rgb(100, 116, 139),
        ItemStatus::Processing => Color32::from_rgb(56, 189, 248),
        ItemStatus::Done => SUCCESS,
        ItemStatus::Error => DANGER,
    }
}

fn status_text(status: ItemStatus) -> &'static str {
    match status {
        ItemStatus::Pending => "Chờ xử lý",
        ItemStatus::Processing => "Đang xử lý…",
        ItemStatus::Done => "Đã tách nền",
        ItemStatus::Error => "Lỗi",
    }
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    a.to_string_lossy().eq_ignore_ascii_case(&b.to_string_lossy())
}


