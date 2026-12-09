#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod banner;
mod brush;
mod enhance;
mod imageops;
mod model;
mod outline;
mod segmentation;
mod settings;
mod worker;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([1440.0, 900.0])
        .with_min_inner_size([1024.0, 650.0])
        .with_title("RemoveBG - Tách nền ảnh");

    if let Some(icon) = icon_data() {
        viewport = viewport.with_icon(icon);
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "Tách Nền AI",
        options,
        Box::new(|cc| Ok(Box::new(app::TachNenApp::new(cc)))),
    )
}

fn icon_data() -> Option<egui::IconData> {
    let image = image::load_from_memory(include_bytes!("../assets/logo.png"))
        .ok()?
        .to_rgba8();
    let (width, height) = image.dimensions();
    Some(egui::IconData {
        rgba: image.into_raw(),
        width,
        height,
    })
}
