#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

mod app;
mod compressor;
mod formats;

use app::KroshkaApp;
use eframe::egui;

fn load_window_icon() -> Option<egui::IconData> {
    let png_bytes = include_bytes!("../assets/icon_64.png");
    let img = image::load_from_memory(png_bytes).ok()?.to_rgba8();
    let (width, height) = img.dimensions();
    Some(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    })
}

fn main() -> eframe::Result<()> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Крошка — Сжатие файлов")
        .with_inner_size([780.0, 620.0])
        .with_min_inner_size([660.0, 520.0])
        .with_drag_and_drop(true);

    if let Some(icon) = load_window_icon() {
        viewport = viewport.with_icon(icon);
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "Kroshka",
        options,
        Box::new(|cc| Ok(Box::new(KroshkaApp::new(cc)))),
    )
}
