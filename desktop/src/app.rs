use crate::compressor::{FileOutcome, QualityMode, QualityLabels, SaveMode, compress_into_folder, compress_with_progress};
use crate::formats::{
    ALL_SUPPORTED_EXTENSIONS, FileKind, FileLabels, MAX_FILES_PER_BATCH, SUPPORTED_FORMAT_GROUPS,
    detect_kind_from_path, format_bytes, plural_files_ru,
};
use kroshka::folder::{self, Mirror};
use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Frame, Layout, Margin, RichText, ScrollArea, Sense,
    Stroke, StrokeKind, Vec2,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;

// Clean Fluent-inspired light palette
const BG_CANVAS: Color32 = Color32::from_rgb(246, 248, 251);
const BG_CARD: Color32 = Color32::WHITE;
const BG_SUBTLE: Color32 = Color32::from_rgb(241, 245, 249);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(226, 232, 240);
const BORDER_STRONG: Color32 = Color32::from_rgb(203, 213, 225);

const TEXT_PRIMARY: Color32 = Color32::from_rgb(15, 23, 42);
const TEXT_SECONDARY: Color32 = Color32::from_rgb(71, 85, 105);
const TEXT_MUTED: Color32 = Color32::from_rgb(100, 116, 139);

const ACCENT: Color32 = Color32::from_rgb(37, 99, 235);
const ACCENT_HOVER: Color32 = Color32::from_rgb(29, 78, 216);
const ACCENT_SOFT: Color32 = Color32::from_rgb(239, 246, 255);
const ACCENT_BORDER: Color32 = Color32::from_rgb(147, 197, 253);

const GREEN_TEXT: Color32 = Color32::from_rgb(21, 128, 61);
const GREEN_BG: Color32 = Color32::from_rgb(240, 253, 244);
const GREEN_BORDER: Color32 = Color32::from_rgb(187, 247, 208);

const AMBER_TEXT: Color32 = Color32::from_rgb(180, 83, 9);
const AMBER_BG: Color32 = Color32::from_rgb(255, 251, 235);
const AMBER_BORDER: Color32 = Color32::from_rgb(253, 230, 138);

const RED_TEXT: Color32 = Color32::from_rgb(185, 28, 28);
const RED_BG: Color32 = Color32::from_rgb(254, 242, 242);
const RED_BORDER: Color32 = Color32::from_rgb(254, 202, 202);

const ROW_HEIGHT: f32 = 38.0;

#[derive(Debug, Clone)]
enum ItemStatus {
    Ready,
    Running(u8),
    Done(FileOutcome),
    Error(String),
    Cancelled,
}

#[derive(Debug, Clone)]
struct QueueItem {
    path: PathBuf,
    display_name: String,
    kind: FileKind,
    size_bytes: u64,
    status: ItemStatus,
    /// The added folder this file came from, if any.
    folder: Option<PathBuf>,
    /// Last drawn height, so rows outside the view can be skipped.
    row_height: f32,
}

/// Result of writing one mirrored folder.
#[derive(Debug, Default)]
struct FolderCopy {
    root: PathBuf,
    copied: usize,
    skipped: usize,
    errors: Vec<String>,
    incomplete: bool,
}

#[derive(Debug)]
enum WorkerEvent {
    Folder(FolderCopy),
    Started(usize),
    Progress(usize, u8),
    Finished(usize, Result<FileOutcome, String>),
    Cancelled(usize),
    AllDone,
}

#[derive(Debug, Clone)]
enum Notice {
    Warning(String),
    Info(String),
}

pub struct KroshkaApp {
    items: Vec<QueueItem>,
    quality: QualityMode,
    save_mode: SaveMode,
    show_formats_drawer: bool,
    notice: Option<Notice>,
    running: bool,
    completed_count: usize,
    rx: Option<Receiver<WorkerEvent>>,
    cancel_flag: Option<Arc<AtomicBool>>,
    close_after_cancel: bool,
    folder_copies: Vec<FolderCopy>,
}

impl Default for KroshkaApp {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            quality: QualityMode::Balanced,
            save_mode: SaveMode::SaveAsNew,
            show_formats_drawer: false,
            notice: None,
            running: false,
            completed_count: 0,
            rx: None,
            cancel_flag: None,
            close_after_cancel: false,
            folder_copies: Vec::new(),
        }
    }
}

impl KroshkaApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_fonts_and_style(&cc.egui_ctx);
        Self::default()
    }

    fn open_file_dialog(&mut self) {
        if self.running || self.loose_count() >= MAX_FILES_PER_BATCH {
            return;
        }
        let picked = rfd::FileDialog::new()
            .set_title("Выберите файлы для сжатия (до 30 за раз)")
            .add_filter("Все поддерживаемые файлы", ALL_SUPPORTED_EXTENSIONS)
            .add_filter("Документы PDF", &["pdf"])
            .add_filter("Видео", kroshka::video::EXTENSIONS)
            .add_filter(
                "Изображения",
                &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif", "svg"],
            )
            .add_filter(
                "Документы Office",
                &["docx", "xlsx", "pptx", "odt", "ods", "odp"],
            )
            .pick_files();

        if let Some(paths) = picked {
            self.add_paths(paths);
        }
    }

    fn open_folder_dialog(&mut self) {
        if self.running {
            return;
        }
        let picked = rfd::FileDialog::new()
            .set_title("Выберите папки для сжатия")
            .pick_folders();
        if let Some(paths) = picked {
            self.add_paths(paths);
        }
    }

    /// The batch limit covers files added one by one, not those from folders.
    fn loose_count(&self) -> usize {
        self.items.iter().filter(|i| i.folder.is_none()).count()
    }

    fn has_folders(&self) -> bool {
        self.items.iter().any(|i| i.folder.is_some())
    }

    /// Queue every supported file of a folder. Returns a warning, if any.
    fn add_folder(&mut self, path: &Path) -> Option<String> {
        let scan = match folder::scan(path) {
            Ok(scan) => scan,
            Err(e) => return Some(format!("Не удалось открыть папку {}: {e:#}.", path.display())),
        };
        let name = scan.name.to_string_lossy().into_owned();
        let mut queued: HashMap<PathBuf, usize> = self
            .items
            .iter()
            .enumerate()
            .map(|(idx, item)| (item.path.clone(), idx))
            .collect();
        let mut found = false;
        for entry in scan.entries {
            let Some(kind) = entry.kind else { continue };
            found = true;
            let display_name = folder_label(&name, &entry.relative);
            if let Some(&idx) = queued.get(&entry.source) {
                // The widest folder wins, so its copy is compressed in full.
                let item = &mut self.items[idx];
                if item.folder.as_ref().is_none_or(|f| f.starts_with(&scan.root)) {
                    item.folder = Some(scan.root.clone());
                    item.display_name = display_name;
                }
                continue;
            }
            queued.insert(entry.source.clone(), self.items.len());
            self.items.push(QueueItem {
                path: entry.source,
                display_name,
                kind,
                size_bytes: entry.size,
                status: ItemStatus::Ready,
                folder: Some(scan.root.clone()),
                row_height: ROW_HEIGHT,
            });
        }
        if !scan.errors.is_empty() {
            return Some(format!(
                "Не удалось прочитать часть папки «{name}» (ошибок: {}).",
                scan.errors.len()
            ));
        }
        (!found).then(|| format!("В папке «{name}» нет поддерживаемых файлов."))
    }

    fn add_paths(&mut self, paths: Vec<PathBuf>) {
        if self.running || paths.is_empty() {
            return;
        }

        // Reset previous run statuses if the user adds new files after a finished batch
        if self.all_finished() {
            for item in &mut self.items {
                item.status = ItemStatus::Ready;
            }
            self.completed_count = 0;
        }

        self.folder_copies.clear();
        let mut messages = Vec::new();
        let (dirs, paths): (Vec<_>, Vec<_>) = paths.into_iter().partition(|p| p.is_dir());
        for dir in &dirs {
            messages.extend(self.add_folder(dir));
        }

        let mut existing: HashSet<PathBuf> = self.items.iter().map(|i| i.path.clone()).collect();
        let mut skipped_limit = 0usize;
        let mut skipped_unsupported = 0usize;
        let mut added = dirs.len();
        let mut loose = self.loose_count();

        for path in paths {
            if existing.contains(&path) {
                continue;
            }
            let Some(kind) = detect_kind_from_path(&path) else {
                skipped_unsupported += 1;
                continue;
            };
            if loose >= MAX_FILES_PER_BATCH {
                skipped_limit += 1;
                continue;
            }

            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let display_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("файл")
                .to_string();

            existing.insert(path.clone());
            self.items.push(QueueItem {
                path,
                display_name,
                kind,
                size_bytes,
                status: ItemStatus::Ready,
                folder: None,
                row_height: ROW_HEIGHT,
            });
            added += 1;
            loose += 1;
        }

        if skipped_limit > 0 {
            messages.push(format!(
                "Лимит — не более {MAX_FILES_PER_BATCH} отдельных файлов за один раз (пропущено: {skipped_limit}). Чтобы сжать больше, добавьте папку."
            ));
        }
        if skipped_unsupported > 0 {
            messages.push(format!(
                "Неподдерживаемый формат (пропущено: {skipped_unsupported})."
            ));
        }
        if !messages.is_empty() {
            self.notice = Some(Notice::Warning(messages.join(" ")));
        } else if added > 0 {
            self.notice = None;
        }
    }

    fn start_compression(&mut self, ctx: &egui::Context) {
        if self.running || self.items.is_empty() {
            return;
        }

        self.notice = None;
        self.running = true;
        self.completed_count = 0;

        for item in &mut self.items {
            item.status = ItemStatus::Ready;
        }

        self.folder_copies.clear();

        // Loose files run first, then one folder at a time.
        let mut loose = Vec::new();
        let mut folders: BTreeMap<PathBuf, Vec<(usize, PathBuf)>> = BTreeMap::new();
        for (idx, item) in self.items.iter().enumerate() {
            let job = (idx, item.path.clone());
            match &item.folder {
                Some(root) if self.save_mode == SaveMode::SaveAsNew => {
                    folders.entry(root.clone()).or_default().push(job)
                }
                _ => loose.push(job),
            }
        }

        let quality = self.quality;
        let save_mode = self.save_mode;
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        let repaint_ctx = ctx.clone();

        thread::spawn(move || {
            let send = |event| {
                let _ = tx.send(event);
                repaint_ctx.request_repaint();
            };
            for (idx, path) in loose {
                run_job(idx, &cancel_worker, &send, |progress| {
                    compress_with_progress(&path, quality, save_mode, &cancel_worker, progress)
                });
            }
            for (root, jobs) in folders {
                compress_folder(&root, jobs, quality, &cancel_worker, &send);
            }
            send(WorkerEvent::AllDone);
        });

        self.rx = Some(rx);
        self.cancel_flag = Some(cancel);
    }

    fn cancel_compression(&mut self) {
        if let Some(flag) = &self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
            self.notice = Some(Notice::Info(
                "Отмена запрошена — завершаем текущий файл…".to_string(),
            ));
        }
    }

    fn poll_worker(&mut self) {
        let mut finished_all = false;
        if let Some(rx) = &self.rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    WorkerEvent::Folder(copy) => self.folder_copies.push(copy),
                    WorkerEvent::Started(idx) => {
                        if let Some(item) = self.items.get_mut(idx) {
                            item.status = ItemStatus::Running(0);
                        }
                    }
                    WorkerEvent::Progress(idx, pct) => {
                        if let Some(item) = self.items.get_mut(idx) {
                            item.status = ItemStatus::Running(pct);
                        }
                    }
                    WorkerEvent::Finished(idx, res) => {
                        if let Some(item) = self.items.get_mut(idx) {
                            match res {
                                Ok(outcome) => {
                                    // Refresh displayed base size if replaced on disk
                                    item.status = ItemStatus::Done(outcome);
                                }
                                Err(err) => {
                                    item.status = ItemStatus::Error(err);
                                }
                            }
                        }
                        self.completed_count += 1;
                    }
                    WorkerEvent::Cancelled(idx) => {
                        if let Some(item) = self.items.get_mut(idx) {
                            item.status = ItemStatus::Cancelled;
                        }
                        self.completed_count += 1;
                    }
                    WorkerEvent::AllDone => {
                        finished_all = true;
                    }
                }
            }
        }
        if finished_all {
            self.running = false;
            self.rx = None;
            self.cancel_flag = None;
            if matches!(self.notice, Some(Notice::Info(_))) {
                self.notice = None;
            }
            if !self.folder_copies.is_empty() {
                self.notice = Some(folder_notice(&self.folder_copies));
            }
        }
    }

    fn all_finished(&self) -> bool {
        !self.running
            && !self.items.is_empty()
            && self.items.iter().all(|it| {
                matches!(
                    it.status,
                    ItemStatus::Done(_) | ItemStatus::Error(_) | ItemStatus::Cancelled
                )
            })
    }

    fn first_output_folder(&self) -> Option<PathBuf> {
        if let Some(copy) = self.folder_copies.first() {
            return Some(copy.root.clone());
        }
        for item in &self.items {
            if let ItemStatus::Done(o) = &item.status {
                if let Some(parent) = o.output_path.parent() {
                    return Some(parent.to_path_buf());
                }
            }
        }
        self.items
            .first()
            .and_then(|i| i.path.parent().map(|p| p.to_path_buf()))
    }
}

fn run_job(
    idx: usize,
    cancel: &AtomicBool,
    send: &impl Fn(WorkerEvent),
    job: impl FnOnce(&mut dyn FnMut(u8)) -> anyhow::Result<FileOutcome>,
) {
    if cancel.load(Ordering::Relaxed) {
        send(WorkerEvent::Cancelled(idx));
        return;
    }
    send(WorkerEvent::Started(idx));
    let res = folder::guard(|| job(&mut |pct| send(WorkerEvent::Progress(idx, pct))))
        .map_err(|e| e.to_string());
    if res.is_err() && cancel.load(Ordering::Relaxed) {
        send(WorkerEvent::Cancelled(idx));
    } else {
        send(WorkerEvent::Finished(idx, res));
    }
}

/// Write a complete copy of `root`: queued files compressed, all others as is.
fn compress_folder(
    root: &Path,
    jobs: Vec<(usize, PathBuf)>,
    quality: QualityMode,
    cancel: &AtomicBool,
    send: &impl Fn(WorkerEvent),
) {
    if cancel.load(Ordering::Relaxed) {
        for (idx, _) in jobs {
            send(WorkerEvent::Cancelled(idx));
        }
        return;
    }
    // Scan again: files may have been added since, or removed from the queue.
    let created = folder::scan(root).and_then(|scan| Ok((Mirror::create(&scan, None)?, scan)));
    let (mirror, scan) = match created {
        Ok(created) => created,
        Err(e) => {
            for (idx, _) in jobs {
                send(WorkerEvent::Finished(
                    idx,
                    Err(format!("Не удалось создать папку. {e:#}")),
                ));
            }
            return;
        }
    };
    let mut copy = FolderCopy {
        root: mirror.root.clone(),
        skipped: scan.skipped,
        errors: scan
            .errors
            .iter()
            .map(|(path, e)| format!("{}: {e}", path.display()))
            .collect(),
        ..Default::default()
    };
    let queued: HashSet<PathBuf> = jobs.iter().map(|(_, path)| path.clone()).collect();
    for (idx, path) in jobs {
        run_job(idx, cancel, send, |progress| {
            let relative = path.strip_prefix(&scan.root)?;
            compress_into_folder(&path, relative, &mirror, quality, cancel, progress)
        });
    }
    for entry in scan.entries.iter().filter(|e| !queued.contains(&e.source)) {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        match mirror.copy(&entry.source, &entry.relative) {
            Ok(_) => copy.copied += 1,
            Err(e) => copy.errors.push(format!("{e:#}")),
        }
    }
    copy.incomplete = cancel.load(Ordering::Relaxed);
    send(WorkerEvent::Folder(copy));
}

fn folder_notice(copies: &[FolderCopy]) -> Notice {
    let mut warning = false;
    let mut lines = Vec::new();
    for copy in copies {
        let name = copy.root.file_name().unwrap_or_default().to_string_lossy();
        let mut line = if copy.incomplete {
            warning = true;
            format!("Отменено. Папка «{name}» неполная.")
        } else {
            format!("Создана папка «{name}».")
        };
        if copy.copied > 0 {
            line += &format!(" Других файлов скопировано без изменений: {}.", copy.copied);
        }
        if copy.skipped > 0 {
            warning = true;
            line += &format!(" Ссылок пропущено: {}.", copy.skipped);
        }
        if let Some(first) = copy.errors.first() {
            warning = true;
            line += &format!(" Не скопировано: {} ({first}).", copy.errors.len());
        }
        lines.push(line);
    }
    let text = lines.join("\n");
    if warning {
        Notice::Warning(text)
    } else {
        Notice::Info(text)
    }
}

/// "Folder/sub/file.pdf", shortened from the left to keep the file name visible.
fn folder_label(folder: &str, relative: &Path) -> String {
    const MAX: usize = 52;
    let full = Path::new(folder).join(relative).display().to_string();
    let count = full.chars().count();
    if count <= MAX {
        return full;
    }
    let tail: String = full.chars().skip(count - MAX + 1).collect();
    format!("…{tail}")
}

impl eframe::App for KroshkaApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker();
        if self.running && ctx.input(|i| i.viewport().close_requested())
            && self.items.iter().any(|i| i.kind == FileKind::Video)
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.close_after_cancel = true;
            self.cancel_compression();
        } else if self.close_after_cancel && !self.running {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }

        // Capture OS drag-and-drop events anywhere over the window
        let is_hovering_files = ctx.input(|i| !i.raw.hovered_files.is_empty());
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if !dropped.is_empty() {
            self.add_paths(dropped);
        }

        // Top header bar
        egui::TopBottomPanel::top("header_panel")
            .frame(
                Frame::NONE
                    .fill(BG_CARD)
                    .inner_margin(Margin::symmetric(20, 14))
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Крошка")
                                    .size(20.0)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            Frame::NONE
                                .fill(ACCENT_SOFT)
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::symmetric(7, 2))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new("v0.3.0")
                                            .size(11.5)
                                            .strong()
                                            .color(ACCENT),
                                    );
                                });
                        });
                        ui.label(
                            RichText::new("Цель — сжать каждый файл в 5 раз")
                                .size(12.5)
                                .color(TEXT_MUTED),
                        );
                    });

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        // Compact supported-formats toggle button when files are already listed
                        if !self.items.is_empty() {
                            let label = if self.show_formats_drawer {
                                "Скрыть форматы"
                            } else {
                                "Форматы"
                            };
                            let btn = egui::Button::new(
                                RichText::new(label).size(12.5).color(TEXT_SECONDARY),
                            )
                            .fill(if self.show_formats_drawer {
                                ACCENT_SOFT
                            } else {
                                BG_SUBTLE
                            })
                            .stroke(Stroke::new(
                                1.0_f32,
                                if self.show_formats_drawer {
                                    ACCENT_BORDER
                                } else {
                                    BORDER_SUBTLE
                                },
                            ))
                            .corner_radius(CornerRadius::same(8));
                            if ui.add(btn).clicked() {
                                self.show_formats_drawer = !self.show_formats_drawer;
                            }
                        }

                        // Live batch counter pill (e.g. 0 / 30 файлов)
                        let count = self.items.len();
                        let at_limit = self.loose_count() >= MAX_FILES_PER_BATCH;
                        let counter = if self.has_folders() {
                            format!("{count} {}", plural_files_ru(count))
                        } else {
                            format!(
                                "{count} / {MAX_FILES_PER_BATCH} {}",
                                plural_files_ru(MAX_FILES_PER_BATCH)
                            )
                        };
                        Frame::NONE
                            .fill(if at_limit { AMBER_BG } else { BG_SUBTLE })
                            .stroke(Stroke::new(
                                1.0_f32,
                                if at_limit {
                                    AMBER_BORDER
                                } else {
                                    BORDER_SUBTLE
                                },
                            ))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(10, 5))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(counter)
                                    .size(12.5)
                                    .strong()
                                    .color(if at_limit {
                                        AMBER_TEXT
                                    } else {
                                        TEXT_SECONDARY
                                    }),
                                );
                            });
                    });
                });
            });

        // Bottom control bar (save mode + primary action button)
        egui::TopBottomPanel::bottom("footer_panel")
            .frame(
                Frame::NONE
                    .fill(BG_CARD)
                    .inner_margin(Margin::symmetric(20, 14))
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                self.render_footer(ui, ctx);
            });

        // Main center canvas
        egui::CentralPanel::default()
            .frame(
                Frame::NONE
                    .fill(BG_CANVAS)
                    .inner_margin(Margin::symmetric(20, 16)),
            )
            .show(ctx, |ui| {
                // Optional notice banner (30-file limit / unsupported format / cancel info)
                if let Some(notice) = self.notice.clone() {
                    let (bg, border, fg, text) = match &notice {
                        Notice::Warning(m) => (AMBER_BG, AMBER_BORDER, AMBER_TEXT, m.as_str()),
                        Notice::Info(m) => (ACCENT_SOFT, ACCENT_BORDER, ACCENT, m.as_str()),
                    };
                    Frame::NONE
                        .fill(bg)
                        .stroke(Stroke::new(1.0_f32, border))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(12, 9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(text).size(12.5).color(fg));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("×").size(14.0).color(fg),
                                            )
                                            .frame(false),
                                        )
                                        .clicked()
                                    {
                                        self.notice = None;
                                    }
                                });
                            });
                        });
                    ui.add_space(10.0);
                }

                // Quality mode & Save mode compact controls row
                self.render_options_bar(ui);
                ui.add_space(12.0);

                if self.items.is_empty() {
                    // Empty state: prominent Drop Zone + Human-Readable Supported Formats card
                    self.render_empty_dropzone(ui, is_hovering_files);
                    ui.add_space(14.0);
                    render_supported_formats_card(ui);
                } else {
                    if self.show_formats_drawer {
                        render_supported_formats_card(ui);
                        ui.add_space(12.0);
                    }
                    self.render_queue_section(ui, is_hovering_files);
                }
            });

        // Full-window drop overlay when dragging files over populated queue
        if is_hovering_files && !self.items.is_empty() && !self.running {
            let screen_rect = ctx.screen_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("drop_overlay"),
            ));
            painter.rect_filled(
                screen_rect,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(239, 246, 255, 225),
            );
            let inner = screen_rect.shrink(18.0);
            painter.rect_stroke(
                inner,
                CornerRadius::same(16),
                Stroke::new(2.5_f32, ACCENT),
                StrokeKind::Inside,
            );
            painter.text(
                screen_rect.center() - Vec2::new(0.0, 10.0),
                egui::Align2::CENTER_CENTER,
                "Отпустите файлы или папки, чтобы добавить в список",
                FontId::proportional(20.0),
                ACCENT,
            );
            let remaining = MAX_FILES_PER_BATCH.saturating_sub(self.loose_count());
            painter.text(
                screen_rect.center() + Vec2::new(0.0, 20.0),
                egui::Align2::CENTER_CENTER,
                format!("Отдельных файлов: ещё до {remaining}. Папки — без ограничений"),
                FontId::proportional(13.5),
                TEXT_SECONDARY,
            );
        }
    }
}

impl KroshkaApp {
    fn render_options_bar(&mut self, ui: &mut egui::Ui) {
        let has_video = self.items.iter().any(|item| item.kind == FileKind::Video);
        ui.columns(2, |cols| {
            // Left card: Save mode (Replace existing vs Save as new)
            Frame::NONE
                .fill(BG_CARD)
                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 10))
                .show(&mut cols[0], |ui| {
                    ui.label(
                        RichText::new("Куда сохранять результат")
                            .size(12.0)
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.add_enabled_ui(!self.running, |ui| {
                            if segmented_pill(
                                ui,
                                "Сохранить как новые",
                                self.save_mode == SaveMode::SaveAsNew,
                                false,
                            )
                            .clicked()
                            {
                                self.save_mode = SaveMode::SaveAsNew;
                            }
                            if segmented_pill(
                                ui,
                                "Заменить исходные",
                                self.save_mode == SaveMode::ReplaceOriginal,
                                true,
                            )
                            .clicked()
                            {
                                self.save_mode = SaveMode::ReplaceOriginal;
                            }
                        });
                    });
                    ui.add_space(4.0);
                    let (hint, color) = match self.save_mode {
                        SaveMode::SaveAsNew if self.has_folders() => (
                            "Создаёт рядом полную копию папки с суффиксом _compressed",
                            TEXT_MUTED,
                        ),
                        SaveMode::SaveAsNew => (
                            "Создаёт копии с суффиксом _compressed рядом с оригиналами",
                            TEXT_MUTED,
                        ),
                        SaveMode::ReplaceOriginal if has_video => (
                            "Видео сохраняются отдельно. Остальные файлы заменяются",
                            AMBER_TEXT,
                        ),
                        SaveMode::ReplaceOriginal => (
                            "Внимание: исходные файлы будут перезаписаны на месте",
                            AMBER_TEXT,
                        ),
                    };
                    ui.label(RichText::new(hint).size(11.5).color(color));
                });

            // Right card: Quality mode
            Frame::NONE
                .fill(BG_CARD)
                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 10))
                .show(&mut cols[1], |ui| {
                    ui.label(
                        RichText::new("Режим сжатия")
                            .size(12.0)
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.add_enabled_ui(!self.running, |ui| {
                            for mode in [
                                QualityMode::Balanced,
                                QualityMode::Compact,
                                QualityMode::Lossless,
                            ] {
                                if segmented_pill(
                                    ui,
                                    mode.label_ru(),
                                    self.quality == mode,
                                    false,
                                )
                                .clicked()
                                {
                                    self.quality = mode;
                                }
                            }
                        });
                    });
                    ui.add_space(4.0);
                    let hint = match (has_video, self.quality) {
                        (true, QualityMode::Balanced) => "Видео → MP4, цель 5×. Оригинал сохраняется",
                        (true, QualityMode::Compact) => "Компактный MP4, цель 5×. Оригинал сохраняется",
                        (true, QualityMode::Lossless) => "Видео без перекодирования. Удаляются только пустые блоки в конце файла",
                        _ => self.quality.hint_ru(),
                    };
                    ui.label(
                        RichText::new(hint)
                            .size(11.5)
                            .color(TEXT_MUTED),
                    );
                });
        });
    }

    fn render_empty_dropzone(&mut self, ui: &mut egui::Ui, hovering: bool) {
        let desired_height = 150.0;
        let (rect, response) = ui.allocate_exact_size(
            Vec2::new(ui.available_width(), desired_height),
            Sense::click(),
        );

        let fill = if hovering {
            ACCENT_SOFT
        } else if response.hovered() {
            Color32::from_rgb(248, 250, 255)
        } else {
            BG_CARD
        };
        let stroke_color = if hovering || response.hovered() {
            ACCENT
        } else {
            BORDER_STRONG
        };

        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::same(14), fill);
        draw_dashed_rounded_rect(painter, rect.shrink(1.0), 14.0, Stroke::new(1.8_f32, stroke_color));

        // Center content inside the dropzone
        let mut child_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(rect)
                .layout(Layout::top_down(Align::Center)),
        );
        child_ui.add_space(10.0);

        // Simple clean upload/compress icon badge
        Frame::NONE
            .fill(ACCENT_SOFT)
            .corner_radius(CornerRadius::same(22))
            .inner_margin(Margin::symmetric(14, 8))
            .show(&mut child_ui, |ui| {
                ui.label(RichText::new("↓").size(20.0).strong().color(ACCENT));
            });

        child_ui.add_space(5.0);
        child_ui.label(
            RichText::new(if hovering {
                "Отпустите, чтобы добавить"
            } else {
                "Перетащите сюда файлы или папки"
            })
            .size(16.0)
            .strong()
            .color(if hovering { ACCENT } else { TEXT_PRIMARY }),
        );
        child_ui.add_space(4.0);
        child_ui.label(
            RichText::new(format!(
                "До {MAX_FILES_PER_BATCH} файлов или папки любого размера • полностью локально, без интернета"
            ))
            .size(12.5)
            .color(TEXT_MUTED),
        );
        child_ui.add_space(6.0);

        const BUTTON: Vec2 = Vec2::new(152.0, 34.0);
        const GAP: f32 = 10.0;
        let row = child_ui.allocate_ui_with_layout(
            Vec2::new(BUTTON.x * 2.0 + GAP, BUTTON.y),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = GAP;
                let button = |text: &str, color, fill, border| {
                    egui::Button::new(RichText::new(text).size(13.5).strong().color(color))
                        .fill(fill)
                        .stroke(Stroke::new(1.0_f32, border))
                        .corner_radius(CornerRadius::same(8))
                        .min_size(BUTTON)
                };
                let files = ui
                    .add(button("Выбрать файлы", Color32::WHITE, ACCENT, ACCENT))
                    .clicked();
                let folder = ui
                    .add(button("Выбрать папку", ACCENT, ACCENT_SOFT, ACCENT_BORDER))
                    .clicked();
                (files, folder)
            },
        );
        let (files, folder) = row.inner;
        if folder {
            self.open_folder_dialog();
        } else if files || response.clicked() {
            self.open_file_dialog();
        }
    }

    fn render_queue_section(&mut self, ui: &mut egui::Ui, _hovering: bool) {
        // Toolbar above file list
        ui.horizontal(|ui| {
            let total_in: u64 = self.items.iter().map(|i| i.size_bytes).sum();
            ui.label(
                RichText::new(format!(
                    "Очередь файлов ({}) • {}",
                    self.items.len(),
                    format_bytes(total_in)
                ))
                .size(13.5)
                .strong()
                .color(TEXT_PRIMARY),
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_enabled_ui(!self.running, |ui| {
                    let clear_btn = egui::Button::new(
                        RichText::new("Очистить").size(12.5).color(TEXT_SECONDARY),
                    )
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(7));
                    if ui.add(clear_btn).clicked() {
                        self.items.clear();
                        self.folder_copies.clear();
                        self.completed_count = 0;
                        self.notice = None;
                    }

                    let folder_btn = egui::Button::new(
                        RichText::new("+ Добавить папку")
                            .size(12.5)
                            .strong()
                            .color(ACCENT),
                    )
                    .fill(ACCENT_SOFT)
                    .stroke(Stroke::new(1.0_f32, ACCENT_BORDER))
                    .corner_radius(CornerRadius::same(7));
                    if ui.add(folder_btn).clicked() {
                        self.open_folder_dialog();
                    }

                    let can_add = self.loose_count() < MAX_FILES_PER_BATCH;
                    ui.add_enabled_ui(can_add, |ui| {
                        let add_btn = egui::Button::new(
                            RichText::new("+ Добавить файлы")
                                .size(12.5)
                                .strong()
                                .color(ACCENT),
                        )
                        .fill(ACCENT_SOFT)
                        .stroke(Stroke::new(1.0_f32, ACCENT_BORDER))
                        .corner_radius(CornerRadius::same(7));
                        if ui
                            .add(add_btn)
                            .on_disabled_hover_text(format!(
                                "Достигнут лимит в {MAX_FILES_PER_BATCH} отдельных файлов. Добавьте папку"
                            ))
                            .clicked()
                        {
                            self.open_file_dialog();
                        }
                    });
                });
            });
        });

        ui.add_space(8.0);

        // Progress bar when running
        if self.running {
            let total = self.items.len().max(1) as f32;
            let current = self.items.iter().find_map(|item| match item.status {
                ItemStatus::Running(pct) => Some(pct as f32 / 100.0),
                _ => None,
            }).unwrap_or(0.0);
            let frac = ((self.completed_count as f32 + current) / total).clamp(0.0, 1.0);
            let bar = egui::ProgressBar::new(frac)
                .desired_height(8.0)
                .fill(ACCENT)
                .corner_radius(CornerRadius::same(4));
            ui.add(bar);
            ui.add_space(8.0);
        }

        // Scrollable card of queued files
        let mut remove_index: Option<usize> = None;
        Frame::NONE
            .fill(BG_CARD)
            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let total_items = self.items.len();
                        for (idx, item) in self.items.iter_mut().enumerate() {
                            // Folders can queue thousands of files. Draw only visible rows.
                            let top = ui.cursor().top();
                            let clip = ui.clip_rect();
                            if top > clip.bottom() || top + item.row_height < clip.top() {
                                ui.allocate_space(Vec2::new(ui.available_width(), item.row_height));
                                if idx + 1 < total_items {
                                    ui.add(egui::Separator::default().spacing(6.0));
                                }
                                continue;
                            }
                            let row = ui.horizontal(|ui| {
                                ui.set_min_height(ROW_HEIGHT);

                                // Format badge
                                let (badge_bg, badge_fg) = badge_colors(item.kind);
                                Frame::NONE
                                    .fill(badge_bg)
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(7, 3))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(item.kind.short_badge())
                                                .size(11.0)
                                                .strong()
                                                .color(badge_fg),
                                        );
                                    });

                                ui.add_space(4.0);

                                // File name + subtext
                                ui.vertical(|ui| {
                                    ui.label(
                                        RichText::new(&item.display_name)
                                            .size(13.0)
                                            .strong()
                                            .color(TEXT_PRIMARY),
                                    )
                                    .on_hover_text(item.path.display().to_string());

                                    let sub = match &item.status {
                                        ItemStatus::Ready => format!(
                                            "{} • {}",
                                            item.kind.human_name(),
                                            format_bytes(item.size_bytes)
                                        ),
                                        ItemStatus::Running(pct) if item.kind == FileKind::Video => format!(
                                            "Сжимаем видео… {pct}% • {}",
                                            format_bytes(item.size_bytes)
                                        ),
                                        ItemStatus::Running(_) => format!(
                                            "Сжимаем… ({})",
                                            format_bytes(item.size_bytes)
                                        ),
                                        ItemStatus::Done(out) => {
                                            if out.compressed {
                                                let saved_name = out
                                                    .output_path
                                                    .file_name()
                                                    .and_then(|s| s.to_str())
                                                    .unwrap_or("");
                                                if out.output_path == item.path {
                                                    format!(
                                                        "{} → {} • заменён",
                                                        format_bytes(out.original_bytes),
                                                        format_bytes(out.final_bytes)
                                                    )
                                                } else {
                                                    format!(
                                                        "{} → {} • сохранён как {saved_name}",
                                                        format_bytes(out.original_bytes),
                                                        format_bytes(out.final_bytes)
                                                    )
                                                }
                                            } else {
                                                format!(
                                                    "{} • {}",
                                                    format_bytes(out.original_bytes),
                                                    out.note
                                                        .as_deref()
                                                        .unwrap_or("Уже оптимизирован")
                                                )
                                            }
                                        }
                                        ItemStatus::Error(err) => err.clone(),
                                        ItemStatus::Cancelled => "Отменено".to_string(),
                                    };
                                    let sub_color = match &item.status {
                                        ItemStatus::Error(_) => RED_TEXT,
                                        ItemStatus::Running(_) => ACCENT,
                                        _ => TEXT_MUTED,
                                    };
                                    ui.label(RichText::new(sub).size(11.5).color(sub_color));
                                });

                                // Right-aligned status pill or remove button
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if !self.running {
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("×")
                                                        .size(15.0)
                                                        .color(TEXT_MUTED),
                                                )
                                                .frame(false),
                                            )
                                            .on_hover_text("Удалить из списка")
                                            .clicked()
                                        {
                                            remove_index = Some(idx);
                                        }
                                    }

                                    match &item.status {
                                        ItemStatus::Ready => {}
                                        ItemStatus::Running(_) => {
                                            ui.spinner();
                                        }
                                        ItemStatus::Done(out) => {
                                            if out.compressed && out.original_bytes > 0 {
                                                let pct = ((out.original_bytes - out.final_bytes)
                                                    as f64
                                                    / out.original_bytes as f64)
                                                    * 100.0;
                                                let met = kroshka::meets_target(out.original_bytes, out.final_bytes);
                                                let (bg, border, text) = if met {
                                                    (GREEN_BG, GREEN_BORDER, GREEN_TEXT)
                                                } else {
                                                    (AMBER_BG, AMBER_BORDER, AMBER_TEXT)
                                                };
                                                let goal = if met { "цель 5×" } else { "меньше 5×" };
                                                status_pill(ui, &format!("−{pct:.1}% • {goal}"), bg, border, text);
                                            } else {
                                                status_pill(ui, "Без изменений • <5×", BG_SUBTLE, BORDER_SUBTLE, TEXT_SECONDARY);
                                            }
                                        }
                                        ItemStatus::Error(_) => {
                                            status_pill(
                                                ui,
                                                "Ошибка",
                                                RED_BG,
                                                RED_BORDER,
                                                RED_TEXT,
                                            );
                                        }
                                        ItemStatus::Cancelled => {
                                            status_pill(
                                                ui,
                                                "Отменено",
                                                BG_SUBTLE,
                                                BORDER_SUBTLE,
                                                TEXT_MUTED,
                                            );
                                        }
                                    }
                                });
                            });
                            item.row_height = row.response.rect.height();

                            if idx + 1 < total_items {
                                ui.add(egui::Separator::default().spacing(6.0));
                            }
                        }
                    });
            });

        if let Some(idx) = remove_index {
            self.items.remove(idx);
        }
    }

    fn render_footer(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let finished = self.all_finished();

        ui.horizontal(|ui| {
            // Left summary text
            if self.running {
                ui.label(
                    RichText::new(format!(
                        "Обработано {} из {}…",
                        self.completed_count,
                        self.items.len()
                    ))
                    .size(13.5)
                    .strong()
                    .color(ACCENT),
                );
            } else if finished {
                let mut total_in = 0u64;
                let mut total_out = 0u64;
                let mut compressed_n = 0usize;
                for it in &self.items {
                    if let ItemStatus::Done(o) = &it.status {
                        total_in += o.original_bytes;
                        total_out += o.final_bytes;
                        if o.compressed {
                            compressed_n += 1;
                        }
                    }
                }
                let saved = total_in.saturating_sub(total_out);
                let pct = if total_in > 0 {
                    (saved as f64 / total_in as f64) * 100.0
                } else {
                    0.0
                };
                if saved > 0 {
                    ui.label(
                        RichText::new(format!(
                            "Готово ({compressed_n} сжато): {} → {} (−{}, −{:.1}%)",
                            format_bytes(total_in),
                            format_bytes(total_out),
                            format_bytes(saved),
                            pct
                        ))
                        .size(13.0)
                        .strong()
                        .color(GREEN_TEXT),
                    );
                } else {
                    ui.label(
                        RichText::new("Размер файлов не изменился")
                            .size(13.0)
                            .color(TEXT_SECONDARY),
                    );
                }
            } else if self.items.is_empty() {
                ui.label(
                    RichText::new("Выберите или перетащите файлы или папку")
                        .size(13.0)
                        .color(TEXT_MUTED),
                );
            } else {
                let total_in: u64 = self.items.iter().map(|i| i.size_bytes).sum();
                ui.label(
                    RichText::new(format!(
                        "Готово к сжатию: {} {} ({})",
                        self.items.len(),
                        plural_files_ru(self.items.len()),
                        format_bytes(total_in)
                    ))
                    .size(13.0)
                    .color(TEXT_SECONDARY),
                );
            }

            // Right primary action buttons
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if self.running {
                    let cancel_btn = egui::Button::new(
                        RichText::new("Отменить")
                            .size(13.5)
                            .strong()
                            .color(RED_TEXT),
                    )
                    .fill(RED_BG)
                    .stroke(Stroke::new(1.0_f32, RED_BORDER))
                    .corner_radius(CornerRadius::same(9))
                    .min_size(Vec2::new(120.0, 38.0));
                    if ui.add(cancel_btn).clicked() {
                        self.cancel_compression();
                    }
                } else {
                    let label = if self.items.is_empty() {
                        "Сжать файлы".to_string()
                    } else if finished {
                        "Сжать снова".to_string()
                    } else {
                        format!(
                            "Сжать {} {}",
                            self.items.len(),
                            plural_files_ru(self.items.len())
                        )
                    };
                    let enabled = !self.items.is_empty();
                    let primary = egui::Button::new(
                        RichText::new(label)
                            .size(13.5)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(if enabled { ACCENT } else { BORDER_STRONG })
                    .corner_radius(CornerRadius::same(9))
                    .min_size(Vec2::new(164.0, 38.0));

                    if ui.add_enabled(enabled, primary).clicked() {
                        self.start_compression(ctx);
                    }

                    if finished {
                        if let Some(folder) = self.first_output_folder() {
                            let open_btn = egui::Button::new(
                                RichText::new("Открыть папку")
                                    .size(13.0)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            )
                            .fill(BG_SUBTLE)
                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                            .corner_radius(CornerRadius::same(9))
                            .min_size(Vec2::new(134.0, 38.0));
                            if ui.add(open_btn).clicked() {
                                open_folder_in_os(&folder);
                            }
                        }
                    }
                }
            });
        });
    }
}

fn render_supported_formats_card(ui: &mut egui::Ui) {
    Frame::NONE
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(16, 12))
        .show(ui, |ui| {
            ui.label(
                RichText::new("Поддерживаемые форматы")
                    .size(13.5)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.add_space(8.0);

            egui::Grid::new("supported_formats_grid")
                .num_columns(2)
                .spacing([14.0, 7.0])
                .show(ui, |ui| {
                    for group in SUPPORTED_FORMAT_GROUPS {
                        ui.label(
                            RichText::new(group.title)
                                .size(12.5)
                                .strong()
                                .color(TEXT_SECONDARY),
                        );
                        ui.label(
                            RichText::new(group.description)
                                .size(12.5)
                                .color(TEXT_MUTED),
                        );
                        ui.end_row();
                    }
                });
        });
}

fn segmented_pill(ui: &mut egui::Ui, label: &str, selected: bool, warn_accent: bool) -> egui::Response {
    let (fill, stroke, text_color) = if selected {
        if warn_accent {
            (AMBER_BG, AMBER_BORDER, AMBER_TEXT)
        } else {
            (ACCENT_SOFT, ACCENT_BORDER, ACCENT)
        }
    } else {
        (BG_SUBTLE, BORDER_SUBTLE, TEXT_SECONDARY)
    };
    let btn = egui::Button::new(
        RichText::new(label)
            .size(12.0)
            .strong()
            .color(text_color),
    )
    .fill(fill)
    .stroke(Stroke::new(1.0_f32, stroke))
    .corner_radius(CornerRadius::same(7))
    .min_size(Vec2::new(0.0, 28.0));
    ui.add(btn)
}

fn status_pill(ui: &mut egui::Ui, text: &str, bg: Color32, border: Color32, fg: Color32) {
    Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.5).strong().color(fg));
        });
}

fn badge_colors(kind: FileKind) -> (Color32, Color32) {
    match kind {
        FileKind::Pdf => (Color32::from_rgb(254, 226, 226), Color32::from_rgb(185, 28, 28)),
        FileKind::Video => (Color32::from_rgb(224, 231, 255), Color32::from_rgb(67, 56, 202)),
        FileKind::Jpeg
        | FileKind::Png
        | FileKind::Webp
        | FileKind::Bmp
        | FileKind::Tiff
        | FileKind::Gif => (Color32::from_rgb(224, 242, 254), Color32::from_rgb(3, 105, 161)),
        FileKind::Svg => (Color32::from_rgb(243, 232, 255), Color32::from_rgb(126, 34, 206)),
        FileKind::Office(_) => (Color32::from_rgb(220, 252, 231), Color32::from_rgb(21, 128, 61)),
    }
}

fn draw_dashed_rounded_rect(painter: &egui::Painter, rect: egui::Rect, radius: f32, stroke: Stroke) {
    // Clean subtle continuous border with dashed feel along the 4 straight sides
    let dash = 8.0;
    let gap = 5.0;
    let step = dash + gap;

    // Top & bottom straight segments
    let mut x = rect.left() + radius;
    while x < rect.right() - radius {
        let x2 = (x + dash).min(rect.right() - radius);
        painter.line_segment([egui::pos2(x, rect.top()), egui::pos2(x2, rect.top())], stroke);
        painter.line_segment(
            [egui::pos2(x, rect.bottom()), egui::pos2(x2, rect.bottom())],
            stroke,
        );
        x += step;
    }

    // Left & right straight segments
    let mut y = rect.top() + radius;
    while y < rect.bottom() - radius {
        let y2 = (y + dash).min(rect.bottom() - radius);
        painter.line_segment([egui::pos2(rect.left(), y), egui::pos2(rect.left(), y2)], stroke);
        painter.line_segment(
            [egui::pos2(rect.right(), y), egui::pos2(rect.right(), y2)],
            stroke,
        );
        y += step;
    }

    // Crisp corner arcs (8-segment quarter circles)
    let corners = [
        (egui::pos2(rect.left() + radius, rect.top() + radius), std::f32::consts::PI, 1.5 * std::f32::consts::PI),
        (egui::pos2(rect.right() - radius, rect.top() + radius), 1.5 * std::f32::consts::PI, 2.0 * std::f32::consts::PI),
        (egui::pos2(rect.right() - radius, rect.bottom() - radius), 0.0, 0.5 * std::f32::consts::PI),
        (egui::pos2(rect.left() + radius, rect.bottom() - radius), 0.5 * std::f32::consts::PI, std::f32::consts::PI),
    ];
    for (center, a0, a1) in corners {
        let segs = 6;
        let pts: Vec<egui::Pos2> = (0..=segs)
            .map(|i| {
                let a = a0 + (a1 - a0) * (i as f32 / segs as f32);
                egui::pos2(center.x + radius * a.cos(), center.y + radius * a.sin())
            })
            .collect();
        painter.add(egui::Shape::line(pts, stroke));
    }
}

fn open_folder_in_os(folder: &std::path::Path) {
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("explorer").arg(folder).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(folder).spawn();
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(folder).spawn();
    }
}

fn configure_fonts_and_style(ctx: &egui::Context) {
    // Load crisp native system Cyrillic font (Segoe UI on Windows 10/11, Helvetica/Arial on macOS)
    let mut fonts = egui::FontDefinitions::default();

    let candidate_paths: &[&str] = if cfg!(target_os = "windows") {
        &[
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
        ]
    } else if cfg!(target_os = "macos") {
        &[
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    } else {
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    };

    for path in candidate_paths {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "system_ui".to_owned(),
                Arc::new(egui::FontData::from_owned(bytes)),
            );
            if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
                fam.insert(0, "system_ui".to_owned());
            }
            break;
        }
    }
    ctx.set_fonts(fonts);

    let mut visuals = egui::Visuals::light();
    visuals.window_fill = BG_CANVAS;
    visuals.panel_fill = BG_CANVAS;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.hovered.weak_bg_fill = ACCENT_HOVER;
    visuals.selection.bg_fill = ACCENT_SOFT;
    visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    ctx.set_visuals(visuals);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_30_file_batch_limit_and_filters_unsupported() {
        let mut app = KroshkaApp::default();
        let mut paths: Vec<PathBuf> = (0..35)
            .map(|i| PathBuf::from(format!("/tmp/doc_{i}.pdf")))
            .collect();
        paths.push(PathBuf::from("/tmp/archive.zip"));
        paths.push(PathBuf::from("/tmp/doc_0.pdf")); // duplicate

        app.add_paths(paths);
        assert_eq!(app.items.len(), MAX_FILES_PER_BATCH);
        assert_eq!(app.items.len(), 30);
        match &app.notice {
            Some(Notice::Warning(msg)) => {
                assert!(msg.contains("30"), "expected 30-file limit message: {msg}");
                assert!(msg.contains("пропущено: 5"), "expected 5 skipped by limit: {msg}");
                assert!(
                    msg.contains("Неподдерживаемый формат"),
                    "expected unsupported warning: {msg}"
                );
            }
            other => panic!("expected warning notice, got {other:?}"),
        }
    }

    struct Temp(PathBuf);
    impl Temp {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("kroshka_app_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn svg(&self, path: &str) -> PathBuf {
            let data = format!("<!-- {} --><svg xmlns=\"http://www.w3.org/2000/svg\"/>", "x".repeat(600));
            self.file(path, data.as_bytes())
        }
        fn file(&self, path: &str, data: &[u8]) -> PathBuf {
            let path = self.0.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, data).unwrap();
            path
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn run(app: &mut KroshkaApp) {
        app.start_compression(&egui::Context::default());
        for _ in 0..2000 {
            app.poll_worker();
            if !app.running {
                return;
            }
            thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("compression did not finish");
    }

    #[test]
    fn folder_becomes_a_complete_copy() {
        let t = Temp::new("copy");
        let inner = t.svg("in/a/b/one.svg");
        t.svg("in/two.svg");
        t.svg("in/removed.svg");
        t.file("in/notes.txt", b"keep");
        t.file("in/bad.pdf", b"not a pdf");
        let mut app = KroshkaApp::default();
        // A nested folder and a loose file join the outer folder added later.
        app.add_paths(vec![t.0.join("in/two.svg"), t.0.join("in/a")]);
        app.add_paths(vec![t.0.join("in")]);
        assert_eq!(app.items.len(), 4);
        assert!(app.items.iter().all(|i| i.folder.as_deref() == Some(&*t.0.join("in"))));
        app.items.retain(|i| !i.path.ends_with("removed.svg"));
        t.svg("in/late/new.svg");
        run(&mut app);

        let out = t.0.join("in_compressed");
        let size = |p: &str| std::fs::metadata(out.join(p)).unwrap().len();
        let original = std::fs::metadata(&inner).unwrap().len();
        assert!(size("a/b/one.svg") < original && size("two.svg") < original);
        assert_eq!((size("removed.svg"), size("late/new.svg")), (original, original));
        assert_eq!((size("notes.txt"), size("bad.pdf")), (4, 9));
        assert!(app.items.iter().any(|i| matches!(i.status, ItemStatus::Error(_))));
        assert_eq!(app.first_output_folder(), Some(out));
        assert!(matches!(app.notice, Some(Notice::Info(_))), "{:?}", app.notice);
    }

    #[test]
    fn replace_mode_compresses_a_folder_in_place() {
        let t = Temp::new("replace");
        let file = t.svg("in/a/one.svg");
        let before = std::fs::metadata(&file).unwrap().len();
        let mut app = KroshkaApp { save_mode: SaveMode::ReplaceOriginal, ..Default::default() };
        app.add_paths(vec![t.0.join("in")]);
        run(&mut app);
        assert!(std::fs::metadata(&file).unwrap().len() < before);
        assert!(!t.0.join("in_compressed").exists());
    }

    #[test]
    fn folder_files_do_not_use_the_batch_limit() {
        let t = Temp::new("limit");
        for i in 0..40 {
            t.svg(&format!("in/{i}.svg"));
        }
        let mut app = KroshkaApp::default();
        app.add_paths(vec![t.0.join("in")]);
        assert_eq!((app.items.len(), app.loose_count()), (40, 0));
        app.add_paths((0..35).map(|i| PathBuf::from(format!("/tmp/doc_{i}.pdf"))).collect());
        assert_eq!((app.items.len(), app.loose_count()), (70, 30));
    }
}
