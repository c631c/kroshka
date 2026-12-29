pub use kroshka::media::{FileKind, detect_kind_from_path};
use kroshka::media::OfficeKind;

pub const MAX_FILES_PER_BATCH: usize = 30;

pub trait FileLabels {
    fn short_badge(self) -> &'static str;
    fn human_name(self) -> &'static str;
}

impl FileLabels for FileKind {
    fn short_badge(self) -> &'static str {
        match self {
            Self::Pdf => "PDF",
            Self::Video => "VIDEO",
            Self::Jpeg => "JPEG",
            Self::Png => "PNG",
            Self::Webp => "WebP",
            Self::Bmp => "BMP",
            Self::Tiff => "TIFF",
            Self::Gif => "GIF",
            Self::Svg => "SVG",
            Self::Office(OfficeKind::Docx) => "DOCX",
            Self::Office(OfficeKind::Xlsx) => "XLSX",
            Self::Office(OfficeKind::Pptx) => "PPTX",
            Self::Office(OfficeKind::Odt) => "ODT",
            Self::Office(OfficeKind::Ods) => "ODS",
            Self::Office(OfficeKind::Odp) => "ODP",
        }
    }

    fn human_name(self) -> &'static str {
        match self {
            Self::Pdf => "PDF-документ",
            Self::Video => "Видео",
            Self::Jpeg => "Изображение JPEG",
            Self::Png => "Изображение PNG",
            Self::Webp => "Изображение WebP",
            Self::Bmp => "Изображение BMP",
            Self::Tiff => "Изображение TIFF",
            Self::Gif => "Изображение GIF",
            Self::Svg => "Векторное изображение SVG",
            Self::Office(OfficeKind::Docx) => "Документ Word (DOCX)",
            Self::Office(OfficeKind::Xlsx) => "Таблица Excel (XLSX)",
            Self::Office(OfficeKind::Pptx) => "Презентация PowerPoint (PPTX)",
            Self::Office(OfficeKind::Odt) => "Документ LibreOffice Writer (ODT)",
            Self::Office(OfficeKind::Ods) => "Таблица LibreOffice Calc (ODS)",
            Self::Office(OfficeKind::Odp) => "Презентация LibreOffice Impress (ODP)",
        }
    }
}

pub struct FormatGroup {
    pub title: &'static str,
    pub description: &'static str,
}

pub const SUPPORTED_FORMAT_GROUPS: &[FormatGroup] = &[
    FormatGroup {
        title: "Документы PDF",
        description: "PDF (.pdf) — сканы, тексты, презентации и отчёты",
    },
    FormatGroup {
        title: "Изображения",
        description: "JPEG (.jpg, .jpeg), PNG (.png), WebP (.webp), BMP (.bmp), TIFF (.tif, .tiff), GIF (.gif)",
    },
    FormatGroup {
        title: "Видео",
        description: "MP4, MOV, M4V — локальное сжатие, оригинал сохраняется",
    },
    FormatGroup {
        title: "Векторная графика",
        description: "SVG (.svg) — иконки, схемы и векторные иллюстрации",
    },
    FormatGroup {
        title: "Документы Office",
        description: "Word (.docx, .odt), Excel (.xlsx, .ods), PowerPoint (.pptx, .odp)",
    },
];

pub const ALL_SUPPORTED_EXTENSIONS: &[&str] = &[
    "pdf", "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif", "svg", "docx", "xlsx",
    "pptx", "odt", "ods", "odp", "mp4", "mov", "m4v",
];

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} ГБ", b / GB).replace('.', ",")
    } else if b >= MB {
        let s = if b >= 100.0 * MB {
            format!("{:.1} МБ", b / MB)
        } else {
            format!("{:.2} МБ", b / MB)
        };
        s.replace('.', ",")
    } else if b >= KB {
        let s = if b >= 100.0 * KB {
            format!("{:.0} КБ", b / KB)
        } else {
            format!("{:.1} КБ", b / KB)
        };
        s.replace('.', ",")
    } else {
        format!("{bytes} Б")
    }
}

pub fn plural_files_ru(count: usize) -> &'static str {
    let rem100 = count % 100;
    let rem10 = count % 10;
    if (11..=14).contains(&rem100) {
        "файлов"
    } else if rem10 == 1 {
        "файл"
    } else if (2..=4).contains(&rem10) {
        "файла"
    } else {
        "файлов"
    }
}
