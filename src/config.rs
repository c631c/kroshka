#[cfg(feature = "cli")]
use clap::ValueEnum;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(ValueEnum))]
pub enum Preset {
    /// Aggressive compression for screen viewing (starts at 96 DPI photos, 200 DPI masks)
    Screen,
    /// Balanced compression comparable to gs /ebook (150 DPI photos, 200 DPI masks)
    Ebook,
    /// High-quality compression for printing (300 DPI photos & masks)
    Printer,
    /// Archival/prepress quality (300 DPI, preserves metadata & ICC profiles)
    Prepress,
    /// Optimized for scanned documents (forces MRC 3-layer decomposition + JBIG2/CCITT G4)
    Scan,
    /// Zero visual loss: structural cleanup, deduplication, PNG-predictor Flate, object streams
    Lossless,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(ValueEnum))]
pub enum MrcMode {
    /// Automatically detect full-page raster scans and apply MRC when it reduces size
    Auto,
    /// Force MRC decomposition on all full-page raster images
    Always,
    /// Disable MRC decomposition
    Never,
}

#[derive(Debug, Clone)]
pub struct CompressConfig {
    pub preset: Preset,
    /// Allow bounded retries at a lower image resolution after a size miss.
    pub allow_size_retries: bool,
    /// Target DPI for photographic / continuous-tone images
    pub photo_dpi: f32,
    /// Target DPI for 1-bit monochrome images and MRC text masks
    pub mask_dpi: f32,
    /// Base JPEG quality (1..=100)
    pub jpeg_quality: u8,
    /// Minimum JPEG quality allowed during adaptive perceptual compression
    pub min_jpeg_quality: u8,
    /// Target SSIM threshold for adaptive JPEG compression (0.0 disables adaptive search)
    pub target_ssim: f32,
    /// Downsample factor for MRC background & foreground color layers relative to mask
    pub mrc_bg_scale: u32,
    /// JPEG quality for MRC background & foreground layers
    pub mrc_bg_quality: u8,
    /// MRC operating mode
    pub mrc_mode: MrcMode,
    /// Enable JBIG2 arithmetic encoding for 1-bit masks (falls back to CCITT G4 / Flate if smaller)
    pub use_jbig2: bool,
    /// Enable palette quantization (imagequant) for graphics/screenshots/charts
    pub quantize_graphics: bool,
    /// Strip XMP / Info metadata
    pub strip_metadata: bool,
    /// Strip private app blobs (/PieceInfo), thumbnails (/Thumb), SpiderInfo
    pub strip_bloat: bool,
    /// Minify PDF page content streams (comments, whitespace, float precision)
    pub minify_streams: bool,
    /// Use Zopfli instead of libdeflate level 12 for Flate streams (slower, ~3-6% smaller)
    pub ultra_flate: bool,
    /// Pack non-stream objects into PDF 1.5 compressed Object Streams (ObjStm + XRef)
    pub object_streams: bool,
    /// Lossless mode flag (no lossy image transforms)
    pub lossless: bool,
    /// Preserve ICC color profiles instead of converting to DeviceRGB/DeviceGray
    pub preserve_icc: bool,
    /// Verbose per-stage diagnostics
    pub verbose: bool,
}

impl CompressConfig {
    pub fn from_preset(preset: Preset) -> Self {
        match preset {
            Preset::Screen => Self {
                preset,
                allow_size_retries: true,
                photo_dpi: 96.0,
                mask_dpi: 200.0,
                jpeg_quality: 58,
                min_jpeg_quality: 38,
                target_ssim: 0.935,
                mrc_bg_scale: 4,
                mrc_bg_quality: 36,
                mrc_mode: MrcMode::Auto,
                use_jbig2: true,
                quantize_graphics: true,
                strip_metadata: true,
                strip_bloat: true,
                minify_streams: true,
                ultra_flate: false,
                object_streams: true,
                lossless: false,
                preserve_icc: false,
                verbose: false,
            },
            Preset::Ebook => Self {
                preset,
                allow_size_retries: true,
                photo_dpi: 150.0,
                mask_dpi: 200.0,
                jpeg_quality: 72,
                min_jpeg_quality: 50,
                target_ssim: 0.96,
                mrc_bg_scale: 3,
                mrc_bg_quality: 45,
                mrc_mode: MrcMode::Auto,
                use_jbig2: true,
                quantize_graphics: true,
                strip_metadata: true,
                strip_bloat: true,
                minify_streams: true,
                ultra_flate: false,
                object_streams: true,
                lossless: false,
                preserve_icc: false,
                verbose: false,
            },
            Preset::Printer => Self {
                preset,
                allow_size_retries: false,
                photo_dpi: 300.0,
                mask_dpi: 300.0,
                jpeg_quality: 84,
                min_jpeg_quality: 68,
                target_ssim: 0.982,
                mrc_bg_scale: 3,
                mrc_bg_quality: 60,
                mrc_mode: MrcMode::Auto,
                use_jbig2: true,
                quantize_graphics: true,
                strip_metadata: false,
                strip_bloat: true,
                minify_streams: true,
                ultra_flate: false,
                object_streams: true,
                lossless: false,
                preserve_icc: false,
                verbose: false,
            },
            Preset::Prepress => Self {
                preset,
                allow_size_retries: false,
                photo_dpi: 300.0,
                mask_dpi: 300.0,
                jpeg_quality: 92,
                min_jpeg_quality: 82,
                target_ssim: 0.992,
                mrc_bg_scale: 2,
                mrc_bg_quality: 75,
                mrc_mode: MrcMode::Never,
                use_jbig2: true,
                quantize_graphics: false,
                strip_metadata: false,
                strip_bloat: true,
                minify_streams: false,
                ultra_flate: false,
                object_streams: true,
                lossless: false,
                preserve_icc: true,
                verbose: false,
            },
            Preset::Scan => Self {
                preset,
                allow_size_retries: true,
                photo_dpi: 150.0,
                mask_dpi: 250.0,
                jpeg_quality: 68,
                min_jpeg_quality: 45,
                target_ssim: 0.955,
                mrc_bg_scale: 4,
                mrc_bg_quality: 40,
                mrc_mode: MrcMode::Always,
                use_jbig2: true,
                quantize_graphics: true,
                strip_metadata: true,
                strip_bloat: true,
                minify_streams: true,
                ultra_flate: false,
                object_streams: true,
                lossless: false,
                preserve_icc: false,
                verbose: false,
            },
            Preset::Lossless => Self {
                preset,
                allow_size_retries: false,
                photo_dpi: 10_000.0,
                mask_dpi: 10_000.0,
                jpeg_quality: 100,
                min_jpeg_quality: 100,
                target_ssim: 1.0,
                mrc_bg_scale: 1,
                mrc_bg_quality: 100,
                mrc_mode: MrcMode::Never,
                use_jbig2: true,
                quantize_graphics: false,
                strip_metadata: false,
                strip_bloat: true,
                minify_streams: true,
                ultra_flate: false,
                object_streams: true,
                lossless: true,
                preserve_icc: true,
                verbose: false,
            },
        }
    }
}
