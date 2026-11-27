//! Rasterize PDF pages locally for previews, exports, and model input.

use anyhow::{Result, anyhow, bail, ensure};
use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::{LoadPdfError, Pdf};
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{PixmapSettings, RenderCache, RenderSettings};
use image::{ImageEncoder, RgbImage};

pub fn is_pdf(bytes: &[u8]) -> bool {
    bytes[..bytes.len().min(1024)]
        .windows(5)
        .any(|bytes| bytes == b"%PDF-")
}

pub struct PdfDocument(Pdf);

impl PdfDocument {
    pub fn open(bytes: Vec<u8>) -> Result<Self> {
        ensure!(is_pdf(&bytes), "expected a PDF document");
        let pdf = Pdf::new(bytes).map_err(|error| match error {
            LoadPdfError::Decryption(_) => anyhow!("could not open encrypted PDF"),
            LoadPdfError::Invalid => anyhow!("invalid PDF document"),
        })?;
        ensure!(!pdf.pages().is_empty(), "PDF has no pages");
        Ok(Self(pdf))
    }

    pub fn page_count(&self) -> usize {
        self.0.pages().len()
    }

    pub fn rasterizer(&self) -> Rasterizer<'_> {
        Rasterizer {
            document: self,
            cache: RenderCache::new(),
            interpreter: InterpreterSettings::default(),
        }
    }
}

pub struct Rasterizer<'a> {
    document: &'a PdfDocument,
    cache: RenderCache<'a>,
    interpreter: InterpreterSettings,
}

impl Rasterizer<'_> {
    /// Render a one-based page number, preserving its aspect ratio and rotation.
    pub fn rgb(&self, number: usize) -> Result<RgbImage> {
        let pages = self.document.0.pages();
        if !(1..=pages.len()).contains(&number) {
            bail!("page {number} is out of range (1–{})", pages.len());
        }
        let page = pages
            .iter()
            .nth(number - 1)
            .ok_or_else(|| anyhow!("missing page {number}"))?;
        let (width, height) = page.render_dimensions();
        ensure!(
            width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0,
            "page {number} has invalid dimensions"
        );
        // Rasterize at 144 DPI, capped at the model's maximum long edge.
        let scale = (crate::MAX_IMAGE_HEIGHT as f32 / width.max(height)).min(2.0);
        ensure!(
            width.min(height) * scale >= 1.0,
            "page {number} is too narrow to render"
        );
        let pixmap = hayro::render(
            page,
            &self.cache,
            &self.interpreter,
            &RenderSettings::default(),
            &PixmapSettings {
                x_scale: scale,
                y_scale: scale,
                bg_color: WHITE,
            },
        );
        let rgb = pixmap
            .data_as_u8_slice()
            .chunks_exact(4)
            .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
            .collect();
        RgbImage::from_raw(pixmap.width().into(), pixmap.height().into(), rgb)
            .ok_or_else(|| anyhow!("invalid raster for page {number}"))
    }

    pub fn png(&self, number: usize) -> Result<Vec<u8>> {
        let image = self.rgb(number)?;
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png).write_image(
            image.as_raw(),
            image.width(),
            image.height(),
            image::ExtendedColorType::Rgb8,
        )?;
        Ok(png)
    }
}
