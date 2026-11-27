//! Native Rust preprocessing and output postprocessing for Nemotron 3.5 Parse.
//!
//! Native Candle preprocessing, vision encoding, decoder generation, and output
//! parsing. No external model runtime is started by the CLI or API server.

pub mod download;
pub mod model;
pub mod parser;
pub mod pdf;
pub mod preprocess;
#[cfg(feature = "cuda")]
mod preprocess_cuda;

use anyhow::{Context, Result, bail};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const MODEL_ID: &str = "nvidia/Nemotron-3.5-Parse";
pub const TASK_PROMPT: &str =
    "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>";
pub const MAX_IMAGE_WIDTH: u32 = 1664;
pub const MAX_IMAGE_HEIGHT: u32 = 2048;
const MAX_PIXELS: u64 = 40_000_000;

pub fn cache_root() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
        .unwrap_or_else(|| PathBuf::from(".cache"))
}

pub fn default_models_dir() -> PathBuf {
    cache_root().join("nemotron-parse-rs/models/nvidia/Nemotron-3.5-Parse")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedPage {
    pub original_size: [u32; 2],
    pub content_size: [u32; 2],
    pub canvas_size: [u32; 2],
    pub patch_grid: [u32; 2],
    pub patches: Vec<f32>,
}

/// Page patches kept on the selected Candle device for model inference.
/// Unlike [`PreparedPage`], this type is not serializable because CUDA patches
/// stay resident on the GPU rather than making a device-to-host round trip.
pub struct PreparedPageTensor {
    pub original_size: [u32; 2],
    pub content_size: [u32; 2],
    pub canvas_size: [u32; 2],
    pub patch_grid: [u32; 2],
    pub patches: Tensor,
}

impl PreparedPageTensor {
    pub fn patch_count(&self) -> usize {
        self.patch_grid[0] as usize * self.patch_grid[1] as usize
    }
}

impl PreparedPage {
    pub fn patch_count(&self) -> usize {
        self.patches.len() / (3 * 16 * 16)
    }
}

/// Apply the released processor's image contract and pack 16×16 channel-first patches.
pub fn prepare_page(input: &[u8], device: &str) -> Result<PreparedPage> {
    if !matches!(device, "cpu" | "cuda") {
        bail!("device must be cpu or cuda");
    }
    if device == "cuda" && !cfg!(feature = "cuda") {
        bail!("this binary was built without CUDA; rebuild with --features cuda");
    }
    let (original_size, content_size, canvas_size, patch_grid, padded) = prepare_page_image(input)?;
    let patches = match device {
        "cpu" => preprocess::patchify(&padded),
        #[cfg(feature = "cuda")]
        "cuda" => preprocess_cuda::patchify(padded)?,
        _ => unreachable!("device validated above"),
    };
    Ok(PreparedPage {
        original_size,
        content_size,
        canvas_size,
        patch_grid,
        patches,
    })
}

/// Prepare a page directly into a Candle tensor on `device`.
///
/// The CUDA path transfers the packed RGB canvas once, then leaves normalized
/// patches resident on CUDA for vision encoding. Use [`prepare_page`] when a
/// host-owned patch vector is needed for serialization or the `/prepare` API.
pub fn prepare_page_on_device(input: &[u8], device: &Device) -> Result<PreparedPageTensor> {
    prepare_rgb_page_on_device(decode_page(input)?, device)
}

pub fn prepare_rgb_page_on_device(input: image::RgbImage, device: &Device) -> Result<PreparedPageTensor> {
    let (original_size, content_size, canvas_size, patch_grid, padded) = prepare_rgb_page(input)?;
    let patch_count = (patch_grid[0] * patch_grid[1]) as usize;
    let patch_elements = patch_count * 768;
    let patches = if device.is_cuda() {
        #[cfg(feature = "cuda")]
        {
            preprocess_cuda::patchify_tensor(padded, device)?
        }
        #[cfg(not(feature = "cuda"))]
        {
            bail!("CUDA preprocessing requires a build with --features cuda")
        }
    } else {
        Tensor::from_vec(preprocess::patchify(&padded), (patch_count, 768), device)?
    };
    debug_assert_eq!(patches.elem_count(), patch_elements);
    Ok(PreparedPageTensor {
        original_size,
        content_size,
        canvas_size,
        patch_grid,
        patches,
    })
}

fn prepare_page_image(
    input: &[u8],
) -> Result<([u32; 2], [u32; 2], [u32; 2], [u32; 2], image::RgbImage)> {
    prepare_rgb_page(decode_page(input)?)
}

fn decode_page(input: &[u8]) -> Result<image::RgbImage> {
    let source = image::load_from_memory(input).context("unsupported or invalid image")?;
    validate_dimensions(source.width(), source.height())?;
    Ok(source.into_rgb8())
}

fn validate_dimensions(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) > MAX_PIXELS {
        bail!("image dimensions must be nonzero and at most 40 million pixels");
    }
    Ok(())
}

fn prepare_rgb_page(
    source: image::RgbImage,
) -> Result<([u32; 2], [u32; 2], [u32; 2], [u32; 2], image::RgbImage)> {
    let original_size = [source.width(), source.height()];
    validate_dimensions(source.width(), source.height())?;
    let content = preprocess::resize_for_model(source);
    let content_size = [content.width(), content.height()];
    let padded = preprocess::pad_to_navit_grid_owned(content);
    let canvas_size = [padded.width(), padded.height()];
    let patch_grid = [canvas_size[1] / 16, canvas_size[0] / 16];
    Ok((original_size, content_size, canvas_size, patch_grid, padded))
}

/// Convenience API that loads the default cached model and parses one page.
/// For repeated requests, hold `model::CandleNemotron` and call
/// `parse_prepared_page` to avoid reloading model weights.
pub fn parse_page(input: &[u8], device: &str) -> Result<parser::Document> {
    let model =
        model::CandleNemotron::from_dir(&default_models_dir(), model::model_device(device)?)?;
    let page = prepare_page_on_device(input, model.device())?;
    model.parse_prepared_page_on_device(&page, 4096)
}

pub fn postprocess(raw_output: &str, image_size: [u32; 2]) -> parser::Document {
    parser::parse_raw(raw_output, image_size)
}

pub fn ensure_model_cache() -> Result<PathBuf> {
    let path = default_models_dir();
    download::ensure_model_files(&path)?;
    Ok(path)
}
