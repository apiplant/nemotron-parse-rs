//! Native Candle model components for NVIDIA Nemotron 3.5 Parse.
pub mod decoder;
mod normalization;
#[cfg(feature = "cuda")]
mod normalization_cuda;
pub mod vision;
#[cfg(feature = "cuda")]
mod vision_cuda;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use std::path::Path;
use tokenizers::Tokenizer;

use crate::{PreparedPage, PreparedPageTensor, parser};

/// End-to-end Candle model for one page. Weights stay memory-mapped from the
/// downloaded Safetensors file and are never copied into a separate runtime.
pub struct CandleNemotron {
    vision: vision::CandleVisionEncoder,
    decoder: decoder::CandleDecoder,
    tokenizer: Tokenizer,
    device: Device,
}

impl CandleNemotron {
    pub fn from_dir(model_dir: &Path, device: Device) -> Result<Self> {
        let weights = model_dir.join("model.bf16.safetensors");
        let tokenizer_path = model_dir.join("tokenizer.json");
        if !weights.is_file() {
            bail!(
                "{} is missing; run `nemotron-parse-rs fetch` first",
                weights.display()
            );
        }
        if !tokenizer_path.is_file() {
            bail!(
                "{} is missing; run `nemotron-parse-rs fetch` first",
                tokenizer_path.display()
            );
        }
        // SAFETY: Candle's mapped backend keeps the read-only mapping alive for
        // every tensor it yields; both model components retain those tensors.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::BF16, &device) }
            .context("opening the BF16 Nemotron checkpoint with Candle")?;
        let vision = vision::CandleVisionEncoder::new(vb.clone(), vision::VisionConfig::default())?;
        let mut decoder_config = decoder::DecoderConfig::default();
        let generation_config = model_dir.join("generation_config.json");
        if generation_config.is_file() {
            let bytes = std::fs::read(&generation_config).with_context(|| {
                format!(
                    "reading generation settings from {}",
                    generation_config.display()
                )
            })?;
            let settings: serde_json::Value = serde_json::from_slice(&bytes)
                .with_context(|| format!("parsing {}", generation_config.display()))?;
            if let Some(penalty) = settings
                .get("repetition_penalty")
                .and_then(serde_json::Value::as_f64)
            {
                decoder_config.repetition_penalty = penalty;
            }
        }
        let decoder = decoder::CandleDecoder::new(vb, decoder_config)?;
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|error| anyhow::anyhow!("loading tokenizer: {error}"))?;
        Ok(Self {
            vision,
            decoder,
            tokenizer,
            device,
        })
    }

    /// Run vision, greedy decoding, and coordinate/Markdown parsing for one page.
    pub fn parse_prepared_page(
        &self,
        page: &PreparedPage,
        max_new_tokens: usize,
    ) -> Result<parser::Document> {
        if page.patches.len() % 768 != 0 {
            bail!("prepared patch data is not divisible into 768-value patches");
        }
        let patches = Tensor::from_vec(
            page.patches.clone(),
            (page.patch_count(), 768),
            &self.device,
        )?;
        self.parse_patch_tensor(
            &patches,
            page.canvas_size,
            page.content_size,
            page.original_size,
            max_new_tokens,
        )
    }

    /// Parse a page whose normalized patch tensor is already on this model's device.
    pub fn parse_prepared_page_on_device(
        &self,
        page: &PreparedPageTensor,
        max_new_tokens: usize,
    ) -> Result<parser::Document> {
        self.parse_patch_tensor(
            &page.patches,
            page.canvas_size,
            page.content_size,
            page.original_size,
            max_new_tokens,
        )
    }

    fn parse_patch_tensor(
        &self,
        patches: &Tensor,
        canvas_size: [u32; 2],
        content_size: [u32; 2],
        original_size: [u32; 2],
        max_new_tokens: usize,
    ) -> Result<parser::Document> {
        if !patches.device().same_device(&self.device) {
            bail!("page patches and model must be on the same device");
        }
        if patches.dim(candle_core::D::Minus1)? != 768 {
            bail!("prepared patch tensor must have shape [patch_count, 768]");
        }
        let visual_prefix = self
            .vision
            .forward_page(patches, canvas_size, content_size)?;
        let raw = self.decoder.generate_from_visual_prefix(
            &visual_prefix,
            crate::TASK_PROMPT,
            &self.tokenizer,
            max_new_tokens,
        )?;
        Ok(parser::parse_raw(&raw, original_size))
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Select the native model device from the CLI/server's `auto`, `cpu`, or `cuda` choice.
pub fn model_device(name: &str) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        "auto" => {
            #[cfg(feature = "cuda")]
            {
                Ok(Device::new_cuda(0).unwrap_or(Device::Cpu))
            }
            #[cfg(not(feature = "cuda"))]
            {
                Ok(Device::Cpu)
            }
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(0).context("initializing CUDA device 0")
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("this binary was built without CUDA; rebuild with --features cuda")
            }
        }
        _ => bail!("device must be auto, cpu, or cuda"),
    }
}
