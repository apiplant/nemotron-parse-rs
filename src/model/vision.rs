//! Candle implementation of Nemotron's released C-RADIOv4-SO400M page encoder.
//!
//! Weight names and tensor layout follow NVIDIA's OpenMDW-1.1 model release. The
//! position resampler implements the release's antialiased resize, content
//! normalized grid sampling, and border behavior. CUDA uses Candle FlashAttention
//! for the 27 full self-attention blocks; CPU keeps a reference implementation.
//! Architecture attribution: NVIDIA's `hf_nemotron_parse_modeling.py` and
//! `hf_prefix_geometry.py` in the Nemotron-3.5-Parse model repository.

#[cfg(feature = "cuda")]
use anyhow::Context;
use anyhow::{Result, bail};
use candle_core::{DType, Tensor};
use candle_nn::{Linear, Module, VarBuilder, ops};
use std::{collections::VecDeque, sync::Mutex};

use super::normalization::ModelLayerNorm;

const POSITION_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub patch_input_size: usize,
    pub hidden_size: usize,
    pub position_rows: usize,
    pub position_cols: usize,
    pub class_tokens: usize,
    pub summary_tokens: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn_size: usize,
    pub adapter_size: usize,
    pub patch_size: usize,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            patch_input_size: 768,
            hidden_size: 1_152,
            position_rows: 128,
            position_cols: 128,
            class_tokens: 10,
            summary_tokens: 2,
            layers: 27,
            heads: 16,
            ffn_size: 4_304,
            adapter_size: 1_024,
            patch_size: 16,
        }
    }
}

impl VisionConfig {
    fn head_size(&self) -> Result<usize> {
        if self.heads == 0 || self.hidden_size % self.heads != 0 {
            bail!("invalid Nemotron vision head configuration");
        }
        Ok(self.hidden_size / self.heads)
    }
}

pub struct CandleVisionEncoder {
    config: VisionConfig,
    dtype: DType,
    patch_embedder: Linear,
    class_tokens: Tensor,
    position_embedding: Tensor,
    blocks: Vec<VisionBlock>,
    neck_conv1: candle_nn::Conv1d,
    neck_norm1: ModelLayerNorm,
    neck_conv2_weight: Tensor,
    neck_norm2: ModelLayerNorm,
    summary_projection: Linear,
    neck_norm3: ModelLayerNorm,
    position_cache: Mutex<VecDeque<PositionCacheEntry>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PositionCacheKey {
    canvas_rows: usize,
    canvas_cols: usize,
    content_height: usize,
    content_width: usize,
    patch_size: usize,
}

struct PositionCacheEntry {
    key: PositionCacheKey,
    positions: Tensor,
    bytes: usize,
}

struct VisionBlock {
    norm1: ModelLayerNorm,
    qkv: Linear,
    attention_projection: Linear,
    norm2: ModelLayerNorm,
    mlp_fc1: Linear,
    mlp_fc2: Linear,
    heads: usize,
    head_size: usize,
}

/// Output of the encoder for one page: `[1, visual_tokens, 1024]`.
impl CandleVisionEncoder {
    pub fn new(vb: VarBuilder, config: VisionConfig) -> Result<Self> {
        let head_size = config.head_size()?;
        let dtype = vb.dtype();
        let radio_root = vb.pp("encoder.model_encoder.radio_model.model");
        let generator_root = radio_root.pp("patch_generator");
        let patch_embedder = candle_nn::linear_no_bias(
            config.patch_input_size,
            config.hidden_size,
            generator_root.pp("embedder"),
        )?;
        let class_tokens = generator_root
            .pp("cls_token")
            .get((config.class_tokens, config.hidden_size), "token")?;
        let position_embedding = generator_root.get(
            (
                1,
                config.position_rows * config.position_cols,
                config.hidden_size,
            ),
            "pos_embed",
        )?;
        let mut blocks = Vec::with_capacity(config.layers);
        let blocks_root = radio_root.pp("blocks");
        for index in 0..config.layers {
            let block = blocks_root.pp(index);
            let norm1 = ModelLayerNorm::new(config.hidden_size, 1e-6, block.pp("norm1"))?;
            let norm2 = ModelLayerNorm::new(config.hidden_size, 1e-6, block.pp("norm2"))?;
            let attention = block.pp("attn");
            blocks.push(VisionBlock {
                norm1,
                qkv: candle_nn::linear(
                    config.hidden_size,
                    3 * config.hidden_size,
                    attention.pp("qkv"),
                )?,
                attention_projection: candle_nn::linear(
                    config.hidden_size,
                    config.hidden_size,
                    attention.pp("proj"),
                )?,
                norm2,
                mlp_fc1: candle_nn::linear(
                    config.hidden_size,
                    config.ffn_size,
                    block.pp("mlp").pp("fc1"),
                )?,
                mlp_fc2: candle_nn::linear(
                    config.ffn_size,
                    config.hidden_size,
                    block.pp("mlp").pp("fc2"),
                )?,
                heads: config.heads,
                head_size,
            });
        }

        let adapter_root = vb.pp("encoder");
        let neck_conv1 = candle_nn::conv1d(
            config.hidden_size,
            config.adapter_size,
            1,
            candle_nn::Conv1dConfig::default(),
            adapter_root.pp("conv1"),
        )?;
        let neck_norm1 =
            ModelLayerNorm::new(config.adapter_size, 1e-6, adapter_root.pp("layer_norm1"))?;
        let neck_conv2_weight = adapter_root
            .pp("conv2")
            .get((config.adapter_size, config.adapter_size, 1, 4), "weight")?;
        let neck_norm2 =
            ModelLayerNorm::new(config.adapter_size, 1e-6, adapter_root.pp("layer_norm2"))?;
        let summary_projection = candle_nn::linear(
            config.summary_tokens * config.hidden_size,
            config.adapter_size,
            adapter_root.pp("sum_proj"),
        )?;
        let neck_norm3 =
            ModelLayerNorm::new(config.adapter_size, 1e-6, adapter_root.pp("layer_norm3"))?;

        Ok(Self {
            config,
            dtype,
            patch_embedder,
            class_tokens,
            position_embedding,
            blocks,
            neck_conv1,
            neck_norm1,
            neck_conv2_weight,
            neck_norm2,
            summary_projection,
            neck_norm3,
            position_cache: Mutex::new(VecDeque::new()),
        })
    }

    /// Encode the already normalized channel/row/column-packed patches produced
    /// by `prepare_page`. `patches` is `[patch_count, 768]`.
    pub fn forward_page(
        &self,
        patches: &Tensor,
        canvas_size: [u32; 2],
        content_size: [u32; 2],
    ) -> Result<Tensor> {
        let (patch_count, patch_width) = patches.dims2()?;
        if patch_width != self.config.patch_input_size {
            bail!(
                "vision encoder expects {} values per patch, got {patch_width}",
                self.config.patch_input_size
            );
        }
        let patch = self.config.patch_size;
        let [canvas_width, canvas_height] = canvas_size;
        let [content_width, content_height] = content_size;
        if canvas_width == 0
            || canvas_height == 0
            || content_width == 0
            || content_height == 0
            || canvas_width % patch as u32 != 0
            || canvas_height % patch as u32 != 0
            || content_width > canvas_width
            || content_height > canvas_height
        {
            bail!(
                "invalid Nemotron page geometry: canvas={canvas_size:?} content={content_size:?}"
            );
        }
        let rows = canvas_height as usize / patch;
        let cols = canvas_width as usize / patch;
        let expected_patches = rows * cols;
        if patch_count != expected_patches {
            bail!("patch metadata mismatch: got {patch_count} patches for {rows}x{cols} page grid");
        }
        let patches = patches.to_dtype(self.dtype)?;
        let mut hidden = self.patch_embedder.forward(&patches)?.unsqueeze(0)?;
        let positions = self
            .page_positions(
                rows,
                cols,
                content_height as usize,
                content_width as usize,
                patch,
            )?
            .to_dtype(hidden.dtype())?;
        hidden = hidden.broadcast_add(&positions)?;
        let class_tokens = self.class_tokens.unsqueeze(0)?;
        hidden = Tensor::cat(&[&class_tokens, &hidden], 1)?;
        for block in &self.blocks {
            hidden = block.forward(&hidden)?;
        }

        let summary = hidden
            .narrow(1, 0, self.config.summary_tokens)?
            .flatten(1, 2)?;
        let features = hidden.narrow(1, self.config.class_tokens, patch_count)?;
        let features = self
            .neck_conv1
            .forward(&features.transpose(1, 2)?)?
            .transpose(1, 2)?;
        let features = self.neck_norm1.forward(&features)?;
        let features =
            features
                .transpose(1, 2)?
                .reshape((1, self.config.adapter_size, rows, cols))?;
        let features = self.conv2_stride_width(&features, rows, cols)?;
        let features = self.neck_norm2.forward(&features)?;
        let summary = self
            .neck_norm3
            .forward(&self.summary_projection.forward(&summary)?)?
            .unsqueeze(1)?;
        Tensor::cat(&[&features, &summary], 1).map_err(Into::into)
    }

    fn page_positions(
        &self,
        canvas_rows: usize,
        canvas_cols: usize,
        content_height: usize,
        content_width: usize,
        patch_size: usize,
    ) -> Result<Tensor> {
        let key = PositionCacheKey {
            canvas_rows,
            canvas_cols,
            content_height,
            content_width,
            patch_size,
        };
        {
            let mut cache = self
                .position_cache
                .lock()
                .map_err(|_| anyhow::anyhow!("vision position cache lock poisoned"))?;
            if let Some(index) = cache.iter().position(|entry| entry.key == key) {
                let entry = cache
                    .remove(index)
                    .ok_or_else(|| anyhow::anyhow!("vision position cache entry disappeared"))?;
                let positions = entry.positions.clone();
                cache.push_back(entry);
                return Ok(positions);
            }
        }

        let positions = normalized_positions(
            &self.position_embedding,
            self.config.position_rows,
            self.config.position_cols,
            canvas_rows,
            canvas_cols,
            content_height,
            content_width,
            patch_size,
        )?;
        let bytes = positions
            .elem_count()
            .saturating_mul(std::mem::size_of::<f32>());
        if bytes <= POSITION_CACHE_MAX_BYTES {
            let mut cache = self
                .position_cache
                .lock()
                .map_err(|_| anyhow::anyhow!("vision position cache lock poisoned"))?;
            if let Some(index) = cache.iter().position(|entry| entry.key == key) {
                let entry = cache
                    .remove(index)
                    .ok_or_else(|| anyhow::anyhow!("vision position cache entry disappeared"))?;
                let cached = entry.positions.clone();
                cache.push_back(entry);
                return Ok(cached);
            }
            let mut cached_bytes = cache.iter().map(|entry| entry.bytes).sum::<usize>();
            while cached_bytes.saturating_add(bytes) > POSITION_CACHE_MAX_BYTES {
                let Some(expired) = cache.pop_front() else {
                    break;
                };
                cached_bytes = cached_bytes.saturating_sub(expired.bytes);
            }
            cache.push_back(PositionCacheEntry {
                key,
                positions: positions.clone(),
                bytes,
            });
        }
        Ok(positions)
    }

    fn conv2_stride_width(&self, input: &Tensor, rows: usize, cols: usize) -> Result<Tensor> {
        if cols % 4 != 0 {
            bail!("Nemotron page width must be divisible by 4 patches for the neck adapter");
        }
        let channels = self.config.adapter_size;
        let width_out = cols / 4;
        let windowed = if input.device().is_cuda() {
            #[cfg(feature = "cuda")]
            {
                super::vision_cuda::pack_conv2_windows(input, rows, cols)?
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("CUDA vision neck requires a build with --features cuda")
            }
        } else {
            let mut windows = Vec::with_capacity(4);
            for offset in 0..4 {
                let column_ids = Tensor::from_vec(
                    (0..width_out)
                        .map(|index| (index * 4 + offset) as u32)
                        .collect::<Vec<_>>(),
                    (width_out,),
                    input.device(),
                )?;
                windows.push(input.contiguous()?.index_select(&column_ids, 3)?);
            }
            let mut kernel_axis = Vec::with_capacity(4);
            for window in windows {
                kernel_axis.push(window.transpose(1, 2)?.transpose(2, 3)?);
            }
            // [batch, rows, output_cols, channels, kernel_width]
            Tensor::stack(&kernel_axis, 4)?.reshape((rows * width_out, channels * 4))?
        };
        let weight = self.neck_conv2_weight.reshape((channels, channels * 4))?;
        let output = windowed.matmul(&weight.t()?)?;
        Ok(output
            .reshape((1, rows, width_out, channels))?
            .transpose(1, 3)?
            .reshape((1, channels, rows * width_out))?
            .transpose(1, 2)?)
    }
}

impl VisionBlock {
    fn forward(&self, hidden: &Tensor) -> Result<Tensor> {
        let (batch, sequence, hidden_size) = hidden.dims3()?;
        let qkv = self.qkv.forward(&self.norm1.forward(hidden)?)?;
        let q = qkv.narrow(2, 0, hidden_size)?.contiguous()?.reshape((
            batch,
            sequence,
            self.heads,
            self.head_size,
        ))?;
        let k = qkv
            .narrow(2, hidden_size, hidden_size)?
            .contiguous()?
            .reshape((batch, sequence, self.heads, self.head_size))?;
        let v = qkv
            .narrow(2, hidden_size * 2, hidden_size)?
            .contiguous()?
            .reshape((batch, sequence, self.heads, self.head_size))?;
        let attended =
            attention(&q, &k, &v, self.head_size)?.reshape((batch, sequence, hidden_size))?;
        let hidden = hidden.broadcast_add(&self.attention_projection.forward(&attended)?)?;
        let mlp = self.mlp_fc2.forward(
            &self
                .mlp_fc1
                .forward(&self.norm2.forward(&hidden)?)?
                .gelu_erf()?,
        )?;
        hidden.broadcast_add(&mlp).map_err(Into::into)
    }
}

fn attention(q: &Tensor, k: &Tensor, v: &Tensor, head_size: usize) -> Result<Tensor> {
    if q.device().is_cuda() {
        #[cfg(feature = "cuda")]
        {
            return candle_flash_attn::flash_attn(q, k, v, 1.0 / (head_size as f32).sqrt(), false)
                .context("running Candle FlashAttention for the C-RADIO vision block");
        }
        #[cfg(not(feature = "cuda"))]
        bail!("CUDA vision execution requires a build with --features cuda");
    }
    let q = q.transpose(1, 2)?;
    let k = k.transpose(1, 2)?;
    let v = v.transpose(1, 2)?;
    let sequence = q.dim(2)?;
    let mut outputs = Vec::with_capacity(sequence.div_ceil(64));
    for start in (0..sequence).step_by(64) {
        let count = (sequence - start).min(64);
        let query = q.narrow(2, start, count)?;
        let scores = (query.matmul(&k.transpose(2, 3)?)? * (1.0 / (head_size as f64).sqrt()))?
            .to_dtype(DType::F32)?;
        let weights = ops::softmax_last_dim(&scores)?.to_dtype(v.dtype())?;
        outputs.push(weights.matmul(&v)?);
    }
    Tensor::cat(&outputs, 2)?
        .transpose(1, 2)
        .map_err(Into::into)
}

/// Reproduce the release's antialiased learned position resize and content
/// normalized, border-clamped bilinear sample. Candle's built-in resize omits
/// antialiasing, so this uses separable linear resampling matrices instead.
fn normalized_positions(
    position_embedding: &Tensor,
    source_rows: usize,
    source_cols: usize,
    canvas_rows: usize,
    canvas_cols: usize,
    content_height: usize,
    content_width: usize,
    patch_size: usize,
) -> Result<Tensor> {
    if source_rows == 0
        || source_cols == 0
        || canvas_rows == 0
        || canvas_cols == 0
        || content_height == 0
        || content_width == 0
    {
        bail!("position interpolation requires positive source and page dimensions");
    }
    if position_embedding.dims() != [1, source_rows * source_cols, position_embedding.dim(2)?] {
        bail!("RADIO position embedding tensor does not match the source grid");
    }
    let hidden = position_embedding.dim(2)?;
    let content_rows = content_height.div_ceil(patch_size);
    let content_cols = content_width.div_ceil(patch_size);
    let source = position_embedding
        .to_dtype(DType::F32)?
        .reshape((1, source_rows, source_cols, hidden))?
        .permute((0, 3, 1, 2))?;
    // The released helper takes one adaptive-pooling path for the full 2D
    // resize whenever either target axis is a single patch. In that case the
    // non-unit axis must also use adaptive pooling rather than antialiasing.
    let use_adaptive_pool = content_rows.min(content_cols) == 1;
    let row_weights = if use_adaptive_pool {
        adaptive_pool_weights(source_rows, content_rows)
    } else {
        antialias_weights(source_rows, content_rows)
    };
    let col_weights = if use_adaptive_pool {
        adaptive_pool_weights(source_cols, content_cols)
    } else {
        antialias_weights(source_cols, content_cols)
    };
    let col_weights = Tensor::from_vec(
        col_weights.into_iter().flatten().collect::<Vec<_>>(),
        (source_cols, content_cols),
        source.device(),
    )?;
    let row_weights = Tensor::from_vec(
        row_weights.into_iter().flatten().collect::<Vec<_>>(),
        (source_rows, content_rows),
        source.device(),
    )?;
    let horizontal = source
        .reshape((hidden * source_rows, source_cols))?
        .matmul(&col_weights)?
        .reshape((1, hidden, source_rows, content_cols))?;
    let resized = horizontal
        .transpose(2, 3)?
        .reshape((hidden * content_cols, source_rows))?
        .matmul(&row_weights)?
        .reshape((1, hidden, content_cols, content_rows))?
        .transpose(2, 3)?;

    let mut sample_ids = Vec::with_capacity(canvas_rows * canvas_cols * 4);
    let mut sample_weights = Vec::with_capacity(canvas_rows * canvas_cols * 4);
    for row in 0..canvas_rows {
        let start_y = row * patch_size;
        let extent_y = content_height.saturating_sub(start_y).min(patch_size);
        let normalized_y = (start_y as f64 + 0.5 * extent_y as f64).min(content_height as f64)
            / content_height as f64;
        let source_y =
            (normalized_y * content_rows as f64 - 0.5).clamp(0.0, (content_rows - 1) as f64);
        let y0 = source_y.floor() as usize;
        let y1 = (y0 + 1).min(content_rows - 1);
        let fy = (source_y - y0 as f64) as f32;
        for col in 0..canvas_cols {
            let start_x = col * patch_size;
            let extent_x = content_width.saturating_sub(start_x).min(patch_size);
            let normalized_x = (start_x as f64 + 0.5 * extent_x as f64).min(content_width as f64)
                / content_width as f64;
            let source_x =
                (normalized_x * content_cols as f64 - 0.5).clamp(0.0, (content_cols - 1) as f64);
            let x0 = source_x.floor() as usize;
            let x1 = (x0 + 1).min(content_cols - 1);
            let fx = (source_x - x0 as f64) as f32;
            for (y, x, weight) in [
                (y0, x0, (1.0 - fy) * (1.0 - fx)),
                (y0, x1, (1.0 - fy) * fx),
                (y1, x0, fy * (1.0 - fx)),
                (y1, x1, fy * fx),
            ] {
                sample_ids.push((y * content_cols + x) as u32);
                sample_weights.push(weight);
            }
        }
    }
    let flattened = resized
        .contiguous()?
        .reshape((1, hidden, content_rows * content_cols))?;
    let index = Tensor::from_vec(
        sample_ids,
        (canvas_rows * canvas_cols * 4,),
        source.device(),
    )?;
    let samples =
        flattened
            .index_select(&index, 2)?
            .reshape((1, hidden, canvas_rows * canvas_cols, 4))?;
    let weights = Tensor::from_vec(
        sample_weights,
        (1, 1, canvas_rows * canvas_cols, 4),
        source.device(),
    )?;
    let sampled = (samples.broadcast_mul(&weights)?.sum(3)?.reshape((
        1,
        hidden,
        canvas_rows,
        canvas_cols,
    ))?)
    .permute((0, 2, 3, 1))?
    .reshape((1, canvas_rows * canvas_cols, hidden))?;
    Ok(sampled)
}

fn antialias_weights(source_size: usize, target_size: usize) -> Vec<Vec<f32>> {
    let scale = source_size as f64 / target_size as f64;
    let filter_scale = scale.max(1.0);
    (0..target_size)
        .map(|target| {
            let center = (target as f64 + 0.5) * scale;
            let mut weights = (0..source_size)
                .map(|source| {
                    (1.0 - (((source as f64 + 0.5 - center) / filter_scale).abs())).max(0.0)
                })
                .collect::<Vec<_>>();
            let sum = weights.iter().sum::<f64>();
            weights.iter_mut().for_each(|weight| *weight /= sum);
            weights.into_iter().map(|weight| weight as f32).collect()
        })
        .collect::<Vec<_>>()
        .transpose()
}

fn adaptive_pool_weights(source_size: usize, target_size: usize) -> Vec<Vec<f32>> {
    let mut weights = vec![vec![0.0; target_size]; source_size];
    for target in 0..target_size {
        let start = target * source_size / target_size;
        let end = ((target + 1) * source_size).div_ceil(target_size);
        for source in start..end {
            weights[source][target] = 1.0 / (end - start) as f32;
        }
    }
    weights
}

trait TransposeVec<T> {
    fn transpose(self) -> Self;
}

impl TransposeVec<f32> for Vec<Vec<f32>> {
    fn transpose(self) -> Self {
        if self.is_empty() {
            return self;
        }
        let rows = self.len();
        let cols = self[0].len();
        let mut transposed = vec![vec![0.0; rows]; cols];
        for row in 0..rows {
            for col in 0..cols {
                transposed[col][row] = self[row][col];
            }
        }
        transposed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use std::collections::HashMap;

    fn insert_linear(
        weights: &mut HashMap<String, Tensor>,
        key: &str,
        input: usize,
        output: usize,
    ) -> Result<()> {
        weights.insert(
            format!("{key}.weight"),
            Tensor::zeros((output, input), DType::F32, &Device::Cpu)?,
        );
        weights.insert(
            format!("{key}.bias"),
            Tensor::zeros(output, DType::F32, &Device::Cpu)?,
        );
        Ok(())
    }

    fn insert_norm(weights: &mut HashMap<String, Tensor>, key: &str, size: usize) -> Result<()> {
        weights.insert(
            format!("{key}.weight"),
            Tensor::ones(size, DType::F32, &Device::Cpu)?,
        );
        weights.insert(
            format!("{key}.bias"),
            Tensor::zeros(size, DType::F32, &Device::Cpu)?,
        );
        Ok(())
    }

    #[test]
    fn content_normalized_positions_have_canvas_shape_and_border_samples() -> Result<()> {
        let position = Tensor::zeros((1, 4, 2), DType::F32, &Device::Cpu)?;
        let result = normalized_positions(&position, 2, 2, 2, 4, 16, 32, 16)?;
        assert_eq!(result.dims(), &[1, 8, 2]);
        assert_eq!(result.to_vec3::<f32>()?, vec![vec![vec![0.0; 2]; 8]]);
        Ok(())
    }

    #[test]
    fn one_patch_axis_uses_adaptive_pooling_on_both_position_axes() -> Result<()> {
        let position = Tensor::from_vec(vec![1.0f32, 3.0, 5.0, 7.0], (1, 4, 1), &Device::Cpu)?;
        let result = normalized_positions(&position, 2, 2, 1, 2, 1, 2, 1)?;
        assert_eq!(result.to_vec3::<f32>()?, vec![vec![vec![3.0], vec![5.0]]]);
        Ok(())
    }

    #[test]
    fn released_vision_layout_runs_small_forward_and_neck() -> Result<()> {
        let config = VisionConfig {
            patch_input_size: 3,
            hidden_size: 4,
            position_rows: 2,
            position_cols: 2,
            class_tokens: 2,
            summary_tokens: 2,
            layers: 1,
            heads: 2,
            ffn_size: 8,
            adapter_size: 4,
            patch_size: 1,
        };
        let mut weights = HashMap::new();
        weights.insert(
            "encoder.model_encoder.radio_model.model.patch_generator.embedder.weight".into(),
            Tensor::zeros((4, 3), DType::F32, &Device::Cpu)?,
        );
        weights.insert(
            "encoder.model_encoder.radio_model.model.patch_generator.cls_token.token".into(),
            Tensor::zeros((2, 4), DType::F32, &Device::Cpu)?,
        );
        weights.insert(
            "encoder.model_encoder.radio_model.model.patch_generator.pos_embed".into(),
            Tensor::zeros((1, 4, 4), DType::F32, &Device::Cpu)?,
        );
        insert_norm(
            &mut weights,
            "encoder.model_encoder.radio_model.model.blocks.0.norm1",
            4,
        )?;
        insert_norm(
            &mut weights,
            "encoder.model_encoder.radio_model.model.blocks.0.norm2",
            4,
        )?;
        insert_linear(
            &mut weights,
            "encoder.model_encoder.radio_model.model.blocks.0.attn.qkv",
            4,
            12,
        )?;
        insert_linear(
            &mut weights,
            "encoder.model_encoder.radio_model.model.blocks.0.attn.proj",
            4,
            4,
        )?;
        insert_linear(
            &mut weights,
            "encoder.model_encoder.radio_model.model.blocks.0.mlp.fc1",
            4,
            8,
        )?;
        insert_linear(
            &mut weights,
            "encoder.model_encoder.radio_model.model.blocks.0.mlp.fc2",
            8,
            4,
        )?;
        weights.insert(
            "encoder.conv1.weight".into(),
            Tensor::zeros((4, 4, 1), DType::F32, &Device::Cpu)?,
        );
        weights.insert(
            "encoder.conv1.bias".into(),
            Tensor::zeros(4, DType::F32, &Device::Cpu)?,
        );
        insert_norm(&mut weights, "encoder.layer_norm1", 4)?;
        weights.insert(
            "encoder.conv2.weight".into(),
            Tensor::zeros((4, 4, 1, 4), DType::F32, &Device::Cpu)?,
        );
        insert_norm(&mut weights, "encoder.layer_norm2", 4)?;
        insert_linear(&mut weights, "encoder.sum_proj", 8, 4)?;
        insert_norm(&mut weights, "encoder.layer_norm3", 4)?;
        let vb = VarBuilder::from_tensors(weights, DType::F32, &Device::Cpu);
        let encoder = CandleVisionEncoder::new(vb, config)?;
        let expected_positions =
            normalized_positions(&encoder.position_embedding, 2, 2, 2, 4, 2, 4, 1)?;
        let cached_positions = encoder.page_positions(2, 4, 2, 4, 1)?;
        assert_eq!(
            expected_positions.to_vec3::<f32>()?,
            cached_positions.to_vec3::<f32>()?
        );
        let repeated_positions = encoder.page_positions(2, 4, 2, 4, 1)?;
        assert_eq!(
            cached_positions.to_vec3::<f32>()?,
            repeated_positions.to_vec3::<f32>()?
        );
        let patches = Tensor::ones((8, 3), DType::F32, &Device::Cpu)?;
        let output = encoder.forward_page(&patches, [4, 2], [4, 2])?;
        assert_eq!(output.dims(), &[1, 3, 4]);
        Ok(())
    }
}
