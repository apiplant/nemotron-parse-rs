//! Candle implementation of the checkpoint's causal GQA text decoder.
//!
//! This loads the matching `decoder.*` Safetensors tensors and greedily generates
//! from the visual prefix supplied by the native C-RADIO encoder in `vision.rs`.
//! Architecture attribution: NVIDIA's `hf_nemotron_parse_modeling.py` in the
//! Nemotron-3.5-Parse model repository; see the OpenMDW-1.1 terms in the model card.

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{ops, Embedding, Linear, Module, VarBuilder};
use std::path::Path;
use tokenizers::Tokenizer;

use super::normalization::ModelLayerNorm;

#[derive(Clone, Debug)]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub layers: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub ffn_size: usize,
    pub max_sequence_length: usize,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub scale_embedding: bool,
    pub repetition_penalty: f64,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            vocab_size: 72_512,
            hidden_size: 1_024,
            layers: 10,
            query_heads: 16,
            kv_heads: 8,
            ffn_size: 4_096,
            max_sequence_length: 16_384,
            decoder_start_token_id: 2,
            eos_token_id: 2,
            scale_embedding: true,
            repetition_penalty: 1.1,
        }
    }
}

impl DecoderConfig {
    fn head_size(&self) -> Result<usize> {
        if self.query_heads == 0 || self.kv_heads == 0 || self.hidden_size % self.query_heads != 0 {
            bail!("invalid Nemotron decoder head configuration");
        }
        if self.query_heads % self.kv_heads != 0 {
            bail!("query head count must be divisible by key/value head count");
        }
        Ok(self.hidden_size / self.query_heads)
    }
}

pub struct CandleDecoder {
    config: DecoderConfig,
    embedding: Embedding,
    embedding_norm: ModelLayerNorm,
    layers: Vec<DecoderLayer>,
    final_norm: ModelLayerNorm,
    device: Device,
}

struct DecoderLayer {
    self_attn_norm: ModelLayerNorm,
    attention: GqaAttention,
    final_norm: ModelLayerNorm,
    fc1: Linear,
    fc2: Linear,
}

struct GqaAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    query_heads: usize,
    kv_heads: usize,
    head_size: usize,
}

struct KvCache {
    key: Tensor,
    value: Tensor,
}

impl CandleDecoder {
    pub fn new(vb: VarBuilder, config: DecoderConfig) -> Result<Self> {
        let head_size = config.head_size()?;
        let embedding = candle_nn::embedding(
            config.vocab_size,
            config.hidden_size,
            vb.pp("decoder.embed_tokens"),
        )?;
        let embedding_norm = ModelLayerNorm::new(
            config.hidden_size,
            1e-5,
            vb.pp("decoder.layernorm_embedding"),
        )?;
        let final_norm =
            ModelLayerNorm::new(config.hidden_size, 1e-5, vb.pp("decoder.layer_norm"))?;
        let mut layers = Vec::with_capacity(config.layers);
        for index in 0..config.layers {
            let root = vb.pp("decoder").pp("layers").pp(index);
            let attention_root = root.pp("self_attn");
            let attention = GqaAttention {
                q_proj: candle_nn::linear(
                    config.hidden_size,
                    config.hidden_size,
                    attention_root.pp("q_proj"),
                )?,
                k_proj: candle_nn::linear(
                    config.hidden_size,
                    config.kv_heads * head_size,
                    attention_root.pp("k_proj"),
                )?,
                v_proj: candle_nn::linear(
                    config.hidden_size,
                    config.kv_heads * head_size,
                    attention_root.pp("v_proj"),
                )?,
                out_proj: candle_nn::linear(
                    config.hidden_size,
                    config.hidden_size,
                    attention_root.pp("out_proj"),
                )?,
                query_heads: config.query_heads,
                kv_heads: config.kv_heads,
                head_size,
            };
            layers.push(DecoderLayer {
                self_attn_norm: ModelLayerNorm::new(
                    config.hidden_size,
                    1e-5,
                    root.pp("self_attn_layer_norm"),
                )?,
                attention,
                final_norm: ModelLayerNorm::new(
                    config.hidden_size,
                    1e-5,
                    root.pp("final_layer_norm"),
                )?,
                fc1: candle_nn::linear(config.hidden_size, config.ffn_size, root.pp("fc1"))?,
                fc2: candle_nn::linear(config.ffn_size, config.hidden_size, root.pp("fc2"))?,
            });
        }
        let device = vb.device().clone();
        Ok(Self {
            config,
            embedding,
            embedding_norm,
            layers,
            final_norm,
            device,
        })
    }

    /// Load the BF16 checkpoint created by `nemotron-parse-rs fetch` and its tokenizer.
    pub fn from_dir(model_dir: &Path, device: &Device) -> Result<(Self, Tokenizer)> {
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
        // SAFETY: the read-only mapping is owned by Candle's VarBuilder and remains valid
        // for the lifetime of all tensors it loads.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::BF16, device) }
            .context("opening the BF16 Nemotron checkpoint with Candle")?;
        let decoder = Self::new(vb, DecoderConfig::default())?;
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|error| anyhow::anyhow!("loading tokenizer: {error}"))?;
        Ok((decoder, tokenizer))
    }

    /// Greedy generation from a `[1, visual_tokens, hidden_size]` visual-prefix tensor.
    /// The model's image encoder must create this prefix before this method can be used.
    pub fn generate_from_visual_prefix(
        &self,
        visual_prefix: &Tensor,
        prompt: &str,
        tokenizer: &Tokenizer,
        max_new_tokens: usize,
    ) -> Result<String> {
        let (batch, visual_tokens, hidden) = visual_prefix.dims3()?;
        if batch != 1 || hidden != self.config.hidden_size {
            bail!(
                "visual prefix must have shape [1, tokens, {}]",
                self.config.hidden_size
            );
        }
        if visual_prefix.device().is_cpu() != self.device.is_cpu()
            || visual_prefix.device().is_cuda() != self.device.is_cuda()
            || visual_prefix.device().is_metal() != self.device.is_metal()
        {
            bail!("visual prefix and decoder must be on the same device");
        }
        let encoding = tokenizer
            .encode(prompt, false)
            .map_err(|error| anyhow::anyhow!("tokenizing task prompt: {error}"))?;
        let prompt_ids = encoding.get_ids();
        if prompt_ids.is_empty() {
            bail!("task prompt produced no tokenizer IDs");
        }
        let initial_len = visual_tokens + prompt_ids.len();
        if initial_len > self.config.max_sequence_length {
            bail!(
                "visual prefix and task prompt exceed the {} token context",
                self.config.max_sequence_length
            );
        }
        let prompt_embeddings = self.embed_ids(prompt_ids)?;
        let mut embeddings = Tensor::cat(&[visual_prefix, &prompt_embeddings], 1)?;
        let (mut logits, mut cache) = self.prefill_last(&embeddings)?;
        let mut generated = Vec::with_capacity(max_new_tokens.min(512));
        let mut predicted_ids = Vec::with_capacity(max_new_tokens.min(512));
        for _ in 0..max_new_tokens {
            let last_position = logits.dim(1)? - 1;
            let mut scores = logits.i((0, last_position))?;
            if self.config.repetition_penalty != 1.0 {
                let history = prompt_ids
                    .iter()
                    .chain(generated.iter())
                    .copied()
                    .collect::<Vec<_>>();
                scores =
                    apply_repetition_penalty(&scores, &history, self.config.repetition_penalty)?;
            }
            let next_id = scores.argmax(0)?.to_scalar::<u32>()?;
            predicted_ids.push(next_id);
            if next_id == self.config.eos_token_id {
                break;
            }
            generated.push(next_id);
            if generated.len() >= max_new_tokens
                || visual_tokens + prompt_ids.len() + generated.len()
                    >= self.config.max_sequence_length
            {
                break;
            }
            let next_embedding = self.embed_ids(&[next_id])?;
            embeddings = next_embedding;
            (logits, cache) = self.decode_one(&embeddings, cache)?;
        }
        if std::env::var_os("NEMOTRON_DEBUG_TOKEN_IDS").is_some() {
            eprintln!("NEMOTRON_GENERATED_TOKEN_IDS={predicted_ids:?}");
        }
        tokenizer
            .decode(&generated, false)
            .map_err(|error| anyhow::anyhow!("decoding generated tokenizer IDs: {error}"))
    }

    fn embed_ids(&self, ids: &[u32]) -> Result<Tensor> {
        let input = Tensor::from_vec(ids.to_vec(), (1, ids.len()), &self.device)?;
        let mut embedded = self.embedding.forward(&input)?;
        if self.config.scale_embedding {
            embedded = (embedded * (self.config.hidden_size as f64).sqrt())?;
        }
        Ok(embedded)
    }

    fn prefill_last(&self, embeddings: &Tensor) -> Result<(Tensor, Vec<KvCache>)> {
        self.prefill_with_logits(embeddings, true)
    }

    fn prefill_with_logits(
        &self,
        embeddings: &Tensor,
        last_only: bool,
    ) -> Result<(Tensor, Vec<KvCache>)> {
        let mut hidden = self.embedding_norm.forward(embeddings)?;
        let mut cache = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (next, layer_cache) = layer.forward(&hidden, None)?;
            hidden = next;
            cache.push(layer_cache);
        }
        let logits = if last_only {
            self.logits_last(&hidden)?
        } else {
            self.logits(&hidden)?
        };
        Ok((logits, cache))
    }

    fn decode_one(
        &self,
        embeddings: &Tensor,
        cache: Vec<KvCache>,
    ) -> Result<(Tensor, Vec<KvCache>)> {
        let mut hidden = self.embedding_norm.forward(embeddings)?;
        let mut next_cache = Vec::with_capacity(self.layers.len());
        for (layer, past) in self.layers.iter().zip(cache.iter()) {
            let (next, updated) = layer.forward(&hidden, Some(past))?;
            hidden = next;
            next_cache.push(updated);
        }
        Ok((self.logits(&hidden)?, next_cache))
    }

    fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let hidden = self.final_norm.forward(hidden)?;
        self.project_logits(&hidden)
    }

    fn logits_last(&self, hidden: &Tensor) -> Result<Tensor> {
        let sequence = hidden.dim(1)?;
        if sequence == 0 {
            bail!("decoder cannot project logits for an empty prefill");
        }
        let last = hidden.narrow(1, sequence - 1, 1)?;
        let last = self.final_norm.forward(&last)?;
        self.project_logits(&last)
    }

    fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let (batch, sequence, hidden_size) = hidden.dims3()?;
        Ok(hidden
            .reshape((batch * sequence, hidden_size))?
            .matmul(&self.embedding.embeddings().t()?)?
            .reshape((batch, sequence, self.config.vocab_size))?)
    }
}

fn apply_repetition_penalty(scores: &Tensor, history: &[u32], penalty: f64) -> Result<Tensor> {
    if penalty == 1.0 || history.is_empty() {
        return Ok(scores.clone());
    }
    if !penalty.is_finite() || penalty <= 0.0 {
        bail!("repetition penalty must be finite and positive");
    }
    let ids = Tensor::from_vec(history.to_vec(), (history.len(),), scores.device())?;
    let previous = scores.index_select(&ids, 0)?;
    let penalized = previous
        .lt(0.0f64)?
        .where_cond(&(&previous * penalty)?, &(&previous / penalty)?)?;
    scores.scatter(&ids, &penalized, 0).map_err(Into::into)
}

impl DecoderLayer {
    fn forward(&self, hidden: &Tensor, past: Option<&KvCache>) -> Result<(Tensor, KvCache)> {
        let (attention, cache) = self
            .attention
            .forward(&self.self_attn_norm.forward(hidden)?, past)?;
        let residual = hidden.broadcast_add(&attention)?;
        let mlp_input = self.final_norm.forward(&residual)?;
        let mlp = self
            .fc2
            .forward(&self.fc1.forward(&mlp_input)?.gelu_erf()?)?;
        Ok((residual.broadcast_add(&mlp)?, cache))
    }
}

impl GqaAttention {
    fn forward(&self, hidden: &Tensor, past: Option<&KvCache>) -> Result<(Tensor, KvCache)> {
        let (batch, query_len, _) = hidden.dims3()?;
        let q = self
            .q_proj
            .forward(hidden)?
            .reshape((batch, query_len, self.query_heads, self.head_size))?
            .transpose(1, 2)?;
        let current_k = self
            .k_proj
            .forward(hidden)?
            .reshape((batch, query_len, self.kv_heads, self.head_size))?
            .transpose(1, 2)?;
        let current_v = self
            .v_proj
            .forward(hidden)?
            .reshape((batch, query_len, self.kv_heads, self.head_size))?
            .transpose(1, 2)?;
        let (key_cache, value_cache) = match past {
            Some(past) => (
                Tensor::cat(&[&past.key, &current_k], 2)?,
                Tensor::cat(&[&past.value, &current_v], 2)?,
            ),
            None => (current_k.clone(), current_v.clone()),
        };
        let kv_len = key_cache.dim(2)?;
        if q.device().is_cuda() {
            #[cfg(feature = "cuda")]
            {
                // Candle FlashAttention accepts and returns [batch, sequence,
                // heads, head_dim]. The KV cache remains [batch, heads,
                // sequence, head_dim], so only its inputs need transposing.
                let output = candle_flash_attn::flash_attn(
                    &q.transpose(1, 2)?,
                    &key_cache.transpose(1, 2)?,
                    &value_cache.transpose(1, 2)?,
                    1.0 / (self.head_size as f32).sqrt(),
                    past.is_none() && query_len > 1,
                )?
                .reshape((batch, query_len, self.query_heads * self.head_size))?;
                return Ok((
                    self.out_proj.forward(&output)?,
                    KvCache {
                        key: key_cache,
                        value: value_cache,
                    },
                ));
            }
            #[cfg(not(feature = "cuda"))]
            bail!("CUDA decoder execution requires a build with --features cuda");
        }
        let repeat_ids = (0..self.query_heads)
            .map(|head| (head / (self.query_heads / self.kv_heads)) as u32)
            .collect::<Vec<_>>();
        let repeat_ids = Tensor::from_vec(repeat_ids, (self.query_heads,), hidden.device())?;
        let key = key_cache.contiguous()?.index_select(&repeat_ids, 1)?;
        let value = value_cache.contiguous()?.index_select(&repeat_ids, 1)?;
        let mut outputs = Vec::with_capacity(query_len.div_ceil(64));
        let past_len = kv_len - query_len;
        for start in (0..query_len).step_by(64) {
            let count = (query_len - start).min(64);
            let query = q.narrow(2, start, count)?;
            let mut scores = (query.matmul(&key.transpose(2, 3)?)?
                * (1.0 / (self.head_size as f64).sqrt()))?
            .to_dtype(DType::F32)?;
            if past.is_none() {
                let allowed_values = (0..count)
                    .flat_map(|row| {
                        (0..kv_len).map(move |column| {
                            if column <= past_len + start + row {
                                1.0f32
                            } else {
                                0.0f32
                            }
                        })
                    })
                    .collect::<Vec<_>>();
                let allowed =
                    Tensor::from_vec(allowed_values, (1, 1, count, kv_len), hidden.device())?
                        .eq(1f32)?
                        .broadcast_as((batch, self.query_heads, count, kv_len))?;
                let masked =
                    Tensor::full(f32::NEG_INFINITY, scores.shape().clone(), hidden.device())?;
                scores = allowed.where_cond(&scores, &masked)?;
            }
            let probabilities = ops::softmax_last_dim(&scores)?.to_dtype(value.dtype())?;
            outputs.push(probabilities.matmul(&value)?);
        }
        let attended = Tensor::cat(&outputs, 2)?.transpose(1, 2)?.reshape((
            batch,
            query_len,
            self.query_heads * self.head_size,
        ))?;
        let output = self.out_proj.forward(&attended)?;
        Ok((
            output,
            KvCache {
                key: key_cache,
                value: value_cache,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use std::collections::HashMap;

    fn put_linear(
        weights: &mut HashMap<String, Tensor>,
        path: &str,
        input: usize,
        output: usize,
    ) -> Result<()> {
        weights.insert(
            format!("{path}.weight"),
            Tensor::zeros((output, input), DType::F32, &Device::Cpu)?,
        );
        weights.insert(
            format!("{path}.bias"),
            Tensor::zeros(output, DType::F32, &Device::Cpu)?,
        );
        Ok(())
    }

    fn put_norm(weights: &mut HashMap<String, Tensor>, path: &str, size: usize) -> Result<()> {
        weights.insert(
            format!("{path}.weight"),
            Tensor::ones(size, DType::F32, &Device::Cpu)?,
        );
        weights.insert(
            format!("{path}.bias"),
            Tensor::zeros(size, DType::F32, &Device::Cpu)?,
        );
        Ok(())
    }

    #[test]
    fn repetition_penalty_matches_bf16_transformers_rule() -> Result<()> {
        let scores = Tensor::from_vec(vec![-2.0f32, -1.0, 0.0, 1.0, 2.0], (5,), &Device::Cpu)?
            .to_dtype(DType::BF16)?;
        let adjusted = apply_repetition_penalty(&scores, &[0, 3, 3], 1.1)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let expected_negative = bf16::from_f32(-2.0 * 1.1).to_f32();
        let expected_positive = bf16::from_f32(1.0 / 1.1).to_f32();
        assert_eq!(
            adjusted,
            vec![expected_negative, -1.0, 0.0, expected_positive, 2.0]
        );
        Ok(())
    }

    #[test]
    fn loads_decoder_weights_and_runs_causal_forward() -> Result<()> {
        let config = DecoderConfig {
            vocab_size: 16,
            hidden_size: 8,
            layers: 2,
            query_heads: 2,
            kv_heads: 1,
            ffn_size: 16,
            max_sequence_length: 64,
            decoder_start_token_id: 2,
            eos_token_id: 2,
            scale_embedding: true,
            repetition_penalty: 1.1,
        };
        let mut weights = HashMap::new();
        weights.insert(
            "decoder.embed_tokens.weight".into(),
            Tensor::from_vec(
                (0..16 * 8)
                    .map(|index| ((index % 17) as f32 - 8.0) / 16.0)
                    .collect::<Vec<_>>(),
                (16, 8),
                &Device::Cpu,
            )?,
        );
        put_norm(&mut weights, "decoder.layernorm_embedding", 8)?;
        put_norm(&mut weights, "decoder.layer_norm", 8)?;
        for index in 0..config.layers {
            let root = format!("decoder.layers.{index}");
            put_norm(&mut weights, &format!("{root}.self_attn_layer_norm"), 8)?;
            put_norm(&mut weights, &format!("{root}.final_layer_norm"), 8)?;
            put_linear(&mut weights, &format!("{root}.self_attn.q_proj"), 8, 8)?;
            put_linear(&mut weights, &format!("{root}.self_attn.k_proj"), 8, 4)?;
            put_linear(&mut weights, &format!("{root}.self_attn.v_proj"), 8, 4)?;
            put_linear(&mut weights, &format!("{root}.self_attn.out_proj"), 8, 8)?;
            put_linear(&mut weights, &format!("{root}.fc1"), 8, 16)?;
            put_linear(&mut weights, &format!("{root}.fc2"), 16, 8)?;
        }
        let vb = VarBuilder::from_tensors(weights, DType::F32, &Device::Cpu);
        let decoder = CandleDecoder::new(vb, config)?;
        let embeddings = Tensor::from_vec(
            (0..4 * 8)
                .map(|index| ((index % 11) as f32 - 5.0) / 8.0)
                .collect::<Vec<_>>(),
            (1, 4, 8),
            &Device::Cpu,
        )?;
        let (logits, cache) = decoder.prefill_with_logits(&embeddings, false)?;
        assert_eq!(logits.dims(), &[1, 4, 16]);
        let (last_logits, _) = decoder.prefill_last(&embeddings)?;
        assert_eq!(last_logits.dims(), &[1, 1, 16]);
        let full_prefill_logits = logits.i((0, 3))?.to_vec1::<f32>()?;
        let last_prefill_logits = last_logits.i((0, 0))?.to_vec1::<f32>()?;
        for (full, last) in full_prefill_logits.iter().zip(last_prefill_logits) {
            assert!(
                (full - last).abs() < 1e-5,
                "full-prefill and last-prefill logits differ: {full} vs {last}"
            );
        }
        assert_eq!(cache.len(), 2);
        assert_eq!(cache[0].key.dims(), &[1, 1, 4, 4]);
        let (next_logits, next_cache) =
            decoder.decode_one(&Tensor::ones((1, 1, 8), DType::F32, &Device::Cpu)?, cache)?;
        assert_eq!(next_logits.dims(), &[1, 1, 16]);
        assert_eq!(next_cache[0].key.dims(), &[1, 1, 5, 4]);
        Ok(())
    }
}
