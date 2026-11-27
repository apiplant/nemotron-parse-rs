//! Shared layer normalization with a CUDA kernel for Candle 0.11.
//!
//! Candle's stock layer-norm custom op has no CUDA forward implementation in
//! the pinned release. Keep its CPU implementation and dispatch CUDA tensors
//! to the same fused kernel from both the vision encoder and text decoder.

use candle_core::{Result, Tensor};
use candle_nn::{LayerNorm, Module, VarBuilder};

#[derive(Clone)]
pub(super) struct ModelLayerNorm {
    inner: LayerNorm,
}

impl ModelLayerNorm {
    pub(super) fn new(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            inner: candle_nn::layer_norm(size, eps, vb)?,
        })
    }
}

impl Module for ModelLayerNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.device().is_cuda() {
            #[cfg(feature = "cuda")]
            {
                let bias = self.inner.bias().ok_or_else(|| {
                    candle_core::Error::Msg("Nemotron layer norm expected affine bias".into())
                })?;
                return super::normalization_cuda::layer_norm(
                    input,
                    self.inner.weight(),
                    bias,
                    self.inner.eps() as f32,
                );
            }
            #[cfg(not(feature = "cuda"))]
            return Err(candle_core::Error::Msg(
                "CUDA layer norm requires a build with --features cuda".into(),
            ));
        }
        self.inner.forward(input)
    }
}
