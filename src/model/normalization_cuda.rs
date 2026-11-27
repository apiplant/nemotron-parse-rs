//! Fused BF16 layer norm used by every Nemotron CUDA transformer block.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

use candle_core::{
    CudaStorage, CustomOp3, DType, Layout, Shape, Tensor,
    backend::BackendStorage,
    cuda_backend::{CudaDType, cudarc},
};
use cudarc::{
    driver::{CudaContext, CudaModule, LaunchConfig, PushKernelArg},
    nvrtc,
};
use half::bf16;

const CUDA_SOURCE: &str = include_str!("normalization.cu");
const THREADS: u32 = 256;
static MODULES: OnceLock<Mutex<HashMap<usize, Arc<CudaModule>>>> = OnceLock::new();

pub(super) fn layer_norm(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> candle_core::Result<Tensor> {
    let hidden = input.dim(candle_core::D::Minus1)?;
    if hidden == 0 || input.elem_count() % hidden != 0 {
        return Err(candle_core::Error::Msg(
            "Nemotron CUDA layer norm received an invalid shape".into(),
        ));
    }
    if input.dtype() != DType::BF16 || weight.dtype() != DType::BF16 || bias.dtype() != DType::BF16
    {
        return Err(candle_core::Error::Msg(
            "Nemotron CUDA layer norm currently expects BF16 tensors".into(),
        ));
    }
    let input = input.contiguous()?;
    let weight = weight.contiguous()?;
    let bias = bias.contiguous()?;
    input.apply_op3_no_bwd(
        &weight,
        &bias,
        &LayerNormOp {
            rows: (input.elem_count() / hidden) as i32,
            hidden: hidden as i32,
            eps,
        },
    )
}

struct LayerNormOp {
    rows: i32,
    hidden: i32,
    eps: f32,
}

impl CustomOp3 for LayerNormOp {
    fn name(&self) -> &'static str {
        "nemotron_fused_layer_norm_bf16"
    }

    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "Nemotron CUDA layer norm received CPU tensors".into(),
        ))
    }

    fn cuda_fwd(
        &self,
        input: &CudaStorage,
        input_layout: &Layout,
        weight: &CudaStorage,
        weight_layout: &Layout,
        bias: &CudaStorage,
        bias_layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        self.forward_cuda(
            input,
            input_layout,
            weight,
            weight_layout,
            bias,
            bias_layout,
        )
        .map_err(|error| candle_core::Error::Msg(format!("{}: {error:#}", self.name())))
    }
}

impl LayerNormOp {
    fn forward_cuda(
        &self,
        input: &CudaStorage,
        input_layout: &Layout,
        weight: &CudaStorage,
        weight_layout: &Layout,
        bias: &CudaStorage,
        bias_layout: &Layout,
    ) -> anyhow::Result<(CudaStorage, Shape)> {
        if input.dtype() != DType::BF16
            || weight.dtype() != DType::BF16
            || bias.dtype() != DType::BF16
        {
            anyhow::bail!("expected BF16 input, affine weight, and affine bias");
        }
        if !input_layout.is_contiguous()
            || !weight_layout.is_contiguous()
            || !bias_layout.is_contiguous()
            || weight_layout.shape().elem_count() != self.hidden as usize
            || bias_layout.shape().elem_count() != self.hidden as usize
            || input_layout.shape().elem_count() != (self.rows * self.hidden) as usize
        {
            anyhow::bail!("layer norm expects contiguous tensors with matching final dimensions");
        }

        let input_slice = input.as_cuda_slice::<bf16>()?;
        let weight_slice = weight.as_cuda_slice::<bf16>()?;
        let bias_slice = bias.as_cuda_slice::<bf16>()?;
        // Candle considers a contiguous narrow/slice tensor contiguous even when
        // its first element is at a nonzero storage offset. Pass a bounded view
        // starting at each layout's offset so the kernel sees the tensor's
        // logical first element without forcing a device-to-device copy.
        let input_len = (self.rows * self.hidden) as usize;
        let input_view = input_slice
            .try_slice(input_layout.start_offset()..input_layout.start_offset() + input_len)
            .ok_or_else(|| anyhow::anyhow!("input layer-norm view exceeds CUDA storage"))?;
        let weight_view = weight_slice
            .try_slice(
                weight_layout.start_offset()..weight_layout.start_offset() + self.hidden as usize,
            )
            .ok_or_else(|| anyhow::anyhow!("weight layer-norm view exceeds CUDA storage"))?;
        let bias_view = bias_slice
            .try_slice(
                bias_layout.start_offset()..bias_layout.start_offset() + self.hidden as usize,
            )
            .ok_or_else(|| anyhow::anyhow!("bias layer-norm view exceeds CUDA storage"))?;
        let cuda = &input.device;
        let stream = cuda.cuda_stream();
        let module = module_for(stream.context())?;
        let kernel = module.load_function("nemotron_layer_norm_bf16")?;
        let mut output = unsafe { cuda.alloc::<bf16>((self.rows * self.hidden) as usize) }?;
        let mut builder = stream.launch_builder(&kernel);
        builder
            .arg(&input_view)
            .arg(&weight_view)
            .arg(&bias_view)
            .arg(&mut output)
            .arg(&self.hidden)
            .arg(&self.eps);
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.rows as u32, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }?;
        Ok((
            <bf16 as CudaDType>::wrap_cuda_slice(output, cuda.clone()),
            input_layout.shape().clone(),
        ))
    }
}

fn module_for(context: &Arc<CudaContext>) -> anyhow::Result<Arc<CudaModule>> {
    let modules = MODULES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut modules = modules
        .lock()
        .map_err(|_| anyhow::anyhow!("Nemotron CUDA layer-norm module cache poisoned"))?;
    if let Some(module) = modules.get(&context.ordinal()) {
        return Ok(module.clone());
    }
    let ptx = nvrtc::compile_ptx(CUDA_SOURCE)?;
    let module = context.load_module(ptx)?;
    modules.insert(context.ordinal(), module.clone());
    Ok(module)
}
