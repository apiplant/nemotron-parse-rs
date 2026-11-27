//! CUDA gather kernel for the width-strided convolution in the vision neck.
//!
//! The reference path builds four selected-column tensors and stacks them.
//! This kernel writes the same `[row, output-column, channel, kernel-column]`
//! matrix in one launch, which Candle then feeds to its optimized matmul.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

use candle_core::{
    CudaStorage, CustomOp1, DType, Layout, Shape, Tensor,
    backend::BackendStorage,
    cuda_backend::{CudaDType, cudarc},
};
use cudarc::{
    driver::{CudaContext, CudaModule, LaunchConfig, PushKernelArg},
    nvrtc,
};
use half::bf16;

const CUDA_SOURCE: &str = include_str!("vision.cu");
const THREADS: u32 = 256;
static MODULES: OnceLock<Mutex<HashMap<usize, Arc<CudaModule>>>> = OnceLock::new();

pub(super) fn pack_conv2_windows(
    input: &Tensor,
    rows: usize,
    cols: usize,
) -> candle_core::Result<Tensor> {
    let (batch, channels, input_rows, input_cols) = input.dims4()?;
    if batch != 1 || input_rows != rows || input_cols != cols || cols % 4 != 0 {
        return Err(candle_core::Error::Msg(
            "Nemotron CUDA neck pack received invalid dimensions".into(),
        ));
    }
    let input = input.contiguous()?;
    input.apply_op1_no_bwd(&PackConv2WindowsOp {
        channels: channels as i32,
        rows: rows as i32,
        cols: cols as i32,
    })
}

struct PackConv2WindowsOp {
    channels: i32,
    rows: i32,
    cols: i32,
}

impl CustomOp1 for PackConv2WindowsOp {
    fn name(&self) -> &'static str {
        "nemotron_cuda_pack_conv2_windows"
    }

    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "Nemotron CUDA neck pack received CPU input".into(),
        ))
    }

    fn cuda_fwd(
        &self,
        storage: &CudaStorage,
        layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        self.forward_cuda(storage, layout)
            .map_err(|error| candle_core::Error::Msg(format!("{}: {error:#}", self.name())))
    }
}

impl PackConv2WindowsOp {
    fn forward_cuda(
        &self,
        storage: &CudaStorage,
        layout: &Layout,
    ) -> anyhow::Result<(CudaStorage, Shape)> {
        if storage.dtype() != DType::BF16
            || !layout.is_contiguous()
            || layout.start_offset() != 0
            || layout.shape().elem_count() != (self.channels * self.rows * self.cols) as usize
        {
            anyhow::bail!("neck pack expects contiguous BF16 [1, channels, rows, cols]");
        }
        let input = storage.as_cuda_slice::<bf16>()?;
        let cuda = &storage.device;
        let stream = cuda.cuda_stream();
        let module = module_for(stream.context())?;
        let kernel = module.load_function("nemotron_pack_conv2_windows_bf16")?;
        let width_out = self.cols / 4;
        let elements = (self.rows * width_out * self.channels * 4) as usize;
        let mut output = unsafe { cuda.alloc::<bf16>(elements) }?;
        let mut builder = stream.launch_builder(&kernel);
        builder
            .arg(input)
            .arg(&mut output)
            .arg(&self.channels)
            .arg(&self.rows)
            .arg(&self.cols);
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (elements.div_ceil(THREADS as usize) as u32, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }?;
        Ok((
            <bf16 as CudaDType>::wrap_cuda_slice(output, cuda.clone()),
            Shape::from((
                self.rows as usize * width_out as usize,
                self.channels as usize * 4,
            )),
        ))
    }
}

fn module_for(context: &Arc<CudaContext>) -> anyhow::Result<Arc<CudaModule>> {
    let modules = MODULES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut modules = modules
        .lock()
        .map_err(|_| anyhow::anyhow!("Nemotron CUDA vision module cache poisoned"))?;
    if let Some(module) = modules.get(&context.ordinal()) {
        return Ok(module.clone());
    }
    let ptx = nvrtc::compile_ptx(CUDA_SOURCE)?;
    let module = context.load_module(ptx)?;
    modules.insert(context.ordinal(), module.clone());
    Ok(module)
}
