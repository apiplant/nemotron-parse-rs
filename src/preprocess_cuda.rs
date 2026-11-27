//! CUDA implementation of the NaViT patchify/normalize preprocessor.
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{Context, Result, bail};
use candle_core::{
    CudaStorage, CustomOp1, DType, Device, Layout, Shape, Tensor,
    backend::BackendStorage,
    cuda_backend::{CudaDType, cudarc},
};
use cudarc::{
    driver::{CudaContext, CudaModule, LaunchConfig, PushKernelArg},
    nvrtc,
};
use image::RgbImage;

const CUDA_SOURCE: &str = include_str!("preprocess/patchify.cu");
const BLOCK: u32 = 256;
static MODULES: OnceLock<Mutex<HashMap<usize, Arc<CudaModule>>>> = OnceLock::new();

pub(super) fn patchify(image: RgbImage) -> Result<Vec<f32>> {
    let device = Device::new_cuda(0).context("opening CUDA device 0 for patchify")?;
    patchify_tensor(image, &device)?
        .flatten_all()?
        .to_vec1::<f32>()
        .context("copying CUDA patch tensor to host")
}

pub(super) fn patchify_tensor(image: RgbImage, device: &Device) -> Result<Tensor> {
    let width = image.width();
    let height = image.height();
    let tensor = Tensor::from_vec(
        image.into_raw(),
        (height as usize, width as usize, 3),
        device,
    )?;
    let patches = tensor.apply_op1_no_bwd(&PatchifyOp { height, width })?;
    Ok(patches)
}

struct PatchifyOp {
    height: u32,
    width: u32,
}

impl CustomOp1 for PatchifyOp {
    fn name(&self) -> &'static str {
        "nemotron_navit_patchify"
    }

    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "Nemotron CUDA patchify received CPU input".into(),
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

impl PatchifyOp {
    fn forward_cuda(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        if storage.dtype() != DType::U8 || !layout.is_contiguous() || layout.start_offset() != 0 {
            bail!("patchify expects contiguous uint8 RGB input");
        }
        if self.width % 16 != 0
            || self.height % 16 != 0
            || layout.shape().elem_count() != (self.width * self.height * 3) as usize
        {
            bail!("patchify input size is not aligned to the 16x16 patch grid");
        }
        let input = u8::as_cuda_slice(storage).context("reading RGB CUDA input")?;
        let cuda = &storage.device;
        let stream = cuda.cuda_stream();
        let module =
            module_for(stream.context()).context("loading Nemotron CUDA patchify kernel")?;
        let patch_count = (self.width as usize / 16) * (self.height as usize / 16);
        let output_elements = patch_count * 768;
        let mut output = unsafe { cuda.alloc::<f32>(output_elements) }
            .context("allocating normalized CUDA patch tensor")?;
        let kernel = module
            .load_function("nemotron_patchify_rgb")
            .context("loading Nemotron patchify kernel function")?;
        let width = self.width as i32;
        let height = self.height as i32;
        let total = output_elements as i32;
        let mut builder = stream.launch_builder(&kernel);
        builder
            .arg(input)
            .arg(&mut output)
            .arg(&width)
            .arg(&height)
            .arg(&total);
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (output_elements.div_ceil(BLOCK as usize) as u32, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .context("launching Nemotron patchify kernel")?;
        Ok((
            <f32 as CudaDType>::wrap_cuda_slice(output, cuda.clone()),
            Shape::from((patch_count, 768)),
        ))
    }
}

fn module_for(context: &Arc<CudaContext>) -> Result<Arc<CudaModule>> {
    let modules = MODULES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut modules = modules
        .lock()
        .map_err(|_| anyhow::anyhow!("CUDA patchify module cache poisoned"))?;
    if let Some(module) = modules.get(&context.ordinal()) {
        return Ok(module.clone());
    }
    let ptx =
        nvrtc::compile_ptx(CUDA_SOURCE).context("compiling CUDA patchify kernel with NVRTC")?;
    let module = context
        .load_module(ptx)
        .context("loading CUDA patchify PTX module")?;
    modules.insert(context.ordinal(), module.clone());
    Ok(module)
}
