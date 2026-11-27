//! Hugging Face cache population for the released Nemotron Parse checkpoint.
//! Downloads are written to temporary siblings and renamed only after validation.

use anyhow::{Context, Result, bail};
use half::bf16;
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors, serialize_to_file, tensor::TensorView};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

const REPO: &str = "nvidia/Nemotron-3.5-Parse";
const FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
];

/// Download the target checkpoint metadata and weights into a complete local cache.
/// Set `HF_TOKEN` for gated access; the token is sent only in an authorization header.
pub fn ensure_model_files(model_dir: &Path) -> Result<()> {
    fs::create_dir_all(model_dir).with_context(|| format!("creating {}", model_dir.display()))?;
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(600))
        .build();
    for name in FILES {
        fetch(&agent, name, &model_dir.join(name))?;
    }
    let source = model_dir.join("model.safetensors");
    let converted = model_dir.join("model.bf16.safetensors");
    if !converted
        .metadata()
        .is_ok_and(|metadata| metadata.len() > 0)
    {
        convert_f32_weights_to_bf16(&source, &converted)?;
    }
    Ok(())
}

/// Convert F32 checkpoint tensors to BF16 for Candle's compact inference dtype.
/// Non-F32 tensors (including integer metadata tensors) are kept byte-for-byte.
pub fn convert_f32_weights_to_bf16(source: &Path, destination: &Path) -> Result<()> {
    if destination
        .metadata()
        .is_ok_and(|metadata| metadata.len() > 0)
    {
        return Ok(());
    }
    let source_file =
        File::open(source).with_context(|| format!("opening {}", source.display()))?;
    // SAFETY: the mapping is read-only and remains alive until all views have been serialized.
    let mapped = unsafe { MmapOptions::new().map(&source_file) }
        .with_context(|| format!("mapping {}", source.display()))?;
    let tensors = SafeTensors::deserialize(&mapped).context("reading checkpoint safetensors")?;
    let mut owned = Vec::with_capacity(tensors.len());
    let mut converted_count = 0usize;
    for (name, view) in tensors.iter() {
        let dtype = view.dtype();
        let data = if dtype == Dtype::F32 {
            converted_count += 1;
            view.data()
                .chunks_exact(4)
                .flat_map(|bytes| {
                    let value = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    bf16::from_f32(value).to_bits().to_le_bytes()
                })
                .collect::<Vec<_>>()
        } else {
            view.data().to_vec()
        };
        owned.push((
            name.to_owned(),
            if dtype == Dtype::F32 {
                Dtype::BF16
            } else {
                dtype
            },
            view.shape().to_vec(),
            data,
        ));
    }
    if converted_count == 0 {
        let part = temporary_path(destination);
        if part.exists() {
            fs::remove_file(&part)?;
        }
        fs::copy(source, &part).with_context(|| {
            format!("copying already-converted checkpoint {}", source.display())
        })?;
        File::open(&part)?.sync_all()?;
        fs::rename(&part, destination).with_context(|| {
            format!(
                "moving cached checkpoint {} to {}",
                part.display(),
                destination.display()
            )
        })?;
        eprintln!(
            "Cached checkpoint without dtype conversion: {}",
            destination.display()
        );
        return Ok(());
    }
    let views = owned
        .iter()
        .map(|(name, dtype, shape, data)| {
            Ok((name.clone(), TensorView::new(*dtype, shape.clone(), data)?))
        })
        .collect::<std::result::Result<Vec<_>, safetensors::SafeTensorError>>()?;
    let metadata: HashMap<String, String> = HashMap::from([(
        "apiplant_conversion".into(),
        "F32 tensors converted to BF16 by nemotron-parse-rs".into(),
    )]);
    let part = temporary_path(destination);
    if part.exists() {
        fs::remove_file(&part)?;
    }
    serialize_to_file(views, Some(metadata), &part)
        .context("writing Candle-ready BF16 safetensors")?;
    let size = part.metadata()?.len();
    if size == 0 {
        let _ = fs::remove_file(&part);
        bail!("converted BF16 checkpoint is empty");
    }
    fs::rename(&part, destination).with_context(|| {
        format!(
            "moving converted checkpoint {} to {}",
            part.display(),
            destination.display()
        )
    })?;
    eprintln!(
        "Cached Candle-ready BF16 checkpoint ({converted_count} tensors): {}",
        destination.display()
    );
    Ok(())
}

fn fetch(agent: &ureq::Agent, name: &str, destination: &Path) -> Result<()> {
    if destination
        .metadata()
        .is_ok_and(|metadata| metadata.len() > 0)
    {
        return Ok(());
    }
    let part = temporary_path(destination);
    if part.exists() {
        fs::remove_file(&part)
            .with_context(|| format!("removing incomplete {}", part.display()))?;
    }
    let url = format!("https://huggingface.co/{REPO}/resolve/main/{name}");
    let mut request = agent.get(&url);
    if let Ok(token) = std::env::var("HF_TOKEN") {
        if !token.is_empty() {
            request = request.set("Authorization", &format!("Bearer {token}"));
        }
    }
    eprintln!("Downloading {REPO}/{name}");
    let response = request.call().map_err(|error| {
        let detail = error.to_string();
        if detail.contains("401") || detail.contains("403") {
            anyhow::anyhow!("Hugging Face denied access to {REPO}/{name}; accept its OpenMDW-1.1 terms and set HF_TOKEN if access is gated")
        } else {
            anyhow::anyhow!("downloading {REPO}/{name}: {detail}")
        }
    })?;
    let expected = response
        .header("Content-Length")
        .and_then(|value| value.parse::<u64>().ok());
    let mut file = File::create(&part).with_context(|| format!("creating {}", part.display()))?;
    let mut reader = response.into_reader();
    let mut buffer = [0u8; 256 * 1024];
    loop {
        let count = reader
            .read(&mut buffer)
            .with_context(|| format!("reading {REPO}/{name}"))?;
        if count == 0 {
            break;
        }
        file.write_all(&buffer[..count])
            .with_context(|| format!("writing {}", part.display()))?;
    }
    file.sync_all()
        .with_context(|| format!("syncing {}", part.display()))?;
    let actual = file.metadata()?.len();
    if actual == 0 || expected.is_some_and(|expected| actual != expected) {
        let _ = fs::remove_file(&part);
        bail!("incomplete download for {name}: received {actual} bytes; expected {expected:?}");
    }
    fs::rename(&part, destination)
        .with_context(|| format!("moving {} to {}", part.display(), destination.display()))?;
    Ok(())
}

fn temporary_path(destination: &Path) -> PathBuf {
    let mut name = destination.as_os_str().to_owned();
    name.push(".part");
    PathBuf::from(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    #[test]
    fn converts_f32_tensors_to_bf16_and_keeps_the_shape() -> Result<()> {
        let base = std::env::temp_dir().join(format!("nemotron-convert-{}", std::process::id()));
        let source = base.with_extension("safetensors");
        let destination = base.with_extension("bf16.safetensors");
        let values = [1.25f32, -0.5f32];
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let view = TensorView::new(Dtype::F32, vec![2], &bytes)?;
        serialize_to_file([("weight", &view)], None, &source)?;
        convert_f32_weights_to_bf16(&source, &destination)?;
        let data = fs::read(&destination)?;
        let converted = SafeTensors::deserialize(&data)?;
        let weight = converted.tensor("weight")?;
        assert_eq!(weight.dtype(), Dtype::BF16);
        assert_eq!(weight.shape(), &[2]);
        let actual = weight
            .data()
            .chunks_exact(2)
            .map(|raw| bf16::from_bits(u16::from_le_bytes([raw[0], raw[1]])).to_f32())
            .collect::<Vec<_>>();
        assert_eq!(actual, vec![1.25, -0.5]);
        let _ = fs::remove_file(source);
        let _ = fs::remove_file(destination);
        Ok(())
    }

    #[test]
    fn copies_checkpoint_when_it_has_no_f32_tensors() -> Result<()> {
        let base = std::env::temp_dir().join(format!("nemotron-preserve-{}", std::process::id()));
        let source = base.with_extension("source.safetensors");
        let destination = base.with_extension("cached.safetensors");
        let values = [0x3f80u16, 0xbf00u16];
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let view = TensorView::new(Dtype::BF16, vec![2], &bytes)?;
        serialize_to_file([("weight", &view)], None, &source)?;
        convert_f32_weights_to_bf16(&source, &destination)?;
        assert_eq!(fs::read(&source)?, fs::read(&destination)?);
        let _ = fs::remove_file(source);
        let _ = fs::remove_file(destination);
        Ok(())
    }
}
