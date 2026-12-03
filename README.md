# nemotron-parse-rs

[Project site](https://nemotron-parse-rs.apiplant.com/) · [Examples](https://nemotron-parse-rs.apiplant.com/examples) · [Documentation](https://nemotron-parse-rs.apiplant.com/docs)

Rust CLI, local ntex API, and SolidJS interface for [NVIDIA Nemotron 3.5 Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse).

This project has a native Candle execution path for the released model: NaViT preprocessing, the 27-block C-RADIOv4-SO400M vision encoder and neck, the causal GQA decoder, greedy token generation, and output parsing. On an RTX 4090, one 64×16 fixture produced the same six generated IDs in the CUDA Rust CLI and BF16 Transformers reference, including EOS, and one parsed `Page-footer` block with no warnings. Ten warm Python in-process requests measured 18.815 ms median (18.458–19.117 ms); ten warm Rust `/parse` requests measured 9.724 ms median (9.346–11.145 ms). These timings cover one tiny fixture and have different request boundaries; they do not establish general performance or model-wide output parity. See [port status](docs/candle-port-status.md) and [performance status](docs/performance.md).

The runtime is one Rust executable. It serves the embedded SolidJS tool and owns model loading and inference; it does not launch Python, Node, ONNX Runtime, vLLM, or another model service. Model weights are downloaded into a cache separately and are not bundled into the executable.

## Install

Install the CPU build with Homebrew, apt, or pacman. Add the signed ApiPlant
repository once for apt or pacman. The model downloads separately when you run
`nemotron-parse-rs fetch`.

### Homebrew

macOS Apple Silicon and Linux:

```sh
brew tap apiplant/tap
brew install apiplant/tap/nemotron-parse-rs
```

### Debian and Ubuntu

```sh
curl -fsSL https://apt.apiplant.com/apiplant-archive-keyring.gpg | sudo tee /usr/share/keyrings/apiplant.gpg >/dev/null
echo 'deb [signed-by=/usr/share/keyrings/apiplant.gpg] https://apt.apiplant.com stable main' | sudo tee /etc/apt/sources.list.d/apiplant.list >/dev/null
sudo apt update
sudo apt install nemotron-parse-rs
```

On Linux x86_64, install `nemotron-parse-rs-cuda` instead for the CUDA build.
It requires a compatible NVIDIA driver and CUDA runtime.

### Arch Linux

```sh
curl -fsSL https://apiplant.github.io/pacman/apiplant.gpg -o /tmp/apiplant.gpg
keyid=$(gpg --show-keys --with-colons /tmp/apiplant.gpg | awk -F: '/^pub:/ {print $5; exit}')
sudo pacman-key --add /tmp/apiplant.gpg
sudo pacman-key --finger "$keyid" && sudo pacman-key --lsign-key "$keyid"
printf '\n[apiplant]\nSigLevel = Required DatabaseOptional\nServer = https://apiplant.github.io/pacman/$arch\n' | sudo tee -a /etc/pacman.conf >/dev/null
sudo pacman -Sy nemotron-parse-rs
```

Install `nemotron-parse-rs-cuda` on Arch Linux x86_64 for CUDA support. CPU and
CUDA release archives are also available on the [GitHub releases page](https://github.com/apiplant/nemotron-parse-rs/releases).

## Commands

Download the public model and build the BF16 Candle cache with the Rust converter:

```sh
nemotron-parse-rs fetch
```

Parse an image to JSON. CUDA feature builds use CUDA automatically when available; other builds use CPU:

```sh
nemotron-parse-rs parse page.png > page.json
nemotron-parse-rs parse document.pdf > document.json
nemotron-parse-rs parse document.pdf --page 2 > page-2.json
nemotron-parse-rs render-pdf document.pdf pages/
```

On a supported NVIDIA GPU, build with CUDA for GPU inference, patch packing, and FlashAttention. The binary picks CUDA automatically when it can initialize the GPU. Use `--device cpu` to force CPU or `--device cuda` to require CUDA:

```sh
cargo build --release --locked --features cuda
nemotron-parse-rs parse page.png > page.json
```

With the pinned `cudarc` 0.19.10, the project selects CUDA 13.4 bindings by default; those bindings build against the installed CUDA 13.5 toolkit. Set `CUDARC_CUDA_VERSION` to the installed toolkit version for older CUDA toolkits (for example, `12010` for CUDA 12.1).

The default cache is `~/.cache/nemotron-parse-rs/models/nvidia/Nemotron-3.5-Parse`, or `$XDG_CACHE_HOME/nemotron-parse-rs/models/nvidia/Nemotron-3.5-Parse`. Override it with `--models-dir PATH` or `NEMOTRON_MODELS_DIR=PATH`. Set `HF_TOKEN` if Hugging Face requests authentication; it is sent only as an authorization header.

The Rust download flow atomically caches model and tokenizer files, then converts F32 Safetensors tensors to BF16 while preserving tensors that are already BF16 or another dtype. This reduces the on-disk Candle checkpoint. It is a precision conversion and has not been validated for output parity.

Additional utilities:

```sh
nemotron-parse-rs prepare page.png
nemotron-parse-rs prepare page.png --patches page.f32
nemotron-parse-rs postprocess page.raw page.json --width 1664 --height 2048
nemotron-parse-rs serve --addr 127.0.0.1:8080
```

`prepare` emits JSON with the image and patch-grid metadata. `--patches` writes little-endian f32 patches in `[patch, channel, y, x]` order. `postprocess` reads serialized `<x_…><y_…>…<class_…>` output and writes structured blocks and Markdown.

## Local API and UI

```sh
nemotron-parse-rs serve --addr 127.0.0.1:8080
```

Open `http://127.0.0.1:8080/` and select an image or PDF. PDFs can be previewed and parsed page by page or parsed as a whole. The server loads the cached model once. `GET /health` reports its status. Run `nemotron-parse-rs fetch` if the model files are missing.

PDF pages are rasterized in Rust at up to 144 DPI, with a maximum long edge of 2,048 pixels. Image parsing returns a document as before. PDF parsing returns `page_count` and an ordered `pages` array with an entry containing `page` and `document` for each parsed page. `render-pdf` exports numbered PNGs and runs without loading the model.

`POST /parse` accepts an optional `max_new_tokens` query parameter. It defaults to `4096`; set a smaller value to cap generation for a request:

```sh
curl --data-binary @page.png \
  'http://127.0.0.1:8080/parse?max_new_tokens=32'
```

| Route | Behavior |
| --- | --- |
| `GET /health` | Reports preprocessing readiness and model-loading status. |
| `POST /parse?max_new_tokens=N` | Accepts image or PDF bytes and returns parsed blocks, Markdown, and warnings. The optional token limit defaults to 4096 per page. |
| `POST /render-pdf?page=N` | Accepts PDF bytes and returns a PNG with the `X-Page-Count` header. Page numbers start at 1 and default to 1. |
| `POST /prepare` | Accepts PNG, JPEG, or WEBP bytes; returns resized content and NaViT patch metadata. |
| `POST /postprocess` | Accepts `{ "raw_output": "…", "image_size": [width, height] }`; returns blocks, Markdown, and warnings. |

The default upload limit is 50 MiB. Configure it with `--max-upload-mib` / `NEMOTRON_MAX_UPLOAD_MIB`; configure worker queue length with `--queue-size` / `NEMOTRON_QUEUE_SIZE`. Bind to localhost unless a trusted access layer protects the service.

## Build from source

```sh
cargo build --release --locked
cargo install --path . --locked
```

The CUDA build needs an NVIDIA driver and CUDA toolkit. It enables fused CUDA kernels for patch packing, BF16 layer normalization, and vision-neck window packing, plus Candle FlashAttention for the vision and decoder attention paths. CPU builds use chunked reference attention to limit temporary score-matrix memory, though large pages can be very slow on CPU. PDF rendering and multipage orchestration are not included.

The release workflows package one executable for Linux x86_64, Linux ARM64, and macOS Apple Silicon, plus CUDA variants for Linux x86_64. The SolidJS output is embedded in the executable. A build environment needs Rust; building the site also needs pnpm/Node, but neither Node nor a separate UI process is needed at runtime.

## Model terms and provenance

The original application scaffold is MIT licensed. The model architecture port and weights follow NVIDIA's **OpenMDW-1.1** terms. The tokenizer has separately documented MIT terms and attribution. The model terms are not replaced by the application's MIT license. Read the [model card and license files](https://huggingface.co/nvidia/Nemotron-3.5-Parse) before using or redistributing model assets.

## Validation status

CPU checks cover processor patch order, model tensor-name mapping and small forward passes, decoder KV-cache growth, conversion, and parsing a checked-in serialized-output fixture. The released checkpoint converted successfully (509 F32 tensors) and loaded in Candle. On the 64×16 parity fixture, Python and Rust used prompt IDs `[2, 0, 50004, 50008, 50001, 50009]` and generated `[50011, 51035, 50971, 52208, 52323, 2]`; Rust parsed the `Page-footer` block and emitted no warnings. This confirms parity for this fixture only. The CUDA path also uses fused BF16 normalization, device-resident patchification, vision-neck window packing, and cached position tensors. The decoder now projects only the final prefill position to vocabulary logits. Ownership-based input changes preserve the patch bytes and avoid about 9 KB of copies on this fixture; the 29.25 MiB maximum-canvas figure is a structural estimate, not a measurement. See [`docs/performance.md`](docs/performance.md) for the parity fixture, timing boundaries, and remaining validation scope.

```sh
cargo test --locked
cd studio && pnpm install --frozen-lockfile && pnpm build
../scripts/embed-website.sh
```
