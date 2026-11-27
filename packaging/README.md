# Release packaging

The release workflow builds one `nemotron-parse-rs` executable archive for macOS Apple Silicon, Linux x86_64, and Linux ARM64. A separate Linux x86_64 CUDA archive enables the CUDA patch-preprocessing kernel and Candle FlashAttention. Archives include the executable, embedded SolidJS UI, README, and MIT license; model files are fetched explicitly with `nemotron-parse-rs fetch` and cached outside the package.

| Platform | Release asset | Package format |
| --- | --- | --- |
| macOS Apple Silicon | CPU archive | Homebrew |
| Linux x86_64 | CPU and CUDA archives | Homebrew, Debian/Ubuntu, Arch |
| Linux ARM64 | CPU archive | Homebrew, Debian/Ubuntu |

The CUDA build needs a compatible NVIDIA driver and CUDA runtime. The Rust binary includes the Candle vision encoder, GQA decoder, greedy generation, and parser. The CUDA build and patchify smoke passed, but CUDA model inference and reference-output parity have not been checked; no speedup is claimed.

The application scaffold is MIT licensed; the model architecture port and checkpoint follow NVIDIA OpenMDW-1.1 terms. The tokenizer has its own MIT attribution. Model files are not bundled with release archives; review the model card terms before downloading or redistributing them.

## Install

```sh
brew tap apiplant/tap
brew install apiplant/tap/nemotron-parse-rs
```

For Debian/Ubuntu or Arch, use the matching package after adding the signed ApiPlant package repository. Install `nemotron-parse-rs-cuda` on Linux x86_64 only when CUDA preprocessing is needed.
