# Performance and parity status

A matched parity check was run on an RTX 4090 with CUDA 13.5 using the cached BF16 model and `/tmp/rust-port-refbench/nemotron-small.png` (64×16 RGB white page). Both implementations used the same prompt IDs `[2, 0, 50004, 50008, 50001, 50009]`, greedy decoding, and a 32-token cap. Both generated exactly `[50011, 51035, 50971, 52208, 52323, 2]`; token `2` is EOS. The Rust API response contained one `Page-footer` block with normalized box `[0.0, 0.0, 0.9375, 0.9164]`, pixel box `[0, 0, 60, 15]`, empty text, and no warnings. The raw generated IDs were captured from the CUDA CLI using `NEMOTRON_DEBUG_TOKEN_IDS`; the API itself returns parsed JSON, not raw IDs. This establishes output parity for this fixture only.

Ten warm in-process Transformers requests measured 18.815 ms median (18.458–19.117 ms). Each timed request included processor work and generation; model and processor loading were excluded. Ten warm Rust `POST /parse?max_new_tokens=32` requests measured 9.724 ms median (9.346–11.145 ms). Each request included HTTP handling, image decode/preprocessing, inference, and JSON parsing; server/model loading were excluded. The first Rust request took 184.614 ms while the CUDA module initialized. The timing boundaries differ, and this one small fixture does not establish general speed or throughput. The earlier 36.161 ms Rust sample and 32–38 ms Python sample predated the decoder layout correction and produced no Rust blocks; those numbers are not valid parity-comparable performance results.

A one-shot Rust CUDA CLI run with `--max-new-tokens 32` took 0.71 s including process startup and model loading before the decoder layout correction. It is not a current startup comparison against Python.

CUDA inference uses a fused BF16 layer-normalization kernel, direct device-resident patchification to avoid a patch-tensor device-to-host-to-device round trip, and a fused vision-neck window-packing kernel. Candle FlashAttention handles vision and decoder attention. The decoder FlashAttention path returns `[batch, sequence, heads, head_dim]`; an erroneous output transpose had scrambled prefill tokens and caused the prior first-token mismatch. Removing it restored the fixture's exact generated IDs. The model now projects only the last hidden position to vocabulary logits after prefill, avoiding unused vocabulary projections for earlier prefill positions. The normalization kernel also accepts contiguous Candle views with nonzero storage offsets through bounded CUDA views, avoiding a forced device copy. Resampled position tensors are cached by page geometry in a 16 MiB LRU; repeating a layout skips the position-table cast, resampling GEMMs, and sample gathers without changing computed values. The cache was verified against the uncached CPU path and both CPU and CUDA configurations compile. No isolated kernel timings are available. CPU encoder and decoder attention operate in query chunks to control temporary memory, but still perform full quadratic attention and may be slow on large pages.

Preprocessing also consumes owned buffers: it takes RGB8 data from `DynamicImage`, returns already aligned canvases without allocating/copying a pad buffer, and moves the RGB vector into CUDA patchify instead of cloning it before upload. These changes preserve the same bytes and normalized patches. They avoid about 9 KB of host copies and temporary allocations for the 64×16 case. For a maximum aligned 1664×2048 RGB canvas, the three avoided full-buffer copies amount to about 29.25 MiB of memory traffic, plus three temporary host allocations. These are structural estimates, not measured timings; no GPU run was made for this copy-only change because the benchmark page is tiny.

## Remaining validation scope

1. Repeat parity checks over a representative set of document images and larger pages; this single fixture is not a general quality assessment.
2. Compare raw serialized output by block class and normalized coordinates. Report OCR character error rate and layout box precision/recall with the official scorer; Markdown similarity alone is insufficient.
3. For broader performance results, warm both runtimes, synchronize timing, use identical end-to-end boundaries, and report p95 latency, throughput, generated-token counts, peak GPU memory, and parse completion coverage.
4. Include a representative high-resolution page and CPU sample. Record GPU model, driver, CUDA version, free VRAM, batch size, and model-load time separately.

Commands for local component checks:

```sh
cargo test --locked
cargo build --release --locked
cargo build --release --locked --features cuda
```

The 64×16 raw-output fixture now matches token-for-token. Add reference and Candle output fixtures plus wider parity metrics before making model-wide output-quality claims. Run further GPU comparisons only when the shared GPU slot is available.
