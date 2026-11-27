# Candle port status

The Rust request path is wired end to end: image preprocessing → C-RADIO vision encoder and neck → greedy GQA decoder → coordinate/class parsing. The model is loaded from the released Safetensors checkpoint using Candle's memory-mapped `VarBuilder`. This is a native Rust implementation; no Python or external model server is used.

## Encoder mapping

`src/model/vision.rs` maps the checkpoint's released `encoder.*` tensors:

| Checkpoint tensors | Candle implementation |
| --- | --- |
| `encoder.model_encoder.radio_model.model.patch_generator.embedder.weight` | `768→1152` packed-patch projection |
| `...patch_generator.cls_token.token`, `...pos_embed` | 10 class tokens and learned 128×128 position field |
| `encoder.model_encoder.radio_model.model.blocks.{0..26}` | 27 pre-norm ViT blocks: width 1152, 16 heads, QKV projection, 4304-wide exact-erf GELU MLP |
| `encoder.conv1.*`, `encoder.layer_norm1.*` | 1152→1024 1D neck projection and LayerNorm |
| `encoder.conv2.weight`, `encoder.layer_norm2.*` | 1×4 stride-4 neck projection and LayerNorm |
| `encoder.sum_proj.*`, `encoder.layer_norm3.*` | First two class-token summary projection (2304→1024) and LayerNorm |

The position sampler performs separable antialiased resizing, then reproduces the release's content-centered normalized coordinates and border-clamped bilinear sampling over the top-left padded patch canvas. The custom implementation has CPU tests for shapes and sample boundaries, but has not been compared numerically against NVIDIA's released helper yet.

## Decoder and model entry point

`src/model/decoder.rs` loads the decoder's shared token embedding, 10 GQA layers (16 query / 8 KV heads, width 1024), LayerNorms, and 4096-wide GELU feed-forward layers. It performs causal prefix prefill, caches keys and values, and greedily decodes the model task prompt. The optional CUDA build uses Candle FlashAttention; CPU attention is processed in query chunks to cap temporary score-matrix memory.

`src/model.rs` combines the encoder, decoder, tokenizer, and raw-output parser. CLI `parse`, the library `parse_page`, and HTTP `POST /parse` use this path. The `/parse` route accepts `?max_new_tokens=N`, defaulting to 4096. The server loads one model instance in a worker thread. If the model cache is absent, `/health` reports the load failure and `/parse` returns a clear unavailable response; run `nemotron-parse-rs fetch` to populate the cache.

The decoder's auxiliary one-token MTP heads are not used by greedy generation. This does not affect the ordinary autoregressive path.

## Validation and remaining checks

CPU synthetic tests cover the decoder's weight mapping/forward/cache growth, the encoder's weight mapping/forward/neck output, patch preparation, F32→BF16 conversion, and a serialized-output parser fixture. The released checkpoint downloaded and converted successfully (509 F32 tensors), loaded in Candle, and completed a one-token CPU smoke parse on a 64×16 page. Weight conversion from F32 to BF16 is format preparation and is not parity validated.

The CUDA feature build and model inference succeeded. Its request path uses fused CUDA BF16 layer normalization, device-resident normalized patches, and fused vision-neck window packing; Candle FlashAttention handles CUDA attention. Resampled positions use a 16 MiB geometry-keyed LRU, which reuses exact tensors for repeated page layouts. On an RTX 4090 with CUDA 13.5, the 64×16 parity fixture matched Python prompt IDs `[2, 0, 50004, 50008, 50001, 50009]` and generated IDs `[50011, 51035, 50971, 52208, 52323, 2]`, including EOS. Rust parsed one `Page-footer` block with normalized box `[0, 0, 0.9375, 0.9164]` and no warnings. Ten warm Python requests measured 18.815 ms median (18.458–19.117 ms); ten warm Rust API requests measured 9.724 ms median (9.346–11.145 ms). Python timing includes processor + generation; Rust timing includes HTTP + decode/preprocessing + inference + parsing. The first Rust request took 184.614 ms while initializing the CUDA module. This establishes parity and these timings only for this fixture; see [`performance.md`](performance.md) for details and remaining validation scope.

## Source and terms

The architecture and tensor naming are based on the official [`hf_nemotron_parse_modeling.py`](https://huggingface.co/nvidia/Nemotron-3.5-Parse/blob/main/hf_nemotron_parse_modeling.py) and [`hf_prefix_geometry.py`](https://huggingface.co/nvidia/Nemotron-3.5-Parse/blob/main/hf_prefix_geometry.py) release files. NVIDIA's source and model are under OpenMDW-1.1; the tokenizer's separately stated MIT attribution is retained in the model-card guidance. Read the [model card and license](https://huggingface.co/nvidia/Nemotron-3.5-Parse) before redistributing model files.
