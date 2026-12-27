# local-llms-rdna-3.5

Standalone C and OpenCL compute executors tuned for AMD RDNA 3.5 integrated GPUs (`gfx1150`, e.g. Radeon 890M / Ryzen AI Z2 Extreme) on Linux, talking directly to the GPU through Linux AMDGPU DRM PM4 ioctls (with an HSA fallback).

Each model family lives in its own top-level directory with its own Makefile, kernels, engine, and documentation. `common/` holds what the models share: the GPU start-up (`drm_rt.c`, `hsa_rt.c`), the tables of the IQ formats, the kernel helpers (`kernel_common.cl`, `iq_decode.cl`) and the core of the tokenizer (`bpe_tokenizer.c`).

## Models

| Directory | Model | Notes |
| --- | --- | --- |
| `qwen-35b-a3b/` | Qwen4-35B-A3B (hybrid GDN + QSA MoE, multimodal) | Custom DRM/HSA runtime, zero-spill gfx1150 kernels, paged 128K KV cache, DFlash2 speculative decoding, AVX-512 BF16 vision encoder, OpenAI-compatible HTTP server |
| `muse-glimmer-30b/` | Muse Glimmer 1.5 30B | In progress: reads the model file, has the tokenizer and the first kernels, cannot run it yet |

## Requirements

- Linux with `/dev/dri/renderD128` (AMDGPU DRM driver) on an AMD `gfx1150` APU (RDNA 3.5)
- `gcc`, `clang` (with AMDGPU target support), `ld.lld`, and `llvm-readelf`
- Model weight files (not committed to this repository; see each model folder's README for download and packing steps)

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
