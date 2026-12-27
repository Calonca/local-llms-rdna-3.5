# Qwen4-35B-A3B Executor for AMD RDNA 3.5 (`gfx1150`)

Standalone C and OpenCL compute executor for **Qwen4-35B-A3B** (hybrid Gated DeltaNet + Query-Sparse Attention MoE, with multimodal vision) targeting AMD RDNA 3.5 APUs (`gfx1150`, e.g., Radeon 890M / Ryzen AI Z2 Extreme, 24 GB unified LPDDR5X) on Linux.

How it works, which formats it supports, and how to add one: [ENGINE.md](ENGINE.md).

## Highlights

- **Bare-metal AMDGPU DRM PM4 compute runtime (`../common/drm_rt.c`)** with HSA fallback (`../common/hsa_rt.c`): allocates directly in the BIOS UMA VRAM carveout (reserving 512 MiB for the desktop compositor) plus GTT system RAM with 1:1 GPU VA mapping.
- **Zero-spill `gfx1150` OpenCL kernels (`kernels/`)**: WMMA prefill (`B=1024`), fused Hyper-Connection mixers, FP16 GDN recurrence (`256`-thread WG, all 32 heads concurrent), GQA-8 paged flash attention + QSA sparse indexer, and native `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S` MoE kernels, plus `IQ4_XS` with `Q4_K` in `--v5` files. Every kernel is checked to have `private_segment_fixed_size == 0` (`make verify-spills`).
- **128K lazy paged KV cache**: 2,048-token quantized pages (`Q8_0` K/V + FP16 pooled indexer keys) with multi-session RAM swap and prefix-cache checkpoints.
- **Lossless speculative decoding**: native Sagittarius-A DFlash2 parallel block drafter (`src/dflash2.c`, 2-branch tree verification) and 2-stage LM head screening (`Q1F` → top-512 exact `Q5_K`).
- **Native multimodal vision (`src/qwen4_vision.c`)**: lazy-mmapped Qwen4 27-layer ViT + `qwen3vl_merger` running on CPU AVX-512 BF16 (`_mm512_dpbf16_ps`), with 3D IMROPE (`[11, 11, 10, 0]`) and zero idle RAM (`MADV_DONTNEED` after encode).
- **OpenAI-compatible HTTP server (`src/qwen4_server.c`)**: streaming SSE, `<think>` reasoning effort, XML tool-call parsing, demand-loading (`--lazy`), and automatic idle unload (`--idle-unload <sec>`).

## Prerequisites

- Linux with `/dev/dri/renderD128` on an AMD `gfx1150` GPU (RDNA 3.5)
- `gcc`, `clang` (AMDGPU target), `ld.lld` (or `zig ld.lld`), `llvm-readelf`
- OpenMP (`libgomp`)

## Build

```sh
cd qwen-35b-a3b
make
```

This builds `build/qwen4_kernels.hsaco` (and verifies zero register spills), `build/q4pack`, `build/qwen4-server`, and `build/test_engine`. You can also build the kernel microbenchmark with `make build/bench_kernels`.

## Getting and Packing Weights

Download the GGUF model files into a directory of your choice (shown below as `<MODEL_DIR>`, e.g. `~/models/qwen4-35b`):

1. **Base model + PLE n-gram table** from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):
   - `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`
   - `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`
   - Optional vision projector: `mmproj-Qwen4-35B-A3B-BF16.gguf`
2. **Optional DFlash2 speculative drafter**:
   - `Qwen4-35B-A3B-DFlash2-MXFP4.gguf`

Pack the shard1 GGUF into the static `.q4f` layout (exact GSQ-RCO IQ MoE + `Q8F`/`Q4F` dense trunk, ~11 GiB):

```sh
./build/q4pack \
  <MODEL_DIR>/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  <MODEL_DIR>/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  <MODEL_DIR>/qwen4-35b-gsq-iq2s-100.q4f \
  --v5-100
```

## Running

### OpenAI-Compatible HTTP Server

```sh
Q4_BACKEND=drm Q4_DF_TREE=2 Q4_DRAFT_Q1F=1 Q4_DRAFT_VOCAB=65536 \
./build/qwen4-server \
  --host 127.0.0.1 --port 9931 \
  --alias qwen4-35b \
  --model  <MODEL_DIR>/qwen4-35b-gsq-iq2s-100.q4f \
  --shard1 <MODEL_DIR>/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  --ngram  <MODEL_DIR>/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --dflash <MODEL_DIR>/Qwen4-35B-A3B-DFlash2-MXFP4.gguf \
  --mmproj <MODEL_DIR>/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --hsaco  build/qwen4_kernels.hsaco \
  --ctx 131072 --draft 7 --lm-mode 1 \
  --lazy --idle-unload 60
```

With `--lazy --idle-unload 60`, the server listens in standby at 0 MiB GPU memory, loads on the first `POST /v1/chat/completions` (~8 s), and frees all GPU/RAM allocations 60 seconds after the last completed request. Omit `--lazy` or pass `--idle-unload 0` to keep weights resident.

Who may use the server:

- Programs on this computer, such as coding agents and `curl`: always.
- Pages in a browser: only pages from this computer (`localhost`, `127.0.0.1`, `[::1]` or the `--host` address, any port), browser extensions, and desktop apps with their own scheme (`app://`). Other websites, and pages opened as a file, get error 403.
- With `--host` you can choose another address than `127.0.0.1`, so that other computers can use the server too. There is no password. Other websites are still refused, but the server then accepts any host name in the address.

Images are sent as `data:` URLs. With `--allow-local-images`, a request can also name an image file on this computer (`file:///path/image.png`). It is off by default, because everyone who may use the server could then have your image files described.

Useful environment variables:

- `Q4_BACKEND=drm|hsa` — select DRM PM4 (default) or HSA fallback
- `Q4_SSM_FP16=0|1` — Gated DeltaNet recurrent SSM state precision (`0` FP32 default to avoid 30K+ context drift; `1` saves ~61 MiB)
- `Q4_DRM_DEVICE=/dev/dri/renderD128` — override DRM render node
- `Q4_VRAM_RESERVE_MB=512` — VRAM headroom reserved for the compositor
- `Q4_VISION_MAX_PIXELS=589824` — cap resized vision pixels (default `768*768`)
- `Q4_PROGRESS_FILE=<path>` (or `--progress-file <path>`) — optional live JSON progress file

### CLI Engine Test

```sh
Q4_BACKEND=drm Q4_DF_TREE=2 Q4_DRAFT_Q1F=1 Q4_DRAFT_VOCAB=65536 \
Q4_SHARD1=<MODEL_DIR>/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
Q4_NGRAM=<MODEL_DIR>/Qwen4-35B-A3B-ngram-Q8_0.gguf \
Q4_DFLASH=<MODEL_DIR>/Qwen4-35B-A3B-DFlash2-MXFP4.gguf \
./build/test_engine 7 1 64 <MODEL_DIR>/qwen4-35b-gsq-iq2s-100.q4f
```

## Measured Performance

Measured on an **AMD Ryzen AI Z2 Extreme** (Radeon 890M `gfx1150`, 24 GB unified LPDDR5X, Linux DRM PM4) with `qwen4-35b-gsq-iq2s-100.q4f` (`~11 GiB`, exact GSQ-RCO IQ MoE) + DFlash2 (`--draft 7`, `Q4_DF_TREE=2`):

| Workload | Prefill | Decode | Notes |
| --- | --- | --- | --- |
| `test_engine` 64-tok prose intro (`T=0.0`, 58-tok prompt) | `347.6 tok/s` | `63.0 tok/s` | `mean=2.52`, `35.6 ms/step` |
| Short C code generation (`T=0.0`, 160 tok) | `364 tok/s` | `155.9 tok/s` | `mean=6.12`, `39.2 ms/step` |
| Reasoning + math (`effort=high`, `T=0.6`, 300 tok) | `382 tok/s` | `130.2 tok/s` | `mean=4.60`, `35.3 ms/step` |
| Multi-turn coding (25K–36K ctx, writing files, `T=0.7`) | `358–390 tok/s` | `90.3–109.7 tok/s` | `mean=3.98–5.07`, `44–46 ms/step` |
| Multi-turn coding (20K–40K ctx, short tool calls, `T=0.7`) | `488 tok/s` (21K cold) | `52–68 tok/s` | `mean=1.9–3.2`, `36–47 ms/step` |
| Vision encode (`512×320` PNG → 160 tokens, CPU AVX-512 BF16) | `~4.5 s` cold (`0 ms` cached) | `53–61 tok/s` | `MADV_DONTNEED` after encode |

Step time on this memory bus is roughly constant (`~35–46 ms/step`), so actual decode throughput scales directly with DFlash2's mean accepted tokens per step (`~2×` on high-entropy reasoning/shell commands up to `~4–6×` on structured code).

## License

MIT — see [../LICENSE](../LICENSE) and [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
