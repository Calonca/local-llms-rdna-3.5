# Qwen4-35B-A3B Executor for AMD RDNA 3.5 (`gfx1150`)

Standalone C and OpenCL compute executor for **Qwen4-35B-A3B** (hybrid Gated DeltaNet + Query-Sparse Attention MoE, with multimodal vision) targeting AMD RDNA 3.5 APUs (`gfx1150`, e.g., Radeon 890M / Ryzen AI Z2 Extreme, 24 GB unified LPDDR5X) on Linux.

How it works, which formats it supports, and how to add one: [ENGINE.md](ENGINE.md).

## Highlights

- **Bare-metal AMDGPU DRM PM4 compute runtime (`../common/drm_rt.c`)** with HSA fallback (`../common/hsa_rt.c`): allocates directly in the BIOS UMA VRAM carveout (reserving 512 MiB for the desktop compositor) plus GTT system RAM with 1:1 GPU VA mapping.
- **Zero-spill `gfx1150` OpenCL kernels (`kernels/`)**: WMMA kernels for reading prompts (`B=1024`: attention, DeltaNet state, experts, dense products), fused Hyper-Connection mixers, FP16 GDN recurrence (`256`-thread WG, all 32 heads concurrent), GQA-8 paged flash attention + QSA sparse indexer, and native `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S` MoE kernels, plus `IQ4_XS` with `Q4_K` in `--v5` files. Every kernel is checked to have `private_segment_fixed_size == 0` (`make verify-spills`).
- **128K lazy paged KV cache**: 2,048-token quantized pages (`Q8_0` K/V + FP16 pooled indexer keys) with multi-session RAM swap and prefix-cache checkpoints.
- **Lossless speculative decoding**: native Sagittarius-A DFlash2 parallel block drafter (`src/dflash2.c`, 2-branch tree verification) and 2-stage LM head screening (`Q1F` → about 256 tokens → exact `Q5_K` or `Q6_K`).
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

This builds `build/qwen4_kernels.hsaco` (and stops if a kernel spills registers), `build/q4pack`, `build/qwen4-server`, and `build/test_engine`. You can also build the kernel microbenchmark with `make build/bench_kernels`.

`make test-kernels` checks the kernels for prompts against an exact calculation. It needs the graphics card, but no model file. `make build/bench_read` builds the program that measures the reading speed.

## Getting and Packing Weights

Download the GGUF model files into a directory of your choice (shown below as `<MODEL_DIR>`, e.g. `~/models/qwen4-35b`):

1. **Base model**, one of these two files:
   - `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
   - `UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
2. **PLE n-gram table** and vision projector from `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`:
   - `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21,760,487,616 bytes), for both base models. Part `00002-of-00002` of UD-IQ2_XS does not work: it has the table in IQ4_NL (11,520,258,240 bytes), and the engine reads only Q8_0.
   - Optional vision projector: `mmproj-Qwen4-35B-A3B-BF16.gguf`. The engine does not read projectors in F16 or F32.
3. **Optional DFlash2 speculative drafter**:
   - `Qwen4-35B-A3B-DFlash2-MXFP4.gguf` (221,253,280 bytes) from [`ponzles/Qwen4-35B-A3B-DFlash2-FP4-GGUF`](https://huggingface.co/ponzles/Qwen4-35B-A3B-DFlash2-FP4-GGUF), under the Apache License 2.0. Tested with revision `996857f`; the file is the same since 5 December 2026. The engine reads only this format, not BF16 or NVFP4.

Pack the shard1 GGUF into the static `.q4f` layout (exact IQ MoE + `Q8F`/`Q4F` dense trunk, ~11 GiB):

```sh
./build/q4pack \
  <MODEL_DIR>/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  <MODEL_DIR>/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  <MODEL_DIR>/qwen4-35b-gsq-iq2s-100.q4f \
  --v5-100
```

For the Unsloth file, the first and the last path change:

```sh
./build/q4pack \
  <MODEL_DIR>/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  <MODEL_DIR>/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  <MODEL_DIR>/qwen4-35b-ud-iq2xs-100.q4f \
  --v5-100
```

Two ways to pack:

- `--v5-100`: the dense weights that matter most in 8 bits, the others in 4 bits.
- `--v5-100-hq`: all dense weights in 8 bits but the largest group, `attn_qkv_gate`. The file is 0.41 GB larger, and the answers are closer to those of the GGUF file.

The experts keep their exact format in both. Files packed with an older `--v5-100` have `hc_attn_up` and `hc_ffn_up` in 4 bits. They still work, but packing again is worth it. How close each file is to llama.cpp with the same GGUF file, at 1785 places of one short text:

| File | KL divergence | same best token |
| --- | --- | --- |
| GSQ-RCO-IQ2_S, older `--v5-100` | 0.246 | 83.8 % |
| GSQ-RCO-IQ2_S, `--v5-100` | 0.067 | 90.6 % |
| UD-IQ2_XS, `--v5-100` | 0.084 | 88.9 % |
| UD-IQ2_XS, `--v5-100-hq` | 0.043 | 92.6 % |

llama.cpp does not agree with itself completely either: with other block sizes it came to 0.026 and 94.3 % (at 510 of these places). The table does not say which GGUF file gives better answers.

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

`--shard1` must be the GGUF file that `--model` was packed from. The server refuses to load another one.

`--output-rows <MB|all>` matters on a computer that is short of memory. The exact scoring reads single rows of the 350 to 400 MB output table, which stays in the `.q4f` file. When other programs need memory, the system drops the table, and the rows come from the disk again. With a size in MB (at least 16, default 32), the engine keeps copies of the rows it used last. With `all`, it keeps the whole table, and with `0` it reserves nothing. The answers are the same with every value.

Sampling, when the request does not say otherwise:

| | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` |
| --- | --- | --- | --- | --- | --- |
| with thinking | 1.0 | 0.95 | 20 | 0 | 0 |
| without thinking | 0.7 | 0.80 | 20 | 0 | 1.5 |

Each value in the request replaces the default. Thinking is off unless the request has `reasoning_effort` (`low`, `high` or `xhigh`) or `enable_thinking`. The model decides how long it thinks. `max_tokens` is the only limit, 16384 if the request has none, and an answer that reaches it ends with `finish_reason: "length"`.

Who may use the server:

- Programs on this computer, such as coding agents and `curl`: always.
- Pages in a browser: only pages from this computer (`localhost`, `127.0.0.1`, `[::1]` or the `--host` address, any port), browser extensions, and desktop apps with their own scheme (`app://`). Other websites, and pages opened as a file, get error 403.
- With `--host` you can choose another address than `127.0.0.1`, so that other computers can use the server too. There is no password. Other websites are still refused, but the server then accepts any host name in the address.

When a client closes its connection, the server stops. While it reads the prompt, it finishes the block of at most 1,024 tokens it is working on. What it has read stays in memory, so the next request can go on from there.

Images are sent as `data:` URLs. With `--allow-local-images`, a request can also name an image file on this computer (`file:///path/image.png`). It is off by default, because everyone who may use the server could then have your image files described.

Useful environment variables:

- `Q4_BACKEND=drm|hsa` — select DRM PM4 (default) or HSA fallback
- `Q4_SSM_FP16=0|1` — Gated DeltaNet recurrent SSM state precision (`0` FP32 default to avoid 30K+ context drift; `1` saves ~61 MiB)
- `Q4_DRM_DEVICE=/dev/dri/renderD128` — override DRM render node
- `Q4_VRAM_RESERVE_MB=512` — VRAM headroom reserved for the compositor
- `Q4_THINK_BUDGET=<tokens>` — end the thinking after this many tokens, for a model that thinks in circles (default: no limit)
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

Measured on an **AMD Ryzen AI Z2 Extreme** (Radeon 890M `gfx1150`, 24 GB unified LPDDR5X, Linux DRM PM4) with `qwen4-35b-gsq-iq2s-100.q4f` (`~11 GiB`, exact GSQ-RCO IQ MoE, packed with `hc_attn_up` and `hc_ffn_up` still in 4 bits) + DFlash2 (`--draft 7`, `Q4_DF_TREE=2`):

| Workload | Prefill | Decode | Notes |
| --- | --- | --- | --- |
| `test_engine` 64-tok prose intro (`T=0.0`, 58-tok prompt) | `347.6 tok/s` | `63.0 tok/s` | `mean=2.52`, `35.6 ms/step` |
| Short C code generation (`T=0.0`, 160 tok) | `364 tok/s` | `155.9 tok/s` | `mean=6.12`, `39.2 ms/step` |
| Reasoning + math (`effort=high`, `T=0.6`, 300 tok) | `382 tok/s` | `130.2 tok/s` | `mean=4.60`, `35.3 ms/step` |
| Multi-turn coding (25K–36K ctx, writing files, `T=0.7`) | `358–390 tok/s` | `90.3–109.7 tok/s` | `mean=3.98–5.07`, `44–46 ms/step` |
| Multi-turn coding (20K–40K ctx, short tool calls, `T=0.7`) | `488 tok/s` (21K cold) | `52–68 tok/s` | `mean=1.9–3.2`, `36–47 ms/step` |
| Vision encode (`512×320` PNG → 160 tokens, CPU AVX-512 BF16) | `~4.5 s` cold (`0 ms` cached) | `53–61 tok/s` | `MADV_DONTNEED` after encode |

Reading a prompt from the start, with the UD-IQ2_XS file packed with `--v5-100-hq`, in tokens per second. "Before" is the same build without the new kernels for prompts, measured in turns with the new ones (1 to 3 runs per text, documents and code):

| Prompt | before | now |
| --- | --- | --- |
| 2,000 tokens | 405–467 | 648–716 |
| 8,000 tokens | 368–390 | 630–698 |
| 30,000 tokens | 357–363 | 612–622 |

The writing speed is the same as before (40 texts of up to 250 tokens: 1.2 % slower, with an uncertainty of 1.7 %).

Newer and shorter measurements, one run of 300 tokens each, with the default sampling without thinking, in tokens per second:

| File | prose | prose, drafter | code | code, drafter |
| --- | --- | --- | --- | --- |
| GSQ-RCO-IQ2_S, older `--v5-100` | 50 | 61 | 50 | 105 |
| UD-IQ2_XS, `--v5-100` | 46 | 57 | 48 | 107 |
| UD-IQ2_XS, `--v5-100-hq` | 41 | 50 | 41 | 101 |

With `--ctx 131072` and the drafter, the last one takes 11.6 GiB after loading. A full context adds up to 1.5 GiB (calculated).

Step time on this memory bus is roughly constant (`~35–46 ms/step`), so actual decode throughput scales directly with DFlash2's mean accepted tokens per step (`~2×` on high-entropy reasoning/shell commands up to `~4–6×` on structured code).

## License

MIT — see [../LICENSE](../LICENSE) and [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
