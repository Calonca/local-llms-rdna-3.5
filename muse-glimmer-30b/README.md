# Muse Glimmer 1.5 30B

An engine for Muse Glimmer 1.5 30B on AMD RDNA 3.5 graphics, next to the Qwen one. `build/muse_run` answers one prompt. A server and faster writing with a draft model are not here yet.

The model file is `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` (10.7 GB) from [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF). It needs about 10 GB of free memory to run. On a Radeon 890M, a token takes about 112 ms, which is about 9 tokens per second.

`make` also compiles the kernels, so it needs `clang`, `ld.lld` and `llvm-readelf`.

```bash
make
build/muse_run Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf "Why is the sky blue?"
```

The first run writes a small file next to the model, with 1 bit per weight of the output matrix. The model reasons before it answers. `--effort low`, `medium`, `high` or `xhigh` sets how much, and `--reasoning` prints it. `low` is the default here; the model's own default is `xhigh`. `build/muse_run` without a prompt lists all options.

`build/muse_info` shows what a model file contains. It needs only a C compiler: `make build/muse_info`.

```bash
build/muse_info Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf
```

It prints the model's shape, then the weight formats and sizes per part:

```text
52 layers, width 6656, feed-forward 19968, 32 heads (2 for keys and values), 202048 tokens in the vocabulary
39 layers see the last 2048 tokens, 13 see all

part                         type     tensors        MiB
output.weight                IQ3_S          1      551.1
token_embd.weight            Q3_K           1      551.1
attn_gate.weight             IQ2_XXS        8       53.6
...
```

With a text after the file name, it prints the tokens of that text:

```bash
build/muse_info Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf "<|start|>user<|message|>Hello"
```

`make test` runs the kernels on the graphics card with made-up inputs and matrices, and compares the results with the same calculation on the CPU. It needs a `gfx1150` card and no model file. `build/test_kernels --model file.gguf` takes the matrices from a model file instead. It reads one matrix per format, never the whole model.

The test then writes a small made-up model to `build/`, with four layers and a small vocabulary, and runs the engine with it.

`make test-cpu` runs the same kernels on the CPU, without a graphics card. It needs an x86-64 CPU, clang and Python, and takes a few minutes. The kernels are the real ones, turned into CPU code. It does two things that a run on the card cannot:

- It checks every memory access. On the card, an access outside a buffer can go unnoticed or stop the whole card. Here it ends the test and names the line of the kernel.
- It lets the parts of a kernel that run side by side (waves) run at different speeds, in three orders. So it finds a barrier that is missing inside a kernel. Two normalization kernels had such a mistake: a fast wave could overwrite a sum that a slow one was still reading. On the card this changed the result only once in several hundred runs. Here the test finds it every time.

It cannot tell how long a kernel takes on the card, and it does not notice when a kernel starts before an earlier one has finished. The engine gets only a short test here, with a prompt of a few hundred tokens.

Matrices in five formats have fast kernels for prompts: IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S and Q4_K. The engine also accepts matrices in Q3_K, IQ2_XS, Q2_K, Q2_0, IQ1_S, IQ1_M, IQ4_XS and Q8_0, but reads prompts with them token by token, which is slow.

The output layer does not multiply the whole output matrix. With a copy that has 1 bit per weight it first works out a rough value for every token, and then the exact values of about 2048 with the highest ones. The next token is always one of these, or a control token. So the most likely token can be missing. The exact values come from the graphics card if `output.weight` is IQ3_S, as in the model file above, and from the CPU for other formats.

Unlike the Qwen engine, this one reads the GGUF directly, without a packing step.

| File | What it does |
|---|---|
| `src/muse_gguf.c` | reads the GGUF header, loads tensors, turns weights into floats on the CPU, makes the 1-bit copy of the output matrix |
| `src/muse_tok.c` | cuts text into pieces the way Muse expects, and knows its special tokens |
| `src/muse_run.c` | answers one prompt |
| `src/muse_info.c` | prints the contents of a model file, or the tokens of a text |
| `src/muse_load.c` | loads a model into graphics memory |
| `src/muse_forward.c` | runs the layers of the model, for up to 256 tokens at once |
| `src/muse_output.c` | finds the most likely next tokens and picks one |
| `src/test_kernels.c` | compares the kernels with the CPU |
| `src/test_engine.c` | writes a small made-up model and tests the engine with it |
| `test_cpu/cpu_rt.c` | runs the kernels on the CPU, for `make test-cpu` |
| `test_cpu/kernels_to_cpu.py`, `test_cpu/builtins.h` | turn the kernels into CPU code |
| `kernels/gemv_decode.cl` | a matrix times the inputs of one token, for IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K and Q3_K |
| `kernels/more_types.cl` | the same for IQ2_XS, Q2_K, Q2_0, IQ1_S, IQ1_M, IQ4_XS and Q8_0 |
| `kernels/gemm_wmma128.cl` | a matrix times the inputs of 17 to 96 tokens, for reading prompts |
| `kernels/gemm_wmma256.cl` | the same for 97 to 256 tokens |
| `kernels/ffn_wmma256.cl` | the feed-forward part of a layer for 97 to 256 tokens |
| `kernels/q4k_few.cl` | a Q4_K matrix times the inputs of 2 to 16 tokens |
| `kernels/check.cl` | the same for IQ2_XXS, IQ2_S, IQ3_XXS and IQ3_S |
| `kernels/attention.cl` | attention for one token, and for up to 16 tokens at the start of a text |
| `kernels/attention_few.cl` | the same for 2 to 16 tokens later in a text |
| `kernels/attention_wmma.cl` | the same for more than 16 tokens |
| `kernels/lm_head.cl` | the output layer: finds the most likely next tokens |
| `kernels/common.cl` | layout of the stored keys and values, SiLU |
| `kernels/norms.cl` | normalization, the residual sum, position rotation, storing keys and values |

The tables for the IQ formats are in `../common/iq_tables.h`. The part of the tokenizer that all models share is in `../common/bpe_tokenizer.c`. The kernel helpers that both engines use are in `../common/kernel_common.cl`, and the code that unpacks the IQ and Q4_K formats in `../common/iq_decode.cl`.

The tokenizer follows the pattern in the model's original `tokenizer.json`, and gives the same tokens as the Hugging Face `tokenizers` library with that file. The only exception is characters that were added or changed in newer Unicode versions than the library uses.

llama.cpp b13071 differs from the original in these cases:

- It knows upper and lower case only for A to Z. `CAFÉS` is one piece here and in the original, but llama.cpp cuts it into `CAFÉ` and `S`.
- It has older Unicode tables, so newer characters do not count as letters, marks or numbers.
- With special tokens off, it still reads `<|start|>` and `<|message|>` as special tokens. Here they are plain text.
