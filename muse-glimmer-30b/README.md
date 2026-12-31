# Muse Glimmer 1.5 30B

An engine for Muse Glimmer 1.5 30B on AMD RDNA 3.5 graphics, next to the Qwen one. `build/muse_run` answers one prompt, and `build/muse_server` is a server for chat programs. A drafter, a small second model, can make writing faster.

The model file is `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf` (10.7 GB) from [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF). On a Radeon 890M, it writes 8.2 to 8.6 tokens per second after a prompt of 1000 tokens, and 6.7 to 7.8 after one of 20000. It reads prompts at about 120 to 165 tokens per second. Other programs slow it down, above all those that use the graphics card. While a browser was drawing, the smaller file wrote 4.7 to 5.0 instead of 10.3 tokens per second. With six busy processor cores it wrote 7.1, because the processor and the graphics card share one power limit.

A smaller file also works: `Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf` (8.9 GB) from [`oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF`](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF), under the Apache License 2.0. All tests and speeds here are from its first version, of 22 December 2026 (8,878,685,888 bytes). On 28 December it was replaced by a version 2 with the same name (8,878,616,000 bytes), which was not tested here. It has matrices in IQ1_M, for which there is no fast kernel for prompts. This downloads the tested version:

```bash
curl -LO https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/resolve/58f7004c2a7fec4c466aa8ea4522209f01e1b626/Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf
```

[Its page at that time](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF/blob/58f7004c2a7fec4c466aa8ea4522209f01e1b626/README.md) compares the answers of both files. It writes 9.8 to 10.3 tokens per second after a prompt of 1000 tokens, and 9.3 to 9.4 after one of 19000, which it reads at about 150 per second. It reads as fast as the larger file. Most examples here use the larger file.

The smaller file was tested less: with two short texts, English and Japanese, against a second calculation on the CPU, one question in Japanese and a few tool calls.

With both files, a text that is read in one piece can give clearly different values at single places than the same text read token by token. The engine rounds to 8 bits in both cases, but not in the same way.

To start, the larger file needs about 12.3 GB of free memory: 11.2 GB for the model and a context of 32768 tokens, and 1.1 GB that stays free for other programs. The smaller file needs 1.7 GB less. This counts the free part of the memory reserved for the graphics card, without 512 MB for the desktop, and the available system memory together. If there is less, it says so and does not start.

`make` also compiles the kernels, so it needs `clang`, `ld.lld` and `llvm-readelf`.

```bash
make
build/muse_run Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf "Why is the sky blue?"
```

The first run writes a small file next to the model, with 1 bit per weight of the output matrix. The model reasons before it answers. `--effort low`, `medium`, `high` or `xhigh` sets how much, and `--reasoning` prints it. `low` is the default here; the model's own default is `xhigh`. `build/muse_run` without a prompt lists all options.

## Server

```bash
build/muse_server Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf
```

It listens on `http://127.0.0.1:9932/v1` and understands the requests of the OpenAI chat API: `/v1/chat/completions`, with and without streaming, and `/v1/models`. `/health` answers once the model is loaded.

- The reasoning comes separately from the answer, in `reasoning_content`. `reasoning_effort` can be `low` (default), `medium`, `high` or `xhigh`.
- It uses `max_tokens`, `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `seed` and `stop` of a request. It refuses pictures and JSON formats.
- The model can call tools: `tools`, `tool_calls` and messages with the role `tool` work as in the OpenAI API. `tool_choice` can be `auto` or `none`. A call is sent when it is complete. Until then, a stream gets a comment every few seconds. If `max_tokens` ends the answer in the middle of a call, that call is not sent.
- A long prompt takes time: 20000 tokens can take 3 minutes before the first text comes. Until then, a stream gets comments, so the connection is not silent. A program that waits only for text may need a longer time limit.
- It answers one request at a time. Others wait. When a client closes the connection, the server stops writing for it.
- The start of a conversation that it has already read is not read again. After an answer of more than about 2000 tokens it can have to read everything again.
- Only programs on the same computer can use it, and only web pages that come from it.

A conversation has room for 32768 tokens, `--ctx` changes that up to 131072. Every 2048 tokens take 14.5 MB more. The largest context needs 0.7 GB more than the default one. Results were compared with a second calculation up to 4400 tokens only. With a text of 20000 tokens, two questions about its beginning were answered correctly. `build/muse_server` without a model lists all options.

`make test-server` tests the server with a stand-in for the engine, so without a graphics card and a model file.

## Drafter

A drafter is a small model that guesses the next tokens. The big model then reads all guesses at once, together with the last token, and compares each one with what it would write itself. Right guesses are kept. From the first wrong one on, they are thrown away. That can be faster than writing one token after the other. How much depends on how many guesses are right, and that depends on the text.

The drafter for this model is Meta's DFlash 2, `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.9 GB) from [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). Drafters with another structure are refused.

```bash
build/muse_server --drafter dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf
```

`build/muse_run` has the same option. The drafter also says how likely each of its guesses is. If it is unsure, the big model gets only 5 guesses, and up to 15 if it is sure. `--draft N` sets a lower limit than 15.

Writing speed in tokens per second on a Radeon 890M, with `Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf`, for 96 to 112 tokens after a text of the given length. The values with the drafter and temperature 0 are the middle of two or three runs, the others are from one run:

| Text | Tokens before | Temperature | without | with the drafter |
|---|---|---|---|---|
| C code | 500 | 0 | 10.4 | 29.1 |
| technical notes | 500 | 0 | 10.3 | 15.6 |
| other technical notes | 4,000 | 0 | 9.8 | 27.0 |
| other technical notes | 12,000 | 0 | 9.2 | 29.6 |
| C code | 500 | 1 | 10.5 | 23.1 |
| technical notes | 500 | 1 | 10.1 | 9.5 |
| other technical notes | 4,000 | 1 | 9.6 | 19.4 |

The speed depends on the text: the more predictable it is, the more guesses are right. With temperature 1 the runs differ more, because every run writes another text. If few guesses are right, writing can also be slower than without a drafter, as in one row of the table.

- It needs about 2 GB more memory. To start with the smaller model file and a context of 32768 tokens, 12.6 GB have to be free. If there is less, the engine says so and does not start.
- The server's line about each request also says how many guesses were right. `build/muse_run` prints it at the end.
- With a temperature, every token keeps the chance that the big model gives it, with `repeat_penalty`, `top_k`, `top_p` and `min_p` as in the request. The same `seed` gives another text than without a drafter.
- With temperature 0, the text can differ from the one without a drafter. The kernels for several tokens add the numbers in another order than the ones for a single token, and the engine rounds to 8 bits many times, so some values are rounded the other way. If two tokens are almost equally likely, the other one can win, and the text goes on differently from there.

Wrong guesses leave nothing behind: what the models stored for them is overwritten by the next tokens. After an answer of more than about 2000 tokens, a conversation may have to be read again a few tokens earlier than without a drafter.

With both model files, the drafter was tried with a question about a text of 4300 tokens, a second question after it, and a tool call.

## Model files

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

## Tests

`make test` runs the kernels on the graphics card with made-up inputs and matrices, and compares the results with the same calculation on the CPU. It needs a `gfx1150` card and no model file. `build/test_kernels --model file.gguf` takes the matrices from a model file instead. It reads one matrix per format, never the whole model.

The test then writes a small made-up model to `build/`, with four layers and a small vocabulary, and runs the engine with it.

`make test-cpu` runs the same kernels on the CPU, without a graphics card. It needs an x86-64 CPU, clang and Python, and takes a few minutes. The kernels are the real ones, turned into CPU code. It does two things that a run on the card cannot:

- It checks every memory access. On the card, an access outside a buffer can go unnoticed or stop the whole card. Here it ends the test and names the line of the kernel.
- It lets the parts of a kernel that run side by side (waves) run at different speeds, in three orders. So it finds a barrier that is missing inside a kernel. Two normalization kernels had such a mistake: a fast wave could overwrite a sum that a slow one was still reading. On the card this changed the result only once in several hundred runs. Here the test finds it every time.

It cannot tell how long a kernel takes on the card, and it does not notice when a kernel starts before an earlier one has finished. The engine gets only a short test here, with a prompt of a few hundred tokens.

`build/test_kernels --drafter` and `build/test_engine --drafter` run only the tests of the drafter, with a small made-up one. The same programs in `build/cpu/` do it without a graphics card, but the engine test takes several minutes there.

Matrices in nine formats have fast kernels for prompts: IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K and Q5_K. The engine also accepts matrices in Q3_K, Q2_K, Q2_0, IQ1_M and Q8_0, but reads prompts with them token by token, which is slow.

The output layer does not multiply the whole output matrix. With a copy that has 1 bit per weight it first works out a rough value for every token, and then the exact values of about 2048 with the highest ones. The next token is always one of these, or a control token. So the most likely token can be missing. At 795 places in real texts it was on the list every time, with each of the two model files above. The exact values come from the graphics card if `output.weight` is IQ3_S or IQ3_XXS, as in the two model files above, and from the CPU for other formats.

Unlike the Qwen engine, this one reads the GGUF directly, without a packing step.

| File | What it does |
|---|---|
| `src/muse_gguf.c` | reads the GGUF header, loads tensors, turns weights into floats on the CPU, makes the 1-bit copy of the output matrix |
| `src/muse_tok.c` | cuts text into pieces the way Muse expects, and knows its special tokens |
| `src/muse_run.c` | answers one prompt |
| `src/muse_server.c` | the server |
| `src/muse_chat.c` | turns a conversation into tokens, and splits what the model writes into reasoning, answer and calls |
| `src/muse_tools.c` | describes the tools to the model, and turns its calls into JSON and back |
| `src/muse_info.c` | prints the contents of a model file, or the tokens of a text |
| `src/muse_load.c` | loads a model into graphics memory |
| `src/muse_forward.c` | runs the layers of the model, for up to 256 tokens at once |
| `src/muse_output.c` | finds the most likely next tokens and picks one |
| `src/muse_drafter.c`, `src/muse_drafter.h` | loads and runs the drafter |
| `src/muse_ahead.c` | reads guessed tokens ahead, and keeps or rejects them |
| `src/test_kernels.c` | compares the kernels with the CPU |
| `src/test_engine.c` | writes a small made-up model and tests the engine with it |
| `src/test_drafter_kernels.h`, `src/test_drafter.h` | the parts of these two tests for the drafter |
| `test_cpu/cpu_rt.c` | runs the kernels on the CPU, for `make test-cpu` |
| `test_cpu/kernels_to_cpu.py`, `test_cpu/builtins.h` | turn the kernels into CPU code |
| `kernels/gemv_decode.cl` | a matrix times the inputs of one token, for IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K and Q3_K |
| `kernels/more_types.cl` | the same for IQ2_XS, Q2_K, Q2_0, IQ1_S, IQ1_M, IQ4_XS, Q5_K and Q8_0 |
| `kernels/gemm_wmma128.cl` | a matrix times the inputs of 17 to 96 tokens, for reading prompts. For Q5_K also of 2 to 16. |
| `kernels/gemm_wmma256.cl` | the same for 97 to 256 tokens |
| `kernels/ffn_wmma256.cl` | the feed-forward part of a layer for 97 to 256 tokens |
| `kernels/q4k_few.cl` | a Q4_K matrix times the inputs of 2 to 16 tokens |
| `kernels/check.cl` | the same for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S and IQ4_XS |
| `kernels/attention.cl` | attention for one token, and for up to 16 tokens at the start of a text |
| `kernels/attention_few.cl` | the same for 2 to 16 tokens later in a text |
| `kernels/attention_wmma.cl` | the same for more than 16 tokens |
| `kernels/lm_head.cl` | the output layer: finds the most likely next tokens |
| `kernels/drafter.cl` | the parts of the drafter that the big model does not have |
| `kernels/common.cl` | layout of the stored keys and values, SiLU |
| `kernels/norms.cl` | normalization, the residual sum, position rotation, storing keys and values |

The tables for the IQ formats are in `../common/iq_tables.h`. The part of the tokenizer that all models share is in `../common/bpe_tokenizer.c`. The kernel helpers that both engines use are in `../common/kernel_common.cl`, and the code that unpacks the IQ and Q4_K formats in `../common/iq_decode.cl`.

The tokenizer follows the pattern in the model's original `tokenizer.json`, and gives the same tokens as the Hugging Face `tokenizers` library with that file. The only exception is characters that were added or changed in newer Unicode versions than the library uses.

llama.cpp b13071 differs from the original in these cases:

- It knows upper and lower case only for A to Z. `CAFÉS` is one piece here and in the original, but llama.cpp cuts it into `CAFÉ` and `S`.
- It has older Unicode tables, so newer characters do not count as letters, marks or numbers.
- With special tokens off, it still reads `<|start|>` and `<|message|>` as special tokens. Here they are plain text.
