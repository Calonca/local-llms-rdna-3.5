# Muse Glimmer 1.5 30B

This folder will hold an engine for Muse Glimmer 1.5 30B on AMD RDNA 3.5 graphics, next to the Qwen one. It arrives in small parts. **It cannot run the model yet.**

What is here now: the code that reads the model file, the tokenizer, and a small program that shows both.

```bash
make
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

Unlike the Qwen engine, this one reads the GGUF directly, without a packing step.

| File | What it does |
|---|---|
| `src/muse_gguf.c` | reads the GGUF header, loads tensors, turns weights into floats on the CPU |
| `src/muse_tok.c` | cuts text into pieces the way Muse expects, and knows its special tokens |
| `src/muse_info.c` | prints the contents of a model file, or the tokens of a text |

The tables for the IQ formats are in `../common/iq_tables.h`. The part of the tokenizer that all models share is in `../common/bpe_tokenizer.c`.

The tokenizer follows the pattern in the model's original `tokenizer.json`, and gives the same tokens as the Hugging Face `tokenizers` library with that file. The only exception is characters that were added or changed in newer Unicode versions than the library uses.

llama.cpp b13071 differs from the original in these cases:

- It knows upper and lower case only for A to Z. `CAFÉS` is one piece here and in the original, but llama.cpp cuts it into `CAFÉ` and `S`.
- It has older Unicode tables, so newer characters do not count as letters, marks or numbers.
- With special tokens off, it still reads `<|start|>` and `<|message|>` as special tokens. Here they are plain text.
