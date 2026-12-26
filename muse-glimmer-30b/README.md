# Muse Glimmer 1.5 30B

This folder will hold an engine for Muse Glimmer 1.5 30B on AMD RDNA 3.5 graphics, next to the Qwen one. It arrives in small parts. **It cannot run the model yet.**

What is here now: the code that reads the model file, and a small program that shows what is in it.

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

Unlike the Qwen engine, this one reads the GGUF directly, without a packing step.

| File | What it does |
|---|---|
| `src/muse_gguf.c` | reads the GGUF header, loads tensors, turns weights into floats on the CPU |
| `src/muse_info.c` | prints the contents of a model file |

The tables for the IQ formats are in `../common/iq_tables.h`.
