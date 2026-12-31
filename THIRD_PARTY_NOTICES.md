# Third-Party Notices

This repository includes or derives tables, data layouts, and code from the following third-party projects.

---

## ggml / llama.cpp

Lookup grids in `common/iq_tables.h` (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` grids and sign tables) and GGUF/GGML quantization block definitions (`Q4_K`, `Q5_K`, `Q6_K`, `IQ*`, `MXFP4`) follow the upstream ggml / llama.cpp format and tables. The kernels that unpack these formats, in `common/iq_decode.cl` and the kernel folders of the models, follow the same layouts. The code in `muse-glimmer-30b/src/muse_gguf.c` that turns these formats into floats follows the ggml versions.

These parts were written for this repository after reading files of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT; paths as in release `b13071`):

- the Qwen engine and its kernels: `src/models/qwen4exp.cpp`, `src/models/delta-net-base.cpp` and `ggml/src/ggml-cpu/ops.cpp`; its vision encoder: `tools/mtmd/models/qwen3vl.cpp`
- the tokenizers: `src/llama-vocab.cpp`
- the Muse engine: `src/models/muse-glimmer.cpp`
- Muse's drafter, `muse-glimmer-30b/src/muse_drafter.c` and `kernels/drafter.cl`: `src/models/dflash.cpp`, `src/models/dflash2.cpp`, `common/speculative.cpp` and `conversion/qwen.py`

Qwen's drafter, `qwen-35b-a3b/src/dflash2.c` and `kernels/k_dflash2.cl`, was written after reading `src/models/dflash2.cpp`, `src/models/dflash.cpp` and `common/speculative.cpp` in [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse), a fork of llama.cpp with the same license and copyright notice (state of 12 December 2026).

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## stb_image.h

`qwen-35b-a3b/src/stb_image.h` (v2.28) is unmodified upstream code by Sean Barrett, dual-licensed under the Public Domain (Unlicense) or MIT License. Its full header and license terms are preserved inside the file.

```text
MIT License

Copyright (c) 2017 Sean Barrett

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Mesa RADV

The GFX1150 PM4 compute preamble sequence and AMDGPU DRM compute packet programming in `common/drm_rt.c` follow the public register and PM4 packet sequences established by Mesa RADV. The time stamp after each dispatch (`DRM_GPU_TIMES=1`) follows the `RELEASE_MEM` packet in Mesa's `src/amd/common/ac_cmdbuf_cp.c` and `sid.h` (revision `b3653a3d066cef08bcb76fcc885fa2be0efe7934`; Copyright 2011, 2012 Advanced Micro Devices, Inc., Copyright 2024 Valve Corporation; MIT).

```text
MIT License

Copyright (c) Mesa 3D Graphics Library authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## shifter-780m

Two kernel files of the Qwen engine follow the method of shaders in [shifter-780m](https://github.com/busterwood/shifter-780m) by Chris Austin (Apache License 2.0, revision `bb0a4c4e99933b8c6dbc6f8007a80a5f256cc578`), written again in OpenCL C for this engine's data layouts:

- `qwen-35b-a3b/kernels/k_attention_wmma.cl`: the shared list of selected pools for 16 tokens follows `src/shaders/qwen4_qsa_union.comp`, and the attention over that list follows `src/shaders/qwen4_qsa_fa.comp`.
- `qwen-35b-a3b/kernels/k_gdn_wmma.cl`: the chunks of 32 tokens and the inverse in blocks of 16 follow `src/shaders/gdn_rec_b.comp`.

Three more ideas come from its documentation (`PERFORMANCE.md`, `docs/qwen4.md`), not from its shaders: tiles of 128 rows and 128 tokens for dense products (`k_gemm_prompt.cl`, `k_gemm_prompt.inc`), and, for the experts (`k_moe_prompt.cl`, `k_moe_prompt.inc`), results as 16-bit floats and one read of the inputs for gate and up.

One kernel of the Muse engine, `muse-glimmer-30b/kernels/attention_few.cl`, multiplies keys and queries as 16-bit floats with the matrix instruction, as `qwen4_qsa_fa.comp` does. The rest of it follows the older kernels of this engine.

The project has no NOTICE file. It credits [TensorFold](https://github.com/ashhart/TensorFold) by Ashley Hart (Apache License 2.0) for the inspiration of its transposed attention.

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object files, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by the Licensor for the
      purpose of discussing and commenting on the Work, but excluding
      communication that is conspicuously marked or otherwise designated in
      writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) were submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Work; and

      (d) If the Work includes a "Notice" file as part of its
          distribution, any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such Notice file, excluding those notices that do not
          pertain to any part of the Work, in at least one of the
          following places: within a Notice file distributed as part of
          the Work; within the Source form or documentation, if provided
          along with the Derivative Works; or, within a display generated
          by the Derivative Works, if and wherever such third-party notices
          appear. The contents of the Notice file are for informational
          purposes only and do not modify the License. You may add Your
          Own attribution notices within Derivative Works that You
          distribute, alongside or as an addendum to the Notice file
          from the Work, provided that You do not modify the License.

      You may add Your own copyright notice to Your modifications and
      may provide additional or different intellectual property rights
      terms and conditions for use, reproduction, or distribution of
      Your modifications, or for any such Derivative Works as a whole,
      provided Your use, reproduction, or distribution of the Work otherwise
      complies with the License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor for inclusion in the Work shall be under
      the terms and conditions of this License, without any remaining
      terms or conditions. Notwithstanding the above, nothing herein shall
      supersede or modify the terms of any separate license agreement you
      may have with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and fair use in describing the
      origin of the Work and reproducing the content of the Work.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contribution) on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS
      OF ANY KIND, either express or implied, including, without limitation,
      any warranties or conditions of TITLE, NON-INFRINGEMENT,
      MERCHANTABILITY, or FITNESS FOR A PARTICULAR PURPOSE. You are solely
      responsible for solving Your own issues with the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Warranty and Liability. In no event and under no
      legal theory, whether in tort (including contract, including
      negligence), or otherwise, unless required by applicable law (such as
      deliberate and grossly negligent acts) or agreed to in writing, shall
      any Contributor be liable for any damages, including any direct,
      indirect, special, incidental, or consequential damages of any
      character arising as a result of this License or out of the use or
      inefficiency of the Work (including but not limited to damages for
      loss of profits, work stoppage, computer failure or malfunction, or
      any and all other commercial damages or losses), even if such
      Contributor has been advised of the possibility of such damages.

   9. Accepting Warranty or Liability. While redistributing the Work or
      Derivative Works thereof, You may accept support, warranty, or
      additional liability distribution, and offer to indemnify, defend,
      and/or other liability obligations and/or rights consistent with
      this License. However, in accepting such obligations, You may act
      only on Your own behalf and on Your own sole responsibility, and not
      on behalf of any other Contributor, and only if You agree to indemnify,
      defend, and/or hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice to the next line of the LICENSE file, with the
      brackets "[]" replaced by your own identifying information. (Don't
      include brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and a descriptive optional line of text be
      included on the same line as the copyright notice.

   Copyright 2026 Chris Austin

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

---

## DFlash

The drafters of both engines are DFlash 2 models ([paper on DFlash](https://arxiv.org/abs/2602.06036), [article on DFlash 2](https://inco.ai/blog/dflash2/)). Muse's drafter was compared with `dflash/model.py` in [z-lab/dflash](https://github.com/z-lab/dflash) (MIT License, revision `1a3834c3bcadca24a3b996ef102ec8dd957514a0`) and with `qwen3_dflash2.py` in [vLLM](https://github.com/vllm-project/vllm) (Apache License 2.0). No code was taken from either.

```text
MIT License

Copyright (c) 2026 Z Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## enigma-labz

The matrix kernels for up to 8 and up to 16 tokens in `muse-glimmer-30b/kernels/q4k_few.cl` use an idea from `muse-glimmer-1.5-30b/lds.patch` in [enigma-labz](https://github.com/jarojarojaro-jaro/enigma-labz) (MIT License, revision `34149341e0ae1bf84d23f3caa7840f413d231e52`): with up to 8 tokens, only half of the sums have to be added up between the waves.

```text
MIT License

Copyright (c) 2026 jarojarojaro-jaro

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Methods from papers

- Skipping small inputs in `muse-glimmer-30b/kernels/gemv_decode.cl`: TEAL, [Training-Free Activation Sparsity in Large Language Models](https://arxiv.org/abs/2408.14690).
- Softmax in steps in the attention kernels: [FlashAttention](https://arxiv.org/abs/2205.14135).
- Accepting a drafter's guesses so that the chances of the big model stay: [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) and [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318).

---

## Unicode Character Database

The tables in `common/unicode_tables.h` are derived from the Unicode Character Database.

```text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```
