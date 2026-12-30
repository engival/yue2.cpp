# Third-party notices

yue2.cpp is MIT licensed (see LICENSE). It ships **no model weights**. The
converter reads weights the user has obtained from Hugging Face themselves.

## Code lineage

- **llama.cpp** (`llama.cpp/` submodule, which also carries **ggml**) —
  Copyright (c) 2023-2026 The ggml authors and the llama.cpp contributors,
  MIT. `yue2-ar` links `libllama`/`libggml` for the whole AR inference path
  (context, batching, sampling primitives it doesn't reimplement, KV cache);
  `yue2-vae` links `libggml` only, for the tensor/graph runtime.
- **nlohmann/json** (`llama.cpp/vendor/nlohmann`, vendored inside the
  llama.cpp submodule) — Copyright (c) 2013-2025 Niels Lohmann, MIT.
  `yue2-ar` includes it directly for `plan.json`/`plan_manifest.json`.
- **llama.cpp `conversion/qwen.py`** (`QwenModel.token_bytes_to_string`,
  `QwenModel.bpe`) — Copyright (c) 2023-2026 The ggml authors and the
  llama.cpp contributors, MIT. Copied nearly verbatim into
  `convert/convert_ar.py` (see the comment above those functions there) to
  turn the raw `qwen.tiktoken` ranks into the gpt2-style vocab + merges GGUF
  expects, since there is no HF `tokenizer.json` to convert from. The same
  two functions now also live in C++ in `src/convert.cpp` (`bpe()`,
  `build_vocab()`), the converter inside `yue2 convert`; its byte → code point
  table is GPT-2's `bytes_to_unicode()` (OpenAI `encoder.py`, MIT), rewritten.
- **SHA-256** — `yue2 convert` hashes the checkpoint with the implementation
  llama.cpp already vendors (`llama.cpp/vendor/hash/sha256`, Igor Pavlov,
  public domain); nothing new is vendored.
- **NumPy** — Copyright (c) 2005-2025 NumPy Developers, BSD-3-Clause.
  `src/convert.cpp` reimplements two of its float routines so the C++
  converter reproduces the Python one bit for bit: the pairwise summation
  behind `np.linalg.norm` and the AVX2/AVX512F float32 `exp`
  (`loops_exponent_log`: Cody-Waite reduction, rational minimax coefficients).
- **stable-diffusion.cpp** — Copyright (c) 2023 leejet, MIT. The Conv1D /
  ConvTranspose1D / SnakeBeta block structure in `src/` follows the pattern of
  its `ltx_audio_vae.hpp`.
- **stable-audio-tools** (Oobleck VAE architecture) — Copyright (c) 2023
  Stability AI, MIT. Commit a6ae0cdf8b2eb1567a4b42ceadddec3712d99d45.
- **BigVGAN SnakeBeta** — Copyright (c) 2022 NVIDIA CORPORATION, MIT.
- **acemusic.cpp** ([ServeurpersoCom/acemusic.cpp](https://github.com/ServeurpersoCom/acemusic.cpp)) —
  Copyright (c) 2023-2026 The acemusic.cpp authors, MIT. Its language-model
  headers are vendored unmodified in `src/ace/` (commit
  53bc029db12cd8568658e71c077afa3a62274df2, `src/ace/LICENSE`) and compiled into
  `yue2` through `src/ace_writer.cpp`, whose stage loops follow them. Parts of
  those headers are adapted from **ACE-Music/ACE-Music-V1-Flash**'s code,
  Apache-2.0 (`src/ace/ACE-Music-V1-Flash.LICENSE`), and `langid.h` from
  **langid.py** (Copyright (c) 2011 Marco Lui, BSD-2-Clause) and **py3langid**
  (Copyright (c) 2021 Adrien Barbaresi, BSD-3-Clause, `src/ace/py3langid.LICENSE`).
- **yyjson** (`src/ace/yyjson/`) — Copyright (c) 2020 YaoYuan, MIT, license text
  at the head of `yyjson.h`. Those headers read the model's config with it.
- **YuE2 reference inference** (`yue2_infer`, m-a-p) — the exact-boundary
  tiled decoding scheme is reimplemented from its documented math, not copied.

All of the above are MIT (NumPy BSD-3-Clause, the SHA-256 public domain, the parts of `src/ace/` named above
Apache-2.0 and BSD); their full license texts are included with the
respective upstream projects (`llama.cpp/LICENSE`, and the same permissive
text for the smaller snippets — see each project's repository for the
canonical copy). `convert/requirements.txt` additionally installs
**transformers** (Apache-2.0, HuggingFace) at runtime for
`bytes_to_unicode()` (used by the copied BPE code above) and for loading
`modeling_vae.py`'s `PretrainedConfig` base class; it is a dependency, not
copied code.

## Libraries in the release binaries

The prebuilt archives link these statically (Linux) or ship libFLAC and libogg as
DLLs (Windows); their license texts are in the archive's `licenses/` directory.

- **libFLAC** — Copyright (c) Xiph.Org Foundation and contributors, BSD-3-Clause.
- **Shaderc** — Copyright (c) The Shaderc Authors (Google), Apache-2.0; with
  **glslang** (The Khronos Group and others, BSD-3-Clause and other permissive
  terms), **SPIRV-Tools** (The Khronos Group, Apache-2.0) and **SPIRV-Headers**
  (The Khronos Group, MIT). ggml's Vulkan backend links them statically, on both
  platforms, to compile fused shaders at run time.
- **libogg** (Windows archive only, a libFLAC dependency there) — Copyright (c)
  Xiph.Org Foundation, BSD-3-Clause.

## Model weights (NOT included, NOT covered by this license)

- **m-a-p/YuE2-Vae** and **m-a-p/YuE2-3B** — CC BY-NC 4.0. Non-commercial.
  Converting them to GGUF with this tool does not change their license.
- **[goldhub/YuE2-VAE-RS-x3](https://huggingface.co/goldhub/YuE2-VAE-RS-x3)**
  (Ruach Studio) — CC BY-NC 4.0. Non-commercial. An alternative decoder,
  trained from m-a-p/YuE2-Vae, that `yue2 vae` can read.
- **ACE Music v1 Flash**, by [ACE Music](https://acemusic.ai) (`yue2 ace-score`, `writers`; GGUFs at
  [Serveurperso/ACE-Music-V1-Flash-GGUF](https://huggingface.co/Serveurperso/ACE-Music-V1-Flash-GGUF)) —
  "ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement,
  Copyright © 2026 TimeDomain, Inc. All Rights Reserved."
  [The agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) — read it before use.
- **[ACE Music v1 Flash LM, HoppouAI LoRA](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA)**, by HoppouAI
  (`--ace-lora`) — a Model Derivative of ACE Music v1 Flash, https://acemusic.ai, under the same agreement and
  copyright notice. A GGUF that `convert/merge_ace_lora.py` writes from the two is one as well.
