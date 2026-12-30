# yue2.cpp — orientation for Claude

YuE2-3B song generation (lyrics + style → FLAC) on ggml/Vulkan, no Python at
runtime. One binary: `build/yue2 song|ar|trace|nar|vae|noise|ace-score`. README.md is the user
manual; this file is where things are and the rules that were learned the hard way.

## Map

- `SPEC.md` (VAE), `SPEC_AR.md`, `SPEC_NAR.md`, `SPEC_SINGLE.md` — the contracts
  each stage was built to. Math with line refs into the reference Python, GGUF
  layout, goldens, acceptance bars. Read the SPEC before touching a stage.
- `src/STATUS*.md` — what was actually built, measured numbers, deviations from
  the SPEC, exact commands. `STATUS_NAR_PERF.md` has the per-op profiles.
- `docs/vulkan_burst_investigation.md` — why F32 on ggml-vulkan needs
  `GGML_VK_DISABLE_F16` + `GGML_VK_DISABLE_COOPMAT` (fp16 staging of F32 matmul).
- Request JSON options (`score_key`, `score_tempo`, `score_temperature`, `abc_template`, `cfg_score`,
  `negative_*`, `sections`, `handover`, `semantic_keep`, `writers`, `ace`, …) — the table in README
  "Write a request" indexes them all. They have no CLI flags. A new option gets a
  row there; it is parsed and validated in `src/stage_ar.cpp`, tested in
  `tests/guidance.cpp`.
- `docs/SCORE_RECIPES.md` — how-to for editing a `score.abc` and feeding it back
  (`"abc"` / `"abc_template"`); `scripts/abc_transpose.lua` (plain Lua) is the
  one script it needs. Patterns only: no opinions, findings or private paths.
- `docs/ROADMAP.md` — what's next and why. The public tree carries no local
  paths, private scripts or addresses (the checklist lives outside this repo);
  keep it that way.
- `convert/` — safetensors → GGUF (`convert_vae.py`, `convert_ar.py`,
  `convert_nar.py`) and the torch-CPU reference scripts that make goldens.
  `yue2 convert` (`src/convert.cpp`, SPEC_CONVERT.md) is their C++ port and
  must stay byte-identical to them (`tests/gguf_compare.py`, `cmp`).
- `SPEC_RENDER.md` — `batch --ar-only` + `yue2 render`: the batch cut at the tokens, for
  drivers that use two GPUs.
- `SPEC_DRAFT.md` — EAGLE-3 speculative decoding (`--draft`). Behind CMake
  `YUE2_EAGLE3` (default ON) because it uses llama.cpp's experimental
  `src/llama-ext.h`: only `src/draft_eagle3.cpp` may include it; OFF builds the
  stubs in `draft_eagle3.hpp`. Keep `stage_ar.cpp` / `stage_song.cpp` `#ifdef`-free.
- `SPEC_ACE.md` — ACE Music's language model as a second writer: `yue2 ace-score`, and turns at one
  score and at the codes (`writers`, a list or a cast by section name; `Runner::ace_turn`, `Runner::ace_play_turn`). `src/ace/` is vendored, unmodified: change `src/ace_writer.cpp`,
  the only file that includes it. CMake `YUE2_ACE` (default ON); OFF builds stubs. Model tests:
  `yue2-ace-writer`, `tests/ace_turns.py` (`src/STATUS_ACE.md`).
- `SPEC_LORA.md` — `--nar-lora`, `--ace-lora`: adapters merged at load (`src/common/lora.hpp`, one key layout each).
- `src/lyric_cursor.*` — which lyric word and score note each frame is on (attention heads L14.H10 and
  L10.H3): `cursor_trace.npy` for every song, `--live-cursor` on screen. `src/score_map.*` — the word of
  every score note and where each lyric section begins (L12.H13): `score_map.json`. `src/STATUS_CURSOR.md`.
- `tests/golden/` — golden inputs/outputs (`*.npy` gitignored, `*_meta.json`
  committed with SHA-256s). `tests/out/` — scratch, gitignored.

## Rules

- **Goldens come from torch on CPU only.** Never torch on a GPU here (ROCm
  crashed the card; that's why this repo exists).
- **Two Vulkan devices, stable by PCIe slot:** 0 = AMD 7900 XTX (the user's
  render card), 1 = Intel Arc B70. Sub-agents use device 1 and CPU only; device 0
  is timed by the coordinator after `pgrep -af yue2` shows it idle.
- Per-agent build dirs (`build_*/`, gitignored); `build/` is the one the drivers use.
  Build with `nice -n 10 cmake --build DIR -j8` — never `-j` at the full core count
  (it stalls the user's desktop).
- `../songs/`, `~/.cache/huggingface`, `tests/golden/` are read-only.
- Style: tabs; braces on their own line except `} else {`; every variable earns
  its existence; `YUE2_WARN_FLAGS` clean.
- Agents report in a `STATUS*.md` (short, tables, exact commands); the
  coordinator commits. A cold review pass before commit has caught real bugs
  every time — keep doing it.

## ggml/Vulkan lessons (each cost hours)

- ggml-vulkan stages **both** F32 operands as fp16 when the device has fp16;
  `GGML_PREC_F32` is honoured only by flash-attention. Env vars are read once per
  device init → per-process. So a run has exactly one precision: `yue2 song` /
  `yue2 batch` decode the VAE at the NAR's, and the exact-F32 decode is the
  standalone `yue2 vae` (SPEC_SINGLE §2.2 — it used to be a forked child).
- F32 K/V makes attention an F32×F32 matmul (slowest path); F16 K/V (`--kv-f16`)
  puts it on coopmat. Flash-attention wins on both cards with coopmat on (the Arc
  needs our fork's coopmat1 FA for its 8x16x16 shape); without coopmat
  (`--nar-f32`) the Arc's FA is the scalar kernel and loses to `--query-chunk`.
- `ggml_gallocr` recycles graph-owned input tensors between evaluations; inputs
  that must survive live in their own backend buffer.
- ggml-vulkan returned zeros for kv heads ≥ 1 on a strided-ne2 F32 `mul_mat`
  src0; attend over the contiguous cache with a wider mask instead.
- libllama exposes no per-layer K/V → the NAR re-prefills the AR prefix in raw
  ggml (1–3 s per chunk); Q8_0 AR weights are fine for that (33 dB).
