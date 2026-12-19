# STATUS — Ruach Studio YuE2-VAE-RS x3 decoder (GGUF) support in `yue2 vae` / `song` / `batch`

**Done; verified against the torch CPU reference.** `yue2 vae` reads the
YuE2-VAE-RS x3 GGUFs (`goldhub/YuE2-VAE-RS-x3`, e.g.
`YuE2-VAE-RS-x3_v3.2-F32.gguf`, 803 MB) next to the Standard m-a-p decoder; the
Standard path is unchanged (golden re-run below). `song` / `batch` refuse the
x3 decoder on Vulkan unless `--nar-f32` is given, because the in-process decode
inherits the NAR's matmul precision and x3 is float32 only.

This is an addition to SPEC.md (the GGUF layout in §2 is m-a-p's converter); the
x3 file is a second, independently produced GGUF layout — §7 records what the
loader relies on.

## 1. What the x3 GGUF is

Ruach Studio's decoder is the same Oobleck VAE family with 200.8 M params
(vs 66.4 M), trained to smooth the Standard decoder's continuous artifacts
(100 Hz ripple, seam lines, lattice). Format, from the file itself:

- `general.architecture = "yue2-vae"`, metadata under **`yue2-vae.*`** (not our
  `yue2vae.*`): `latent_channels = 64`, `sampling_rate = 48000`,
  `upsampling_ratios = [6,5,4,4,2,2]` (**execution order**), `decoder_pre_units
  = 3`, `decoder_extra_units = 3`, `halo_frames = 60`, `weights_f32 = true`,
  `train_step` (v1 161953, v3.2 59956).
- Tensor names: `decoder.conv1`, `decoder.pre.{0..2}.{snake1,conv1,snake2,conv2}`,
  `decoder.block.{0..5}.snake1`, `.conv_t1`,
  `.res_unit{1..6}.{snake1,conv1,snake2,conv2}`, `decoder.snake1`,
  `decoder.conv2` (no bias). Raw weight-norm pairs `weight_g` / `weight_v`
  (`weight_g` is GGUF `ne = [1, 1, rows]`), Snake alpha/beta **log-scale**.
- Graph: `conv1(k7)` → 3 pre residual units at the latent rate (dilations
  1,3,9) → 6 blocks (Snake → `conv_t1` stride `s` = 6,5,4,4,2,2, kernel `2s`,
  pad `ceil(s/2)`, **output_padding `s % 2`** → 6 residual units, dilations
  1,3,9,1,3,9) → Snake → `conv2(k7)`.
- **Output is `1920·T` samples**, not `1920·T − 64`: the stride-5 block's
  `output_padding = 1` keeps the sample that m-a-p's decoder drops (torch
  ConvTranspose1d length is `s·L + out_pad − (s % 2)`; the −1 propagates
  through the downstream ×4·4·2·2 = 64).
- Float32 only (weights and matmuls).

## 2. Loader (`src/stage_vae.cpp`)

`is_ruach_gguf()` keys on `yue2-vae.latent_channels` / `.upsampling_ratios`.
`load_ruach_tensors()` maps the names above to the canonical
`decoder.layers.*` the graph already reads, folds `weight_norm` in double,
exponentiates Snake alpha / turns beta into `1/(exp(beta)+1e-9)`, rearranges
each `conv_t1` weight (`[2s, Cout, Cin]` → `[2, Cin, s·Cout]`) exactly as the
Standard loader does, and dies on any tensor it did not expect. `Config` gains
`pre_units`, `extra_units`, `output_padding`; `output_length()` walks the
strides instead of hard-coding `−64`. `conv_transpose1d` takes `out_pad`.

`run_vae` enforces the decoder's limits:
- `--im2col f16` and `--vk-f16-matmul` : **refused** ("float32 only").
- Tiling halo: `max(--halo-frames, metadata halo_frames)` — prints
  `halo:    16 -> 60 (the decoder's required context)`. Core stays 256.
- `vae_model_info()` (header) reads the metadata alone; `run_batch` uses it
  to refuse Vulkan `song`/`batch` with x3 unless `--nar-f32`, to write
  `vae_halo_frames: 60` in `config.json`, and to compute
  `audio_seconds = 1920·T/48000` in `result.json` / the batch summary.

The Standard path (names, `−64`, halo 16, f16 options) is untouched.

## 3. Verification (2026-12-19, `YuE2-VAE-RS-x3_v3.2-F32.gguf`)

Reference: torch CPU decoder built from the kit's `yue2_vae_rs.py` structure
(validated against the kit's own `decode_tiled` at **127–139 dB** interior on
the same window). Input: a 750-frame window (latent frames 1280..2029) of a
rendered song → 1,440,000 samples/ch.

Command (untiled CPU):
```
build/yue2-vae -m ~/.cache/huggingface/hub/models--goldhub--YuE2-VAE-RS-x3/snapshots/<rev>/VAE-RS/YuE2-VAE-RS-x3_v3.2-F32.gguf \
    -i win1280_2030.npy --cpu --threads 8 --full --npy out.npy
```

| run | vs torch CPU | notes |
|---|---|---|
| CPU untiled | **123.4 dB** (max err 1.6e-06) | 31.2 s decode |
| CPU tiled, core 256, halo 16→60 | **123.7 dB** (trim 0.2 s edges) | 38.3 s; tiled vs untiled **133.6 dB** |
| Vulkan AMD 7900 XTX, exact F32, untiled | **116.8 dB** | **0.663 s** decode, 1.4 s load |
| Vulkan vs CPU untiled | 116.9 dB | |

Regression — Standard decoder, `alley_swing_s1` latent, `--frames 8 --full
--cpu`: **99.8 dB** vs `tests/golden/alley_swing_s1_f8.npy` (unchanged).

Full song (3873 frames, 154.92 s), Vulkan AMD, tiled 16 tiles core 256 halo
60: **4.955 s** decode (vs ~7.5 s for Standard on a 164 s song, README), output
7,436,160 samples/ch = 1920·3873. Vulkan exact vs torch CPU was 116.8 dB on the
window, so the full decode is the same decoder path.

End-to-end `song` (one request, seed 3, AMD, `--vae <x3>
--nar-f32`, 4290 frames → 8,236,800 samples = 171.60 s): NAR 58.3 s, VAE 6.4 s,
e2e 89.9 s (AR 5.7 + semantic 18.6 s). The in-process VAE output is
**bit-identical** (max |err| 0.0) to a standalone `yue2 vae -m <x3>` decode of
the artifacts' `latent.npy`; `config.json` records `nar_precision: "f32"`,
`vae_halo_frames: 60`, and `result.json` `audio_seconds: 171.6`. `--nar-f32`
changes the AR sampling too (README): this run's latent is 4290 frames vs the
Standard batch's 3873, so it is a different song, not the same one at higher
precision. The VAE cost of the option is small; the NAR cost is the price
(58 s vs ~13 s f16-staged).

Guards (all exercised):
```
yue2-vae ... --im2col f16      -> error: --im2col f16: the YuE2-VAE-RS x3 decoder is float32 only
yue2-vae ... --vk-f16-matmul   -> error: --vk-f16-matmul: the YuE2-VAE-RS x3 decoder is float32 only
yue2 song --vae <x3> --gpu 0   -> error: ... rerun with --nar-f32, or decode the saved latent separately
```

## 4. Use

```bash
# Standalone exact decode of any saved latent (best way; no NAR precision constraint)
build/yue2 vae -m YuE2-VAE-RS-x3_v3.2-F32.gguf -i DIR/latent.npy -o out.flac --gpu 0

# In-process from song / batch: must use --nar-f32 (whole process exact F32)
build/yue2 song --request R.json --out out.flac --vae YuE2-VAE-RS-x3_v3.2-F32.gguf --gpu 0 --nar-f32
```

`--core-frames` can stay 256; a smaller `--halo-frames` is raised to the
decoder's 60 with a printed notice.

## 5. Does it fix the pops? No

Decoded the full latent of the same song with x3_v1 (torch, kit
structure) and x3_v3.2 (this ggml port) and ran a transient detector on each:

| measure (155 s take) | Standard (s16) | x3_v1 | x3_v3.2 |
|---|---|---|---|
| audible 2–16 kHz events >12 dB | 51 | 39 | 40 |
| of which ≤3 ms / >18 dB / >24 dB | 20 / 14 / 3 | 9 / 9 / 2 | 13 / 8 / 2 |
| max excess | +34.1 dB @ 68.152 s | +33.7 @ 116.125 | +32.9 @ 116.125 |
| spur ticks 17.5–23.5 kHz | 72 | 44 | 40 |
| strongest spur | −57.7 dBFS | −63.4 dBFS | −60.3 dBFS |

The loud bursts are the same events at the same times in all three decodes
(e.g. 68.152, 116.125, 116.797, 20.323, 53.230 s), and their ±10 ms waveforms
stay correlated (0.64–0.95 std vs v3.2; 0.73–0.98 std vs v1) with aligned
peaks: they are driven by the latent, not by the Standard decoder's defects.
x3 only quiets/half-removes the >17 kHz spur family and shifts the tone
slightly (band SNR std vs x3: 0–1k 16.6 dB, 1–4k 3.6, 4–8k −1.3, 8–16k −2.5).
