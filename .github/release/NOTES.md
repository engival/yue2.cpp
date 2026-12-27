**yue2.cpp**: YuE2-3B song generation (lyrics + style prompt → full-length 48 kHz stereo FLAC) on ggml/Vulkan. No PyTorch, any GPU with a Vulkan driver.

## New since v0.1.1

- **Small cards and long songs.** `song`, `batch` and `render` look at the free VRAM before each song's audio stage and keep everything loaded, or hold one set of weights at a time (same sound), or also render the song in overlapping 90 s pieces. `--low-memory` asks for the last one directly: about 3.7 GiB for a song of any length. `--low-memory=off` keeps the old behaviour. A song rendered in pieces differs in the fine detail from the same seed in one piece.
- An **RX 580 8 GB** makes full songs: 90 s of music in 194 s, a 3:38 song in 750 s, or 553 s with `--low-memory`.
- **Lyric and score cursors**: with `--artifacts`, each song also gets `cursor_trace.npy` and `cursor_map.json`, which say which word and which note of the score every frame is on. `--live-cursor` shows the word on screen while the song is being written.
- **`"score_key"`** forces the key of the written score, beside the existing `"score_tempo"`. **`"score_temperature"`** sets the sampling temperature of the score phase, for example to write a new ending after cutting a score that got stuck. The README now has one table of all request options.
- **`--stop-runaway`** (`song`, `batch`, `ar`): a song whose score gets stuck (50 bars without a sung note, or nearly at the token limit) is stopped before any audio is rendered. Its score is kept and the rest of the batch goes on. Off by default.
- **Two GPUs**: `yue2 batch --ar-only` writes the tokens on one card while `yue2 render` turns finished ones into audio on the other.
- **Ruach Studio's YuE2-VAE-RS x3 decoder**: `yue2 vae` reads their GGUFs (CC BY-NC 4.0, not included).

## Changed

- **llama.cpp / ggml moved from October to 2026-12-19.** The numerical tests against the PyTorch reference pass on AMD, Intel and CPU, and rendering speed is within a few percent of v0.1.1 on both cards.
- **A seed gives a different song than it did in v0.1.1.** Seeds were only ever repeatable on the same build and card. To keep a song, keep its `--artifacts` directory: `yue2 nar` and `yue2 vae` render its saved tokens again.
- Building from source needs Python 3 and CMake 3.22.1+, and no longer `glslc`. The first build downloads and compiles Shaderc.

## Downloads

| File | For |
|---|---|
| `yue2-@VERSION@-linux-x86_64.tar.gz` | Linux x86_64, glibc 2.35+ (Ubuntu 22.04 or newer and equivalents). One static binary; needs only `libvulkan.so.1`. |
| `yue2-@VERSION@-windows-x64.zip` | Windows 10/11 x64. `yue2.exe` + FLAC/ogg DLLs; needs a Vulkan driver and the MSVC x64 redistributable. |
| `SHA256SUMS.txt` | Checksums for both. |

Each archive has a `README-QUICKSTART.txt`. GGUFs converted with v0.1.0 or v0.1.1 are still valid; there is no need to convert again.

## Quick start

```
hf download m-a-p/YuE2-3B
hf download m-a-p/YuE2-Vae
yue2 song --request song.json --out song.flac --gpu 0
```

The first `yue2 song` converts the Hugging Face weights to GGUF next to the binary (one time, CPU, under a minute). See the [README](https://github.com/engival/yue2.cpp#readme) for the request format, scores, style changes and every option.

## Known limits

- The Windows build is CI-built; it is tested on real hardware only through user reports. Please open an issue, good or bad.
- Tested on Linux with an RX 7900 XTX and an RX 580 (RADV) and an Intel Arc Pro B70 (ANV). On NVIDIA (Windows), the AR stage has been reported working (#4); a full render is not confirmed yet.
- Free VRAM is read from the driver (`VK_EXT_memory_budget`); a driver without it reports the whole card as free. If a song runs out of memory, use `--low-memory`.
- The release builds write FLAC only; Opus output needs a build from source with libopusenc.

## Licences

yue2.cpp is MIT. The YuE2 model weights (m-a-p/YuE2-3B, m-a-p/YuE2-Vae) and the EAGLE-3 draft head are **CC BY-NC 4.0: non-commercial use only**. Third-party code is listed in `NOTICE.md` and `licenses/` inside each archive.
