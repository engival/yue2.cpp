**yue2.cpp**: YuE2-3B song generation (lyrics + style prompt → full-length 48 kHz stereo FLAC) on ggml/Vulkan. No PyTorch, any GPU with a Vulkan driver.

## New since v0.3.0

- **ACE Music joins in.** The language model of [ACE Music v1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) now runs inside `yue2`. It speaks the same score and audio-token language as YuE2, so the two can share a song: either one writes the score, either one sings, and YuE2 renders the sound. ACE composes differently, and it sings languages YuE2 can't (we have used it for Hungarian). Optional: without its model nothing changes.
- **`"writers"`: a cast by section.** `{ "score": { "*": "ace" }, "semantic": { "verse": "ace", "*": "yue2" } }` lets ACE write the score and sing the verses, and YuE2 sing the rest. The change of hands is placed where the singing really reaches the section, not where the score's clock says.
- **Keep an intro you like, and get a new song behind it**, in one request: `semantic_keep` holds the first seconds of an earlier render, `abc_template` its bars. End the template in `%%yue2-continue` or `%%ace-continue` to say who writes the rest of the score. Step by step: [docs/COOKBOOK_KEEP_INTRO.md](https://github.com/engival/yue2.cpp/blob/master/docs/COOKBOOK_KEEP_INTRO.md).
- **`yue2 ace-score`** writes just a score with ACE, for YuE2 to sing later.
- **Score map**: `score_map.json`, beside the cursor files in `--artifacts`, says which word of the lyrics each sung note is for and where each section begins, also in scores without section labels.
- **Tags** `YUE2_SCORE` and `YUE2_SEMANTIC` in the audio file say who wrote and who sang what, for songs made in parts.

## Good to know

- ACE's model is one more download (3.9 GB, below) and is loaded beside YuE2's while it is needed. A song with `writers` is decoded alone: `--parallel 1` in a batch.
- Not together with `writers`: `cfg_score`, `handover`, `--draft`; and no `cfg_scale` or `guidance` where ACE sings.
- Requests without the new options give the same songs as v0.3.0 on the same card.

## Downloads

| File | For |
|---|---|
| `yue2-@VERSION@-linux-x86_64.tar.gz` | Linux x86_64, glibc 2.35+ (Ubuntu 22.04 or newer and equivalents). One static binary; needs only `libvulkan.so.1`. |
| `yue2-@VERSION@-windows-x64.zip` | Windows 10/11 x64. `yue2.exe` + FLAC/ogg DLLs; needs a Vulkan driver and the MSVC x64 redistributable. |
| `SHA256SUMS.txt` | Checksums for both. |

Each archive has a `README-QUICKSTART.txt`. GGUFs converted with any earlier version are still valid; there is no need to convert again.

## Quick start

```
hf download m-a-p/YuE2-3B
hf download m-a-p/YuE2-Vae
yue2 song --request song.json --out song.flac --gpu 0
```

The first `yue2 song` converts the Hugging Face weights to GGUF next to the binary (one time, CPU, under a minute). See the [README](https://github.com/engival/yue2.cpp#readme) for the request format, scores, style changes and every option.

For ACE Music, once, into the directory `yue2` is in:

```
hf download Serveurperso/ACE-Music-V1-Flash-GGUF ACE-Music-V1-Flash-lm-BF16.gguf --local-dir .
```

## Known limits

- The Windows build is CI-built; it is tested on real hardware only through user reports. Please open an issue, good or bad.
- Tested on Linux with an RX 7900 XTX and an RX 580 (RADV) and an Intel Arc Pro B70 (ANV). On NVIDIA (Windows), the AR stage has been reported working (#4); a full render is not confirmed yet.
- ACE Music was tested on the RX 7900 XTX and the Arc Pro B70 only, on Linux.
- Free VRAM is read from the driver (`VK_EXT_memory_budget`); a driver without it reports the whole card as free. If a song runs out of memory, use `--low-memory`.
- The release builds write FLAC only; Opus output needs a build from source with libopusenc.

## Licences

yue2.cpp is MIT. The YuE2 model weights (m-a-p/YuE2-3B, m-a-p/YuE2-Vae) and the EAGLE-3 draft head are **CC BY-NC 4.0: non-commercial use only**. ACE Music's weights are under the [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE). No model is included. Third-party code is listed in `NOTICE.md` and `licenses/` inside each archive.
