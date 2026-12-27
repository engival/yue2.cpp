# --low-memory — status

Code: `src/stage_nar.cpp` (`load_ar` / `drop_ar` / `load_nar`, `plan_pieces`, the
`hold` lambda in `run_nar`), `render_job` in `src/stage_song.cpp`. User manual: README
"Small cards and long songs".

Per piece: AR weights on, prefill, AR off (`output_norm` stays: the velocity head uses
it), NAR weights on, ODE, NAR off. A reload costs 1-2 s from the page cache.

Piece = `[begin, keep)` context already made + `[keep, until)` new + `[until, end)`
look-ahead that is thrown away. The context is held on `x_t = (1 - t) x0 + t noise` at
both evaluations of every midpoint step, with the song's own noise. All pieces have the same length.

## Checks (7900 XTX, `--kv-f16 --flash-attn --vk-f16-matmul`, 16 steps)

3:38 song, P = 1948, T = 5447. Peak = the process's `drm-memory-vram`, every 0.1 s.

| run | peak MiB | s | latent |
|---|---|---|---|
| master | 7046 | 25.4 | 237d4218d8 |
| no flags | 7046 | 25.5 | identical |
| `--low-memory` | 4851 | 28.2 | identical |
| + 90 s, no overlap, no look-ahead (hard cuts) | 3772 | 26.5 | |
| + 90 s, 10 s overlap, 2 s look-ahead | 3699 | 28.5 | |
| + 90 s, 30 s overlap, 2 s | 3679 | 36.9 | |
| + 60 s, 10 s overlap, 2 s | 3470 | 34.9 | |

6:23 song, P = 4423, T = 9584: 8881 MiB / 70.1 s whole, 6686 / 73.1 `--low-memory`,
4013 / 57.3 with 90 s pieces.

Joins: the latent step at each cut is within the song's own range (45th-85th percentile
for 90/10/2; hard cuts 75th-96th), the spectral step in the audio is no bigger than at the same
place of the one-piece render, and the level changes there match it. Any cut render is about
0.5 (relative RMS) from the one-piece latent, everywhere, not only near the cuts.

RX 580 8 GB, the whole of `yue2 song` on the 3:38 song: 553 s with `--low-memory`, 750 s without; the process
peaks at 3711 MiB (writing), 3672 (NAR), 2097 (VAE), the NAR at 428 s instead of 627. Same tokens.

The singer: two takes with a voice that is hard to keep (3:55 and 5:22). ERes2Net cosine of the vocal stem, 3 s
windows, against the same place of the one-piece render:

| | 3:55 take | 5:22 take |
|---|---|---|
| pieces, overlap 0 | 0.93-0.94 | 0.88-0.91 |
| pieces, overlap 10 | 0.94-0.95 | 0.89-0.93 |
| pieces, overlap 30 / 45 | 0.93-0.95 | |
| one piece, another noise seed | 0.83-0.84 | 0.78-0.81 |
| other places of the same render | 0.41 | 0.48 |

No drift from the opening voice in later pieces, at any overlap. The voice comes with the semantic tokens.

## The automatic choice

`pick_plan` in `src/stage_nar.cpp`, once per song when its length is known. Free memory is
`ggml_backend_dev_memory` (plus weights `render` still has loaded); the need is weights + `piece_bytes` +
512 MiB. For the 3:38 song that is 6.8 GiB before the margin, 6.9 measured. `render` also counts 4.2 GiB
for a VAE beside loaded weights.

7900 XTX, another process holding the rest of the card:

| free | choice | latent |
|---|---|---|
| 22.1 GiB | everything loaded | as master |
| 5.9 | one set of weights at a time | as master |
| 4.5 | and pieces | as `--low-memory --piece 90` |

`render`, three times the same tokens with memory taken before the second and given back before the third:
loaded, swapped, loaded; three identical latents. The CPU backend never swaps or cuts.

RX 580: 7.1 GiB free on an idle desktop, so the 3:38 song swaps and a 1:30 one stays loaded. A process that has
just exited can hold its memory for up to half a second, hence the second reading when a song does not seem to fit.

## Limits

- The floor is about 3.7 GiB: NAR weights 2.7 + cache, and the AR stage at 2.1 + 1.44
  of KV. Going lower means both quantised NAR weights and a shorter AR context.
- `render --low-memory` does not keep the weights loaded between songs.
