# SPEC_RENDER — the AR and the rest in separate processes

`yue2 batch` decodes every song's tokens and only then starts the first NAR, on one
device. With two GPUs that leaves one idle all the time. `yue2 batch --ar-only` and
`yue2 render` are the same batch cut at the tokens, for a driver that schedules the
second half itself.

## 1. `yue2 batch --ar-only`

- Same jobs file and flags; `artifacts` is required for every job (error otherwise).
- When a song's last token is sampled, while the others still decode, its artifacts are
  written as always, then `ar_request.json` (the request as given), then
  `ar_handoff.json` by rename. The last one's presence means the directory is complete.
- Then one unprefixed line: `ready:   <frames> frames <artifacts dir>`.
- `ar_handoff.json` holds what the render needs of `ArResult` beyond `prefix.npy` and
  `semantic.npy`: seed, phase timings, guidance and template stats, AR device, the job's
  `noise` path, and `frames`, for a driver that resumes. It is private to one version of
  the binary.
- With `--stop-runaway`, a song whose score was stopped prints `stopped: <tokens> tokens
  <artifacts dir>` instead and leaves no `ar_handoff.json` (SPEC_BATCH §3.5).
- `--summary` reports `"status": "tokens"` for such a song.
- Any `yue2 batch` removes a stale `ar_handoff.json` from its jobs' directories first.

## 2. `yue2 render`

- A worker: one `{"artifacts": DIR, "out": FILE}` per line on stdin, until it closes.
- Per song: NAR, VAE, tags, `config.json`, `result.json`, through the function `batch`
  itself uses (`render_job`), then `ar_handoff.json` is removed and
  `rendered: <seconds> <artifacts dir>` is printed.
- The NAR and VAE weights load with the first song and stay loaded until stdin closes
  (about 5.3 GiB between songs); every other command still loads them per song.
- Any error is fatal, as a NAR failure is in `batch`; the hand-off stays, so another
  worker can take the song.
- `config.json` gets `render_device` only when it is not the AR's device.
  `e2e_seconds` is the AR batch's time up to this song's tokens plus its render, without
  the wait in between.

## 3. Checked

On one device the split is bit-identical to `batch`: same tokens, noise, latent,
`config.json` and FLAC (two songs of 1000 frames, one with an `abc_template`, one with
`score_key` + `score_tempo`; 7900 XTX). Across devices the latent differs in the low
bits, as any two cards' do.
