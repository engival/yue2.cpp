# Live lyric cursor (`--live-cursor`) — status

What it is: README.md "Live lyric cursor". Code: `src/lyric_cursor.{hpp,cpp}`
(capture, readout, view), hooks in `src/stage_ar.cpp` (`g_cursor`,
`Runner::cursor_step`, `cursor_write`).

## How

- Head L14.H10 (libllama layer numbering, 0-based). GQA: query head 10 reads
  kv head 10 / (16 / 8) = 5.
- `cparams.cb_eval` is set only with the flag. The callback asks for one node per
  graph: layer 14's K RoPE output (`Kcur-14`, `GGML_OP_ROPE`). libllama expands Q
  before K and Q's RoPE output stays alive until the attention reads it, so Q is
  copied in the same callback: **one graph split per decode**. If a graph ever
  had K first, Q is asked for on its own (two splits), still correct.
- K of kv head 5 is kept on the host for every position of every slot (feeds,
  score steps, semantic steps): 512 B per position. Q of head 10 is kept per
  batch row of a semantic step.
- The ubatch row order is reproduced from the batch: split_simple keeps it;
  split_equal (more than one KV stream) runs over consecutive seq ids. Only the
  two shapes yue2 submits are mapped (one sequence; one token per sequence); a
  row-count mismatch or a decode that was not armed turns the cursor off with a
  warning, never wrong data.
- Readout: softmax(q·k / √128) over every position 0..pos of the slot — the
  head's exact row, so the lyric mass has its true normaliser. Lyric span =
  tokens overlapping the request's lyrics after `\n[Lyrics]\n` in the slot's own
  prompt (found per slot, so guidance slots, section cuts and re-prefills work);
  score span = ABC_START+1 .. ABC_END.
- Words/lines: tokmap / lyric_map numbering (lines without words and `[Tag]`
  lines skipped; a word is `[A-Za-z0-9']+` with a letter left once a trailing
  contraction is dropped). A non-word argmax token (newline, punctuation) counts
  as the next word.
- Per step `Seq::cursor` (a `CursorRead`: frame, pos, tok, word, line, mass,
  peak, abc) is filled after the lockstep decode and before sampling: the API a
  live consumer (steering gate, take-2 rewind) reads. The view and
  `cursor_trace.npy` are its two consumers.

## Measured (Intel Arc B70, Q8_0 AR, one song, 1500 semantic codes, cot=full)

| | abc tok/s | semantic tok/s |
|---|---|---|
| without the flag (3 runs) | 127.3 | 130.3 |
| `--live-cursor=trace` (3 runs) | 120.2 (−5.6 %) | 119.2 (−8.5 %) |

- ≈ 0.75 ms per semantic step: 0.15 ms copying Q/K out, 0.13–0.26 ms CPU
  readout (≈3000 keys), the rest the GPU idling at the split. The cost is per
  step, so it is a larger fraction on a faster card.
- Codes are bit-identical with and without the flag (cot=off guided and
  cot=full, `cmp semantic.npy`).

**Against the offline teacher-forced dump** (explicit softmax, no flash
attention, F32, CPU), same codes, layer 14 head 10:

| render | frames | argmax token | argmax word | on dump frames with mass ≥ 0.5 | mass mean abs diff |
|---|---|---|---|---|---|
| cot=off, guided, Arc | 999 | 99.2 % | 99.5 % | 100 % | 0.0024 (max 0.035) |
| cot=full, Arc | 999 | 99.0 % | 99.4 % | 100 % | 0.0015 (max 0.016) |
| cot=off, CPU | 149 | 99.3 % | 100 % | 99.2 % | 0.0017 |

The disagreements are rest frames where two lyric tokens are near-tied.

**Rewind** (`yue2 ar --rewind-test N:M`, hidden, unguided `--parallel 1`): at
step N the last M codes are removed with `llama_memory_seq_rm(slot, pos, -1)`,
the history truncated and the RNG restored, then decoded again. Arc, cot=full,
600:100 → 100/100 codes identical, and the 100 repeated `cursor_trace.npy` rows
are identical to the first pass. CPU 100:40 → same.

## Singer probe (`--singer-probe PROBE.npz`)

- A linear probe on the residual stream (layers 16/18/20 in the probe it was
  built for): x_l = the input of layer l = libllama's `l_out-<l-1>` node, at the
  semantic step's row (the position of the code just fed, as the offline
  teacher-forced dumps take it). Per layer ((x − mu)/sd)·w + b, folded at load
  into x·w' + c; logits averaged, / temp, sigmoid. The callback dots each
  residual row with w' while copying it out; nothing else is kept.
- Read every SINGER_STRIDE = 2 frames (each read is one more split per probe
  layer), smoothed by an exponential average with a 0.4 s time constant →
  `CursorRead::p_female` (smoothed) and `p_raw` (this step's read, −1 between
  reads); columns 9 and 10 of `cursor_trace.npy`.
- Display: the current word reversed in blue (≤ 0.35) / magenta (≥ 0.65) /
  plain; words already sung in the line keep the hue they had; plain mode
  appends `F0.92` / `M0.08` / `?0.50`.

**Against the offline probe** (`probe_read.py` on the stride-1 teacher-forced
dump of the same render): duet `lone_oct` (B lines written an octave up), live
codes identical to the original render. 2833 reads: |P_live − P_offline| mean
0.0019, median 0.0004, p95 0.009, max 0.031; same side of 0.5 on 99.9 %.
Per lyric line (sung frames, smoothed P): 29/30 lines read A = male, B = female;
the odd one (an A line at 0.75) reads 0.68 offline too — the probe's verdict, not
the engine's.

**Cost** (Arc, `lone_oct`, 5665 codes, one run each):

| | semantic tok/s |
|---|---|
| without the flag | 127.1 |
| `--live-cursor=trace` | 119.3 (−6.1 %) |
| `--live-cursor` + `--singer-probe` | 113.0 (−11.1 %) |

## Limits

- Not with `--draft` (its multi-row verify decodes are not mapped; refused).
- Display: the first song in its semantic phase only (`batch --parallel N`
  traces every song).
- After the last line the head parks on a lyric (often the first word); the view
  shows it dimmed — there is no "song over" state.
- Lyrics without ASCII letters/digits have no words (trace word = −1).
- After a rewind `cursor_trace.npy` holds the rewound frames twice (rows are
  appended per step); take the last row per frame. The singer average
  (`JobState::p_female`, `p_frame`) is per-step state a rewind must restore too.
- The head is fixed (L14.H10); `LyricCursor` takes any layer/head.
