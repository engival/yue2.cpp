# Lyric and score cursors — status

What they are and the files they write: README.md "Lyric and score cursors". Code:
`src/lyric_cursor.{hpp,cpp}` (capture, readout, view); `src/stage_ar.cpp`
(`Runner::cursor_trace`, `Runner::cursor_show`, `cursor_write`, `g_live_cursor`).

| | trace (default) | `--live-cursor` |
|---|---|---|
| when | after the song's tokens are finished | every semantic step |
| heads | L14.H10 (lyrics) and L10.H3 (score) | L14.H10 |
| output | `cursor_trace.npy`, `cursor_map.json` | a stderr display |
| guidance / `--draft` | yes / yes | yes / no |

## How

- Layers and heads are libllama's, 0-based. GQA: query head h reads kv head h / 2.
- The context's `cb_eval` copies a head's K and Q after RoPE (`Kcur-<l>`, `Qcur-<l>`)
  to the host; its attention row is recomputed on the CPU as softmax(q·k / √128) over
  everything the slot holds. Flash attention stays on.
- Trace: the prefix and the final codes are prefilled once more in the song's slot and
  the callback ends each graph after layer 14. The slot is cleared afterwards. It reads
  the kept tokens, so takes, guidance and drafting need no handling of their own.
- Live: one graph split per decode. The ubatch row order is reproduced from the batch
  for the two shapes yue2 submits (one sequence; one token per sequence). Anything else
  turns the display off with a warning.
- Lyric span: the tokens of the request's lyrics in the slot's own prompt. Score span:
  ABC_START+1 .. ABC_END.
- Words and lines are counted as in `lyric_words()`, notes as in `score_notes()`
  (`tests/cursor_words.cpp`); a token between two counts as the next one.

## Measured

Q8_0 AR; Arc = Intel Arc B70, AMD = Radeon 7900 XTX.

**Against an offline replay** (separate program, explicit softmax), one 5:41 song, cot=full,
8531 frames, Arc: same word on 99.55 % of the frames and 99.92 % of the sung ones
(`lyric_mass` >= 0.5); same score token on 99.87 %.

**Cost of the trace**

| | |
|---|---|
| 8531 frames, prefix of 3787 tokens, Arc | 2.10 s |
| 2500 frames, five songs, `--parallel 4` | Arc 0.36-0.74 s, AMD 0.33-0.62 s each |
| that batch, tokens/s in all, trace off -> on | Arc 255.4 -> 244.5 |
| CPU, 100 frames without a score | 2.4 s |

**Cost of `--live-cursor`** on top of the trace, same batch: Arc 244.5 -> 237.4. One song,
no trace, 1500 codes, 3 runs each, Arc: 133.3 -> 124.3 semantic tokens/s (-6.7 %), 142.9 -> 138.3 for
the score (-3.2 %). Without a terminal to draw on nothing is read.

**Same codes?** Five songs (three with scores, one cot=off, one instrumental), `ar
--requests --parallel 4 --max-semantic 2500`, compared with `master`:

| | Arc | AMD |
|---|---|---|
| `--no-cursor-trace` | 5/5 same | 5/5 same |
| trace | 5/5 same | the 4 songs in fresh slots same, the 5th differs |
| `--live-cursor` | 5/5 same | 0/5 same |
| one guided song, trace on / off | same | same |
| `--draft`, trace on / off | same | same |

The AMD's fifth song reuses the slot of a traced one. That is the slot's history, not the
trace as such: `master` with `--parallel 1` gives other codes there when only the order of
the jobs changes. Repeats of the same run agree. The live display's difference on the AMD is
the graph split at layer 14; why that changes the rounding was not looked into.

## Limits

- A `handover` song gets no trace: its prefix is not one prompt.
- After the last line the lyric head parks on some word, or past the last one (-1): go by
  `lyric_mass`.
- The trace replays the song under the request's own style. After a `guidance` style change or a
  `sections` entry the slot was written under another prefix. One style change, 115 frames after it:
  `lyric_mass` off by 0.032 on average (0.36 at most), another word on 3.
- The trace runs before the song is handed on, so `batch --ar-only` passes each song on that much
  later, and the other slots wait.
- The live display follows the first song in its semantic phase only.
