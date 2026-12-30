# Lyric and score cursors — status

What they are and the files they write: README.md "Lyric and score cursors". Code:
`src/lyric_cursor.{hpp,cpp}` (capture, readout, view); `src/score_map.{hpp,cpp}` (from
the third head to a word per note); `src/stage_ar.cpp`
(`Runner::cursor_trace`, `Runner::cursor_show`, `cursor_write`, `score_map_write`, `g_live_cursor`, `run_trace`).

| | trace (default) | `--live-cursor` |
|---|---|---|
| when | after the song's tokens are finished | every semantic step |
| heads | L14.H10 (lyrics), L10.H3 (score), L12.H13 (the score map) | L14.H10 |
| output | `cursor_trace.npy`, `cursor_map.json`, `score_map.json` | a stderr display |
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

## The score map

- While the AR writes the score, L12.H13 looks at the lyric token that comes **next**: at the
  note for "took" of "took me" it is on "me". Read as the current word it is right on 6 % of the
  notes, read as the next one on 90 %.
- A word's evidence at a note is the attention between its first token (left out) and the next
  word's first token (included), summed over all copies of the line: the head does not
  tell the copies of a repeated line apart.
- `score_words()` then finds the likeliest way through the lyrics in order (Viterbi), and the
  probability of each word by forward-backward. The costs are at the top of `score_map.cpp`. The only
  timing it uses is whether half a beat or more of rest lies before a note.
- The queries come from the replay the trace makes anyway, so a score that was given, or written by ACE Music, is
  read the same way as YuE2's own.

Checked against the audio: a word the aligner hears clearly, whose onset falls on one
written note, says which word that note begins. Costs tuned on 14 takes of 7 songs.

| right word / right line | takes | notes | head and order | head alone | order alone |
|---|---|---|---|---|---|
| tuning songs | 14 | 3194 | 97.0 / 98.8 | 92.4 | 60 |
| other songs | 10 | 1773 | 94.1 / 97.7 | 90.1 | 56 |
| scores by ACE Music | 9 | 1669 | 96.6 / 98.7 | 94.4 | 5 |

| confidence, other songs | >= 0.95 | 0.8-0.95 | 0.5-0.8 | < 0.5 |
|---|---|---|---|---|
| right word | 98 % | 97 % | 85 % | 48 % |

Sections: 184 scores have both a `[Bridge]` with words in the lyrics and a `% bridge` of their own. The map finds the
former in 175, 140 of them within a bar of the label, mostly on the pickup note before it. In the
far ones that were looked at, the label is on another part of the lyrics and the notes agree
with the syllables line by line where the map has them.

The accuracy was measured with scripts that are not in this repository (they need the finished songs and an
aligner). The C++ picks the same word as they do on all 81,354 notes of 205 scores, and on 4 songs read by the program itself.

A section begins the first time a good part of it (half as many notes as its longest stretch) is sung in one go, not
at the first note on its words: a refrain that comes round once more than it is written can run a few notes into the next section.
That moved 8 of 2151 places.

Cost, 1500 frames on the Arc: trace 0.41-0.46 s -> 0.47-0.54 s. Codes, `cursor_trace.npy` and
`cursor_map.json` are the same as before it on six songs (own score, given, by ACE Music, `cot` off,
instrumental, `cfg_score`).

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

## `yue2 trace`: the files for songs that have none

`run_trace` in `src/stage_ar.cpp`. It feeds `prefix.npy` and `semantic.npy` to the same `Runner::cursor_replay`, with
the same writers after it. One context, as long as the longest song of the run, is used for all.

- Before the replay the prefix is turned back into text. Its score must be `score.abc` byte for byte, its
  lyrics those of `request.json`; the style is not compared. The other refusals: `handover`, no codes, a prefix of another shape, more than 24576 tokens in all.
- Guided songs, kept codes, `writers`, `cot` off and songs without words get what a normal run gives them.
- The files are made in `DIR/.yue2-trace-N` and renamed into place, `cursor_trace.npy` last. A song with nothing to
  map loses a `score_map.json` that is there, as in a normal run.

Against the files the normal run had written, Arc, Q8_0 (not bit-equal: the replay's chunks are 512 tokens here, in a
normal run they depend on the job):

| | frames | same word | same word, `lyric_mass` >= 0.5 | same note |
|---|---|---|---|---|
| 7 songs, 3022 to 9584 frames | 52658 | 99.39 % | 99.80 % | 99.59 % |
| 5 songs with a `score_map.json` (one of them also above) | 26743 | 99.37 % | 99.89 % | 99.54 % |
| `cot` off, `cfg_scale`, `guidance` style change, no words (5 x 600) | 3000 | 99.90 % | 99.70 % | 99.80 % |

The worst song had 98.6 % of the words. `cursor_map.json` was byte-identical in all of them; in `score_map.json` 1 of 1277 notes had another word.
0.6 to 3.9 s a song (2.2 s on average), 1 s to load the model; 5.9 GB on the card for songs of up to 14007 tokens, 2.4 GB of host memory.
CPU, 4 threads, 600 frames without a score: 3.3 s.

## The score map before the first code

`Runner::score_map_now(q, map)` makes the map as soon as the score is finished (`js.abc_ids`), for
code that has to know where a lyric section is before the codes are sampled. `writers` calls it when it has
to find a section that the score has no label for (STATUS_ACE.md). It saves the song's slot, replays the prefix there and puts the slot back byte for byte. The logits
of the last decode are lost: the next thing has to be a feed. It returns an error text; without a job
that writes a trace that is "there is no cursor trace".

`YUE2_TEST_SCORE_MAP=1` calls it for every song and writes `score_map_now.json`. With and without it, Arc:

- 25 songs, all codes, traces and maps byte-identical: YuE2's own score, a given one, `cfg_score`, `sections`
  (own and given score), templates (holes, opening), `semantic_keep`, `cot` off, no words, `--parallel 4`, and the
  14 YuE2 runs of `tests/ace_turns.py`. Also two songs with `--draft`.
- `score_map_now.json` = `score_map.json` in every word, place and confidence (23 songs with a map).
- On a 7900 XTX (4 songs, 500 codes) three were the same and one was not, a song with `sections`: its slot is empty at that point,
  and there the codes depend on what the emptied cells still hold (STATUS_ACE.md). `writers` makes the map before the slot is emptied.
- 0.23 to 0.95 s a song, with two or three other runs on the card.

## Limits

- The path always gives a note some word: singing that is not in the lyrics shows only as a low
  confidence. Leaving out a whole short section (four words or so) costs about as much as a few misplaced notes, so a
  short closing section after one the score left out can be put on the wrong words.
- A section without words has no place in the score map.
- Lyrics that go round in circles (one short line over and over) are followed by order and
  rests alone; look at the confidence.
- A `handover` song gets no trace: its prefix is not one prompt.
- After the last line the lyric head parks on some word, or past the last one (-1): go by
  `lyric_mass`.
- The trace replays the song under the request's own style. After a `guidance` style change or a
  `sections` entry the slot was written under another prefix. One style change, 115 frames after it:
  `lyric_mass` off by 0.032 on average (0.36 at most), another word on 3.
- The trace runs before the song is handed on, so `batch --ar-only` passes each song on that much
  later, and the other slots wait.
- The live display follows the first song in its semantic phase only.
