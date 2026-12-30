# ACE Music as a score writer: status

SPEC_ACE.md milestone 1: `yue2 ace-score`, ACE writes a plan and a score alone. Milestone 2: `writers`, ACE and
YuE2 take turns at one score. Milestone 3: `semantic`, they take turns at the audio codes too. Milestone 4 (the
blend) is not built.

| file | |
|---|---|
| `src/ace/` | acemusic.cpp's language-model headers and yyjson, unmodified (commit and licences in its README) |
| `src/ace_writer.{hpp,cpp}` | the writer: open, plan, write until a pause, append, save, restore, finish; perform, play. The only file that sees `src/ace/`; stubs with `-DYUE2_ACE=OFF` |
| `src/stage_ace.{hpp,cpp}` | the command |
| `src/stage_ar.cpp` | the request's `ace` and `writers`, and the turns |
| `tests/guidance.cpp` | their errors and defaults, whose turn it is, the forced line; no model |
| `tests/ace_writer.cpp` | `yue2-ace-writer`: the writer through its interface; needs the model, not in smoke-test.sh |
| `tests/ace_turns.py` | mixed scores and codes against each model alone, bars at the seams; needs both models |

## How

- The plan stage is upstream's `lm_generate`; the score has its own loop, because upstream's
  allocates and frees its cache within one call. Same evaluations in the same order: whole
  prefix, then one token at a time.
- A written token waits in a queue that the next evaluation feeds. `ace_append` adds another
  writer's lines to the queue, to the repetition penalty's window and to the text. A token's place in
  the score is its place in the seed's stream, whoever wrote it.
- `ace_save` copies the cache into a second one of the same size (164 MB for a usual song), made at
  a song's first save; `ace_restore` copies it back.
- `lm_eval` keeps its graph while the shape and the cache's *address* stay the same. A cache made anew
  has the old address, so `forget_graph` runs before each is used. Without it a song started over
  after one token aborted in ggml-vulkan.
- A given plan is never handed to the model: `ace_check` refuses one that disagrees with the job.
- The vendored headers sit in an anonymous namespace, after every header they include. They are
  on a system include path, so `YUE2_WARN_FLAGS` does not apply to them.
- Upstream installs a ggml log callback when it loads: the caller's is put back.
- Upstream logs to stderr by `fprintf`, which `ace_writer.cpp` defines as `upstream_log` around the include: in
  `writers` its `[LM]` progress is dropped, errors are not. A missing tensor makes it exit.
- `ace_memory_error`: file size + 448 MiB for `ace-score`, 1024 MiB for `writers` (`ACE_WORK_ALONE`, `ACE_WORK_TURNS`) against the device's free memory. Before anything loads,
  with YuE2's file size on top, and again in `ace_open`. ggml's CPU backend calls all memory free, except on Windows.

## Same as am-synth

`am-synth` of the vendored commit, built against this repository's ggml (llama.cpp 9bb3bcc82), with
`"music": false`; Intel Arc B70, ACE-Music-V1-Flash-lm-BF16. `cmp` of plan and score:

| request | seed | plan | score | tokens | same |
|---|---|---|---|---|---|
| caption rewritten | 1 | 817 bytes | 2800 bytes | 185 + 2235 | yes |
| `rewrite_caption` false, arrangement notes in the lyrics | 2 | 526 | 2853 | 198 + 2277 | yes |
| `score_key` | 2 | 773 | 2896 | 179 + 2335 | yes |
| Hungarian, `rewrite_caption` false | 41 | 328 | 1606 | 143 + 1303 | yes |
| `score_key`, `score_tempo` 97.5, `score_sampling` | 123456789012345 | 905 | 2876 | 200 + 2247 | yes |
| `plan` given, `score_key` and `score_tempo` as in it | 5 | 817 | 2423 | given + 1869 | yes |

The tool writes no token ids: plan and score were compared as text. Its `--plan` is `ace_plan_followed.yaml`.
`ace_plan.yaml` given back as `plan`, same request and seed: the same score, 6 of 6.

```bash
GGML_VK_VISIBLE_DEVICES=1 am-synth --device Vulkan0 --lm LM.gguf --dit DIT.gguf --decoder DECODER.gguf \
	--request ref.json --plan plan.yaml --score score.abc --out x.wav
build_ace/yue2 ace-score -m LM.gguf --request yue2.json --artifacts out --gpu 1
cmp plan.yaml out/ace_plan_followed.yaml; cmp score.abc out/score.abc
```

`ref.json` to `yue2.json`: `caption` = `style`, `lm_seed` = `seed`, `keyscale` "D minor" = `score_key`
"Dm", `bpm` = `score_tempo`, `use_cot_caption` = `ace.rewrite_caption`, `abc_sampling` =
`ace.score_sampling`; `language` and `plan` go into `ace`.

## Speed and memory

Arc, BF16: 76-79 score tokens/s, 17-30 s per score; the plan 3-4 s; loading 2 s from a warm file cache.
At most 4.0 GiB of the card in use: 3726 MB of weights, 164 MB of cache for an 8900-token score stage.

## The writer's own test

```bash
build_ace/yue2-ace-writer -m LM.gguf --gpu 1
```

Passes on the Arc (80 s): the same score when paused at each of 6 section lines, after `ace_save`, twice after
`ace_restore`, after starting over in the middle, and with its own plan given back; calls in the wrong
state are errors. ACE's own lines given to `ace_append`, a section in the middle or the opening, were
followed by the same rest here, which the test reports and does not require. Nor does it test that a token
taken back and drawn again is the same: `ace_retake` always puts text there.

It caught a copy of half the state: upstream's `LMCache::views` are wrong for a cache of a single set
(only the first key/value head), so `ace_save` copies the slots' own tensors.

## Taking turns at the score (`writers`, milestone 2)

`src/stage_ar.cpp`: `parse_writers`; `writers_start` / `writers_read`, whose turn it is, read off the score's
text alone; `forced_line`, the forced `K:` / `Q:` line for either writer; `Runner::ace_turn`, one turn of ACE;
`Runner::ace_done`, ACE freed and the warnings. `score_done` is the end of the score phase, whoever
ended it.

- YuE2 keeps its sampler, its random stream and its token history. After an ACE turn the slot is fed the section
  line's last token and ACE's lines in one prefill, and YuE2 draws on.
- ACE holds the whole score as text: `ace_append` gives it what YuE2 wrote since. A forced header
  line replaces the token just drawn (`ace_retake`), as `header_token` does it for YuE2: that token has not been
  read yet, so nothing has to be rewound.
- No token of either vocabulary goes on past a line end (YuE2's: 2178 hold one), so a handover never cuts a
  token. Blank lines behind the section line belong to the writer that wrote it.
- ACE's model is loaded at its first turn, not with the request: a score without the section never loads it.
  Its file is looked at (header only) before YuE2's loads.
- `ace_done` runs before the semantic prefill. A whole `yue2 song` on the Arc (219 s of music, 117 s):
  3.7 GiB in use with YuE2 alone, 7.55 with both, 3.7 again 1 s after the score's end; the later stages peak at 7.1.
  The turn took 10 s: loading 1.9, plan 3.7, 25 lines 4.5.
- `sections` beside `writers`: a cut re-prefills under the new tags as ever, also when ACE wrote the label.
- `ACE_CLOSED` ends the song's score like YuE2's own end token.
- Out of room: `whole_bars` cuts ACE's part after the last line of notes with both voices equally far, and whose turn
  it is and which entries came is read again from what stays. At `--max-abc` the score ends there; at ACE's own
  limit (8192 tokens) `writers_yield` gives the pen to YuE2. ACE has read the lines that went, so it is freed and later
  turns of it are refused (`writers_refuse`): the entry gets a `note` in `writers.json`. A turn is not begun with fewer
  than 128 tokens left of either (`ACE_ROOM`); under the cap that is known before ACE is loaded.
- An error in a turn goes to `fail_job`: it ends the program, or with `--continue-on-error` the song.
- `sections` in ACE's lines: only the last label is a cut. Each one empties the slot and prefills the whole history,
  so an earlier one leaves nothing behind. `section_cuts` counts those made.
- The environment variable `YUE2_TEST_ACE_LIMIT` lowers ACE's own limit, for tests.

### Checked

Arc, AR Q8_0 and ACE BF16 in one process, YuE2's default caps, 60 to 500 codes per run; `cmp` of the files.

| | songs x seeds | |
|---|---|---|
| no `writers`: the committed build against this one (plain, `score_key` + `score_tempo` + `cfg_score`, `sections`, `--max-abc 300`) | 5 requests | same score, tokens, prefix, codes |
| every section to YuE2 = no `writers` | 2 x 1 | same score, tokens, prefix, codes |
| a section that never comes = no `writers` | 1 | same, and a warning |
| every section to ACE = `ace-score` | 3 | same score and plan |
| ACE opens: the lines up to the first handover = ACE alone | 3 | same, and other lines right after it |
| YuE2 opens: likewise = YuE2 alone | 2 x 2 | same, and other lines right after it |
| two songs with ACE in one list, `--parallel 1` | 2 | same as on their own |
| `--max-abc` 300, 1600 in ACE's part | 2 | ends in whole bars, `truncated` |
| `--max-abc` 12, 40, 1446 before a turn, 150 in ACE's first bars | 4 | a warning, YuE2 writes the section |
| ACE's own limit (test variable): before a turn, in one, in its first bars | 3 | a warning, YuE2 writes on |
| `sections` with two labels in ACE's part: one cut against two | 1 | same score, prefix, codes |
| too little memory (a sparse file with ACE's header): before loading, at the turn, `yue2 batch` | 2 songs | that song fails with both numbers; the other renders with `--continue-on-error` |

Of 12 mixed scores of three songs (ACE opening, ACE in the middle, two ACE turns, forced key and tempo from either side,
with `sections`, with a given plan) every section has as many bars of Vocal as of Ins, no bar departs from
its metre, and no ACE turn changed `L:`, `M:`, `K:` or the voices. The score head finds notes for every lyric line in all 12.

YuE2 names its sections as it likes: of 8 seeds of a song with a `[Bridge]` tag one had a `% bridge` (two of them);
another song had one in 2 seeds of 4, a third in 3 of 3.

## Taking turns at the codes (`semantic`, milestone 3)

`src/stage_ar.cpp`: `code_turns`, the turns by the score's clock; `section_frame`, where the cursor's trace has a section
begin; `Runner::ace_play_turn`, one turn of ACE; `Runner::place_turn`, the measured handover; `Runner::code_turn_due`,
YuE2 to ACE. `ace_perform` starts the writer's music stage, `ace_play` draws.

- **Where.** By the clock the switch came too late every time. ACE's intro, YuE2 from the first verse, switch 35
  frames before the bar: the verse was sung from frames 190, 174 and 164, the switch was at 199, 199 and 192, so ACE sang
  the first word. Later in a song the players are 50 to 80 frames ahead of the clock, 250 at worst. So the writer in
  turn plays to 25 frames past the bar, YuE2's cursor replays the song so far, and `section_frame` takes the first frame
  whose note lies in the section and in more than half of the 25 after it too. Codes from `lead_frames` (12) before it
  are dropped. Not found: 250 frames more, up to 750 past the bar, then the clock with a warning. A replay takes about 1.5 s
  and empties YuE2's slot, which is prefilled again, or put back as it was when nothing is found yet ("A look leaves no trace").
- The clock is used, with a warning, where there is no cursor (`--no-cursor-trace`) or the song is guided (`sections`
  with `against`): a guided song's branches cannot be moved back.
- **Random streams.** ACE's draw for a frame has the frame's number, as in upstream, whoever played before it. YuE2's stream
  makes no draw for ACE's frames; draws for frames of its own that were dropped stay spent.
- **The slot.** A measured turn has emptied it, so `Runner::play_on` prefills the song so far, also when ACE then plays nothing.
- **The end token** is not masked for YuE2 while a turn is still to come: if it is drawn, that step is drawn again without
  it. Masked, it would have changed YuE2's codes before the first handover. ACE's was masked in milestone 3 and is drawn again too since
  the cast (below). The first such frame of a turn is `wanted_end_frame`, unless it is cut.
- ACE reads the song anew (`ace_perform`) when codes it drew were dropped, as its state cannot go back. A turn after
  YuE2's codes is fed them, 1024 at a time: 3600 in one piece took 0.8 GB for a second. YuE2's part of a score is
  still read in one piece: 450 MB beside the weights with 1900 tokens, hence the larger reserve without codes too.
- Out of room (`YUE2_TEST_ACE_FRAMES` lowers it, for tests): YuE2 has the rest, with a warning. An error only when ACE has the whole
  song and no room at all. `YUE2_TEST_ACE_FAILS` = N: an error from N codes on.
- A turn placed where the next one's `frame` already is has no codes (`code_turns_skip`), with a warning.
- `writers.json`, `codes`: `heard_frame` is what decided, `cursor_frame` the same from the finished song's trace. They were
  0 or 1 frame apart in five of the six handovers below, 6 in the other (164 and 170): the codes behind the cut are others.
  `plan.json` is written before the trace and lacks it.

### Checked

Arc, AR Q8_0 and ACE BF16 in one process; `cmp` of the files. The renders, the second am-synth song and
the 3399 and 910 codes are earlier builds'; the last build gave all five rendered songs the same score and codes.

| | songs x seeds | |
|---|---|---|
| score and codes all ACE's = am-synth's `--score` and `--tokens` (same ggml) | 2 | same: 5227 and 4569 codes |
| no `writers`, and `writers` with `score` alone | milestone 2's table | as before |
| YuE2's codes up to the first handover = without `writers` | 1 x 2 requests | same: 3399 and 910 codes |
| a turn resumed = the same turn after a fresh prefill fed in the same order (`yue2-ace-writer`) | 1 | same |
| ... and after everything in one piece | 1 | 200 of 300 codes: see "Known limits" |
| two songs in one list = on their own | 2 | same codes |
| `--verify-sampler`; `frame`; `lead_frames` 0; `sections` beside; `--no-cursor-trace`; ACE plays all of YuE2's score | 1 each | as documented |
| `--max-semantic` before a turn and in it; no room for ACE before it and in it | 1 each | a warning, the song goes on |
| no room at a turn the cursor has placed, `--greedy`: YuE2's codes = after `semantic_keep` of the ones before | 1 | same |
| the cursor finds nothing (the token limit comes 9 frames after the section begins) | 1 | the clock, a warning |
| `sections` with `against`, its branches live before ACE's turn and after it | 1 each | the clock, a warning |
| `--live-cursor`, also with a measured turn | 1 each | same codes |
| an error in ACE's turn at the codes, two songs in the list | 1 | stops; with `--continue-on-error` ACE is loaded anew and the second song = on its own |

The handover, whole renders. Clock: the section's bar by the score. Heard: the finished song's trace. Level: the second before
and after, and the 95 % range of all steps between neighbouring seconds of that song.

| | clock | heard | made | level, dB | step | 95 % |
|---|---|---|---|---|---|---|
| song A, seed 1, ACE to YuE2 at verse 1 | 234 | 190 | 178 | -23.2, -19.7 | +3.5 | 4.0 |
| song A, seed 2 | 227 | 174 | 162 | -20.6, -23.1 | -2.4 | 5.4 |
| song B, seed 1 | 234 | 174 | 162 | -16.6, -27.5 | **-10.9** | 4.4 |
| song B, seed 2 | 227 | 170 | 152 | -28.1, -26.1 | +2.0 | 7.3 |
| song C, seed 1, YuE2 to ACE at the bridge | 3713 | 3637 | 3626 | -19.7, -17.7 | +2.0 | 4.9 |
| song C, ACE to YuE2 at chorus 3 | 4538 | 4456 | 4444 | -15.7, -12.5 | +3.2 | 4.9 |

- Song B, seed 1: the score's intro ends in half a bar of rest, and the last chord rings out over it to -38 dB before YuE2 comes
  in. No gap in any of the ten seconds round the seams but one window of 50 ms at -51 dB, 4.5 s behind one, between two lines.
- Song C: ACE plays the bridge more quietly than YuE2 does. With YuE2's codes for the whole of the same score the bridge ends at
  -12 dB and the step into the chorus is +1.9. An earlier take, ACE fed the song so far in one piece, had other codes in the
  bridge and a step of +5.7, over that song's 95 % (4.7).
- By ASR every lyric line outside parentheses is sung in the five songs, some words misheard. Not recognised: a
  backing line in parentheses in both seeds of song B, and song C's opening one, sung as "ah" with YuE2 alone too.

Memory on the card, song C: 3.7 GiB with YuE2 alone, 7.7 with both models through the semantic phase, 3.7 again after ACE's
last turn; at most 7.8. The four intro songs: at most 7.6 to 7.9. ACE draws about 100 codes/s, YuE2 the same. Song C took 124 s for 219 s
of music, 54 of them for the codes; ACE's turn (reading 7000 tokens, 818 codes, two replays) 12 s. An intro turn takes 3.6 s.

## A cast by section name, a given score

`"writers"` as an object is a `WriterCast`: two lists of keys. It has no entries of its own; `writers_read` makes one for every label
as it comes (`cast_find`: "name nth", then the name, then `*`), and from there on the code is the list's. `cast_opens`: the start of the score is
`intro`'s or `*`'s. In `code_turns` the first section has frame 0 and every section with a bar gets a turn.
With `"abc"` the entries are read off the given score before the first code (`Runner::enter`), `turns` is empty and the plan is
written against its header, as for a score without a turn of ACE's.

What differs from the list, which keeps its places and codes:

- **The look-ahead goes by the section heard last** (`code_turns_drift`). Players drift from the clock slowly: in 301 stored songs the
  distance between two neighbouring sections as heard is the clock's within -40 to +23 frames (1 % and 99 %, 1613 pairs), while the place itself
  is off by -215 to +139. So the next place is looked for 50 frames behind where it is expected, where the list goes by the clock + 25.
  That is right the first time in 99 % and throws away 54 frames on average instead of 77. It is also the fallback's place when the cursor does not
  find a section.
- **A section is looked for behind the beginning of the turn in progress only**, so an earlier copy of a chorus cannot be taken for this
  one. In the 301 songs the cursor never did: of 1723 sections one is not found and seven are placed more than a second from the best
  single cut between "before" and "from here on".
- `writers.json` has `cast`, and for every section `clock_frame` and `cursor_frame`.

ACE's end token is now drawn again without it, as YuE2's, where it was masked: else a turn's codes could depend on whether
another one comes behind it, and two casts differ before their first difference. So a song with the list form can differ from
an earlier build's from the frame on at which ACE drew the end token in a turn that was not the last. None of the 8 below did.

Two casts on one score part at the first (writer, first frame) that only one of them has. A label at the end of the score without
a bar gets no turn, in the list neither: YuE2 used to play 30 s past the score's end to look for it, and the other writer had the rest.

Checked, AMD unless it says Arc:

| | |
|---|---|
| `yue2-guidance` | 0 failures (the cast's choice of writer, its turns, drift, refusals) |
| `tests/ace_turns.py`, eighteen runs | pass; two casts on one score have the same codes up to the first turn only one of them has |
| no `writers`: score, prefix and 500 codes of 4 requests | byte-identical to the build before `writers` |
| the list: scores and whole songs' codes of 8 requests | byte-identical to the build before the cast |
| three and four choruses in a song | each found in its own place |
| 10 changes, song of 4:20 | codes 63.0 s, YuE2 alone 31.5 s |
| 12 changes, interludes of one bar (turns of 40 to 49 frames) | codes 55.2 s; 2.6 to 3.7 s for each such turn |
| 6 changes, song of 3:39 | codes 42.4 s, YuE2 alone 25.5 s |
| 10 changes, song of 4:26, Arc B70 | codes 89 s |

On the 7900 XTX the same request gives the same codes in every run of its own, but not with `--live-cursor` and not as the second
job of a serial batch. The builds before the cast and before `writers` do the same there; it is the card's rounding, which README says of
both. So an A/B pair needs two runs.

A section shorter than its `lead_frames`, or one the player skips, leaves the turn in progress a single frame. It did not come up.

### A look leaves no trace

A look that found nothing yet used to empty YuE2's slot and prefill the song again. That is another rounding than the tokens left that were
written one by one, so the codes went another way before the handover, and an A/B pair parted before its first
difference. Now `place_turn` saves the slot (`Runner::slot_keep`, `slot_put_back`, shared with `score_map_now`) and puts it back; `q.next` is
still pending and the next step is the one that would have come. The same when the turn turns out to have no codes (`code_turns_skip`).
ACE's codes do not come from the slot, so nothing is saved in its turns. A list song with such a look in YuE2's turn can differ from an earlier build's.

RX 7900 XTX, saving, replaying and putting back together, 112 KiB a token in host memory for that long:

| song so far | | |
|---|---|---|
| 980 frames, prefix 1283 tokens | 0.42 s | 247 MiB |
| 2158 frames, prefix 2852 | 1.05 s | 548 MiB |
| 6434 frames (4:17), prefix 3434 | 2.45 s | 1079 MiB |

At seven minutes that makes about 1.5 GiB.

**What an unused cell holds decides on the rounding (7900 XTX).** Cleared cells keep their old K and V, and a prefill over them
gives other codes than one over zeros or over other leftovers, though they are masked. Shown on a song whose slot is cleared after the score
(`sections`): with the map made behind the clearing its codes differ from the first on, and with the cells zeroed in both runs
they are the same. Hence:

- A slot is put back exactly: the replay goes one cell past what it held, and the next step writes that one.
- `codes_cast` makes the map before the slot is cleared for the semantic phase, not after.
- When a turn of ACE's has been placed, YuE2 is fed the song over what the cursor's replay left. The replay reads a third head since the score map
  was merged, and 4 of 8 list songs have other codes from the first such place on. Two casts in one build have the same replays there.

### A section without a label

`writers_want_map` compares the lyrics' tags with the names under `semantic` that no label met, and only then `Runner::codes_cast` makes the score map
(0.4 to 0.6 s). `writers_map` makes entries of its sections: `mapped`, block line and bar, and per note of the score whether it is the
section's, which is what `notes_frame` looks for in the cursor's trace. The clock is `score_end` of the score up to that bar.

- **The pickup rule** (`MappedPlace::own`) came from the first song tried: its `[Bridge]` begins with two notes in the last bar under `% chorus`,
  and the next line is `% verse`. Ended by that label it would have had one bar. The label is the bridge's own, and its section goes with it.
- Tried on 15 stored scores with a `[Bridge]` and no `% bridge`: 14 placed, one refused (confidence 0.43). For 11 of the 14 the song itself is there to compare: at
  the place, its lyric cursor, another attention head than the map's, sings the bridge's first line in all 11.

| | |
|---|---|
| `yue2-guidance` | 542 cases, 0 failures |
| `tests/ace_turns.py`, twenty-two runs | pass; among them a pair with a look too early, and a bridge without a label |
| no `writers`, 500 codes of 4 requests | byte-identical to the build before `writers` |
| a cast with a `bridge` to YuE2 that needs the map = the same without the key, 800 codes of 8 requests (6 given scores, YuE2's own, YuE2's with `sections`) | same |
| the list, whole songs of 8 requests | 4 byte-identical to the build before the score map was merged, 4 not (below); same scores |
| the experiment's cast on a score with an unlabelled bridge, `bridge` to YuE2 and to ACE | same score; the same codes up to 2140, where ACE's bridge begins, with a look too early at 2158 |

### Known limits

- The vendored loader calls `exit(1)` on a missing tensor or a failed allocation. Only the architecture
  and the free memory are checked before (README says so).
- It does not look at the status of a graph computation: a lost device shows as bad logits, not an error.
- Its CPU backend always takes half the hardware threads, no `--threads`.
- A plan can come without a caption, although `rewrite_caption` is true: 97.5 bpm and seed 1 on one song gave
  a plan of 36 tokens. am-synth writes the same plan and score with `bpm` 97.5; at 97, at 120 and without `bpm`
  it writes a caption, and so does `ace-score`. Left as it is.
- Text fed in one piece, or a history prefilled afresh, is not bit-equal to the same tokens written one by one:
  logits off by up to 0.047 and 0.068 on two songs (Arc).
- **ACE does not obey its plan**, hence the forced lines: with D minor in the plan it wrote `K:D`, 97.5 bpm became
  `Q:1/4=96`, and a plan of 128 bpm in 4/4 got a score in 2/4 at 64. `ace-score` only warns.

## Deviations from the spec

- `ace.language` was added: ACE's requests give it and it is forced in the plan.
- Caption and lyrics: 4074 characters together (`[Instrumental]` counted for lyrics without a sung line),
  not upstream's 4096. Upstream does not count the 21 characters around them and cuts the end of the
  lyrics silently.
- An unreadable `plan`, or one that disagrees with `score_key`, `score_tempo` or `language`, is an error
  before the model loads. Upstream drops the first and has the model write the second on from there.
- `"section": "*"` in `writers`, the section after the entry before. Without it "ACE writes only the bridge" needs
  the name and number of the section behind the bridge, which nobody knows before the score is written.
- An entry whose section does not come does not hold up a named one behind it, as it does in `sections`:
  what the entries say is who writes a section.
- ACE alone (`ace-score`) forces no header line, so with `score_key` or `score_tempo` "every section to ACE"
  can differ from it. Without them the two are the same.
- `writers` is refused beside `handover` too: its legs reuse one take's score.
- An unreadable `ace.plan` is a request error; one that differs from the score YuE2 opened is a warning.

- `"semantic"` turns are placed by the cursor and not by the score's clock less `lead_frames` (above). `lead_frames` is a key of
  the entry, and counts from the place the cursor found.
- YuE2's end token is drawn again, not barred (above), and so is ACE's.
- A cast's `*` without a section, and a phase without keys, are no warning.

## Kept codes, then ACE

`semantic_keep` beside a cast of the codes, with the score given or written by a template in the same request.
Against `am-synth` with the same codes as `source_tokens`, same score, plan and seed, RX 7900 XTX: `am-synth` counts its random draws
from the first new code, yue2 from the song's first frame (so ACE goes on in a kept song as it did there: `keep_ace` in
`tests/ace_turns.py`). With that evened out for the test, 4694 new codes in a row were the same, of 5013; from there on the rounding differs.

## Other checks

| | |
|---|---|
| `.github/scripts/smoke-test.sh build_ace` (all model-free tests), `yue2-cursor-words` | pass |
| `-DYUE2_ACE=OFF` | builds, the model-free tests pass, `ace-score` and `writers` with ACE say what it was built without |
| `yue2 ar`, one song, 500 codes, Arc: an earlier build, this one, this one with an `ace` object | same score and codes |
| `--cpu`, a short song | `ace-score`, milestone 1's first build only: complete plan and score, 7.3 score tokens/s |
| `--cpu`, `writers`, ACE's intro and then YuE2, `--max-abc 110` | runs; ACE's turn 32 s, loading and plan included |
| warnings in our files, GCC and Clang (syntax only) | none new |

Not tested: the AMD card, the Q8_0 GGUF, Windows, macOS. On an AMD card yue2
sets `GGML_VK_DISABLE_FA_FLIP` (src/common/device.hpp) and am-synth does not: set it for both when
comparing there.
