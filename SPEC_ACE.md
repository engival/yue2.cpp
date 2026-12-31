# SPEC_ACE — a second writer: ACE Music's language model beside YuE2's

ACE Music V1 Flash and YuE2 write the same two things: a score in the same ABC
dialect (`V: Vocal` / `V: Ins`, `% verse` section comments, chord symbols) and
codes from the same 32,768-entry codebook at 25 Hz. So one can take over from the
other. YuE2's NAR and VAE render whatever codes come out; ACE's own renderer is
not used and not ported.

Opt-in. A request without `writers` is bit-identical to before and loads nothing.

## 1. The model

- GGUF `acemusic-lm`: Qwen3.5-2B, 24 layers. Layers 0-7 once, 8-15 twice with a
  loop boundary before each visit, 16-23 once. Three layers of four are gated
  delta networks (recurrent state), the fourth is attention.
- libllama has the layers but not the loop. We vendor the language-model headers
  of acemusic.cpp (MIT; the loop is adapted from ACE-Music's Apache-2.0 code)
  under `src/ace/`, unmodified where possible, with upstream's commit, both
  licences and a NOTICE.md entry. They need only ggml.
- One translation unit, `src/ace_writer.cpp`, includes them, inside an anonymous
  namespace if the headers allow. `src/ace_writer.hpp` is the narrow interface
  `stage_ar.cpp` sees: no ggml or upstream types in it.
- Prompt: chat with `# Caption` + `# Lyric`; then the plan (YAML, ends at
  `</think>`), the score (`<abc>` ... `</abc>`), the codes.
- **The recurrent state cannot be rewound.** Feeding is append-only. Going back
  means restoring a copied cache set, or a new prefill. Nothing may assume
  that dropping KV cells is enough.
- Token ids differ between the models. The score crosses as text, codes as
  0..32767.

## 2. Request

```json
"writers": [
  { "score": "ace" },
  { "section": "verse", "score": "yue2" },
  { "section": "bridge", "score": "ace", "semantic": "ace" },
  { "section": "chorus", "nth": 3, "score": "yue2", "semantic": "yue2" }
],
"ace": { "caption": "...", "lyrics": "...", "seed": 1 }
```

- An entry holds from its section until the next entry. The first entry may leave
  `section` out: it holds from the start of the score, header included. Without
  such an entry YuE2 starts. `section` / `nth` (default 1) as in `sections`; order
  in the array = order in the song.
- `"section": "*"` is the next section after the entry before, whatever it is called:
  "ACE writes only the bridge" is `bridge` to ACE, `*` to YuE2. It has no `nth`. It
  waits for the entry before it, and is passed over when a later entry's section comes first.
- A section that does not come does not hold up the named entries behind it (in
  `sections` it does): the entries say who writes a section.
- `score`, `semantic`: `"yue2"` or `"ace"`. A missing one: `score` keeps the
  previous entry's writer, `semantic` is `"yue2"`. At least one must be given.
- `frame`, `lead_frames`: where the codes change hands, for an entry with a `section` and a
  `semantic` (§4). `frame`: exactly there, 25 to the second, increasing from entry to entry.
  `lead_frames` (default 12, 0 to 250): so long before the section is heard to begin. One of them.
- `ace` is optional. `caption` defaults to `style`, `lyrics` to `lyrics`, `seed`
  to `seed`. ACE's lyrics may carry arrangement notes in the section tags
  (`[Chorus - Full Orchestra]`), YuE2's may not, hence two fields. `plan`: a
  ready plan. `rewrite_caption` (default true): false makes the plan carry the
  caption as written. `score_sampling`: temperature, top_k, top_p. `language`: of the
  vocals, a code like `en`, forced in the plan; without it ACE's plan chooses.
- Unknown keys, and a `score` in `writers` beside `abc` or an `abc_template` that does not end in `%%yue2-continue` (see "A given score" and "A given opening"), `cfg_score`, `cot` other than
  `full`, `handover` (its legs share one take's score), `--draft`: request errors, before
  anything loads, until a milestone lifts them.

### A cast by section name

The list above names single places in a song whose sections nobody knows before the score is
written: "every verse is ACE's" can't be said in it. So `writers` may also be an object, one
cast per phase:

```json
"writers": {
  "score":    { "intro": "ace", "*": "yue2" },
  "semantic": { "intro": "yue2", "verse": "ace", "chorus": "yue2", "bridge": "yue2", "bridge 2": "ace", "*": "yue2" }
}
```

- A key is a section label as the score writes it, and means every section of that name.
  `"verse 2"` is the second one only and goes before `"verse"`. `"*"` is any section not
  named, default `"yue2"`; it is not "the next section" here. The order of the keys means nothing.
- The two casts are independent. A phase left out is YuE2's.
- The start of the score, header included, is written by whoever has `intro` (else `*`). If the
  first section line is another section, that one's writer goes on from it. In the codes the
  start belongs to whoever has the first section.
- Each section is looked up as its label comes, so any number of turns, in any order.
  Neighbouring sections of one writer are one turn.
- A value may be an object, `{ "by": "ace", "lead_frames": 0 }`, in `semantic`. `frame` stays with the list.
- `writers.json`, `YUE2_SCORE` and `YUE2_SEMANTIC` show the turns as with the list. A key that
  matched no section is a warning and is listed as not reached; `"*"` that matched none is only listed.
- A label at the end of the score, with no bar behind it, gets no turn at the codes, in the list neither.
- Where a section is looked for: the list goes by the clock (§4), a cast by how far ahead of the clock the
  section heard last was, and 50 frames more. That moves little from one section to the next. It is the fallback too.
- Known limit: a section shorter than its `lead_frames`, or one the player skips, leaves the turn
  in progress one frame.

**A section without a label.** YuE2 labels a score by its music: about three quarters of the songs with a `[Bridge]` have no
`% bridge`. A name in `semantic` that met no label, or a list entry with `semantic` whose section did not come, is looked up in the score map's
sections (`Runner::score_map_now`), tag and `nth`, in any case:

- Its place is the map's note: a block and a bar in it, mostly in the middle of a stretch under another label. No label is written into
  the score; YuE2 reads it unchanged.
- It ends where the next lyric section or the next label begins, whichever is first. In a cast such a lyric section goes to whoever has
  its tag's name, else `*`; in a list a `"*"` behind the entry is that place.
- Pickup: when it begins in the last bar of a block and a label follows, that label is its own, not its end, unless another
  lyric section begins there. In a cast that label's section goes with it.
- Confidence below 0.5: not used; the warning gives the confidence.
- The map runs only when a name needs it and the lyrics have it: other songs cost nothing and stay identical. It needs the cursor trace.
- The clock has the bar, the cursor the notes from there on: the Vocal ones from the note itself, the accompaniment from the first bar that begins
  with or behind it.
- `writers.json`: `"found_by": "map"`, `bar`, `confidence`.
- Not for `score`: where the words are is known when the score is written.

**A given score.** With `"abc"` only the semantic side is cast (list or object); a `score` in it is
a request error. It is what an A/B test needs: one score, two casts. The codes are the same up to
the first turn, by writer and first frame, that only one of the two songs has: from frame 0 if they open with different writers.
They are not those of the render the score came from: a score written token by token leaves other rounding behind than one that
is read. ACE's plan is written anew for a given score unless `ace.plan` is given.

**A given opening.** With an `abc_template` that ends in `%%yue2-continue`, `score` says who writes what is left: the opening is
nobody's turn, the writer of the section it ends in goes on, and turns are taken from there as in §3. `writers.json` has
`given_lines`, and the first turn begins behind them. `%%ace-continue` as the last line is the short form of `{ "score": { "*": "ace" } }`,
and a request error beside another `score`. The finished score is then read into an empty slot, as any template's is, so `semantic_keep`
and a cast of the codes work as with a given score. YuE2 going on alone gives what the template without `writers` gives.

## 3. Turn-taking on the score

- The writer whose turn it is writes until it has written a complete section
  comment line (`% <label>\n` at the start of a line). That line is kept. If the
  request gives that section to the other model, the other one continues right
  after it. So the outgoing writer decides WHEN the next section starts and which
  one it is; the request only decides who writes it.
- Hand over at line ends only. The text written since the incoming model's last
  turn is tokenized by it and fed.
- Either model ending the score ends it. An entry whose section never came is a
  warning on stderr and `"reached": false` in `writers.json`, not an error; a `*` that
  was passed over is only noted there.
- Two limits: the score's token cap, in YuE2's tokens whoever writes, and ACE's own
  budget (8192 of its tokens, the whole score counted). Where ACE's part has to be cut,
  it ends after the last line that leaves both voices equally many bars. At the cap that
  ends the score, truncated. At ACE's budget YuE2 goes on, and has the rest of the song:
  ACE has read lines that are gone. A turn without room for a few bars is not begun.
- **ACE does not obey its plan** (milestone 1: D minor in the plan, `K:D` in the
  score). `score_key` / `score_tempo` with ACE opening go into its plan and are also
  forced: its header is cut at the `K:` / `Q:` line, as YuE2's is, and the asked value
  is appended. A `Q:` or `K:` it did not write is still added.
- **YuE2 opening:** ACE's plan is written at its first turn, not before, and is given
  the key, tempo and metre of the score so far (`lm_score_metas`), so that plan and
  score agree when it comes in. A given `ace.plan` that disagrees with them is a
  warning, not an error: the score is not known when the request is read.
- A handover may come with blank lines glued to the section line (one token of ACE's can
  hold several newlines). They stay, and the other model is fed them.
- A model's own token history is kept as it wrote it. Only the other model's lines are
  tokenized anew.
- One song at a time: `writers` in a batch of several lanes is an error until needed.
- ACE's load failures call `exit(1)` in vendored code. The file's architecture and the
  device's free memory are looked at before it runs; a damaged file is a stated limit.
- Any other error in ACE's turn fails its song, as a rejected request does.
- Bar repairs, runaway stop and header checks apply to YuE2's lines as today. A
  score with no sung note is reported: ACE then speaks the words.
- `score.abc` is one plain score. `result.json` gets a `writers` block: who wrote
  which lines; the ACE plan is kept as `ace_plan.yaml`.

## 3a. One voice each

In a cast, a value of `score` may be `{ "vocal": "yue2", "ins": "ace" }`: in those sections YuE2 writes everything but the blocks of the
`Ins` voice, which are ACE's. A score's sections are blocks of about four bars, `V: Vocal`, then `V: Ins`, and the two have equally many
bars in every block (31214 blocks looked at, no exception). So:

- YuE2 writes the labels, the `V:` lines, the Vocal blocks with the chord names in them, and decides when the score ends. After a `V: Ins` line that
  leaves Vocal ahead, ACE is fed what it has not read and writes until Ins has caught up, at a line end. Then YuE2 goes on.
- The two voices take turns: `Ins` has notes where nobody sings (in 1685 scores of YuE2's and 279 with ACE's part in them, only in ones edited by hand
  does an instrument's note begin while the voice sounds). So ACE's blocks are the answers between the lines, interludes and the ending,
  and many are only rests.
- ACE's block is held to Vocal's bars: too long is cut at the bar line, too short, or broken off by another line or the end of the score, is
  filled up with rests. ACE's state is copied before every block; for a mended one it goes back and reads that.
- A change of meter or key (`M:9/8`) is a line of its own under both `V:` lines. ACE's block gets
  Vocal's before ACE writes, which left to itself wrote `M:2/8` under `M:2/4`.
- Blank lines go: behind one YuE2 wrote the block on, in 6 cases of 7. Should it still write bars too many, a warning says so, and the next
  block is counted for itself.
- The chords, written into Vocal, are YuE2's. An intro is mostly its chords and its Ins line, so `"intro": "ace"` beside `"*"` split is the usual cast.
- The blocks are no turns in `writers.json`: a turn's `ins_blocks` says how many are in it, and the `ins_blocks` beside the turns counts them all.
- The other way round, and a list of entries, are request errors. Without room for a block, or memory for the copy, YuE2 writes both voices from
  `yue2_from_line` on, with a warning.

## 4. ACE in the semantic phase

An entry with `"semantic": "ace"`: from that section's first frame ACE writes the
codes, until the next entry that gives them to YuE2. The use this is for: ACE plays
the intro, YuE2 sings the song.

- **What ACE reads:** its prompt, the plan, the whole finished score, `</abc>` and
  the codes so far, whoever wrote them, in one fresh prefill at its first turn (the
  score's state has seen the lines in another order). The prefix is upstream's, plan
  and all, so that a song given to ACE whole has am-synth's codes. A song without an
  ACE score turn has its plan written now, against the score's header.
- **What it samples:** its own recipe, its own seed stream, as upstream's music stage.
  A later turn goes on from its state; it is fed the codes YuE2 wrote meanwhile.
- **YuE2** is fed ACE's codes as if it had drawn them; its history, penalty window and
  random stream go on. How the stream is counted over frames it did not draw is written
  down in STATUS.
- **The end token** does not end the song while an entry that changes the writer is still to
  come. Where a model draws it, the step is drawn again without it: masked from the start it would change the
  codes before the next handover, and two casts would differ before their first difference. (ACE's was masked before the cast: a
  list song can differ from an earlier build's where ACE drew the end token in a turn that was not the last.) So YuE2 may play on past its own ending: a warning, and
  `wanted_end_frame` in `writers.json`. An entry whose frame is never reached (`--max-semantic`) is a warning.
- **When.** The score's clock is no place for the switch: by it ACE sang the first word
  itself in three intros of three, and players run seconds ahead of it late in a song. So the
  model in turn plays past the bar, YuE2's lyric cursor finds where the section really
  begins, and the codes are cut `lead_frames` (default 12) before that. The clock is the
  fallback, with a warning: no cursor trace, or the section not found. `"frame": N` is
  obeyed as it stands, with a warning when the section is heard far from there. `writers.json` gives
  the clock, the place as measured on the way, the same in the finished song's trace, and the switch.
- **A look leaves no trace.** While YuE2 is in turn its slot is saved before the cursor looks and put back byte for byte when the
  section has not begun yet. Fed again, the song would go on from another rounding, and two casts would differ before their first difference.
- **No room.** ACE without room for the score or for more codes leaves the rest to YuE2, with a warning.
  An error only when the whole song is ACE's and there is room for none of it.
- Codes ACE drew and lost to a cut are in its state: a later turn of its reads the song anew.
- `semantic_keep` beside a cast of the codes: the kept frames are nobody's turn, the writer of the section they end in (measured by the score cursor, which
  reads them first) goes on from there. Not with `sections`.
- Refused, before anything loads: `cfg_scale` other than 1, `guidance`,
  and `--draft` beside an ACE semantic turn, until one of them is wanted.
- `sections` go on applying to YuE2's frames.
- ACE's model stays loaded from the score to its last semantic turn when it has both, and is
  freed before the NAR.
- `semantic.npy` is one stream; `writers.json` lists the spans.

## 5. Blended guidance

Both models read the same history; per step, over the codes and the end token,

    log p = (1 - w) * log p_yue2 + w * log p_ace

each log-softmaxed over that set first, then YuE2's sampler. `w` is a curve like
those of SPEC_GUIDANCE. Details when milestone 3 has been heard.

## 6. Milestones

| | What | Accept when |
|---|---|---|
| 1 | Vendored model, `ace_writer`, `yue2 ace-score --request R.json --artifacts DIR`: ACE writes plan + score alone | token-identical plan and score to acemusic.cpp's `am-synth` with `"music": false`, same ggml, same device, same seed, 3 requests; every existing test unchanged; a build with `-DYUE2_ACE=OFF` works |
| 2 | `writers` with `score`, both directions | no `writers`: bit-identical. ACE's part of a mixed score identical to ACE alone up to the handover (YuE2's likewise). `writers` that give every section to YuE2 = no `writers`; every section to ACE = `ace-score`. A handover and back gives a score that parses, with no bar lost at the seams and voices, `L:` and key unchanged across them |
| 3 | `semantic` in `writers` | score and codes both ACE's for the whole song = am-synth's `--tokens`, same device and ggml, 2 songs. No semantic turn: bit-identical. YuE2's codes before the first handover = its own alone; a turn resumed = the same turn after a fresh prefill fed in the same order. ACE intro then YuE2: every lyric line sung (ASR), no jump in level or gap at the seam |
| 4 | Blend | `w = 0` bit-identical to YuE2 alone |

Memory: both models fit a 24 GB card together (2.3 GB Q8 + 3.9 GB BF16). ACE's is
loaded only for a request that uses it, and freed before the NAR like the AR.
