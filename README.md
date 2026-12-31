# yue2.cpp

ggml / Vulkan runtime for pieces of the [YuE2](https://huggingface.co/m-a-p/YuE2-3B)
song-generation pipeline. Motivation: the reference implementation is PyTorch
on CUDA; on AMD (ROCm) the VAE decode alone takes ~194 s for a 3.4-minute song
and MIOpen occasionally takes the GPU down with it. ggml's Vulkan backend sidesteps
rocBLAS/MIOpen entirely.

Check out other YuE-based projects in [awesome-YuE](https://github.com/RevolutionLA/awesome-YuE).

**Provenance and warranty.** This code was written entirely by Claude (Anthropic's
Fable 5.1 model) working as a coding agent, directed by a human who set the goals,
ran the renders and listened to the results, but did not closely review the
source. Every stage has a numeric acceptance test against the PyTorch reference
(see the `SPEC*.md` / `src/STATUS*.md` pairs), and the audio is checked by ear,
but treat it as unreviewed software: use at your own risk. Issues and pull
requests are welcome; expect the maintainer to answer them with the same tool.

Status:
- **stage 1 — Oobleck VAE decoder** (`yue2-vae`, latent → 48 kHz stereo): done. [SPEC.md](SPEC.md)
- **stage 2 — ABC plan + semantic tokens** (`yue2-ar`, request → tokens, on
  libllama with a standard `qwen3` GGUF): done. [SPEC_AR.md](SPEC_AR.md)
- **stage 3 — NAR flow matching** (`yue2-nar`, tokens → `[T, 64]` latent, raw
  ggml): done. [SPEC_NAR.md](SPEC_NAR.md)
- **stage 4 — one `yue2` binary end to end** (request → FLAC, no PyTorch
  at runtime): done. [SPEC_SINGLE.md](SPEC_SINGLE.md)

Notes and measurements in [docs/](docs/); per-stage status in `src/STATUS*.md`.

Weights are not included. `yue2 convert` builds the three GGUFs from your own
copies of [`m-a-p/YuE2-3B`](https://huggingface.co/m-a-p/YuE2-3B) (AR + NAR,
one checkpoint) and [`m-a-p/YuE2-Vae`](https://huggingface.co/m-a-p/YuE2-Vae)
(the decoder), both CC BY-NC 4.0 — see the Quick start. Code is MIT; NOTICE.md
has the lineage.

Optionally a second model joins in: the language model of ACE Music v1 Flash, by
[ACE Music](https://acemusic.ai). It can write the score, or sections of it, and sing whole songs or
single sections, in languages YuE2 can't sing too, while YuE2 renders the sound ("Let ACE Music write the score" and
the three parts behind it).

**Recipes:** [keep an intro you like and let YuE2 or ACE sing the rest](docs/COOKBOOK_KEEP_INTRO.md) ·
[change the style mid-song](docs/COOKBOOK_STYLE_CHANGE.md) · [work with scores](docs/SCORE_RECIPES.md) ·
[a LoRA for ACE's score writer](docs/COOKBOOK_ACE_LORA.md)

## Quick start

From a fresh clone to a FLAC. Needs libFLAC 1.5 (`pkg-config flac`), a Vulkan
driver with the Vulkan headers and loader, CMake 3.22.1+ and Python 3 (ggml builds
its shader compiler, Shaderc, from source and downloads it on the first build);
libopusenc is optional and adds `.opus` output. No PyTorch, and no Python at all
to convert or render; the few optional helper scripts that are Python need only
numpy.
All paths below are relative to the repo root.

**Tested on** two Slackware64-current (Linux) boxes: one with an AMD Radeon RX 7900
XTX (RADV) and an Intel Arc Pro B70 (ANV), one with an AMD Radeon RX 580 8 GB
(RADV), all through ggml's Vulkan backend.
**Not tested:** NVIDIA, Windows, macOS, or any backend other than Vulkan. The
code has no platform-specific parts beyond `/proc/self/exe` (used to find the
GGUFs next to the binary), so other Vulkan setups may well work; reports either
way are welcome.

**1. Build.** `GGML_VULKAN=ON` is the only option that matters (it is also the
default); llama.cpp's examples/tests/tools/server are forced off here.

```bash
git submodule update --init
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build -j8
```

Binaries land in `build/`: `yue2` (everything) plus `yue2-ar`, `yue2-nar`,
`yue2-vae`, one-line mains over the same `src/stage_*.cpp` as `yue2 ar|nar|vae`.

**2. Get the weights** (CC BY-NC 4.0, **non-commercial**, per NOTICE.md; the
GGUFs you make inherit that licence). One checkpoint holds both the AR and NAR
halves:

```bash
hf download m-a-p/YuE2-3B      # AR + NAR, model.safetensors + config.json + qwen.tiktoken
hf download m-a-p/YuE2-Vae     # VAE, model.safetensors + config.json
```

They go to `~/.cache/huggingface/hub` (or wherever `$HF_HUB_CACHE`, `$HF_HOME`
or `$XDG_CACHE_HOME` point it, as huggingface_hub resolves them), where `yue2`
finds them on its own.

**3. Convert, once** — or skip this: the first `yue2 song` / `yue2 batch` that
finds a default GGUF missing converts it first (one line of notice, then the
render). Either way the files land next to the binary, where `song` looks:

```bash
build/yue2 convert     # yue2-ar-q8_0.gguf 2,308,448,480 B, yue2-nar-f16.gguf
                       # 2,939,691,584 B, yue2-vae-f32.gguf 265,437,856 B; ~35 s
```

`--src-3b DIR` / `--src-vae DIR` read a snapshot from elsewhere, `--out DIR`
writes elsewhere (`song` also looks one directory up from the binary and in the
working directory), `--ar-type f16|bf16`, `--nar-type f32` and `--vae-type f16`
make the other variants, `--only ar|nar|vae` one file, and `--force` redoes an
existing one. Conversion is CPU-only and streams tensor by tensor (~0.3 GB RSS).

The Python converters in `convert/` (`convert_ar.py`, `convert_nar.py`,
`convert_vae.py`; torch CPU, `convert/requirements.txt`) are the **reference**
`yue2 convert` was ported from and is tested against: the default GGUFs are
byte-identical to theirs (the Q8_0 AR to `convert_ar.py` + `llama-quantize`).
They are optional; `convert_nar.py --lora` (baking a LoRA in) exists only there.

**4. Write a request.** `style` and `lyrics` are required strings; `cot`
(`off|melody|full`, default `full`), `seed` (integer in `[0, 2**63)`), `id`,
`abc`, `abc_template` (or `lyrics_file` / `abc_file` / `abc_template_file`, below), `cfg_scale`, `negative_style`, `negative_lyrics`, `cfg_score`, `score_tempo`, `score_key`, `score_temperature`, `guidance`,
`sections`, `semantic_keep`, `handover`, `base_take`, `writers` and `ace` are optional.
Lyrics carry `[Section]` tags on
their own lines:

```json
{
  "style": "slow dream pop, reverb guitar, brushed drums, breathy female vocal",
  "lyrics": "[Verse]\nThe kettle sings a flat blue note\n\n[Chorus]\nStay a while, the rain is warm\n",
  "cot": "full",
  "seed": 1
}
```

What each optional key is for; the paragraphs below have the rules and which ones
combine:

| key | what it does |
|---|---|
| `abc` | sing this score instead of writing one |
| `abc_template` | a partly written score: `%%yue2-gen` / `%%yue2-chords` lines are holes, `%%yue2-continue` ends an opening YuE2 writes on, `%%ace-continue` one that ACE Music does |
| `score_key` | force the key (`"Gm"`); the model writes the rest of the score |
| `score_tempo` | force the tempo (`90`); the model writes the rest of the score |
| `score_temperature` | sampling temperature of the score phase (default `0.7`) |
| `cfg_scale` | classifier-free guidance in the semantic phase |
| `negative_style`, `negative_lyrics` | what that guidance pushes away from |
| `cfg_score` | guide the score phase with the same negative |
| `guidance` | weight curves and tag swaps at given frames |
| `sections` | tag swaps at named score sections |
| `handover`, `base_take` | pass the song from one style's take to another's at a cut |
| `semantic_keep` | keep the first N frames of an earlier render |
| `writers` | YuE2 and ACE Music's model take turns at the score, and at the audio codes, section by section ("Write the score in turns", "Play the song in turns", "Cast the sections by name") |
| `ace` | what ACE Music's model is asked, for `writers` and `yue2 ace-score` ("Let ACE Music write the score") |

**Lyrics and scores from files.** `"lyrics_file"`, `"abc_file"` and
`"abc_template_file"` name a plain UTF-8 text file to read in place of
`"lyrics"`, `"abc"` and `"abc_template"` — no `\n` escapes, edit it in any text
editor. A relative path resolves against the request file (in a `--jobs` /
`--requests` batch, against the batch file, as `semantic_keep` does); CRLF line
ends and a UTF-8 BOM are dropped. Giving both the text and its file is an error.
The text is read once, when the request loads: `request.json` and
`ar_request.json` in the artifacts directory hold the text as read and no file
name, so editing or deleting the file later never changes what an artifacts
directory reproduces.

```json
{ "style": "slow dream pop, reverb guitar, brushed drums, breathy female vocal", "lyrics_file": "my-song.txt", "seed": 1 }
```

**5. Render.**

```bash
build/yue2 song --request song.json --out song.flac --gpu 0
```

`--gpu N` picks the Vulkan device (and with it the NAR's flags). Measured on an
Intel Arc B70: 200 s for 340 s of audio (abc 31 s, semantic 84 s, NAR 78 s,
VAE 6.8 s); a 7900 XTX is roughly 1.7× as fast (VAE of a 191 s song: 1.9 s vs 3.3 s).
An RX 580 8 GB makes full songs too, at 2-3.5 s per second of audio ("Small cards and long songs"). The
**first** Vulkan run spends ~16 min compiling RADV pipelines; later runs start in
under a second.

**Re-skin a song you like.** With `--artifacts DIR` a render leaves its score in
`DIR/score.abc`. Point a new request's `"abc_file"` at it (or put the text in
`"abc"`) and the AR skips writing a score and sings the given one (ignored with
`cot: "off"`):

```json
{ "style": "orchestral rock, distorted guitars, gravelly male vocal", "lyrics_file": "my-song.txt", "abc_file": "DIR/score.abc" }
```

The score carries the tune, the timing and much of the vocal delivery; the
style decides the voice and the band. In our tests the re-skinned song came out
within 0.3 % of the original's length with the same melody and phrasing in
another genre, and ~25 % faster (no score phase). Nothing after the AR can do
this: the NAR follows the semantic tokens and ignores both its noise seed and a
changed style text, audibly. `yue2 ar --prefix-only` writes just `prefix.npy`
for a request that carries its `"abc"` (tokenizer only, no GPU).

**Let the model write part of a score.** `"abc_template"` is the middle between
no score and a whole one: score text in which a `%%yue2-gen` line is a hole the
model fills. Everything else is fed to it verbatim, so a written line is
conditioned on every line above it — which is what makes the accompaniment
answer the vocal it sits under instead of being improvised over bars of rests:

```
V: Vocal
"C"c8e8g8e8|"G"d8B8G16|"Am"c8e8a8e8|"G"G32|
V: Ins
%%yue2-gen
```

A hole must be written as a body line with the right number of bars — by
default the bar count of the nearest body line above it, or `%%yue2-gen bars=N`.
A line that comes out wrong is rolled back and drawn again up to four times,
then filled with rests (`ZN|`). Lines between `%%yue2-primer-begin` and
`%%yue2-primer-end` are fed as context and then dropped from the score: the
model is causal, so that is how an intro gets to see the verse it introduces.
In practice it then quotes that verse, and the intro sounds like an interlude;
`yue2` warns when a template carries a primer. The chord symbols on the intro's
resting vocal line already give the hole the tune's harmony bar by bar, which
turns out to be the tether that matters.
A template whose last line is `%%yue2-continue` is an opening rather than a
form: the lines above it are fed as the score's beginning and the model writes
the rest freely, as it would with no score at all. The opening need not be
well-formed; the result shows what the model makes of it. With `%%ace-continue` ACE Music writes the rest instead
(its model is needed: "Let ACE Music write the score").
`%%yue2-chords` in place of a Vocal body line asks for the harmony of a given
accompaniment: the model is shown the Ins line under it first, writes a line of
rests carrying chord symbols, and that line is put back above the Ins line, as
if it had been written in order. An intro handed over as Ins lines only gets
its chords that way, and everything after it is then written with chords too.
`score.abc` and the rest of the artifacts hold the finished score with no
directives and no primer; `request.json` records the score the holes produced as
a plain `"abc"`, so the artifacts directory is a request that reproduces the
song, and the template as given is kept beside it as `template.abc`.
`result.json` gains a `template` block counting the holes, retries and
rest-fills. `"abc_template"` is mutually exclusive with `"abc"` and needs `cot`
`full` or `melody`.

**Push the semantic phase around: `cfg_scale` and `guidance`.** The codec phase
can be decoded beside up to two *negative* sequences carrying the same generated
history under a different prefix, and the blend of the three is what the sampler
sees:

```
L = B + sum_i w_i(t) * (B - N_i)
```

`"cfg_scale": c` is the reference's classifier-free guidance and needs nothing
else: one negative branch holding the instruction and the exact score but no tags
and no lyrics, at the constant weight `c - 1`, for the whole phase. (`cot: "off"`
defaults to `1.01`, as the reference does; say `"cfg_scale": 1.0` for the plain
single-sequence decode.)

`"negative_style"` turns that blank branch into a negative prompt: its text
replaces the branch's (empty) tags, so the song is pushed away from what you
describe as well as towards its own tags and lyrics.

```json
{ "style": "…", "lyrics": "…", "cfg_scale": 3, "negative_style": "children's song" }
```

The negative branch is the positive prefix's recipe with those tags and **no
lyrics** (the blank has none either, so `cfg_scale`'s push towards the words is
kept), then the same score; the weight is still `c - 1`. It needs a `cfg_scale`
other than 1 (`cot: "off"`'s 1.01 counts), must be non-empty text, and does not
combine with `guidance`, `sections` or `handover`; it does combine with
`semantic_keep`. The prefix lands as `negative_prefix.npy` in the artifacts
directory and the text in `plan.json` / `config.json` (not in `request.json`,
which stays loadable by the reference).

`"negative_lyrics": true` gives that negative branch the song's own lyrics, so it
differs from the song in its tags alone and `cfg_scale` pushes along the style
difference only:

```json
{ "style": "…", "lyrics": "…", "cfg_scale": 3, "negative_style": "children's song", "negative_lyrics": true }
{ "style": "…", "lyrics": "…", "cfg_scale": 3, "negative_lyrics": true }
```

Without it a short negative tag line behaves almost exactly like the blank: both
branches are mostly "the song without its words". Measured with
`--guidance-trace` on full songs at `cfg_scale` 3, the mean TV(song, negative)
was 0.095 for `"children's song, happy"` vs 0.093 for the blank; on a second song
0.124 vs 0.122, and 0.029 once that negative kept the lyrics. Without a
`negative_style` the tags are empty (`[Tags]\n\n[Lyrics]`, not the blank's bare
instruction), so `cfg_scale` amplifies the style tags only. `false` (the default)
is the stage-11 branch; `true` has the same rules as `negative_style` (a
`cfg_scale` other than 1, no `guidance` / `sections` / `handover`, fine with
`semantic_keep`) and is recorded in `config.json` / `plan.json`.

`"cfg_score": c` guides the **score phase** with that same lyric-carrying
negative: every abc step samples from `B + (c - 1)·(B - N)` over the ids the abc
sampler can visit, so the score itself is written away from the negative style
instead of every cfg take of a seed sharing one `score.abc`. The reference has no
equivalent — it never guides the abc phase — so this is opt-in and yue2.cpp's own.

```json
{ "style": "…", "lyrics": "…", "negative_style": "eurodance, four on the floor", "negative_lyrics": true, "cfg_score": 2, "cfg_scale": 3 }
```

It needs `"negative_lyrics": true` (`negative_style` may be absent: empty tags),
takes `0 < c ≤ 20` (absent, `null` or 1 = today's unguided score), and is
independent of `cfg_scale`: the negative is one branch, prefilled at abc step 0,
fed every score token and then the same `[ABC_END, MUSIC_START]` as the song, at
which point it *is* `negative_prefix.npy` (checked token by token) and goes on as
`cfg_scale`'s negative — or is dropped when `cfg_scale` is 1. A request that gives
its score (`abc`, `abc_template`, `semantic_keep`) or has none (`cot: "off"`) has
no score phase to guide and is an error, as are `guidance` / `sections` /
`handover` beside it; a `cfg_score` job needs `--parallel 1`. `config.json`
always records it, `plan.json` when it is not 1, `request.json` never. The score's
header (`X:` … `K:`) is never guided: the weight is 0 until the first `K:` line is
written, so the metre and key lines stay the model's own (or `score_key`'s).

`"score_tempo": t` forces the score's tempo line to `Q:1/4=t` (quarter notes per
minute, `20 ≤ t ≤ 300`): sampling stops at the header's `Q:`, and the rest of that
line is fed as given text, the way a template line is — or a whole `Q:` line goes
in ahead of `K:` if the model skips it. It works with or without guidance; a
request with no header to write (`abc`, `abc_template`, `semantic_keep`,
`cot: "off"`) is an error.

```json
{ "style": "…", "lyrics": "…", "score_tempo": 90 }
```

`"score_key": "Gm"` does the same for the key: the model writes its own metre, note
length and tempo, sampling stops at the header's `K:`, and the key is fed as given
text before the first note is written. A key is a tonic `A`–`G`, `#` or `b`, and
`m` for minor. It is used as spelled, and the model has habits: it writes `D#m`,
`Bbm`, `G#m` and `Ab`, not `Ebm`, `A#m`, `Abm` and `G#`. It combines with
`score_tempo`, and is an error in the same requests.

`"score_temperature": 0.95` samples the score hotter than the default `0.7` (above 0,
at most 2). The use for it is a score that got stuck repeating itself: cut it back to
before the loop, send that as an `"abc_template"` ending in `%%yue2-continue`, and
only the new ending is sampled at this temperature. Too hot, and bars stop adding up,
so read the score before rendering it. It works on a whole score and on template holes
too, is an error when no score is sampled (`abc`, `semantic_keep`, `cot: "off"`,
`handover`), and leaves the semantic phase at its own temperature, `1.0`.

`plan.json` records `score_temperature`, `score_key`, `score_tempo` and what the model had begun to write
(`score_tempo_sampled`), and — for every job — `"score_header_ok": false` with a
warning when a score, written or given, lacks a well-formed `M:`, `L:` or `K:`.

`"guidance"` is the same machinery with time-varying weights and a positive
prefix that can change part-way through — which is how a song changes band or
gains a voice mid-stream:

```json
"guidance": [
  { "frame": 3400,
    "style": "brass band, snare rolls, bright trumpet lead",
    "against": {
      "previous": [[0, 11], [60, 11], [85, 3]],
      "blank":    [[0, 2]]
    } }
]
```

- `frame` is the semantic step the entry takes effect at — **25 frames = 1 s of
  audio**. Entries are strictly increasing in `frame`; one that the song never
  reaches is reported as `"reached": false` rather than being an error.
- `style` replaces the tags of the positive prefix (same lyrics, same score). It
  is optional: without it the entry only changes the curves. It cannot sit on an
  entry at frame 0 — from the first frame on, the request's own `style` is that.
- `against.previous` pushes away from the prefix that was in force *before* this
  entry — it needs a `style` to have something to push away from. `against.blank`
  pushes away from `cfg_scale`'s negative prefix.
- A curve is a list of `[offset, weight]` with `offset` in frames after the
  entry's `frame`: linear in between, the first weight before the first keyframe,
  the last weight after the last, and two keyframes at one offset a step. A curve
  that reaches zero and stays there drops its branch, and the song goes back to
  full speed.
- A new entry replaces the previous entry's curves; a branch it does not name has
  weight 0 from there on.

Swapping the tags mid-stream on its own does nothing audible — after ~3 s of
audio the codec history dominates the next token and the tags barely move it.
Amplifying what is left of their influence is what works. Starting points, from
listening tests on one song (not laws):

| intent | `previous` | `blank` |
|---|---|---|
| the band changes at a section | `[[0, 5]]` | `[[0, 2]]` |
| a new lead voice enters | `[[0, 11], [60, 11], [85, 3]]` | `[[0, 2]]` |
| gradual colouring | `[[0, 0], [750, 5]]` | — |

Start the entry about 1.4 s (35 frames) **before** the bar line of the section
that should open in the new style; a push that starts inside a sung phrase
garbles it. A strong `previous` push alone will bring in a voice the recording
never held but destroys the words with it — the small `blank` push beside it is
what keeps them intelligible.

The normalised block, with a `reached` flag per entry, is written to
`guidance.json` in the artifacts directory and into `plan.json`; `request.json`
keeps only `cfg_scale`, so it stays loadable by the reference. Guidance needs
`--parallel 1` (the branches are the other KV streams) and does not combine with
`"abc_template"` yet. Only the semantic phase is guided, unless the request asks
for `cfg_score` (above).

**What the push actually did: `--guidance-trace`.** A flag on `yue2 ar`,
`yue2 song` and `yue2 batch`. A guided job run with it and `--artifacts DIR` writes
`DIR/guidance_trace.npy` beside the rest: float32, one row per semantic step that
had a live branch, eight columns. It costs about 0.5–0.8 ms a step (two or three
softmaxes over the 32 769 ids the semantic sampler can visit) and changes
nothing else — the same request, seed and card sing the same `semantic.npy`
traced or not. Without `--artifacts`, or on a request with no guidance, it writes
nothing and says so. A `cfg_score` job also writes `DIR/guidance_trace_abc.npy`:
the same eight columns, one row per abc step, over the abc sampler's ids (about
2.5 ms a step on the Arc — the abc vocabulary is 151 644 ids wide).

```python
import numpy as np
t = np.load("DIR/guidance_trace.npy")      # [steps, 8] float32

step      = t[:, 0]        # the semantic step; 25 = 1 s of audio
w_prev    = t[:, 1]        # the weights that were in force, 0 where the
w_blank   = t[:, 2]        #   branch is not live (its curve had dropped it)
tv_prev   = t[:, 3]        # how far each branch's own distribution stands
tv_blank  = t[:, 4]        #   from the positive one — NaN where not live
same_top  = t[:, 5]        # 1 where `previous` still wants the same token
tv_blend  = t[:, 6]        # how far the blend moved what the sampler saw
logp      = t[:, 7]        # log p of the token drawn, under the *unguided* model

print("pushed hardest at frame", int(step[tv_blend.argmax()]),
      "- the unguided model gave that token", float(np.exp(logp[tv_blend.argmax()])))
print("frames where the branches had parted:", int(np.nansum(same_top == 0)))
```

A `tv_blend` near 1 with a very negative `logp` is a step the guidance carried
on its own — musically the interesting ones, and, if a whole run looks like
that, the sign that the weights are too high for the lyrics to survive.

`scripts/trace_summary.py DIR/guidance_trace.npy` prints the same trace as a
per-5-seconds timeline with the hardest-pushed moments as timestamps.

**Keep the start of an earlier render: `semantic_keep`.** A guided song is still
sampled from frame 0, so feeding the same score back gives a *new* performance.
`"semantic_keep"` does the opposite — it forces the codes of a render you already
like as history and only changes what comes after the cut:

```json
"abc": "X:1\nM:3/4\n…the score that render sang…",
"semantic_keep": { "file": "earlier/semantic.npy", "frames": 3400 },
"guidance": [
  { "frame": 3400,
    "style": "uptempo ska, offbeat guitar, horn section, bright tenor vocal",
    "against": { "previous": [[0, 11], [60, 11], [85, 3]], "blank": [[0, 2]] } }
]
```

- It is not automatically the better way to restyle a render you like. Guidance
  only pushes where the old and the new tags disagree *given the history*: a kept
  history that lacks what the new style expects (no drums under a voice the model
  associates with a beat) gives the transition the most to fight, and the band may
  be rebuilt along with the voice. A fresh guided take, whose own band suits both
  halves, often cuts cleaner. Try fresh seeds first; keep is for A/B against a known
  first half and for skipping its sampling time.
- `file` is a `semantic.npy` as `yue2 ar|song --artifacts` writes it; a relative
  path resolves against the request file (for `--requests`/`--jobs`, against the
  batch file). `frames` is how many of its leading codes to keep — required,
  there is no implicit "all of it".
- It needs the score those codes were sung to, in `"abc"`: a freshly written
  score would not match them. Or an `"abc_template"` that gives the bars the kept codes were sung
  to; the lines the template has written may only come behind them, which nothing checks.
- Frames `0 .. N-1` are not sampled and cost one prefill instead (1000 frames in
  0.4 s on the Arc, against 7.3 s to sample them). Everything else counts them as
  steps: the repetition window, the frame cap, the end token.
- The run's `semantic.npy` is the kept codes followed by the sampled ones, so the
  NAR and VAE need nothing new, and `plan.json` records `frames` and a SHA-256 of
  what was kept (not the path — artifacts stay relocatable).
- Combine it with `guidance` at `"frame": N` for "keep this take up to the cut,
  change the band from there". A `guidance` entry *below* `N` is a request error.

**A style per section: `sections`.** `guidance` addresses semantic *frames*, and
counting frames by hand to land on a section is tedious. `sections` names the
score's own section labels instead and the engine works out the frame:

```json
"abc": "X:1\nM:3/4\n…the score…",
"sections": [
  { "section": "verse", "nth": 2,
    "style": "uptempo ska, offbeat guitar, horn section, bright tenor vocal" },
  { "section": "chorus", "nth": 2, "style": "marching band, snare, brass",
    "lead_frames": 35,
    "against": { "previous": [[0, 5]], "blank": [[0, 2]] } }
]
```

The finding behind it: **in the semantic phase the score decides who sings.** A
vocal line moved an octave down from one section on brought in a male singer at
that bar on every seed tried, even with "female vocal" still in the tags — the
tags then colour the voice the score has already chosen. So a tag change the
score contradicts (a deep voice over a line written high) is a fight: coin-flip
takeovers, wobble, garbled words under strong guidance. **Match the voice tag to
the register the score actually writes**, and use
[docs/SCORE_RECIPES.md](docs/SCORE_RECIPES.md) to move that register if you want
a different singer.

- `section` is a label as the score writes it after the `% `. Planner-written
  scores use a closed vocabulary — `intro`, `verse`, `chorus`, `interlude`,
  `bridge`, `outro` — and `nth` (1-based, default 1) picks the occurrence,
  counted over every label of that name, so the `% interlude` the planner
  inserts between two verses does not shift the count.
- `style` is required and is the full tag string from that label on; it replaces
  the request's `style`, which covers everything before the first entry.
- `lead_frames` (default 35, `0..250`) moves the semantic swap that many frames
  *before* the section's bar line: the render runs ahead of the score clock by
  about a second, and the swap wants to land in the breath before the phrase.
- `against` is exactly a `guidance` entry's, with the same presets. Left out, the
  entry is a plain swap: the new prefix is prefilled, the old sequence is dropped,
  and the song still owns one KV stream — so a plain-swap request decodes beside
  others at `--parallel > 1`, where `guidance` and an `against` do not.
- Entries are in the order the song plays them. They resolve against the score
  that was actually written, and **a label the score never writes is reported,
  not an error**: `sections.json` in the artifacts directory records each entry
  with `reached`, its line number in `score.abc`, its bar, that bar's start in
  seconds and the frame it became. The compiled entries are in `guidance.json`
  as always, so `--guidance-trace` and the rest work unchanged; `request.json`
  carries neither, so it stays loadable by the reference.
- It combines with `semantic_keep` — "keep this take up to the second chorus,
  change the band from there" — and an entry that lands inside the kept frames is
  a request error, as a `guidance` frame there is. `abc_template`, `cot: "off"`,
  a `guidance` block and a `cfg_scale` other than 1 are all errors beside it.
- When the engine writes the score (no `"abc"`), the label line is written under
  the old tags and the score is re-prefilled under the new ones from there. Do
  not expect much of that: the score already written outvotes the tags much as
  the audio history does in the semantic phase, so a swap late in a long score
  conditions the rest of it only weakly — the same tags on a *fresh* score give a
  different key, tempo and register entirely. The frame arithmetic is the point
  of the score phase; the audible change is the semantic swap.
- Frames per bar come from the score's `M:` and `Q:` (25 Hz, so 4/4 at
  `Q:1/4=120` is 50 frames a bar); inline `[M:…]` changes are honoured, and the
  bar clock follows the `V: Vocal` voice.

**Hand the song over to another style's take: `handover`.** Swapping the tags
mid-song changes the singer when the score agrees, but a *genre* change needs the
audio history to change too — and pushing tags against the history is
seed-dependent. What works every time is to render **one full take per style from
the same score** and hand the song from one take to the next at a cut:

```json
"base_take": "out/base",
"handover": [
  { "section": "chorus", "nth": 1, "style": "…tags…" },
  { "section": "verse",  "nth": 3, "take": "takes/reggae", "seconds": 1 },
  { "section": "verse",  "nth": 4 }
]
```

At each cut the incoming style's renderer is run over a forced history — its own
take up to a few seconds before the cut, then the last few seconds of the song so
far — and samples on from there. Its long memory is already the new style, the
short intrusion ties it to where the song is (phrase, beat, singer), and it
recovers into its own style within a bar or two. Chains work (A→B→C→D→A).

- **Audition the takes first.** The handover can only be as good as the take it
  hands to: render each style on its own, listen, and hand over to the ones that
  work. `--artifacts DIR` saves every take the engine renders as an ordinary
  artifacts directory `DIR/take_<k>/`, so it can be auditioned with `yue2 nar` +
  `yue2 vae` and reused later through `take`.
- The two settings that matter: `"seconds"` (default 5) is how much of the song
  so far the incoming renderer is shown. **5 s is a gradual blend** — the band
  changes first, the singer at the next natural entry. **1 s on a section
  boundary is a hard cut.** The range is 0.2–30.
- Where: `section` + `nth` exactly as in `sections` (same labels, same
  `lead_frames`), `"frame": N` in the base take's own timeline, or `"at"` — the
  same place as a time in the base take's **audio**, the thing you read off a
  player: `78.6`, `"78.6"`, `"1:18.6"` or `"1:18"` (25 frames = 1 s, and no lead
  is subtracted — you already heard where it is). One of the three per entry;
  `nth` and `lead_frames` belong to a `section`. Cuts must be strictly
  increasing, and the array is the order the song plays them in.
- What takes over: `style` (the engine renders that take itself, once per
  distinct style), `take` (an artifacts directory of an earlier render — its
  `score.abc` must be byte-identical to the base score, and its tags are read
  from its `request.json`), or neither, which is back to the request's own style
  and its base take.
- `"base_take": "dir"` uses an earlier render as the base instead of rendering
  it, and supplies the score when the request has no `"abc"`. Without it the
  engine renders the base take first, as `take_0`.
- **Two takes of one score do not run at the same pace** — one leads the other by
  up to a couple of seconds, and the lead drifts over the song — so the incoming
  take is read at its own clock. `"offset"` is how many frames it runs ahead at
  the cut; the default `"auto"` measures it from the tokens (at the right lag two
  takes of one score share 2–3 % *identical* tokens over a 30 s window and next
  to none at every other lag). When no lag stands out the measurement is not
  used: the leg is handed over at **offset 0** with a warning, and
  `handover.json` records `confident: false` and `measured` — the lag that was
  not believed. A lag measured out of noise skips real song; 0 does not. An
  offset you give as an integer is never second-guessed.
- `handover.json` also records, per entry, the label and bar it resolved to (or
  the `at` as you wrote it), the cut
  frame, which take took over, the intrusion and how many frames of the final
  song that leg contributed. An entry whose label the score never writes, or
  whose cut is past the end of the song, is reported there rather than being an
  error.
- The model is loaded once and every take and leg decodes through it, but each
  one is its own generation: a take is bit-identical to rendering that request
  with `yue2 ar` by hand. Expect a take to cost a full song's sampling time and a
  leg rather less (it starts from a forced history and stops after the next cut).
- `guidance`, `sections`, `semantic_keep`, `abc_template`, `cot: "off"` and a
  `cfg_scale` other than 1 are all errors beside it, and so is a batch of more
  than one song (`yue2 batch --jobs` / `yue2 ar --requests`) — render a handover
  on its own with `yue2 song` or `yue2 ar`.
- Everything the request names is read and everything that can be decided by
  arithmetic is decided **before the first take is rendered**: a take that is not
  there, is not of this score or does not reach a cut, a cut with less than the
  intrusion before it, a `--max-semantic` that would leave a leg nothing to
  sample. A leg that cannot be played is an error, never a silently short song;
  the one thing that is reported instead is a cut past the end of the song.

A worked request is in [docs/examples/handover.json](docs/examples/handover.json);
which styles to hand over to, and in what order, is
[docs/COOKBOOK_STYLE_CHANGE.md](docs/COOKBOOK_STYLE_CHANGE.md).

Transposing a score, moving the singer's register, stripping the chords, resting
out or re-writing the accompaniment, reading a seed's score before rendering it:
[docs/SCORE_RECIPES.md](docs/SCORE_RECIPES.md), with `scripts/abc_transpose.lua`.

Several songs at once: [`yue2 batch`](#render-several-songs-yue2-batch). Running
the stages separately: [`yue2-ar`](#generate-the-symbolic-plan--semantic-tokens-yue2-ar),
[`yue2-nar`](#flow-match-the-semantic-tokens-into-a-latent-yue2-nar),
[`yue2-vae`](#decode).

## Render a whole song (`yue2 song`)

```bash
build/yue2 song --request song.json --out song.flac --artifacts out/song
```

One process: AR on libllama → NAR in raw ggml → VAE. `--seed N` overrides the
request's seed for both the AR sampling and the noise; `--noise FILE` replaces
the generated noise; `--gpu 0|1` picks the Vulkan device and with it the NAR's
flags (AMD `--flash-attn`, Intel one untiled query chunk — by device *name*, and
falling back to the default tiling on songs whose score buffer would not fit).
`--steps N` is the NAR's ODE step count: the default is 16, the reference's
`ode_steps` is 32, and the NAR's time scales with it.
`--nar-f32` trades the fp16-staged matmuls for the exact ones; because
ggml-vulkan reads that switch once per device init, it applies to the AR as
well, whose logits then shift — so `--nar-f32` yields a *different song*, not the
same song rendered more precisely. The three GGUFs
default to `yue2-ar-q8_0.gguf`, `yue2-nar-f16.gguf`, `yue2-vae-f32.gguf` next to
the executable, then one directory up. `--artifacts` writes the same file set the
reference pipeline did (`plan.json`, `prefix.npy`, `semantic.npy`, `nar_noise.npy`,
`latent.npy`, `config.json`, `result.json`, …); without it a temporary directory
is used and removed.

**Every stage runs in one process, at one Vulkan precision.** ggml-vulkan fixes
matmul operand staging at device init (`GGML_VK_DISABLE_F16`/`_COOPMAT`, read
once), so the VAE decodes at whatever precision the NAR is using — fp16-staged
by default. That decode is 58.5 dB from the exact-F32 one (~40 dB at the worst
burst) and a listening test could not separate the two, so the exact path is a
numeric reference, not a render default. To get it, run the stage on its own
against the latent the render left behind:

```bash
build/yue2 vae -m yue2-vae-f32.gguf -i DIR/latent.npy -o exact.flac --device vulkan --gpu 0
```

`song` and `batch` refuse `--vk-f16-matmul` (and the matching `request.json`
key) rather than silently downgrading — the error names that command. `--nar-f32` is the one switch that does move the whole process,
VAE included, onto the exact pipelines — and the only way `song` / `batch`
will run the float32-only YuE2-VAE-RS x3 decoder (see Decode).

The two precisions cost about the same: a 191 s song decodes on the Intel Arc
B70 in 4.1 s exact vs 3.3 s fp16-staged (65 dB apart). Details, the per-stage
goldens and the Q8_0/F16 prefix measurement are in
[src/STATUS_SINGLE.md](src/STATUS_SINGLE.md).

**Tags in the FLAC.** A `.flac` from `song` or `batch` carries Vorbis comments
(FLAC's native tags; players and `metaflac` read them). What goes in is what the
request names, plus the words that are sung:

```json
"tags": { "TITLE": "My Song", "ARTIST": "Someone", "GENRE": "lullaby" }
```

- `tags` is free-form `NAME: "text"` (names printable ASCII without `=`, text
  UTF-8); a bad block is a request error before anything renders.
- Written without being asked: `LYRICS` (the request's lyrics, unless `tags` has
  its own), `ENCODER=yue2.cpp`, and `YUE2_ID` — the first 16 hex digits of the
  SHA-256 of `semantic.npy`, which finds the artifacts directory a file came from
  without saying anything about it.
- Only in a song put together from parts (`writers`, `handover`, `semantic_keep`), one tag per phase:
  `YUE2_SCORE`, who wrote the score, and `YUE2_SEMANTIC`, who performed it (the semantic tokens), and when.
  The sound itself is always rendered by YuE2's NAR and VAE. ACE Music wrote the intro, YuE2 plays and sings everything:
  `YUE2_SCORE=ACE Music; YuE2 (from verse 1)`, `YUE2_SEMANTIC=0:00.00-4:18.20 YuE2`. With the instruments' line by ACE as well:
  `YuE2 with 21 blocks of instruments by ACE Music (from verse 1)`.
- Never written: the style, the seed (it repeats a song only on the same card,
  build and batch shape — `semantic.npy` is the durable record), `id`, paths.
- `--no-tags` writes none: the file as earlier versions made it. The standalone
  `yue2 vae` has no request and writes none.

**Opus output.** `song`, `batch` and `vae` pick the format from the output name,
so `--out X.opus` writes an Ogg Opus file instead of FLAC (and `X.wav` a float
WAV, as before). `--opus-bitrate KBPS` sets the rate, 16 to 510, default 160; the
tags above are written as Vorbis comments there too, and with `--no-tags`
libopusenc still puts its own vendor string in the file. Opus is lossy, so it is
for the copy you listen to or upload, never for the exact and regression paths —
those stay FLAC. Nothing is lost by choosing it late either: keep the render's
`--artifacts` directory and `yue2 vae -m yue2-vae-f32.gguf -i DIR/latent.npy -o
X.flac` decodes the lossless file again whenever you want it.

Opus support is optional at build time: it needs libopusenc (pkg-config
`libopusenc`), CMake reports which way it went (`yue2: Opus output ...`), and a
build without it — or one configured with `-DYUE2_OPUS=OFF` — refuses an `.opus`
output name while it parses its arguments, before any model loads.

`yue2 noise --seed N --frames T -o noise.npy` exposes the NAR's noise generator
(`std::mt19937_64` + Box–Muller, no `<random>` distribution, so one seed gives
the same bytes everywhere); torch seed compatibility is explicitly not a goal.

## Render several songs (`yue2 batch`)

```bash
build/yue2 batch --jobs jobs.json --parallel 4 --gpu 0 --summary results.json
```

```json
[
  { "request": "a/request.json", "out": "a.flac", "artifacts": "out/a", "seed": 831001 },
  { "request": "b/request.json", "out": "b.flac" },
  { "request": "c/request.json", "out": "c.flac", "noise": "c/noise.npy" }
]
```

`request` and `out` are required; `artifacts`, `seed` and `noise` are optional
and mean what the `yue2 song` flags of those names mean. **Paths are relative to
the working directory, not to the JSON file.** Two jobs may not share an `out` or
an `artifacts` path. Everything else — the GGUFs, `--device`/`--gpu`, `--steps`,
`--nar-f32`, the sampling limits — is per batch.

Only the AR stage is batched, and that is where the time is: it decodes one token
per `llama_decode` per song, which leaves the card mostly idle, so up to
`--parallel` songs share each step. The NAR and the VAE are already
compute-bound, so they run per song, in file order, after the whole AR is done
and its context is freed — peak VRAM is `max(AR batch, one NAR)`, not the sum.

`--parallel` costs KV cache: **112 KiB per token per sequence** (28 layers × 8 kv
heads × 128 × K+V × 2 B), about 1.5 GiB per slot at a full-length song's ~13.8k
context, printed before anything is allocated. 4 is the default because that is
roughly where the AR batch stops being cheaper than the NAR peak. Jobs are taken
in file order and a slot is refilled as soon as its song finishes, so
`--parallel` is a ceiling on concurrent songs, not a wave size.

`--summary FILE` writes one JSON array of `{out, status, error, audio_seconds,
e2e_seconds}` so a driver can read the outcome without parsing the log; per-job
log lines are prefixed `[k/N name]`. While the AR loop runs it prints one
unprefixed `ar: 84 s, 3 active (1 abc, 2 semantic), 12345 tokens, 486 tok/s`
line every 10 s — batch-level, never per step, and absent entirely from a batch
that finishes inside the first 10 s. stdout is line-buffered, so a driver reading
a pipe sees all of this as it happens. `--continue-on-error` turns a bad request or
a failed VAE into a recorded failure and a non-zero exit instead of stopping the
batch; anything else (including a NAR failure) is still fatal.

**Stuck scores.** Now and then the model's score never ends: it writes bars of rest, or
the same few bars, until `--max-abc` cuts it off, and the audio made from it is not worth
the time. `--stop-runaway` (`song`, `batch`, `ar`; off by default) stops such a score when

- its Vocal voice has gone 50 bars in a row without a note (not checked when the lyrics
  hold nothing but `[section]` labels, i.e. the song is meant to be instrumental), or
- it has used 95 % of `--max-abc` (default 4096) without ending.

The song gets no semantic tokens and no audio; its `score.abc`, `abc_tokens.npy` and
requests stay in the artifacts directory (without one, the score goes to
`OUT.runaway.abc`), and the rest of a batch goes on. `result.json` and the `--summary`
entry say `"status": "runaway_score"`, with the trigger and the bar and token counts, and
the exit code is 1, as for any song that did not render. The same seed gets stuck again:
use another one, or a higher `score_temperature`. To render it anyway, leave the flag out,
or give the kept score back as the request's `"abc"`. A long instrumental stretch at
the end of a finished song can trip the first rule. It is not applied to a `handover`.

`yue2 ar -m AR.gguf --requests jobs.json` is the same list for the AR stage
alone, for a caller that runs the NAR and VAE elsewhere; there `out` is ignored
and `artifacts` is required.

**Two GPUs.** `yue2 batch --ar-only` stops at the tokens and prints
`ready:   <frames> frames <artifacts dir>` as each song gets there; `yue2 render`
turns such directories into audio, on any `--gpu`, one JSON line each on stdin:

```bash
build/yue2 batch --jobs jobs.json --ar-only --gpu 0
echo '{"artifacts": "out/a", "out": "a.flac"}' | build/yue2 render --gpu 1
```

It is a worker: keep one per card and feed it songs while the AR is still busy with the
rest. It prints `rendered: <seconds> <artifacts dir>` after each. On one card the result
is bit-identical to a plain `batch`. [SPEC_RENDER.md](SPEC_RENDER.md)

**Reproducibility.** A `seed` *selects* a song; it is not a promise to re-create
one. A batched step runs the matmuls with N rows instead of one, and ggml-vulkan
picks different kernels and reduction orders for different shapes, so
per-sequence logits differ from single-stream logits in the low bits — and
sampled decoding turns that into a different, equally valid song as soon as the
top-p cut or the uniform draw lands inside the noise. Exact re-creation is the
job of the artifacts instead: `semantic.npy` and `latent.npy` from
`--artifacts DIR` re-render bit-identically through `yue2 nar` and `yue2 vae` on
the same card, with no seed involved. The same seed with the same card, build,
`--parallel` and batch shape will in practice repeat a song — treat that as a
convenience, not a contract. A guided song (`cfg_scale`, `guidance`) decodes
batches of two or three rows for as long as a branch is live, so the same rule
applies to it: a seed repeats it only together with the same guidance block. The
steps before the first entry are single-row and match the unguided song exactly.

## Speculative decoding (optional)

```bash
build/yue2 song --request song.json --out song.flac --gpu 1 \
	--draft YuE2-3B-EAGLE3-draft-Q8_0.gguf --draft-k 2
```

`--draft HEAD.gguf` speeds up the semantic phase with an EAGLE-3 draft head: a
one-layer model proposes `--draft-k` codec tokens (default 2) and one
multi-row AR decode verifies them. The head is
[`engival/YuE2-3B-EAGLE3-draft-GGUF`](https://huggingface.co/engival/YuE2-3B-EAGLE3-draft-GGUF)
(`YuE2-3B-EAGLE3-draft-Q8_0.gguf`, 154 MB, CC BY-NC 4.0 as a derivative of the
YuE2 weights). It was trained against yue2.cpp's own Q8_0 AR GGUF — what
`yue2 convert` makes by default; other AR quants are untested.

- **Exact** (`--draft-lambda 1`, the default) is rejection sampling: the tokens
  are distributed exactly as without a draft, so only the speed changes. The
  same seed gives a different (equally valid) song than without `--draft`,
  because the draws are spent differently; it is repeatable for a given seed,
  head, K and λ.
- **Lossy** (`--draft-lambda λ > 1`) accepts drafted tokens more readily inside
  the sampler's support: faster, and the song then follows the head's taste
  somewhat. λ 3 could not be told apart from exact by ear in our tests.

Measured, Q8_0 head, K 2: the semantic phase runs 1.15× faster on an Intel Arc
B70 and 1.11× on a 7900 XTX in exact mode, up to 1.36× at λ 3. The abc phase
and the NAR are not drafted, so a whole song gets about 5–10 % faster
(SPEC_DRAFT.md, src/STATUS_DRAFT.md); one 6.1k-token song on the Arc went
from 122.8 to 143.4 semantic tok/s (1.17×), 121 → 115 s end to end
(src/STATUS_EAGLE3_MERGE.md). K above 2 loses on both cards.

Scope: unguided songs only — `--draft` refuses guided requests (`guidance`,
`cfg_scale` ≠ 1, `cfg_score`, `sections` with an `against`; `"cot": "off"` needs
`"cfg_scale": 1`), `semantic_keep`, `handover`, `--greedy` and `--parallel > 1`. `yue2 ar` and
`yue2 batch` take the same flags (`batch` at `--parallel 1`); `--draft-trace`
writes per-round acceptance to `draft_trace.npy`, and `result.json` carries the
acceptance per depth.

The head runs on llama.cpp's experimental EAGLE-3 API (`src/llama-ext.h`, not
the public `llama.h`). Configure with `-DYUE2_EAGLE3=OFF` to build without it,
e.g. after a llama.cpp bump that breaks that API: the `--draft*` flags still
parse, and `--draft` exits with `built without EAGLE-3 support`.

## Lyric and score cursors

Two attention heads of the AR point at what it is doing: layer 14, head 10 at the
lyric word being sung (about 0.2 s ahead of the voice), layer 10, head 3 at the
note of the score being played (about 0.25 s ahead of the sound). Every song with
an artifacts directory gets both, per frame:

- `cursor_trace.npy`: float32, one row per frame of `semantic.npy`, 25 a second:

  | column | |
  |---|---|
  | 0 `word`, 1 `line` | the word most attended to, and its line |
  | 2 `lyric_mass` | the head's attention on the lyrics: about 0.5-1 while a word is sung, 0.05-0.2 in a rest, where `word` is only where the head is parked |
  | 3 `lyric_peak`, 4 `lyric_token` | the strongest lyric token's weight and index |
  | 5 `note` | the note or rest of the score |
  | 6 `score_mass`, 7 `score_peak`, 8 `score_token` | the same three for the score |

  A head can also rest on what lies between words or notes (a comma, a line end, a
  `[Section]` tag, a bar line, a chord): that counts as the next word or note. An
  index is −1 when there is none: past the last one, in lyrics without words, in a
  song without a score.
- `cursor_map.json`: what the indices count. `words` is `[text, line]`, `lines` the
  lines' text, `notes` `[text, voice, byte offset in score.abc]`, and
  `score_token_byte` the byte offset of every score token.

Which word and note is at 1:00:

```python
import json, numpy as np
t, m = np.load("cursor_trace.npy"), json.load(open("cursor_map.json"))
r = t[60 * m["frame_rate"]].astype(int)
print(m["words"][r[0]] if r[0] >= 0 else None, m["notes"][r[5]] if r[5] >= 0 else None)
```

`score_map.json` says which word of the lyrics each sung note of the score is for. It is read off the
score, not the singing: while the score is written, layer 12, head 13 looks at the lyric
token that comes next. So it is there for any score, YuE2's own, one given as `abc` or one
ACE Music wrote, and it does not depend on how the song was sung. There is none for a song
without a score or without words, nor where there is no trace.

- `notes`: `[note, word, line, confidence]` for each note of the Vocal voice, numbered as in
  `cursor_map.json`. Rests are left out and tied notes count as one, the first. A word held
  over several notes is on all of them. A word on no note was most likely left out of the score,
  as often happens to an (echo). Notes with nothing written for them (an "ooh", a refrain sung once
  more) get a word too, with a low confidence.
- `sections`: every `[Tag]` line of the lyrics. YuE2's own `% labels` in a score follow the
  music and often sit elsewhere than the lyrics' tags; this goes by the words. A tag right above
  another (`[Verse]`, `[Male]`) has the same place.

  | key | |
  |---|---|
  | `tag`, `nth` | the tag as written, and which one with that tag it is, from 1 |
  | `line` | its first line of words, `null` if it has none: such a section cannot be placed |
  | `note` | the note it begins on, `null` if no note is on its words |
  | `confidence` | that this note is the section's; below 0.5, do not rely on the place |
  | `score_line` | the block of `score.abc` that note is in: its `V: Vocal` line, from 1. A `% label` for the section goes above that line |
  | `bar`, `bars` | the note's bar in the block, from 0, and how many the block has. A note in the last bar is often a pickup: the section's first full bar is then the next block's. In a bar between, a label above the block comes that many bars early |
  | `label` | the `% label` the score has in force there |

How good it is: of the notes on which a speech aligner clearly heard a word begin, in songs
that played no part in the tuning, 94 % have the right word and 98 % the right line.
A confidence of 0.95 and up is right 98 % of the time, below 0.5 about half. To have the
map before any audio is made, stop after the score: `yue2 ar … --max-semantic 1`.

The trace is made after the song's tokens are finished, by one pass of them through
the first 15 layers, so it changes nothing in that song and works with guidance,
`--draft` and `semantic_keep`. It takes about 2 s for a 5:41 song on an Arc B70;
`--no-cursor-trace` turns it off. (In a batch on some cards, a 7900 XTX for one, a
song's rounding depends on what its slot held before, so the next song in that slot
may come out different with the trace off, as it does when the jobs are reordered.)
It reads the song under the request's own `style`: where `guidance` or `sections`
wrote a part under other tags, the attention masses there are close, not exact. A `handover` song, which is joined from several takes, gets none;
the takes it renders do, in their own directories.

Songs made without these files (by an older version, or with `--no-cursor-trace`) can get them later
from their artifacts directory. Nothing is generated:

```bash
build/yue2 trace -m yue2-ar-q8_0.gguf --artifacts out/a --artifacts out/b
```

It needs `prefix.npy`, `semantic.npy`, `request.json` and, unless `cot` was `off`, `score.abc`, and
writes the three files beside them (again, if they are there); no other file is touched. The lyrics and the
score must still be the ones the song was sung from: if one was edited afterwards the
directory is refused, because the indices and byte offsets would point at the wrong places. A
`handover` song is refused too, and one that has no codes. Each directory gives one JSON line on stdout when it is done,
`{"artifacts": "out/a", "status": "ok", "frames": …, "words": …, "notes": …, "mapped_notes": …, "seconds": …}`, or
`{"artifacts": "out/b", "status": "error", "error": "why"}`; a failed one does not stop the
others, and the exit code is then 1. Everything else goes to stderr. When the model itself cannot be loaded there are no
lines for the directories that were waiting for it, only the message on stderr.

`--live-cursor` (`song`, `batch`, `ar`; not with `--draft`) shows the word while the
song is being written: one status line on a terminal's stderr with the lyric line,
the word highlighted and the song time. Between lines it is dimmed, with the word
the head is parked on underlined. `--live-cursor=plain` prints a line per word
change instead, for logs. It shows the first song of a batch that is in its
semantic phase. This one does read the head at every step: 6-7 % fewer semantic
tokens a second on an Arc B70, and on some cards (a 7900 XTX) another take from the
same seed.

Words are runs of letters, digits and apostrophes, in any script, with at least one
letter: `1999` is not a word, and a line of only digits is not a line. Text written
without spaces is one word per run.

## Decode

```bash
build/yue2-vae -m yue2-vae-f32.gguf -i latent.npy -o song.wav --device vulkan --gpu 0
```

(or `build/yue2 vae …` — same flags.) Every stage runs on Vulkan device `--gpu N`
(default 0) and never falls back to the CPU: `--cpu` (= `--device cpu`) is the
only way onto it, and a missing Vulkan device is an error. An `-o` ending in `.flac` is written as
24-bit FLAC through libFLAC instead of float WAV; its integer samples are
identical to what `soundfile`'s `PCM_24` wrote for the reference pipeline. One
ending in `.opus` goes through libopusenc at `--opus-bitrate KBPS` (default 160),
when the build has it.

`latent.npy` is the `[T, 64]` float32 array the reference pipeline writes with
`--artifacts` (also accepts `[1, 64, T]`). Output is 48 kHz stereo float WAV,
`1920·T − 64` samples (`1920·T` with the x3 decoder below). `--npy out.npy` dumps the unclamped `[2, samples]` array
for numeric comparison; `--device cpu` is bit-exact with the torch reference
(tiling included), Vulkan is within ~65–70 dB (see `src/STATUS.md`).

Measured, 164 s song: Vulkan 7900 XTX 7.5 s, Intel Arc B70 15 s, CPU (i9-11900K)
157 s. torch + MIOpen on the same AMD card: ~194 s.

**Ruach Studio's YuE2-VAE-RS x3 decoder.** The same command reads the
`YuE2-VAE-RS-x3` GGUFs (`goldhub/YuE2-VAE-RS-x3`, e.g.
`YuE2-VAE-RS-x3_v3.2-F32.gguf`, CC BY-NC 4.0, **non-commercial**), a 200.8 M-param
decoder for the same latent space, trained from m-a-p's Standard one; it is
recognized by its `yue2-vae.*` GGUF keys. It is float32 only (`--im2col f16` and `--vk-f16-matmul` are refused),
takes `halo_frames = 60` from the file (a smaller `--halo-frames` is raised
with a printed notice; `--core-frames` can stay 256), and outputs `1920·T`
samples, not `1920·T − 64`. On Vulkan exact F32 it matches a torch CPU decode
to 117 dB (CPU 123 dB), and a 155 s song decodes in ~5 s on the 7900 XTX. In
`song` / `batch` the in-process VAE runs at the NAR's precision, so those
commands refuse x3 without `--nar-f32`; to keep the NAR fast, render as usual
and decode the saved latent with `yue2 vae`. Layout and numbers:
[src/STATUS_X3.md](src/STATUS_X3.md), SPEC.md §7.

## Generate the symbolic plan + semantic tokens (`yue2-ar`)

```bash
build/yue2 convert --only ar --out .    # yue2-ar-q8_0.gguf (--ar-type f16 for the F16 one)
build/yue2-ar -m yue2-ar-q8_0.gguf --request song.json --artifacts out/song --device vulkan --gpu 0
```

`--src-3b DIR` reads a snapshot outside the huggingface_hub cache. The reference
path is `convert/convert_ar.py` then `llama-quantize … Q8_0` (same bytes).
`llama-quantize` (and `llama-tokenize`, used by
`convert/check_tokenizer.py`) are **not** built by this repo's own CMake —
`CMakeLists.txt` sets `LLAMA_BUILD_TOOLS OFF` on purpose, to keep `yue2-ar`
and `yue2-vae` small single-binary builds instead of pulling in `common` and
`cpp-httplib`. Get them from a separate, ordinary llama.cpp build instead:

```bash
git clone https://github.com/ggml-org/llama.cpp /path/to/llama.cpp
cmake -B /path/to/llama.cpp/build -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF
cmake --build /path/to/llama.cpp/build -j --target llama-quantize llama-tokenize
```

(any llama.cpp build with `LLAMA_BUILD_TOOLS=ON` — including this project's
own `llama.cpp/` submodule built standalone that way, or a prebuilt release
tarball — works; the quantize/tokenize formats are stable across versions.)

`song.json` is the reference pipeline's request format (`style`, `lyrics`,
optional `cot`, `seed`). The artifacts dir gets `score.abc`, `abc_tokens.npy`,
`prefix.npy`, `plan.json`, `plan_manifest.json`, `semantic.npy` in the exact
layout the Python pipeline's `SymbolicPlan.load()` verifies, so the reference
NAR can resume from them, plus the cursor files ("Lyric and score cursors"). Q8_0 on the 7900 XTX: ~200 tokens/s in both phases
(torch ROCm: 42 / 33). The first Vulkan run of the 3B spends ~16 min compiling
RADV pipelines; later runs start in under a second.

## Let ACE Music write the score (`yue2 ace-score`)

[ACE Music v1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash), a model by
[ACE Music](https://acemusic.ai), writes its scores in the same ABC dialect as YuE2.
`ace-score` runs its language model on a request and leaves the score for YuE2 to sing:

```bash
hf download Serveurperso/ACE-Music-V1-Flash-GGUF ACE-Music-V1-Flash-lm-BF16.gguf   # 3.9 GB
build/yue2 ace-score -m .../ACE-Music-V1-Flash-lm-BF16.gguf --request song.json --artifacts out/song-ace
```

The weights are under the
[ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
Without `-m` the file is looked for beside the binary. The directory gets:

| file | |
|---|---|
| `score.abc` | the score. To render it, name it in a request: `"abc_file": "out/song-ace/score.abc"` |
| `ace_plan.yaml` | the plan ACE read (caption, key, tempo, length). Given back as `plan` with the same request and seed, it gives the same score |
| `ace_plan_followed.yaml` | that plan with the key, metre and tempo the score states instead; the command names the changes. Another plan, so it gives another score |
| `ace_score.json` | settings, adapters, token counts, times |

ACE reads the request's `style`, `lyrics`, `seed`, `score_key` and `score_tempo`. The last
two go into its plan and are not forced as they are for YuE2: ACE may write another key
or tempo, and the command warns when it did. An
`"ace"` object says what it should get instead; every key is optional and an unknown
one is an error:

```json
{ "style": "…", "lyrics": "…", "ace": { "lyrics": "[Chorus - Full Orchestra]\n…", "language": "en", "rewrite_caption": false } }
```

| key | |
|---|---|
| `caption`, `lyrics`, `seed` | in place of `style`, `lyrics`, `seed`. ACE's lyrics may carry arrangement notes in the section tags, YuE2's may not |
| `rewrite_caption` | `true` (default): the plan describes the song in ACE's words; `false`: it carries the caption as written |
| `language` | code of the vocals' language (`"en"`); without it the plan chooses |
| `plan` | a ready plan, as `ace_plan.yaml` has it. It needs a `duration`, and must agree with `score_key`, `score_tempo` and `language` where they are given |
| `score_sampling` | `temperature` (0.7), `top_k` (30), `top_p` (0.9) of the score |

**A LoRA for ACE's model: `--ace-lora LORA.safetensors[:S]`**, repeatable, on `ace-score`, `ar`, `song` and `batch`. It is merged into the
weights when the model loads, at strength `S` (default 1, times the file's own `alpha / rank`), which takes about 10 s for a rank-64
adapter: once per song in a `batch`, since ACE's model goes when its part is written. The keys must be `{layer}/{module}/{proj}/A` and `/B`, as in
[HoppouAI's](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA), and the model the BF16 GGUF. An adapter may want a trigger word at the start of the
caption: give it in `ace.caption`, where YuE2 does not see it. An adapter that does not fit the
model ends the run before anything loads. `ace_score.json`, or the `ace` part of `writers.json`, records the adapter; `ace_plan.yaml` gives the same score only with
the same one. One that was trained on long captions may write a score without a sung note for a list of tags: describe the song in sentences, or lower `S`.
Step by step with HoppouAI's, download and licence included: [docs/COOKBOOK_ACE_LORA.md](docs/COOKBOOK_ACE_LORA.md).
Adapters have licences of their own (NOTICE.md); none are distributed here.

To keep an adapter, or for a long batch, merge it once and name the new file with `-m` or `--ace`. The new file does not say what is in it, so name it well:

```bash
python3 convert/merge_ace_lora.py ACE-Music-V1-Flash-lm-BF16.gguf LORA.safetensors:0.8 ACE-merged.gguf
```

Caption and lyrics together may hold 4074 characters. `abc`, `abc_template`,
`handover` and a `cot` other than `full` are refused; options that only steer YuE2 (`cfg_score`,
`sections`, …) are named in a warning and not used. The other commands use the `ace` object
only for a request with `writers`. `-DYUE2_ACE=OFF` builds without the model code.

### Write the score in turns (`writers`)

`yue2 song`, `yue2 ar` and `yue2 batch --parallel 1` can have both models write one score. YuE2
then sings it as if it were its own:

```json
{ "style": "…", "lyrics": "…", "writers": [ { "section": "bridge", "score": "ace" }, { "section": "*", "score": "yue2" } ] }
```

```bash
build/yue2 song --request song.json --out song.flac --ace .../ACE-Music-V1-Flash-lm-BF16.gguf
```

- An entry says who writes (`"score"`: `"yue2"` or `"ace"`) from a section on, until the next
  entry. `section` and `nth` (default 1) name a `% bridge` line of the score as in `sections`;
  `"*"` is whatever section comes after the entry before; when a later entry's section comes first, it is
  passed over without a warning. A first entry without `section`
  holds from the start, header included; without one YuE2 opens the score.
- The model that is writing decides which section comes next and when. The request only decides
  who writes it. An entry whose section never comes is a warning, and `"reached": false` in `writers.json`:
  a `[Bridge]` in the lyrics is often no `% bridge` in the score (for the codes it is then looked up by its words, see "Cast the sections by name"). Look at a score's
  `% …` lines first, or name several sections.
- `score_key` and `score_tempo` are forced whoever opens. When YuE2 opens, ACE's plan is written at its first
  turn and gets the key, tempo and metre of the score so far; a `plan` of yours that has
  others is a warning.
- `score_temperature`, `--greedy` and `--stop-runaway` are for YuE2's lines only. `--max-abc` limits the whole
  score, counted in YuE2's tokens.
- ACE holds at most 8192 tokens of its own of a score, YuE2's lines included. When they run out, or `--max-abc` does,
  its part ends at the last line where both voices have equally many bars. In the first case YuE2 writes on,
  with a warning; so it does when ACE's turn comes and there is no room for one.
- The artifacts get `writers.json` (which lines are whose; also in `plan.json` and `result.json`) and
  `ace_plan.yaml`. `request.json` does not carry the block.
- ACE's model is loaded at its first turn, beside YuE2's, and freed after its last one: when the score is written, or
  later if it plays too ("Play the song in turns"). It needs its file's size and 1 GiB more, also for the score alone, as it has
  to read what YuE2 wrote (`yue2 ace-score`: 0.44 GiB): 4.7 GiB free for the BF16 GGUF, on top of the 3.7 GiB that YuE2's Q8_0 AR takes.
  With less the request is refused, before anything loads if that can be told by then.
- An error in ACE's turn ends that song only, with `--continue-on-error`. A damaged GGUF ends the program from
  within ACE's loader.

Not with `abc` (nor `semantic_keep`, which needs it; but see "Cast the sections by name" for all three), an `abc_template` that does not end in `%%yue2-continue`, `cfg_score`, `handover`, `cot` other than
`full`, `--draft` or several songs side by side.

### Play the song in turns (`"semantic"` in `writers`)

Both models write the same audio codes, so either can perform a section too. Try the score alone first (above):
in our listening YuE2 performs a score of ACE's better than ACE does, and most of what ACE adds is in the score.
This is for a section whose playing you want from ACE as well, here the intro.

```json
{ "style": "…", "lyrics": "…", "writers": [ { "score": "ace", "semantic": "ace" }, { "section": "verse", "score": "yue2", "semantic": "yue2" } ] }
```

- `"semantic"` is `"yue2"` or `"ace"`. An entry without it, or with `score` alone, gives the codes to YuE2. An
  entry may have `semantic` alone.
- **Where the codes change hands.** Players run ahead of the score's bar count, by one to ten seconds, so the
  change is not made there. Whoever plays goes on past the section's bar until the lyric and score cursor
  hears its first note; the codes are cut `"lead_frames"` (default 12 of 25 a second, 0 to 250) before that
  note, and the other model plays from there. When the cursor doesn't find the section within 30 s, or can't be
  used, the change is made 35 frames before the bar, with a warning.
- `"frame": N` in an entry makes the change exactly there. It moves the codes only; the score still turns at the section.
- `writers.json` lists under `codes` who played which frames, and for every change the section's bar by
  the score (`clock_frame`), the place the cursor heard it on the way (`heard_frame`) and in the finished song
  (`cursor_frame`), and what decided (`placed_by`). A `frame` more than 2 s from the latter is a warning.
  A seam that sounds wrong: listen, then set `frame` or `lead_frames`.
- With every section ACE's the codes are those of ACE Music's own program. YuE2's codes up to the first change are those it writes
  alone.
- A label at the very end of the score, with no bar behind it, gets no codes; `writers.json` has a note.
- No model ends the song before the last change. When YuE2 wants to, it plays on, with a warning, and
  `wanted_end_frame` in `writers.json` says from where.
- When ACE has no room for the score or for more codes, YuE2 plays on, with a warning.
- `sections` go on applying to YuE2's frames. Together with a section guided against another (`against`)
  the bar count places the change.

Not with `guidance` or `cfg_scale` other than 1.

### Cast the sections by name

The list names single places, but nobody knows a song's sections before its score is written: YuE2 repeats verses and
adds interludes. `writers` can also be an object that says for each phase who has the sections of a name:

```json
{ "style": "…", "lyrics": "…", "writers": {
  "score":    { "intro": "ace", "*": "yue2" },
  "semantic": { "intro": "yue2", "verse": "ace", "chorus": "yue2", "bridge": "yue2", "*": "yue2" }
} }
```

ACE opens the score and YuE2 writes the rest; YuE2 plays the opening, ACE every verse, YuE2 every chorus.

- A key is a label as the score writes it (`% verse`) and means every section of that name. `"verse 2"` is the second one
  only and goes before `"verse"`. `"*"` is every section no other key names, YuE2's unless you say so (in the list it is the
  next section). The order of the keys means nothing. A phase you leave out is YuE2's.
- Whoever has `intro` (else `*`) begins the score, header included, whatever its first section turns out to be. The
  first codes are the first section's.
- In `score` a value can be `{ "vocal": "yue2", "ins": "ace" }`: YuE2 writes the melody that is sung, and the chords, and after every few
  bars ACE writes the instruments' line for them. With `"intro": "ace"` the opening, chords and all, is ACE's:
  `"score": { "intro": "ace", "*": { "vocal": "yue2", "ins": "ace" } }`. A score has notes for the instruments only where nobody sings, so this
  decides on the answers between the lines, the interludes and the ending; what is played under the singing YuE2 makes up as ever. It
  works in a cast only, not in the list.
- `ins_blocks` in `writers.json` tells what came of that: the blocks ACE wrote, how many of them have notes (often few: the rest are rests), and
  how many had to be cut or filled up to the bars of the melody. In `turns` ACE's blocks lie inside YuE2's lines, and are counted there. If ACE
  runs out of room, YuE2 writes both from `yue2_from_line` on.
- In `semantic` a value can be `{ "by": "ace", "lead_frames": 0 }`. It has no effect on the song's first section, nor on one whose
  neighbour before it has the same player: nothing changes hands there. For a `frame`, use the list.
- **Where the codes change hands** is measured as with the list, but each section is expected as far ahead of its bar as the one
  before it was. That is also the place, with a warning, when the cursor doesn't find it (the list: 35 frames before the bar).
- **A section the score has no label for.** Three songs of four with a `[Bridge]` have no `% bridge`. A name under `semantic` that no label
  has is looked for among the `[Tag]` lines of the lyrics, in any case, and its words in the score (`score_map.json`, "Lyric and score
  cursors"). It begins at the note for its first word, which can be in the middle of a line, and ends where the next section of the lyrics or the
  next label begins. If it begins with a pickup right before a label, that label is taken for its own. A lyric section that ends it goes to
  whoever has that tag's name, else `*`. The score stays as written. `writers.json` marks such a place
  `"found_by": "map"`, with its line, its bar there (from 0) and the map's `confidence`; below 0.5 it is not used, and a warning says so. It takes about
  half a second, only when a name needs it, and the cursor trace. `score` can't do this: the words' places are known when the score is written.
  A list's entries with `semantic` are looked up the same way, by `section` and `nth`, and a `"*"` behind one is what follows it.
- `writers.json` lists every section of the score under `entries`: who has it and, if `semantic` was cast, its bar by the score
  (`clock_frame`) and where it is heard (`cursor_frame`, once the cursor trace is made). `turns` and `codes` are as with the list. `cast` has your keys and how many sections each one met; one
  that met none is a warning.
- **What the changes cost.** On an RX 7900 XTX the codes of a song of 4:20 with ten changes took 63 s, against 32 s with YuE2 alone. ACE draws its
  codes at about half of YuE2's speed; at every change what was played past it is thrown away (two to four seconds of the song), and a
  model that comes back reads the song so far. An ACE turn of two seconds of music takes 2.6 s.

**The same score, another cast.** With the score given in `abc`, or written by an `abc_template`, `writers` casts the codes alone (list or object, no
`score` in it). Take the `score.abc` of a song you like and render it twice, here with the bridge the other way round:

```json
{ "style": "…", "lyrics": "…", "abc": "…", "writers": { "semantic": { "verse": "ace", "bridge": "ace" } } }
```

With the same seed, on the same card, each in a run of its own (not as two jobs of a batch), the two renders have the same codes
up to the first turn that only one of them has: compare `writer` and `first_frame` under `codes` in the two `writers.json`. Casts that
open with different players differ from the first frame on. From there on everything can differ, not that section alone. (Neither has the codes of the render the score came from.) ACE plays by a plan, which it writes anew for a given score; to keep an earlier render's, put its
`ace_plan.yaml` into `ace.plan`.

**Go on from an intro you like** (step by step: [docs/COOKBOOK_KEEP_INTRO.md](docs/COOKBOOK_KEEP_INTRO.md)). `semantic_keep` beside such a cast keeps the first frames of an earlier render, and whoever has the
section they end in sings on from there. YuE2 can't sing Hungarian, ACE can: here YuE2 has written the score, the intro is another render's,
and ACE sings all the rest.

```json
{ "style": "…", "lyrics": "…", "abc": "…", "semantic_keep": { "file": "earlier/semantic.npy", "frames": 474 },
  "writers": { "semantic": { "*": "ace" } }, "ace": { "language": "hu" } }
```

- The kept codes should be of the same opening bars as `abc` has. Whose codes they are doesn't matter. Cut a little before the first word.
- They count as the song's first frames: `codes` in `writers.json` begins behind them, and a change of hands is never put inside them.
- The score can be written on in the same request: instead of `abc`, `abc_template` with the opening bars of the kept intro and `%%yue2-continue` as its last
  line. YuE2 writes the rest, then ACE sings it. With `%%ace-continue` as the last line ACE writes the rest, and without `writers` YuE2 sings it. `seed` is the score's, `ace.seed` the singing's: keep one, change the other. To choose among
  scores first, make several with `yue2 ar --max-semantic 1` and give the best one's `score.abc` as `abc`.
- Not together with `sections`.

## Flow-match the semantic tokens into a latent (`yue2-nar`)

```bash
build/yue2 convert --only nar --out .   # yue2-nar-f16.gguf (reference: convert/convert_nar.py)
build/yue2-nar --ar yue2-ar-f16.gguf -m yue2-nar-f16.gguf \
    --artifacts out/song --noise noise.npy --steps 32 --device vulkan --gpu 0
```

Reads `prefix.npy` + `semantic.npy` from the `yue2-ar` artifacts dir and writes
`latent.npy`, exactly what `yue2-vae -i` takes. `--noise FILE` or `--seed N`
supplies the noise (with `--artifacts` and neither flag, the seed comes from
`request.json`).

On the **exact-F32** path use the F16 AR half, not Q8_0: its K/V feeds all 64
velocity evaluations unchanged and Q8_0 costs ~55 dB there. On the **fp16-staged**
fast path the staging error (~33 dB) already dominates and Q8_0 is free —
measured 33.44 dB vs F16's 32.71 on the full song — which is why `yue2 song`
loads one Q8_0 file for both stages.

Speed/accuracy flags (SNR is against the torch f32 CPU reference; the torch
ROCm bf16 artifact is itself 35 dB from it, so ~30 dB is inaudible here):

| flag | what it does |
|---|---|
| `--kv-f16` | F16 K/V cache. Halves it, and puts the attention matmuls on ggml-vulkan's f16 pipelines — the difference between 8 and 27 TFLOP/s on an Arc B70. |
| `--vk-f16-matmul` | Skips the `GGML_VK_DISABLE_F16`/`COOPMAT` guard, so Vulkan stages matmul operands as f16. Big speedup, ~33 dB instead of ~66. |
| `--query-chunk N` | Query tile for the materialized-score path. `8192` (one tile) is fastest and needs 2.8 GB of arena at `N = 4111`; `512`–`1024` trade ~10 % for a quarter of that. |
| `--flash-attn` | `ggml_flash_attn_ext` instead of materialized scores. Wins on both cards with `--vk-f16-matmul`; on the Arc without it (scalar FA kernel) it loses to `--query-chunk`. |
| `--weights f32` | Widen F16 weights at load. Needed only on `--device cpu`, where ggml's F16 `mul_mat` rounds the activations too. |

Measured on the 164 s `alley_swing_s1`, 32 steps: Arc B70 92 s with
`--kv-f16 --vk-f16-matmul --query-chunk 8192` (32.7 dB) or 252 s on the exact
F32 path (66.0 dB); 7900 XTX 52 s with `--flash-attn --vk-f16-matmul` (29.3 dB)
or 124 s exact. torch ROCm bf16 on the same AMD card: 46 s. Details in
`src/STATUS_NAR.md` and `src/STATUS_NAR_PERF.md`.

### Small cards and long songs (`--low-memory`)

`yue2 song`, `batch` and `render` look at the free VRAM before each song's NAR and take the
first of these that fits: everything loaded; one set of weights at a time (same sound, 3 s
slower); that and the song in pieces. They print the choice (`memory: ...`), and `config.json` has it as
`low_memory` and `piece_seconds`. A driver without `VK_EXT_memory_budget` reports the whole card as
free, and a program that takes memory after the check is not seen: then use `--low-memory`, which does
all of the below without looking. `--low-memory=off` keeps everything loaded. A song that was cut
sounds slightly different from the same seed uncut; `--piece 0` forbids cutting.

Writing the song needs about 3.6 GiB at any setting. Measured on a 7900 XTX with
the default GGUFs, process VRAM in GiB:

| | default | `--low-memory` |
|---|---|---|
| NAR, 3:38 song | 6.9, 25 s | 3.6, 28 s |
| NAR, 6:23 song | 8.7, 70 s | 3.9, 57 s |
| writing the song (AR, one slot) | 3.6 | 3.6 |
| VAE | 4.2 | 1.9 |

On an RX 580 8 GB (2017; no fp16, no cooperative matrix; Mesa 26.0, a desktop on the same card), the whole of
`yue2 song`:

| song | | time | NAR alone |
|---|---|---|---|
| 1:30 | everything loaded | 194 s | |
| 3:38 | everything loaded | 750 s | 627 s |
| 3:38 | `--low-memory`, 90 s pieces | 553 s | 428 s |

About 7.1 GiB is free there, so by default the 1:30 song stays loaded and the 3:38 one swaps its weights but
stays in one piece. NAR time grows faster than the song on such a card: ask for `--low-memory` or `--piece 90`
to get the shorter time.

`--low-memory` does three things:

- **One set of weights at a time.** The NAR stage needs the AR weights (2.1 GiB) only
  for its prefill, so they leave the card before the ODE. The latent is bit-identical.
- **Pieces of 90 s.** The NAR's cache and attention grow with the song. Each piece
  starts on the last 10 s of the piece before it, held fixed while the new part is
  made, and runs 2 s past what is kept of it. The words, the notes and the timing come
  from the semantic tokens and stay as they are; the fine detail of the sound differs
  from a one-piece render. `--piece SECONDS` sets the length (`0` = whole song); it also works
  without `--low-memory`, where it saves time on a slow card. `--overlap SECONDS` (default 10)
  is how much of the song so far each piece hears: more costs time, not memory. A song that fits in one
  piece is not cut.
- **Smaller VAE tiles**, 96 dB from the default decode.

`yue2 nar` takes `--low-memory` (off by default, `=auto` as above), `--piece`, `--overlap` (default 10) and `--lookahead`
(default 2), all in seconds; there `--low-memory` alone does not cut the song. With `batch`,
`--parallel` still decides the AR's memory: use `--parallel 1` on a small card.

### Trying a NAR LoRA (`--nar-lora`)

`yue2 song`, `yue2 batch` and `yue2-nar` take `--nar-lora LORA.safetensors[:S]`,
repeatable, and fold the adapter into the NAR weights while they are read — no
new GGUF, no graph change, no per-step cost:

```bash
build/yue2 song --request song.json --out song.opus --nar-lora LORA.safetensors:0.8
```

`S` is the strength (default 1.0). Per weight the merge is `W += S·(B @ A)`, and
for the `vae2llm` / `llm2vae` full replacements some adapters carry,
`W += S·(W_new − W_base)`. Both are deltas against the base, so several
`--nar-lora` flags stack in any order and `:0` is exactly the stock model. Each
tensor is widened to F32 once, takes every adapter's delta and is narrowed back
once; tensors no adapter names are not touched at all, so a run without the flag
is bit-identical to one from a build that has never heard of LoRA. It is a
property of the model, not of a request: one setting covers a whole `batch`, and
`config.json` records the file, the strength and its SHA-256.

Only the **plain** adapter layout is read: `layers.{i}.nar_self_attn.{q,k,v,o}_proj`
and `layers.{i}.nar_mlp.{gate,up,down}_proj` as `lora_A` `[r, in]` + `lora_B`
`[out, r]`, plus optional `vae2llm.*` / `llm2vae.*` replacements; `F32`, `F16`
and `BF16` all load. A fused ComfyUI file (`diffusion_model.…`, block-diagonal
`qkv_proj` / `gate_up_proj`) is refused with a message saying so — use the plain
file. The AR half goes through libllama and is a separate job; this flag does not
touch it.

Once an adapter is a keeper, bake it in instead of merging it every load:

```bash
convert/convert_nar.py --out yue2-nar-lora.gguf --lora LORA.safetensors:0.8
```

Same merge rule, so the baked GGUF and the runtime merge agree to ~90 dB on the
latent (they differ only in float summation order and in whether the base was
rounded to F16 before the delta or after). `src/STATUS_LORA.md` has the numbers.

The layout above is the one published by
[Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4),
whose `nar_lora_joint_v*.safetensors` files this was built and tested against
(the plain ones, not `_comfyui`; its README documents the merge rule used here).

Adapter weights carry their own licence, which is not this repo's: the NAR LoRAs
published so far are CC BY-NC, and none are distributed here.
