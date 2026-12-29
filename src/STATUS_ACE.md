# ACE Music as a score writer: status

SPEC_ACE.md milestone 1: `yue2 ace-score`, ACE writes a plan and a score alone. Milestones 2-4
(`writers`, `semantic`, the blend) are not built.

| file | |
|---|---|
| `src/ace/` | acemusic.cpp's language-model headers and yyjson, unmodified (commit and licences in its README) |
| `src/ace_writer.{hpp,cpp}` | the writer: open, plan, write until a pause, append, save, restore, finish. The only file that sees `src/ace/`; stubs with `-DYUE2_ACE=OFF` |
| `src/stage_ace.{hpp,cpp}` | the command |
| `src/stage_ar.cpp` | the request's `ace` object: `parse_ace`, `ace_job`, `load_ace_job` |
| `tests/guidance.cpp` | its errors and defaults, no model |
| `tests/ace_writer.cpp` | `yue2-ace-writer`: the writer through its interface; needs the model, not in smoke-test.sh |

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
- Upstream logs to stderr (`[LM] ...`), a missing tensor makes it exit.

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
followed by the same rest here, which the test reports and does not require.

It caught a copy of half the state: upstream's `LMCache::views` are wrong for a cache of a single set
(only the first key/value head), so `ace_save` copies the slots' own tensors.

## For milestone 2

- No token of the vocabulary goes on past a line end (200 hold one), but some hold several: a pause
  after a section line may already have blank lines behind it.
- Text fed in one piece, or a history prefilled afresh, is not bit-equal to the same tokens written one
  by one: logits off by up to 0.047 and 0.068 on two songs (Arc). The rest of those scores came out the same,
  which is no guarantee: milestone 3's bar ("codes equal those of a fresh prefill") may need the same
  feeding order.
- **ACE does not obey its plan.** With D minor in the plan it wrote `K:D`; 97.5 bpm became `Q:1/4=96`.
  A plan of 128 bpm in 4/4 got a score in 2/4 at 64 with another seed; that plan was a followed one, its
  tempo and metre edited after the score they came from. `score_key` / `score_tempo` with ACE opening need
  more than the plan (SPEC_ACE §3): a cut and a forced header line, as for YuE2.

Known limits for running inside `yue2 song`:

- the vendored loader calls `exit(1)` on a missing tensor or a failed allocation;
- it does not look at the status of a graph computation: a lost device shows as bad logits, not an error;
- its CPU backend always takes half the hardware threads, no `--threads`.

## Deviations from the spec

- `ace.language` was added: ACE's requests give it and it is forced in the plan.
- Caption and lyrics: 4074 characters together (`[Instrumental]` counted for lyrics without a sung line),
  not upstream's 4096. Upstream does not count the 21 characters around them and cuts the end of the
  lyrics silently.
- An unreadable `plan`, or one that disagrees with `score_key`, `score_tempo` or `language`, is an error
  before the model loads. Upstream drops the first and has the model write the second on from there.
- The `ace` object is checked by every command and used by `ace-score` only. `writers` is
  an error in every command until milestone 2.

## Other checks

| | |
|---|---|
| `.github/scripts/smoke-test.sh build_ace` (all model-free tests), `yue2-cursor-words` | pass |
| `-DYUE2_ACE=OFF` | builds, the model-free tests pass, `ace-score` says what it was built without |
| `yue2 ar`, one song, 500 codes, Arc: an earlier build, this one, this one with an `ace` object | same score and codes |
| `--cpu`, a short song | complete plan and score, 7.3 score tokens/s; not compared with am-synth |
| warnings in our files, GCC and Clang (syntax only) | none new |

Not tested: the AMD card, the Q8_0 GGUF, Windows, macOS. On an AMD card yue2
sets `GGML_VK_DISABLE_FA_FLIP` (src/common/device.hpp) and am-synth does not: set it for both when
comparing there.
