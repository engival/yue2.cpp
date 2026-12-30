# Keep an intro you like, let the models write and sing the rest

You have a render whose first seconds are just right, and want a whole song that begins like that: the same
words sung better, other words, or another language. One request does it:

1. the first seconds of that render are kept as they were performed (`semantic_keep`);
2. YuE2 or ACE Music reads the intro's bars and writes the rest of the score (`abc_template`);
3. YuE2 sings the rest, or ACE Music does (`writers`);
4. YuE2 renders all of it as one piece of audio, so the kept part and the new part share one sound.

Why ACE: YuE2 sings English and Chinese well, but not every language. ACE Music v1 Flash knows more of them
(we have used it for Hungarian), and both models write the same audio codes, so ACE can sing where YuE2 renders.

## 1. Take the intro out of the good render

Render with `--artifacts DIR`; the directory has all that is needed.

- **The bars.** Copy the start of `DIR/score.abc` up to the end of the intro into `opening.abc`: the header, and the
  first section's lines for both voices, as they are. Add a last line that says who writes the rest of the score:
  `%%yue2-continue` or `%%ace-continue`.
- **The performance.** `DIR/semantic.npy` holds the codes, 25 for each second. Listen for the first sung word and
  take a moment just before it: 19 s is `"frames": 475`.

The bars and the kept codes have to belong together. Nothing checks that.

## 2a. YuE2 sings the rest

```json
{
  "style": "slow sorrowful ballad, string section, solo cello, soft piano, female vocal",
  "lyrics": "[Verse]\n…\n\n[Chorus]\n…",
  "seed": 1,
  "abc_template_file": "opening.abc",
  "semantic_keep": { "file": "DIR/semantic.npy", "frames": 475 }
}
```

```bash
build/yue2 song --request song.json --artifacts out/song --out song.flac
```

## 2b. ACE Music sings the rest

The same request with two keys more:

```json
  "writers": { "semantic": { "*": "ace" } },
  "ace": {
    "caption": "A dark, sorrowful ballad. Clear, tender female vocal in Hungarian. Strings, solo cello, soft piano.",
    "language": "hu",
    "rewrite_caption": false
  }
```

It needs ACE's language model, once (3.9 GB; its licence is in the README, "Let ACE Music write the score"):

```bash
hf download Serveurperso/ACE-Music-V1-Flash-GGUF ACE-Music-V1-Flash-lm-BF16.gguf --local-dir build
```

Beside the binary it is found by itself; anywhere else, name it with `--ace FILE`. Both models are loaded side by side.

- Write the lyrics in the language's normal spelling, and always give `language`.
- `*` is every section. `{ "verse": "ace", "*": "yue2" }` gives ACE the verses only (README, "Cast the sections by name").

## 2c. ACE Music writes the rest of the score, YuE2 sings it

The request of 2a, and `opening.abc` ends in `%%ace-continue` instead of `%%yue2-continue`. That is all: ACE composes from the
intro's bars on, YuE2 performs. It needs ACE's language model too. An `ace` block can be added for its caption and seed;
without one, ACE gets the `style`. With the `writers` of 2b as well, ACE both writes and sings.

To share the score out by section, end the file in `%%yue2-continue` and name the writers:

```json
  "writers": { "score": { "chorus": "yue2", "*": "ace" } }
```

The writer of the section the opening ends in goes on from there.

## 3. Try again without losing what is good

| to change | do |
|---|---|
| the singing, same score (ACE) | another `ace.seed` |
| the singing, same score (YuE2) | the finished `out/song/score.abc` as `"abc"` in place of the template, another `seed` |
| the score | another `seed` with the template |

Scores are cheap: `yue2 ar --max-semantic 1` writes only the score, in a few seconds. Make several, read them (does every line of the
lyrics have notes, about one for each syllable?), and give the best one as `"abc"`.

## What to expect

- 73 s for a song of 3:30 on an RX 7900 XTX with ACE singing, 102 s for 3:34 on an Arc Pro B70.
- The file's tags say what was kept and who sang: `YUE2_SEMANTIC=0:00.00-0:18.96 kept from an earlier render; 0:18.96-3:29.76 ACE Music`.
- ACE follows the caption and pronounces better in some languages; YuE2 is often the stronger performer where it knows the
  language. Try both on the same score.
- Not every take is good. Make a few and listen to the whole song, not only to the join.
- `sections` can't be used beside `semantic_keep` and `writers` together.
