# Give ACE Music's score writer another taste: HoppouAI's LoRA

ACE Music v1 Flash can write the score that YuE2 sings. A LoRA changes what it writes: melody, arrangement, form.
[HoppouAI](https://huggingface.co/HoppouAI) trained one on 497 songs, mostly English pop, electronic and rock, about three
times as many with male as with female vocals. YuE2 still sings and renders, so its sound stays YuE2's.

| file | from | licence |
|---|---|---|
| `hoppouai-flash-lm-lora.safetensors`, 250 MB | [HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA) (v3), by HoppouAI | [ACE Music v1 Flash Community License](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA/blob/main/LICENSE) |
| `ACE-Music-V1-Flash-lm-BF16.gguf`, 3.9 GB | [Serveurperso/ACE-Music-V1-Flash-GGUF](https://huggingface.co/Serveurperso/ACE-Music-V1-Flash-GGUF), the model by [ACE Music](https://acemusic.ai) | the same |

Neither is part of this repo. What the licence asks is at the end.

## 1. Download

```bash
hf download Serveurperso/ACE-Music-V1-Flash-GGUF ACE-Music-V1-Flash-lm-BF16.gguf --local-dir build
hf download HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA hoppouai-flash-lm-lora.safetensors --local-dir build
```

The LoRA needs the BF16 file; the quantized ones are refused.

## 2. One song

`song.json`. The caption for ACE starts with the LoRA's trigger word, `hoppouai, `; YuE2 reads `style` and never sees it:

```json
{
  "style": "broadway musical, big production number, orchestra, theatrical, male and female vocals",
  "lyrics": "[Verse]\n…\n\n[Chorus]\n…",
  "seed": 1,
  "writers": { "score": { "*": "ace" } },
  "ace": {
    "caption": "hoppouai, A Broadway production number with a dramatic mood featuring male and female vocals. A pit orchestra opens quietly and swells behind the singers, with a large ensemble in the chorus. It sounds like an original cast album."
  }
}
```

```bash
build/yue2 song --request song.json --artifacts out/song --out song.flac \
    --ace-lora build/hoppouai-flash-lm-lora.safetensors:0.5
```

`:0.5` is the strength. `out/song/writers.json` records the file, the strength and its SHA-256.

To look at scores before rendering any, `ace-score` takes the same request and flag:

```bash
build/yue2 ace-score --request song.json --artifacts out/score --ace-lora build/hoppouai-flash-lm-lora.safetensors:0.5
```

It also goes with [an intro you keep](COOKBOOK_KEEP_INTRO.md): add the flag and the `ace.caption` to a request whose opening
ends in `%%ace-continue`.

To give ACE and the LoRA the instruments and leave the song to YuE2, change the cast. Here ACE writes the intro and, after it, the instruments'
line; YuE2 writes the sung melody and the chords:

```json
"writers": { "score": { "intro": "ace", "*": { "vocal": "yue2", "ins": "ace" } } }
```

A score has notes for the instruments only where nobody sings, so that line is the answers between the sung lines, the interludes and the
ending, and many of its blocks are rests: `ins_blocks` in `out/song/writers.json` counts them. For the intro alone: `{ "intro": "ace", "*": "yue2" }`.

## 3. Strength and caption

At full strength (1, the default) the LoRA can write a score that nobody sings in: bars of rests, no note for any line. What we
counted, one seed each:

| caption | strength | songs | scores with singing |
|---|---|---|---|
| its author's own test prompts, several sentences | 1 | 9 | 9 |
| ours, a list of tags | 1 | 8 | 3, one of them with half its lines |
| 4 of the 5 that failed, rewritten as sentences | 1 | 4 | 2 |
| the same 4, tags | 0.5 | 4 | 4 |

So start at 0.5, and describe the song in sentences: genre and mood, the singer, what the instruments do, the production.
If a score has no notes in its `V: Vocal` lines, lower the strength or take another seed. The author gives the same advice for songs
that come out worse than without the LoRA. These counts say nothing about which scores are better; listen to both.

## 4. Merge it for good

The flag merges at every load of ACE's model, about 10 s per song. For a long batch, write a merged model once:

```bash
python3 convert/merge_ace_lora.py build/ACE-Music-V1-Flash-lm-BF16.gguf \
    build/hoppouai-flash-lm-lora.safetensors:0.5 build/ACE-hoppouai-0.5.gguf
build/yue2 song … --ace build/ACE-hoppouai-0.5.gguf      # instead of --ace-lora
```

## 5. Another LoRA

Any adapter with this key layout works (`{layer}/{module}/{proj}/A` and `/B`), and `--ace-lora` can be given more than once.
HoppouAI's [audio tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer) has the same keys but is not a
song LoRA: it merges without an error and then writes nonsense.

## Credits and licence

ACE Music v1 Flash is by [ACE Music](https://acemusic.ai), the LoRA by HoppouAI, an independent fine-tune not affiliated with ACE
Music. The LoRA is a Model Derivative of ACE Music v1 Flash, and both are under the ACE Music v1 Flash Community License
Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved. Read
[the agreement](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA/blob/main/LICENSE) itself; some points in it:

- It claims no rights in the songs you make. Commercial use is allowed, with a separate licence needed above USD 500,000 of
  annual revenue and for offering music generation as a service.
- A product or service that uses the models and is open to others has to show "ACE Music" linked to https://acemusic.ai.
- A merged GGUF is a Model Derivative too. If you pass it on, add the agreement, the notice above in a `NOTICE` file, a remark
  that you changed the file, and a README that says it is based on ACE Music v1 Flash, with the link.
- Neither the models nor their outputs may be used to train other AI models.
