# Vendored: the language model of acemusic.cpp

From [ServeurpersoCom/acemusic.cpp](https://github.com/ServeurpersoCom/acemusic.cpp),
commit `53bc029db12cd8568658e71c077afa3a62274df2`. **Every file is unmodified**: the
headers and `ACE-Music-V1-Flash.LICENSE` from its `src/`, `LICENSE` from its root,
`yyjson/` (0.12.0) from its `vendor/yyjson/`. Only `src/ace_writer.cpp` includes them.

| licence | covers |
|---|---|
| `LICENSE` (MIT, The acemusic.cpp authors) | everything here not named below |
| `ACE-Music-V1-Flash.LICENSE` (Apache-2.0) | ACE-Music's code that `lm.h` (the loop) and `sampling.h` (the recipe) are adapted from |
| `py3langid.LICENSE` (BSD-3-Clause, langid.py BSD-2-Clause) | what `langid.h` is adapted from; `prompt.h` includes it, yue2 never calls it. The text is not in upstream's tree, it was added here |
| the head of `yyjson/yyjson.h` (MIT, YaoYuan) | `yyjson/` |

No model weights: see `NOTICE.md` for those.

To update: copy the same files from a newer commit, change the hash above, and run the
comparison in `src/STATUS_ACE.md`. A header that starts to include another standard or
system header needs it added to the list at the top of `src/ace_writer.cpp`, or it
lands inside the anonymous namespace.
