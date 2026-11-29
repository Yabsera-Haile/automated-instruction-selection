# Reference files (vendored, unmodified)

Downloaded 2026-11-29 for step A5c. Used by `audit/labels/lang2tax.py` to build
`audit/configs/iso_to_joshi_crosswalk.csv`.

| file | source | sha256 |
|---|---|---|
| `lang2tax.txt` | https://microsoft.github.io/linguisticdiversity/assets/lang2tax.txt (Joshi et al. 2020, "The State and Fate of Linguistic Diversity and Inclusion in the NLP World", ACL; 2,485 lines `name,class`, sorted by class) | `2e182e8f4bd9adb0bc04af2f74852d770581ac0b5a3609224ced7b08266d6dd2` |
| `iso-639-3.tab` | https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3.tab (SIL, ISO 639-3 Registration Authority: codes, scope, reference names) | `07ce5fed94472312bdd1a4bd7f297c83e7cd4ac4ff335dfbed0824a270f482ed` |
| `iso-639-3_Name_Index.tab` | https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3_Name_Index.tab (print and inverted names) | `6d28c44813c8bd2a7257fb2090384719514764d45439eec3e1aaf3157342f2d1` |
| `iso-639-3-macrolanguages.tab` | https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3-macrolanguages.tab (macrolanguage to individual-language map) | `fb01a86376d9c1abfc96d16be1b6dcffb4776a1f52fa22338d4979e9ffe1822f` |
| `iso-639-3_Retirements.tab` | https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3_Retirements.tab (retired codes, e.g. ajp, eml, which GlotLID v3 still emits) | `c4c5105798541859ce6f0125572132dfcfaf6ab8485ed6a77ca9592404386cb8` |

The ISO 639-3 code tables are published by SIL International as the ISO 639-3 Registration
Authority. lang2tax.txt is the resource-class file released with Joshi et al. (2020).

The GlotLID model behind every stored language label is pinned in `../glotlid_pin.json`:
GlotLID v3, `cis-lmu/glotlid` `model_v3.bin`, revision `85cd6716`, sha256 `a818b6bd42a628ab47d3dfc1578c7ea615c45381f3494c42535e31e8c4cafc9e`.
