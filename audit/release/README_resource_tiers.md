## Resource tiers

Every example's language is identified with **GlotLID v3** (`cis-lmu/glotlid` `model_v3.bin`, pinned with
its sha256 in `configs/glotlid_pin.json`; later GlotLID versions label some rows differently). Each ISO
639-3 code is then mapped to its class in the taxonomy of Joshi et al. (2020), *The State and Fate of
Linguistic Diversity and Inclusion in the NLP World*, using the authors' released `lang2tax.txt`
(classes 0–5, where 0 is the least resourced). The code-to-class crosswalk is
`configs/iso_to_joshi_crosswalk.csv`. It is built by `audit/labels/lang2tax.py` from the SIL ISO 639-3
tables, and each code records how it was matched:
- `exact_name`: the ISO reference name or one of its print names appears in lang2tax;
- `macrolanguage`: the code's macrolanguage appears in lang2tax (for example, Plateau Malagasy takes
  Malagasy's class);
- `manual`: reviewed by hand, with a note in `configs/lang2tax_manual.json`.

When a name appears in lang2tax with two classes, the higher class is used.

Two groups sit outside classes 0–5:
- **unlisted**: the language has no lang2tax entry. It is kept as its own group rather than folded
  into class 0.
- **unidentified**: the row's language cannot be trusted. This covers not-a-language codes (`und`,
  `zxx`) and Tulu 3 rows in classes 0–2 or unlisted that are math or code sources or have GlotLID
  confidence below 0.7. MURI-IT rows keep their language, because their language comes from the
  dataset.

`resource_bucket` in the metadata files holds this label (0–5, unlisted, unidentified). The tier that
an earlier version of the pipeline assigned from a hand-written table (`configs/joshi_resource.json`)
is kept as `resource_bucket_builder` for provenance only.
