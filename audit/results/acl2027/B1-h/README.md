# B1-h: MURI-IT fluency check sheets (blank)

## What to rate

Fill in the three blank columns in `sheet_amharic.csv` (50 rows) and `sheet_english_afrikaans.csv` (25 English + 25 Afrikaans):

| Column | Values |
|---|---|
| `instruction_fluent` | 1 = broken · 2 = understandable with errors · 3 = fluent |
| `output_matches_instruction` | yes / no |
| `notes` | free text |

Do not open `key_not_for_raters.csv` until the rating is finished. It holds each row's source dataset and, for rows in the B1 MURI-IT pool, its Judge rating, response loss and IFD (Amharic 19, English 6, Afrikaans 6 rows).

## Where the rows come from (differs from the step as written)

The 10,842 audit pool has no MURI-IT Amharic, English or Afrikaans rows. Its 816 MURI-IT rows are aym, ceb, bod, bre, bak, dzo, smo, gla, que, jav, orm, mri and pus, whether labelled by config or by GlotLID.

So the rows come straight from MURI-IT at the pinned revision, using the B1 MURI-IT pool's draw (`audit/labels/sample_b1h.py`):
- each config streamed with `shuffle(seed=0, buffer_size=2000)`;
- empty and duplicate rows skipped;
- the first 50 / 25 / 25 rows taken.

Ids use the pool scheme (`muri:` + sha256 prefix).

## Know before comparing

**The English rows are mostly not MURI-IT's own data.** In MURI-IT's `eng` config, 20 of 25 rows are `flan_v2_tulu`, 2 `OpenAssistant` and 1 `xP3`; only 2 are `MRI`, the multilingual reverse-instruction data. All Amharic and all Afrikaans rows are `MRI`.

So Afrikaans is the like-for-like control for Amharic. English rows mostly test other datasets that MURI-IT includes.

**Lengths:** instructions are short (median 33 characters). Outputs are long (median about 640, up to about 9,600).

**Excel:** the files are UTF-8 with a byte-order mark, so Excel shows Amharic script correctly.
