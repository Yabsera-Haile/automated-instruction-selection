# B1-h: MURI-IT fluency check sheets (blank)

**Rating instruction:** rate `output_matches_instruction` on `output_preview`; `instruction_fluent` is 1 (not fluent), 2 (understandable with errors), 3 (fluent).

## What to rate

Fill in the three blank columns in `sheet_amharic.csv` (50 Amharic rows) and `sheet_afrikaans.csv` (50 Afrikaans rows):

| Column | Values |
|---|---|
| `instruction_fluent` | 1 = not fluent · 2 = understandable with errors · 3 = fluent |
| `output_matches_instruction` | yes / no, judged on `output_preview` |
| `notes` | free text |

Column order: `id, language, instruction, output_preview, instruction_fluent, output_matches_instruction, notes, output`.
- `output_preview` holds the first 1,500 characters of the output.
- `output` holds the full text and comes last.
- 11 Amharic and 36 Afrikaans outputs are longer than the preview.

Do not open `key_not_for_raters.csv` until the rating is finished. For each row it holds:
- `dataset_name` and `subdataset_name`;
- `in_b1_pool`;
- for B1 pool rows, the B1 Judge rating (`judge_score`), response loss (`ppl_nll`) and IFD (`ifd_score`).

## Where the rows come from

The 10,842 audit pool has no MURI-IT Amharic or Afrikaans rows. So the rows come straight from MURI-IT at the pinned revision. They are drawn the same way as the B1 MURI-IT pool (`audit/labels/sample_b1h.py`):
- each config is streamed with `shuffle(seed=0, buffer_size=2000)`;
- empty and duplicate rows are skipped;
- ids use the pool scheme (`muri:` + sha256 prefix).

Each sheet puts the B1 MURI-IT pool rows first, then fills to 50 with the next rows of the same seed-0 stream:

| Sheet | B1 pool rows (first) | Next stream rows | Filter |
|---|---|---|---|
| `sheet_amharic.csv` | 30 | 20 | none needed (all `MRI`) |
| `sheet_afrikaans.csv` | 20 | 30 | `dataset_name == "MRI"` (all rows were already `MRI`) |

The B1 rows were found by id. The B1 pool's row labels were rebuilt from its write order, and every B1 Amharic and Afrikaans id was found in the stream:
- Amharic: within the first 89 stream rows;
- Afrikaans: within the first 70.

English was dropped. Most of MURI-IT's `eng` rows are not MURI-IT's own reverse-instruction data: they come from `flan_v2_tulu`, OpenAssistant and xP3. Afrikaans is the like-for-like control for Amharic.

## Know before comparing

**Source mix:** all 100 rows are `MRI`, built from Wikipedia, CulturaX/mC4 and CulturaX/OSCAR text.
- Amharic: 29 Wikipedia, 13 mC4, 8 OSCAR.
- Afrikaans: 19 Wikipedia, 29 mC4, 2 OSCAR.

**Lengths:**

| Language | Median instruction (chars) | Median output (chars) | Longest output (chars) |
|---|---|---|---|
| Amharic | 31 | about 515 | about 9,600 |
| Afrikaans | 46 | about 2,500 | about 25,700 |

**Excel:** the files are UTF-8 with a byte-order mark, so Excel shows Amharic script correctly.
