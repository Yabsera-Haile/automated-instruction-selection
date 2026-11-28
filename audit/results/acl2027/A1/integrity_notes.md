# A1 — Data-integrity notes (2026-11-28)

Every known problem in the local results, the cells it touches, and the paper tables that could
inherit it. The table numbers follow the release package README (`rarity-aware-selection/README.md`):

- Tables 1–2: audit.
- Table 3: language-axis downstream.
- Table 4: skill-axis downstream.
- Table 5: metric blindness.
- Tables 6–7: correction / necessity map.
- §6.6: cross-model.

The release ships no CSV for Tables 4, 6 and 7, so "could be affected" means that a table built
from the named source would carry the problem. It does not mean the printed table was checked.

SD convention for all numbers below: **population SD (ddof=0)**, matching the paper until the
one-pass switch. Both SDs are in `sd_recomputed_all_cells.csv`.

---

## 1. Copy bug: `quality|skill|absolute@10%` decisive held-out ppl (patch `97f75d9`)

**What is wrong.** In `stagec/phase2/results.parquet`, the 21 rows of decisive-language held-out
perplexity (7 languages × 3 seeds, `kind=recovery`, `metric=heldout_ppl`) for
`quality|skill|absolute@0.1` are an exact copy of `quality|language|absolute@0.1`.

| | s0 | s1 | s2 | mean ± SD |
|---|---|---|---|---|
| In the parquet now (wrong; this is the language-axis cell) | 26.78 | 26.94 | 27.39 | 27.04 ± 0.26 |
| Correct (`matrix/eval/results.parquet`, and the parquet before `97f75d9`) | 33.60 | 33.79 | 33.61 | **33.67 ± 0.09** |

**Cause.** Commit `97f75d9` (2026-08-23) reported that the `quality|language|absolute|b10` cell was
"30.35" and overwrote it with 27.04. But 30.35 is exactly the mean of the two axes,
(27.04 + 33.67) / 2. The check filtered on selector, floor and budget but not on axis. The
language rows were already correct. The patch then overwrote the **skill** rows with the language
values. The parent commit `97f75d9^` holds the correct skill values.

**Not affected in the same cell.** Control ppl, Belebele, chrF++, MMLU, GSM8K and IFEval differ
from the language cell as expected. One MBPP seed matches, but that is a coincidence at 0.005
granularity.

**Where the correct value already is.**
- `PHASE2_SUMMARY.md`: "quality-skill absolute pushes decisive ppl to 33.7".
- `sd_recomputed_all_cells.csv`: row flagged `CORRECTED`.

**Paper tables that could be affected.**
- **Tables 6–7, the cross-axis cost of skill floors.** If the table is regenerated from
  `phase2/results.parquet`, the skill floor would show 27.04. That is *better* than the language
  baseline, so it reverses the "skill floors mildly cost languages" claim. Using 33.67 keeps the
  claim.
- Any figure or table assembled from `phase2/results.parquet` that includes skill-axis floored
  cells.
- **Not affected:** §6.6 Claim 1 quotes Gemma `quality` absolute = 27.04 ± 0.26. That is the
  *language*-axis cell, which is correct.

**Fix.** Restore those 21 rows from `97f75d9^`. The parquet has not been edited yet; this needs
your go-ahead.

---

## 2. Pre-reseed outlier: `perplexity-high|skill|absolute@10%` seed 1

**What is wrong.** Both local Phase-2 parquets (`phase2/results.parquet` and
`matrix/eval/results.parquet`) hold s1 from the **original** run.
- The `PHASE2_SUMMARY` caveat says this seed was reseeded.
- Every local s1 file is dated 2026-08-05 to 08-08 (commit `e4954c0`): held-out ppl JSON, lm-eval
  outputs and skill-eval JSONs.
- The summary was written 2026-08-10 (`b539d1d`).
- The reseeded outputs were never synced from the server.

**Every s1 metric in this cell comes from the old adapter**, not only perplexity.

| metric | local (pre-reseed) s0 / s1 / s2 | local mean ± SD | summary value |
|---|---|---|---|
| decisive ppl | 28.32 / **32.13** / 27.77 | 29.40 ± 1.94 | **27.71 ± 0.63** (PHASE2_SUMMARY) |
| control ppl | 28.29 / **35.37** / 28.27 | 30.64 ± 3.34 | not reported |
| GSM8K | 0.400 / 0.385 / 0.410 | 0.398 ± 0.010 | **0.407** (PHASE2_SUMMARY); **0.398 ± 0.010** (CROSSMODEL_SUMMARY) |
| IFEval | 0.370 / 0.345 / 0.390 | 0.368 ± 0.018 | 0.368 in both summaries |
| Belebele, chrF++, MMLU, MBPP | see CSV | — | — |

Two summaries quote different GSM8K values for the **same cell**:
- PHASE2_SUMMARY's 0.407 implies a reseeded s1 of about 0.41. This is inferred; the run is not on
  disk.
- CROSSMODEL_SUMMARY's Gemma column matches the pre-reseed parquet.

IFEval agrees across the summaries. So either the reseed left IFEval unchanged, or both summaries
used the old value. This cannot be told apart locally.

**Where it is flagged.** `sd_recomputed_all_cells.csv`: all 10 metric rows of this cell are
flagged `PRE-RESEED`.

**Paper tables that could be affected.**
- **Tables 6–7, necessity map.** The perplexity-high rows (IFEval absolute 0.368; GSM8K absolute
  0.407 vs 0.398) and the language cost of the skill floor (decisive ppl 27.71 vs 29.40).
- **§6.6 cross-model.**
  - Claim 2: Gemma IFEval perplexity-high absolute 0.368 ± .018.
  - Claim 3: Gemma math-absolute 0.398 ± 0.010.
  - The Gemma column is built from the pre-reseed data and disagrees with Table 6/7 if that table
    uses 0.407.
  - `crossmodel_results.parquet` holds only Aya and Llama, so the Gemma values come from Phase 2.
- **Table 4**, if it prints floored skill cells.

**Fix.** Pull the reseeded `perplexity-high__skill__absolute__b10__s1` metrics from the server
(heldout_ppl JSON, lm-eval belebele/flores/mmlu, eval_skill JSON). Then rebuild both parquets and
make the two summaries agree.

---

## 3. Mixed SD convention

- `ROUND4_SUMMARY.md` uses sample SD (ddof=1).
- Everything else uses population SD (ddof=0): the Phase 1/2, Part B and cross-model summaries,
  and release `table3`/`table5`.
- `assemble_matrix.py` uses pandas `std` (ddof=1). The summaries were not written from it.

**Could affect:** every table with an SD (Tables 3–7, §6.6, `code_recovery.csv`,
`safety_calibration.csv`), and any text that quotes ROUND4_SUMMARY.

**Status:** the paper uses population SD throughout and says so, until the one-pass switch using
`sd_recomputed_all_cells.csv`.

## 4. Single-seed rows printed with SD 0.0

`table3_language_downstream.csv` and `table5_metric_blindness.csv` print `ppl_sd = 0.0` for
n = 1 rows. That reads as zero variance:
- Table 3: base, full, perplexity-high @10/25%, quality @10/25%.
- Table 5: quality, perplexity-high.

The seed-completion batch (`709c093`, quality / perplexity-high / full, s1 and s2) produced
`round4/stageb_seed_results.csv`. That file is **server-only**.

**Could affect:** Tables 3 and 5. Print "—" for n = 1, or fill these rows from the server batch.

## 5. V4: Judge (quality) IFEval, 0.267 / 0.247 has no provenance

Every source on disk gives quality skill-axis IFEval prompt-strict @10%:
- proportional **0.245 ± 0.014**;
- absolute **0.367 ± 0.037**.

The sources are one raw lm-eval run per seed (200 of 541 prompts), the metric JSONs, both parquets
and PHASE2_SUMMARY. The evidence is in `verification/v4_quality_ifeval_provenance.csv`. 0.267 /
0.247 matches no quality cell on any IFEval variant, on either axis, at either budget.

**Could affect:** whichever table carries the conflicting row (Table 4 or Tables 6–7).

## 6. MBPP ran 3-shot, not 0-shot

`run_skill_cells_eval.py` never sets `num_fewshot`, so lm-eval's MBPP default (3-shot) applied.
The eval_skill logs confirm this. The scores are valid; only the description is at risk.

The HumanEval shot count is **unconfirmed**: no log is on disk.

**Could affect:** Table 4, `code_recovery.csv` MBPP rows, and the evaluation-settings appendix.

## 7. Duplicate MURI ids in the 24,477 pool

5 ids appear on 31 rows; one Breton id appears 21 times. An `id` join inflates counts.
`rr_24477_trained_subsets.csv` avoids this by using the subset rows' own labels.

**Could affect:**
- the pool description for Tables 3 and 5 ("N = 24,477" counts these rows);
- any representation ratio on that pool that is computed by an id join.

## 8. `rr_37090_random_b10_regenerated.csv` is rebuilt, not read

The trained Stage C random subsets are on the server. The CSV re-runs
`random.Random(seed).sample(gated_ids, 3709)` with the same code as
`materialize_stagec_variants.py`. It should match exactly, but it has not been compared against
the trained files.

**Could affect:** any Stage C representation or accounting numbers in Tables 6–7 that cite it.

## 9. Documentation mismatch: Phase 2 row count

PHASE2_SUMMARY says `results.parquet` has 2,419 rows; the local file has 2,239. No table is
affected directly, but the gap is consistent with server-side rows (for example the reseed) never
reaching the local parquet.

## 10. Results that cannot be checked locally (server-only)

| Missing locally | Could affect |
|---|---|
| SemDeDup Wave-2 GSM8K cells | Tables 6–7, the selector-dependence of deletion-prevention |
| Phase-1 noised quality-gate ablation (`eval_noised`) | the gate load-bearing claim (+3.58 ppl) |
| C2-Step 9 necessity arm B (isolated kir) | the necessity sub-gate |
| R4 seed-completion CSVs | see item 4 |
| Llama-3.1-8B training log (hyperparameters unconfirmed at run time) | §6.6 and the training-settings appendix |
