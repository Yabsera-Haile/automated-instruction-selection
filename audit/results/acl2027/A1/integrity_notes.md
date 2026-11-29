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


## Status after A2 (2026-11-28, server collection — see `../A2/README.md`)

- **Item 2: FIXED for held-out ppl and GSM8K/IFEval/MBPP**, using the reseeded s1 collected from the
  server (`repair --fix A2-reseed-ppl-high-skill-abs-s1`). Three local tables are updated:
  `phase2/results.parquet` (14 rows), `matrix/eval` (22) and `matrix/eval_skill` (3). Both
  summaries now agree:
  - decisive ppl **27.71 ± 0.51**;
  - IFEval **0.367 ± 0.020**;
  - GSM8K **0.407 ± 0.005**.

  **Still open:** Belebele, chrF++ and language-eval MMLU for s1 were never re-run after the
  reseed (server evals dated 5–6 Aug, adapter retrained 8 Aug). They are flagged `PRE-RESEED s1`
  in the SD table, and an eval-only rerun on the server would close this.
- **Item 4: the seed-completion batch is now local.** quality, perplexity-high @10/25% and full
  all have 3 seeds (`../A2/derived/round4_seed_cells_existence.csv`). Tables 3 and 5 can report
  real SDs for these rows.
- **Item 6:** HumanEval confirmed 0-shot (all 45 runs). Base Gemma HumanEval = 0.3476.
- **Item 9: partly explained.** The server's `results.parquet` also has 2,239 rows. The server's
  matrix parquets hold the 9 SemDeDup Wave-2 cells: 144 consolidated rows, and their GSM8K
  reproduces PHASE2_SUMMARY's 0.297 / 0.390 / 0.302. That accounts for 2,383 of the summary's
  2,419; **36 rows remain unexplained**.
- **Item 10:** SemDeDup Wave-2, the gate ablation (27.32 ± 0.12 vs 30.89 ± 0.28, reproduced) and
  the R4 seed batch are now local. The Llama training logs were collected (3 epochs, batch 64,
  LR 1e-4). C2-9 arm B (isolated kir) held-out ppl was also collected.
- **New:** perplexity-low|-|none@10% decisive ppl has only s0 (36.30) at 10%. The s1/s2 models
  exist (Part B trained them) but were never evaluated on held-out ppl.

---

## 1. Copy bug: `quality|skill|absolute@10%` decisive held-out ppl (patch `97f75d9`)

> **FIXED in `493bdf3` (2026-11-28).**
> - **How:** `python -m audit.integrity.repair --fix 97f75d9-quality-skill-absolute` restored the
>   21 rows from `97f75d9^`.
> - **Result:** decisive macro now reads 33.60 / 33.79 / 33.61. All 990 language-axis rows and
>   every other row are bit-identical to before. The file is now row-identical to `97f75d9^`.
> - **Diff:** `A1b_copybug_diff.csv`.
> - **SD table:** `sd_recomputed_all_cells.csv` regenerated with `python -m audit.integrity.sd_table`.
>   The row is now read straight from the fixed parquet and flagged `FIXED in 493bdf3`.
> - **Other files:** no other parquet or summary carried the bad values. `matrix/eval/results.parquet`
>   and PHASE2_SUMMARY (33.7) were already correct.
>
> The text below describes the problem as found.

**What was wrong.** In `stagec/phase2/results.parquet`, the 21 rows of decisive-language held-out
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

**Fix.** Restored those 21 rows from `97f75d9^` in `493bdf3` (see the box above).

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

## 7. Duplicate example ids (MURI-IT, plus one Tulu row)

> **Counting FIXED in `7ec8c7a` (2026-11-28).**
> - **Default:** representation ratios now count unique example ids in numerator and denominator
>   (`audit_metrics` `counting="unique"`).
> - **Legacy:** row counting is kept as `--counting rows` and reproduces the released table byte
>   for byte.
> - **Re-exports** in `../A1c/`: full table, budget-curve PNGs, unique group and subset sizes,
>   the 49 5%-cells that change at 2 dp, and the 24,477 / 37,090 subset ratios.
> - **Unchanged:** pools, subsets and selections (SHA-256 manifest in `../A1c/`).
> - **Random tier 1 at 5%:** 1.132 under this definition, not the 1.080 estimated below.
>
> The text below describes the problem as found.

**Pools not deduplicated. No pool or subset changed.** The full measurement is in `A1b_dupids_rowcount_report.md`.

Every duplicate is an exact copy of the same example: same id, same content.
- **10,842 and 24,477 pools:** the same 5 MURI-IT ids, 31 rows, 26 surplus.
  - Breton ×21 and ×2, Dzongkha ×3 and ×2: tier 1.
  - Bashkir ×3: tier 2.
- **37,090 pool:** 1 Tulu hard-coded id ×2, 1 surplus.

**Numbers that would change:**
- The released audit (`audit_metrics._counts`) marks kept rows with `id.isin(set(selected_ids))`.
  When a selector keeps one copy of the ×21 Breton id, all 21 count as kept.
- Deterministic selectors keep or drop all copies together, so their numbers are unchanged.
- **random** is inflated, and so is **RDS+ at 50%**. 71 of 615 cells in
  `audit_representation_ratio_N10842.csv` change at 3 dp; 15 of them are plotted in Figures 1–2.
  - Random tier-1 RR: 1.337 → 1.080 at 5%; 1.433 → 1.054 at 10%.
  - Random multilingual RR at 5%: 1.056 → 0.999.
- **Tables 1 and 2** count the 26 surplus rows. Table 2's tier-1 mean could move by −0.14 to
  +0.06; the judge-score pickle is not on disk.
- **Tables 3 and 5:** no measured number changes. Round-4 materialization deduplicated ids, so
  some trained subsets are smaller than k. The worst case is perplexity-high@10%: 2,427 unique
  rows vs 2,448 selected. The dropped rows are Breton, Dzongkha and Bashkir, none of which is a
  decisive or control language.

## 8. `rr_37090_random_b10_regenerated.csv` is rebuilt, not read

The trained Stage C random subsets are on the server. The CSV re-runs
`random.Random(seed).sample(gated_ids, 3709)` with the same code as
`materialize_stagec_variants.py`. It should match exactly, but it has not been compared against
the trained files.

**Could affect:** any Stage C representation or accounting numbers in Tables 6–7 that cite it.

## 9. Documentation mismatch: Phase 2 row count (2,419 vs 2,239)

**Not fixed. No data changed.** See `A1b_dupids_rowcount_report.md`.

Every committed version of `phase2/results.parquet` has 2,239 rows (`e4954c0`, `97f75d9`,
`493bdf3`). PHASE2_SUMMARY (`b539d1d`, 2026-08-10) says 2,419. So the summary counted a
server-side parquet with **180 more rows**, and those rows were never committed.

The 180 rows cannot be identified from disk. The parquet has **no SemDeDup cells**, yet the
summary prints the SemDeDup GSM8K row, so Wave-2 is the leading candidate.

**Numbers affected:** none would change from fixing the count. But two printed values cannot be
reproduced from the local parquet:
- the SemDeDup GSM8K row, 0.297 / 0.390 / 0.302 (Tables 6–7);
- perplexity-high GSM8K absolute 0.407. Locally it is 0.398; see item 2.

Every other value in the PHASE2 skill-necessity table matches the local parquet.

## 10. Results that cannot be checked locally (server-only)

| Missing locally | Could affect |
|---|---|
| SemDeDup Wave-2 GSM8K cells | Tables 6–7, the selector-dependence of deletion-prevention |
| Phase-1 noised quality-gate ablation (`eval_noised`) | the gate load-bearing claim (+3.58 ppl) |
| C2-Step 9 necessity arm B (isolated kir) | the necessity sub-gate |
| R4 seed-completion CSVs | see item 4 |
| Llama-3.1-8B training log (hyperparameters unconfirmed at run time) | §6.6 and the training-settings appendix |

## 11. The quality gate removes corrupted rows by their label (A3, V2)
`default_quality_gate` rejects `is_noised` rows outright. Its other checks are format/length only
(non-empty user + assistant turns, 1–500,000 characters). The final gate-ablation corruption,
`"the "` × 200 (799 characters), passes every content check. So "gate on keeps 0 of 2,310" holds,
but it shows the cost of admitting bad rows, not that the gate can detect them.

**Could affect:** the gate claim in §6 / Phase 1 Q4 wording. See `../A3/quality_gate.md`.

## 12. "Gemma-3-1B: 0 of 12 above chance" depends on the gate rule (A3, V8)
The stored rule (one-sided 95%, uncorrected) gives **3/12** for the 1B and 10/12 for the 4B. With
a Bonferroni correction over 12 languages it gives **0/12** and **7/12**, and the 7 are exactly
the decisive set.

**Could affect:** the base-model selection text, the above-chance gate description,
ROUND3_SUMMARY's "10/12", and `above_chance_gate.csv`. See `../A3/base_model_facts.md`.

## 13. Table 2: SD convention and unique-id counting (A3, V3)
- **SDs:** the released `table2_quality_judge_by_tier.csv` uses **sample** SD (pandas `std`).
- **Unique-id counting:** tier 1 goes 2.214 → **2.225** (n 500 → 476). Multilingual vs all other
  skills goes from **3.09** to **3.11**, against 4.04. See `../A3/judge_stats.csv`.

## 14. Quality-selector ties are broken by pool order, and MURI-IT is last (A4)
- **The mechanism:** judge scores are integers 1–5, and `run_quality` ranks them with a stable
  sort, so ties keep pool order. MURI-IT rows were injected at the end of the 10,842 pool (rows
  10,000–10,841). The selector therefore keeps **0** MURI-IT rows at every budget up to 25%,
  regardless of their ratings. Random tie-breaking would keep about 6 at 5% and 13 at 10%.
- **Budget trends:** the trends in quality's ratios across budgets ≤ 25% (e.g. tier 0 falling
  0.80 → 0.56, tier 3 rising 0.24 → 0.68) are tie-break artifacts. With random ties each tier
  would be flat at its share of 5-ratings (tier 0: 0.563, tier 3: 0.691).
- **The level still holds:** MURI-IT has 60 five-ratings out of 816 (7%), against 53% for
  Tulu-3, so quality under-selects it either way.

**Could affect:** Figures 1–2 and the audit table (quality rows), and any text about quality's
budget trend or "zero retention" of tier 1 / MURI-IT. See `../A4/SUMMARY.md` and
`../A4/rr_by_tier_source.csv` (column `rr_random_tiebreak`).

**Update (A4b, 1,000 seeded random tie orders; see `../A4b/README.md`).** The tie-break effect
reaches the trained cells:
- **24,477 language pool:** quality@10% keeps 0 target-language rows. Random ties would keep
  607 [572, 642]; the Random selector keeps ~1,411. At 25% the pool-order selection keeps
  **0 Somali and 0 Zulu** rows (random ties: 279 and 75), because MURI-IT is ordered by language.
- **37,090 pool, no floor:** 0 vs 208 [185, 230] at 10%.
- **Floors:** quota counts are unaffected, but 14–29% of the quota's row ids change.

**Could affect** (in addition to the above): Table 3 / Round-4 quality rows, especially any
per-language reading at 25%, and Stage C `quality` none cells.

**Fix available:** `run_quality --tie_break random --tie_seed N`. The default stays `pool_order`.

## 15. Tier 0 is partly a default class (A5)
- **The mechanism:** `ResourceMapper` assigns tier 0 to every GlotLID code missing from
  `joshi_resource.json`: 500 rows / 121 codes in the 10,842 pool. That includes `und`/`zxx`,
  Arabic and Chinese dialect codes, and regional languages. All Aya tier-0 rows are tier 0 by this
  default.
- **The Tulu-3 rows:** of the 658 Tulu-3 rows in tiers 0–2, 256 are math/code sources, low
  confidence (< 0.7) or `und`/`zxx`.
- **Relabelled:** dialects → macrolanguage tier, flagged rows → "unidentified". Tier 0 shrinks from
  500 to 260, and at 5% the tier-0 ratio changes for perplexity-low (0.84 → 0.00), RDS+
  (0.88 → 0.15), quality (0.76 → 0.38) and perplexity-high (5.69 → 9.98).

**Could affect:** Figures 1–2, Table 1 tier sizes, Table 2 judge-by-tier, and every tier-0
statement. See `../A5/SUMMARY.md`.

## 16. The resource tiers are not Joshi's own classes (A5c)

The builder's tiers come from `audit/configs/joshi_resource.json`. It is a hand-curated table of 142 codes that describes itself as "approximate" and assigns no code to tier 0. It was never derived from Joshi et al.'s `lang2tax.txt`.

**Agreement:**
- The table agrees with lang2tax on 72 of its 142 codes.
- 218 of the 336 codes in the three pools disagree.

**Decisive languages:**
- ceb is lang2tax class **3**, i.e. high-resource; the builder had 1.
- plt, som and kir are class **1**; the builder had 2.
- hau, mlt and zul are 2, matching the builder.

**Tier 0:** tier 0 of the audit pool shrinks from 500 (260 after A5b) to 35. Codes with no lang2tax entry become a separate "unlisted" group.

**Robustness:** the main selector pattern holds: perplexity-low drops tiers 0–2 to 0 at 5%, and quality under-selects tiers 1–2. The tier-indexed numbers in the text change, for example perplexity-mid tier 2 and IFD tier 1.

**Pinned:** GlotLID v3 (`configs/glotlid_pin.json`). The crosswalk is `configs/iso_to_joshi_crosswalk.csv`.

**Could affect:** every tier-indexed table, figure and sentence; the "decisive = low-resource" framing for ceb; and the appendix tier column. See `../A5c/SUMMARY.md` and `../A5c/tier_source.md`.
