# A1b — Duplicate ids and the Phase 2 row-count mismatch (2026-11-28)

This is a report only: no data was changed. Table and figure numbers follow the release README.

## 1. Duplicate example ids

### Rows affected, per pool

Every duplicated id carries **identical content** in all its copies (same `messages` hash), with
identical language, tier and skill labels. These are repeated examples, not id collisions.

| pool | rows | unique ids | duplicated ids | rows on those ids | surplus rows |
|---|---|---|---|---|---|
| 10,842 controlled (release `data/`) | 10,842 | 10,816 | 5 | 31 | **26** |
| 24,477 Round-4 concentrated | 24,477 | 24,451 | 5 (the same 5) | 31 | **26** |
| 37,090 Stage C | 37,090 | 37,089 | 1 | 2 | **1** |
| 10,000 pilot (`audit/results/pilot_pool.jsonl`) | 10,000 | 10,000 | 0 | 0 | 0 |

The ids in the 10,842 and 24,477 pools are all MURI-IT, all `multilingual`:

| id | language | tier | copies |
|---|---|---|---|
| `muri:88ad9e3b75671df437424fde` | bre | 1 | 21 |
| `muri:6a638a9c14b473f14ab7d08e` | bre | 1 | 2 |
| `muri:82192bfb3f159f7c8540f333` | dzo | 1 | 3 |
| `muri:dc491bbabe55077532b66523` | dzo | 1 | 2 |
| `muri:b7c0775f3b400fff6766e312` | bak | 2 | 3 |

**Surplus by group (10,842):**
- tier 1: 24 surplus (500 rows → 476 unique);
- tier 2: 2 surplus (500 → 498);
- multilingual: 26 surplus (1,995 → 1,969).

**37,090:** `hard_coded_18` ×2. Source `ai2-adapt-dev/tulu_hard_coded_repeated_10`; srd, tier 0,
`other`. None of the decisive or control languages is involved in any pool.

### Would any paper number change?

There are two separate mechanisms.

**(a) The audit's id join, which overcounts.** In `audit_metrics._counts`,
`kept_mask = df["id"].isin(set(selected_ids))` marks *every* copy of a selected id as kept. When a
selector keeps 1 of the 21 Breton copies, the audit counts 21.
- I recomputed all 615 cells of `audit_representation_ratio_N10842.csv` from the shipped
  selections. The current method reproduces the released table exactly (615/615 at 3 dp).
- I then recounted with each selected entry counted once (`A1b_dupid_rr_impact_N10842.csv`).

| selector | cells | change at 3 dp | change at 2 dp | max \|ΔRR\| |
|---|---|---|---|---|
| random | 75 | 60 | 46 | 0.380 |
| rdsplus | 75 | 11 (all at 50%) | 2 | 0.026 |
| ifd, perplexity-low/high/mid, quality, semdedup | 465 | 0 | 0 | 0 |

The deterministic selectors give all copies the same score, so they keep all or none of them, and
the overcount cancels. Random and RDS+@50% keep only some copies.

Largest changes:

| cell | released | corrected |
|---|---|---|
| random, tier 1, 5% | 1.337 | **1.080** |
| random, tier 1, 10% | 1.433 | **1.054** |
| random, tier 1, 25% | 1.208 | 1.078 |
| random, multilingual, 5% | 1.056 | 0.999 |
| random, multilingual, 10% | 1.102 | 1.021 |
| rdsplus, tier 1, 50% | 1.514 | 1.488 |

**Effect on the paper:**
- **Figures 1–2** (`fig1_rr_skill_b0.05.csv`, `fig2_rr_resource_b0.05.csv`): **15 plotted values
  change**. Every random bar moves: 6 on the resource-tier figure, 9 on the skill figure. No
  other selector's bar moves.
  - The visible change is the random tier-1 bar (1.34 → 1.08).
  - The other random bars shift by about +0.01. This is because the corrected total kept is 542
    rather than ~549.
- **Audit RR table:** 71 of 615 cells change at 3 dp.
- **Text:** any claim of the form "random sits near 1" gets *stronger* after the fix. Any claim
  that quotes random's tier-1 value needs the corrected number.

**(b) Pool composition, which counts surplus rows.**
- **Table 1** (10,842 pool composition): N, tier-1, tier-2 and multilingual counts include the 26
  surplus rows. These change only if the pool is deduplicated.
- **Table 2** (judge rating by tier) averages over rows (`pool_row_idx`), so tier 1 contains one
  Breton example 21 times. The per-example judge scores (`quality_scores.pkl`) are not on disk, so
  the deduplicated mean is **MISSING**. The bounds from ratings in [1, 5]:
  - tier 1: 2.214 → between 2.074 and 2.275;
  - tier 2: 3.100 → between 3.093 and 3.108.
- **Tables 3 and 5** (Round-4 downstream): **no measured number changes**.
  `materialize_round4.py:68` deduplicates selected ids, so each trained subset contains each
  example at most once and can be smaller than k:

| trained cell | selected | unique (trained before the validity filter) |
|---|---|---|
| perplexity-high @10/25/50% | 2,448 / 6,119 / 12,238 | 2,427 / 6,098 / 12,215 (−21 / −21 / −23) |
| perplexity-low @25/50% | 6,119 / 12,238 | −3 / −3 |
| random @10% (s0, s1, s2) | 2,448 | −1 each |
| random @25% | 6,119 | −2 / −6 / −3 |
| random @50% | 12,238 | −13 / −18 / −10 |
| quality, all budgets | — | 0 |

  The dropped rows are Breton, Dzongkha and Bashkir copies, none of which is evaluated. So the
  reported metrics describe what was actually trained. Only a stated subset size of "k = 2,448"
  for perplexity-high@10% is off, by 21 (0.9%).
  `rr_24477_trained_subsets.csv` was computed from the trained rows and is unaffected.
- **Stage C (Tables 6–7, §6.6):** 1 surplus row out of 37,090. At most 1 row per subset (≤0.03% of
  3,709), in tier 0 / `other`, which no floor protects. No printed number can change at the
  reported precision.

## 2. Phase 2 row count: 2,419 vs 2,239

**Rows affected:** 180, the gap between the summary's count and the file.

| version of `stagec/phase2/results.parquet` | rows |
|---|---|
| `e4954c0` (2026-08-08, first commit) | 2,239 |
| `97f75d9` (2026-08-23) | 2,239 |
| `493bdf3` (2026-11-28, copy-bug fix) | 2,239 |
| PHASE2_SUMMARY.md (`b539d1d`, 2026-08-10) states | 2,419 |

No committed version ever had 2,419 rows. The summary was written against a server-side parquet
with 180 additional rows, and those rows never reached git.

**Which rows they are** cannot be determined from disk. The local parquet contains **no SemDeDup
cell at all**: 0 rows in `results.parquet`, `matrix/eval` and `matrix/eval_skill`. Yet
PHASE2_SUMMARY prints SemDeDup GSM8K none / proportional / absolute = 0.297 / 0.390 / 0.302, so
the Wave-2 SemDeDup cells are the leading candidate. The reseeded `perplexity-high` s1 would
replace rows rather than add them.

**Would any paper number change?** Correcting the count changes nothing. But I checked every value
in PHASE2_SUMMARY's skill-necessity table against the local parquet:
- **Match:** perplexity-low / perplexity-high / quality IFEval (none, proportional, absolute), and
  perplexity-high GSM8K none and proportional.
- **Not reproducible locally:**
  - SemDeDup GSM8K row: no rows on disk.
  - perplexity-high GSM8K absolute: 0.407 in the summary vs 0.398 locally (pre-reseed s1; see
    integrity item 2).

Both feed Tables 6–7. A table regenerated from the local parquet would **lose** the SemDeDup row,
not show different numbers.
