# A4b — Quality ("Judge") selector: pool-order tie-break vs random tie-break

The quality selector ranks integer 1–5 judge ratings with a stable sort, so equal ratings keep
**pool order**, and MURI-IT rows sit at the end of every pool. This compares the actual
selections (pool order) with **1,000 seeded random tie orders** (`random.Random(seed)`,
seeds 0–999). Each random result is reported as the mean and the 2.5/97.5 percentiles.

- **Code:** `audit/selectors/tie_break.py` holds the reusable option (`tie_break="pool_order" |
  "random"`, plus `seed`).
- **Quality selector:** `audit/selectors/run_quality.py` takes `--tie_break pool_order|random` and
  `--tie_seed N`. The default is `pool_order`, which reproduces all five released 10,842 quality
  selections exactly, order included.
- **Counterfactual:** `audit/metrics/tiebreak_counterfactual.py` uses the selectors' own code
  paths; only the order of tied rows changes.
- **Target languages:** the 7 decisive languages (ceb, hau, kir, mlt, plt, som, zul).

## Files
- `tiebreak_counterfactual.csv`: parts (a)–(c).
  - `actual_pool_order` is the trained selection.
  - `random_mean` / `random_p025` / `random_p975` are the random tie orders.
  - `n_rated5_in_pool` is the number of target-language rows rated 5 in the pool.
  - `metric` is either `target_rows_kept` or `selected_ids_changed_vs_actual`.
- `rr_quality_random_tiebreak_N10842.csv`: part (d). Every quality representation ratio
  (6 tiers + 9 skills × 5 budgets, unique ids), pool order next to random (mean, 2.5/97.5).
  The pool-order column equals `A1c/rr_unique_N10842.csv` (75/75).

## (b) 37,090 correction pool, no floor — target rows kept

The pool has 900 target-language rows rated 5.

| | 10% (k = 3,709) | 2% (k = 742) |
|---|---|---|
| Pool order (trained) | **0** | **0** |
| Random tie-break | **208** [185, 230] | **42** [30, 54] |

Per language at 10% (random): mlt 55, som 39, plt 38, hau 33, kir 25, zul 12, ceb 6.

## (c) 37,090, language-axis floors — does pool order change which rows fill the quota?
- **How many: no.** The quota fixes the count (proportional 110 per language at 10%, 22 at 2%;
  absolute 500).
- **Which: yes.** All target-language rows are MURI-IT, so the *MURI-last* effect does not apply
  inside a quota. But ties *within* MURI-IT are still broken by MURI file order:

| Condition | Target ids that differ from the trained selection (of the quota) | Whole selection |
|---|---|---|
| proportional @10% | 223 [208, 237] of 770 (29%); kir 0 (its quota of 110 equals its 110 five-rated rows) | 2,551 of 3,709 |
| absolute @10% | 479 [460, 499] of 3,500 (14%); zul 145, hau 81, kir 80 | 685 of 3,709 |
| proportional @2% | 111 [103, 118] of 154 | 673 of 742 |
| absolute @2% | 479 of 3,500 (the floor overspends the 2% budget, so the selection is the quotas) | — |

Every one of the 1,000 seeds changes at least one id in every condition (except kir at
proportional 10%).

## (d) 10,842 audit pool, 5% — quality ratios, pool order vs random tie-break

Random tie-break values are mean [2.5, 97.5].

| Group | Pool order (paper) | Random tie-break |
|---|---|---|
| tier 0 | 0.758 | 0.566 [0.319, 0.838] |
| tier 1 | 0.000 | 0.110 [0.000, 0.252] |
| tier 2 | 0.281 | 0.343 [0.160, 0.561] |
| tier 3 | 0.515 | 0.691 [0.375, 1.031] |
| tier 4 | 1.347 | 1.027 [0.674, 1.431] |
| tier 5 | 1.118 | 1.129 [1.097, 1.161] |
| multilingual | 0.456 | 0.467 [0.355, 0.588] |
| instruction-following | 2.157 | 1.527 [1.011, 2.157] |

All tiers, skills and budgets are in the CSV.

## (a) 24,477 language pool — PENDING (server)
The judge scores for this pool are not in git, so the random tie-break cannot be computed
locally. Collector item 9 (`--items 9 --out_dir audit/results/acl2027/A2c`) fetches them, and
`python -m audit.metrics.tiebreak_counterfactual --parts a` then appends part (a).

Already known from tracked selections, without scores:

| 10% / 25% | Target rows kept (of 14,000 target rows in the pool) |
|---|---|
| quality, pool order (trained) | **0** / 1,057 |
| Random (seeds 0, 1, 2) | **1,421, 1,424, 1,387** / 3,468 (s0) |

## Verdict (three lines)
1. On the 24,477 language pool at 10%, quality keeps **0** target-language rows against
   ~1,411 for Random. *The random-tie-break count is pending the server scores (part a).*
2. On the 37,090 pool with no floor, random tie-breaking alone would add **208 [185, 230]**
   target rows at 10% (42 at 2%) where the trained selection has 0. That is about a seventh of
   Random's level: ratings still keep quality well below Random, but the exact zero comes from
   pool order.
3. Floors fix *how many* target rows enter; pool order still changes *which* ones (14–29% of the
   quota ids). The 10,842 audit's tier-1 zero becomes 0.11 [0, 0.25], and tier 0's 1%→25% decline
   disappears. The paper should print both columns.
