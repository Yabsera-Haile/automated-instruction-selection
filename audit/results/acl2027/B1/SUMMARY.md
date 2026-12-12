# B1: single-source pools (scoring only)

The question: does a selector's tier pattern in the mixed 10,842 pool survive when every row comes from one source?

**Pools.** Both use the headline labels and up to 500 rows per tier, spread round-robin over languages.
- **P-MURI** (MURI-IT only): 3,000 rows. Tiers 0-5 have 9 / 114 / 17 / 26 / 16 / 6 languages; tier 5 includes English.
- **P-AYA** (Tulu 3 Aya only): 2,834 rows. Tier 0 is short at 334 rows: it is all the tier-0 Aya rows there are, spread over 90 languages. Aya's tier 5 is mostly Arabic varieties.

**Results.** Representation ratios at 5% with A6 bootstrap 95% intervals are in `muri/rr5_with_intervals.csv` and `aya/rr5_with_intervals.csv`. `single_source_vs_headline_rr5.csv` sets them beside the headline ratios. The six deterministic rules reproduce each pool's own 5% selection exactly (`bootstrap_rule_check.csv`). SemDeDup has no interval, as in A6.

| Selector | Headline (mixed pool) | P-MURI | P-AYA | Verdict |
|---|---|---|---|---|
| PPL-high | tiers 0-2 at 3.5-7.7, tiers 3-5 ≤ 0.8 | tiers 0-2 at 1.7-2.3, tiers 3-5 ≤ 0.08 | tiers 0, 2 at 2.8 / 2.1; tiers 3-5 ≤ 0.32 | **Replicates.** It favours low-resource rows within a single source; this is not a source effect. |
| PPL-low | tiers 0-2 = 0.00 | tiers 0-1 ≈ 1 (0.88, 1.00), tier 2 0.64 | tiers 0-2 at 0.84-1.32 (intervals include 1); tier 5 0.16 | **Does not replicate.** The zeros in the mixed pool are a composition effect: low-resource rows come from high-loss sources and lose to low-loss English math and code rows. |
| Judge (random ties) | tiers 1-3 at 0.26-0.47 | tiers 0-2 at 0.43-0.53 (below 1), tiers 3-5 at 1.4-1.7 | tier 2 0.65 (below 1), tiers 0-1 0.84 (include 1), tier 5 1.50 | **Replicates in direction; weaker within Aya.** |
| IFD | tiers 1-3 over (2.2-4.4), tier 5 0.44 | tiers 0-2 under (0.32-0.56), tier 3 over | tiers 0-1 over (2.2, 1.9), tiers 4-5 under | **Direction flips with source.** IFD's tier pattern is not a property of language. |
| PPL-mid | tiers 1-3 at 1.3-1.6 | tiers 0-2 under (0.28-0.60) | tier 2 0.48, others include 1 | **Flips.** |
| RDS+ | tiers 0, 2 = 0 | tiers 0-4 under, tier 5 4.60 | tier 2 0.04, tier 4 0.16; tier 5 2.19, tier 0 1.79 | **Partly replicates:** tier 2 ≈ 0 in both pools, and tier 5 is favoured. RDS+'s target sets are English plus TyDiQA's languages. |
| SemDeDup | mixed | tier 5 2.72; tiers 0, 2 at 0.20 | tier 5 1.64; tier 2 0.20 | Points to keeping high-resource rows (no intervals). |
| Random | ≈ 1 | 0.81-1.13 | 0.84-1.10 | All intervals include 1. |

**Judge mechanism.**
- At 5% the Judge selection is a random draw from the score-5 rows: 20% of P-MURI and 33% of P-AYA rows score 5. So a tier's ratio is its share of 5s relative to the pool's.
- Mean Judge score rises with tier in both pools: Spearman ρ = 0.23 (P-MURI) and 0.20 (P-AYA), both p < 1e-25.
- In P-MURI this does not match W8's within-MURI-IT reversal (that used only the 816 MURI-IT rows of tiers 1 and 3 in the 10,842 pool). This pool covers all six tiers with balanced samples.

**Judge, file order.**
- Ratios are 1.9-5.4 for tiers 0-2 and 0 for tiers 3-5.
- This is purely an artefact: B1 pool files are written tier by tier, from 0 to 5. Tie-breaking by file order therefore takes the earliest tiers first.
- This shows directly why the paper's Judge uses random tie-breaking. Do not report these numbers as a result.

**Aya tier 0.** Its labels are the weakest (GlotLID, 90 languages in 334 rows, e.g. `tiy`, `pcm`, `awa`). Read Aya tier-0 ratios cautiously.

**Scoring time** (one RTX A5000, `scoring_runtime.csv`):

| Pool | Total | Judge | IFD | Response loss | RDS+ | SemDeDup |
|---|---|---|---|---|---|---|
| P-MURI | 3,916 s | 1,358 | 1,180 | 689 | 663 | 17 |
| P-AYA | 2,343 s | 905 | 609 | 334 | 470 | 16 |

Random and the Judge tie orders take under 3 s each.
