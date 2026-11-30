# A6 — bootstrap intervals for the 10,842 audit representation ratios

`rr_bootstrap_ci.csv` has, per selector × group × budget (5%, 10%): the 2.5 / 50 / 97.5 percentiles, the bootstrap mean, the share of resamples with RR = 0, and whether the interval excludes 1.
- **Groups:** the A5c headline tiers (`lang2tax_flagged_to_unidentified`: 0–5, unlisted, unidentified) and the skills.
- **Reference columns:** `rr_point` is the rule applied once to the unique pool; `rr_reported_a5c` is the paper's value.

Code: `python -m audit.metrics.bootstrap_rr --n_boot 1000` (`audit/metrics/bootstrap_rr.py`, seed 0).

## Method
- **Resampling unit:** the 10,816 unique ids (A1c), drawn with replacement 1,000 times. Duplicated draws count as separate items; rows keep pool order within a resample.
- **Selection:** in each resample, each selector's own rule is re-applied to its saved scores (`A2/derived/scores_N10842.csv`), keeping k = round(b · n).
- **Rule check:** every rule reproduces the released selections exactly, as a set and in order, at all five budgets on the original rows.
  - quality: judge score, stable sort, so ties keep pool order. Also reported with random ties per resample.
  - perplexity-low / -high / -mid: NLL; mid keeps the central k.
  - IFD: drop IFD ≥ 1, keep the highest.
  - RDS+: round-robin over 5 tasks. Closed form: an item enters at min over tasks of (rank × 5 + task index).
- **Random:** analytic, Hypergeometric(10,816, K_g, k); no resampling.
- **SemDeDup:** skipped, because its selection depends on the pool itself. No selector is MISSING; every score is saved.
- **Point vs paper:** `rr_point` differs from the paper's value by at most 0.36. The bootstrap runs on unique ids (k = 541 / 1,082), while the paper's selections ran on 10,842 rows with duplicates (k = 542 / 1,084; one MURI id appears 21 times). So a few items change sides of the cutoff, which matters only in small groups.

## What the intervals say (5%; 10% in the CSV)
- **perplexity-low's erosion is structural.** Tiers 0, 1 and 2, unlisted and multilingual are 0 in **every** resample (interval [0, 0]). Random, by contrast, keeps none of tier 0 with probability 0.17, so a zero there is not evidence on its own; perplexity-low's zero is.
- **quality excludes 1 on tiers 1–2:** tier 1 0.18 [0.08, 0.31], tier 2 0.25 [0.00, 0.53]. With random ties, tier 1 is 0.28 [0.14, 0.43] and tier 2 0.40 [0.09, 0.80]; both still exclude 1. Multilingual is 0.45 [0.33, 0.58].
- **perplexity-high over-selects:** tier 1 7.19 [6.75, 7.65], tier 2 8.41 [7.03, 9.60], multilingual 5.21 [5.01, 5.46].
- **RDS+:** tier 1 1.02 [0.79, 1.26] is consistent with 1, but tier 2 is 0 [0, 0.18] (0 in 85% of resamples) and tier 0 is 0 [0, 0].
- **perplexity-mid:** tier 2 1.08 [0.48, 1.70] is consistent with 1. The A5c correction (from 0 to ~1) is therefore not erosion.
- **Tier 0 (35 ids) and unlisted (28):** intervals span about 0 to 2 for most selectors, so their ratios cannot be interpreted. The exceptions are structural: perplexity-low and RDS+ give 0 in every resample, and perplexity-high gives 4.57 [1.82, 7.43].
- **Random (hypergeometric) band at 5%:** tier 0 [0, 2.86], tier 1 [0.76, 1.26], tier 2 [0.50, 1.58], unlisted [0, 2.86].
