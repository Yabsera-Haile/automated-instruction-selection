# C1: the audit at 10× scale (100k pool)

Question: does selection behaviour measured on the 10,842 pool hold in a pool built the same way but ten times larger?

## Pool (`pool_manifest.json`)

The pool uses the 10,842 pool's recipe with every size multiplied by 10:
- a seeded reservoir sample of 100,000 Tülu 3 rows (b14afda6, seed 42);
- MURI-IT (4987fc82) top-ups of Joshi buckets 0–2 to 5,000 each, with at most 1,500 rows per config;
- labels from pinned GlotLID v3 with the headline labelling `lang2tax_muri_config_flagged`.

| | 10,842 pool | 100k pool | ratio |
|---|---|---|---|
| rows | 10,842 | 108,616 (100,000 Tülu + 8,616 MURI-IT) | 10.0 |
| unique ids | 10,816 | 108,607 | 10.0 |
| tier 0 / 1 / 2 | 30 / 1,061 / 188 | 224 / 10,625 / 1,610 | 7.5 / 10.0 / 8.6 |
| tier 3 / 4 / 5 | 397 / 408 / 8,474 | 4,488 / 3,999 / 84,980 | 11.3 / 9.8 / 10.0 |
| unlisted / unidentified | 22 / 236 | 278 / 2,403 | 12.6 / 10.2 |
| instruction following / science / other | 296 / 112 / 56 | 3,167 / 1,035 / 566 | 10.7 / 9.2 / 10.1 |
| math / multilingual / code | 3,494 / 1,969 / 1,501 | 35,634 / 19,380 / 15,203 | 10.2 / 9.8 / 10.1 |

- **Injection quotas were met exactly:** 1,744 / 4,800 / 2,072 for buckets 0 / 1 / 2.
- **Build time:** 735 s (reservoir 264 s, injection 320 s).
- **1× construction check** (`construction_check_1x.json`): rerunning the injection at the original sizes against the 10,842 pool's own Tülu rows reproduces its quotas exactly (184 / 483 / 175). It recovers 814 of the 816 unique MURI-IT ids, with the same configs. The 10,842 pool's 26 repeated MURI-IT rows (bre 21, bod 3, bak 2) predate the rule that skips repeats.

## Scoring (one RTX A5000; `scoring_runtime.csv` as recorded, RDS+ and Judge from `scoring_runtime_reconstructed.csv`)

| Selector | Model | Time | ms per row |
|---|---|---|---|
| Random (3 seeds) | – | 3 s | – |
| PPL-high / low / mid (one pass) | Qwen2.5-1.5B | 6.76 h | 224 |
| IFD | Qwen2.5-1.5B | 10.64 h | 353 |
| RDS+ | Llama-2-7b-hf | 5.37 h, reconstructed: the pool index took 18,759 s, the 3 query sets up to the crash 194 s, and the 2 query sets plus selection after the restart 380 s. The crashed tydiqa attempt is excluded because its end time was not logged. | 178 |
| SemDeDup | RDS+ embeddings | 976 s | 9.0 |
| Judge (+ 3 random-tie variants) | Qwen2.5-7B-Instruct | 9.43 h, reconstructed (from the end of SemDeDup to the scores file being written). This is an upper bound: it includes downloading the model (~15 GB) and loading it. The random-tie variants reuse the scores (3 s each). | ≤ 313 |

## Agreement of representation ratios, 10,842 → 100k (`agreement.csv`, `fig_rr_10k_vs_100k.png`)

There is one point per selector × group × budget (1/5/10/25/50%). Random and Judge (random ties) are means of 3 seeds. A class is eroded (< 0.8), neutral or amplified (> 1.25).

| Axis | Scope | Points | Pearson r | Spearman ρ | Median abs. change | Same class |
|---|---|---|---|---|---|---|
| resource tier | groups ≥ 50 rows in the 10,842 pool | 240 | 0.97 | 0.93 | 0.064 | 89% |
| resource tier | all groups | 320 | 0.92 | 0.80 | 0.089 | 82% |
| skill | groups ≥ 50 rows (all skill groups qualify) | 360 | 0.97 | 0.94 | 0.040 | 92% |

Per selector, on tiers with ≥ 50 rows:
- Spearman ρ is 0.92–0.99 for PPL-high, PPL-low, IFD, SemDeDup and Judge.
- PPL-mid is 0.80 and RDS+ 0.80.
- Random's ρ (0.24) is not meaningful, because all its ratios sit near 1.

## The headline patterns at 5% and 10% (`rr_tier_10k_to_100k.csv`, `rr_skill_10k_to_100k.csv`)

| Selector | Tier 1 @5% | Tier 2 @5% | Tier 1 @10% | Tier 2 @10% |
|---|---|---|---|---|
| PPL-high | 7.75 → 7.52 | 5.63 → 7.28 | 5.48 → 5.30 | 6.40 → 6.19 |
| IFD | 4.35 → 4.19 | 2.24 → 2.00 | 2.86 → 3.02 | 1.76 → 1.71 |
| PPL-low | 0.00 → 0.01 | 0.00 → 0.00 | 0.00 → 0.01 | 0.00 → 0.00 |
| SemDeDup | 0.23 → 0.22 | 0.53 → 0.26 | 0.23 → 0.18 | 0.37 → 0.23 |
| Judge (random ties) | 0.26 → 0.29 | 0.25 → 0.36 | 0.27 → 0.28 | 0.34 → 0.36 |
| RDS+ | 0.96 → 0.84 | 0.00 → 0.06 | 0.73 → 0.60 | 0.21 → 0.09 |
| Random | 1.07 → 1.02 | 0.81 → 1.11 | 1.03 → 1.02 | 0.96 → 1.09 |

Skills at 5%:
- **Unchanged near zero:**
  - PPL-high: math 0.00 → 0.00, code 0.00 → 0.00.
  - PPL-low: instruction following 0.00 → 0.03, multilingual 0.00 → 0.00.
  - SemDeDup: math 0.01 → 0.01.
- **Amplification preserved:**
  - PPL-high: multilingual 5.21 → 5.33.
  - PPL-low: math 2.98 → 2.88.
  - SemDeDup: instruction following 3.78 → 4.19.
- **Judge:** instruction following 1.28 → 1.38; multilingual 0.42 → 0.43.

**Judge in file order (sensitivity):** the tie-break artifact reappears at scale, because MURI-IT is again appended after the Tülu rows. Tier 1 @5% is 0.17 in file order against 0.29 with random ties, and 0.19 against 0.28 @10%.

## Where it changes

- **56 of 600 big-group points change class.**
- **No flips in tiers 1 or 5 at any budget.**
- **Tier 2 flips only from neutral to amplified:** PPL-mid at 10%, and IFD and RDS+ at 25%. None go from eroded to amplified or the reverse.
- **The other flips concentrate in:**
  - tiers 3, 4 and unidentified, where most ratios sit near the 0.8 / 1.25 class lines;
  - the 1% budget;
  - the 56-row "other" skill group.
- **RDS+ moves most.** It depends on its five query sets, whose nearest neighbours change in a larger pool:
  - tier 1 @10% 0.73 → 0.60;
  - tier 4 @10% 1.03 → 1.98;
  - tier 3 @1% 2.27 → 0.20.
- **Tier 0** (30 rows in the 10,842 pool) and "unlisted" (22) are noisy, as expected. The paper already declines to interpret tier 0.

## Reading

1. **The audit's findings are not a small-pool artifact.** For every group with at least 50 examples, the 100k ratios rank like the 10,842 ratios (ρ 0.93 tiers, 0.94 skills), and about 9 in 10 points keep their class.
2. **Every headline pattern survives the tenfold increase:** PPL-high and IFD amplify tiers 1–2; PPL-low, SemDeDup and Judge erode them; PPL-low keeps zero target-tier and instruction-following data. This holds at 5% and at 10%.
3. **The least stable selector is RDS+,** the only one whose scores depend on external query sets. Its tier-1 erosion deepens at scale (0.73 → 0.60 at 10%).
4. **Cost:** scoring all 108,616 rows takes about 32.5 h on one A5000. Per row: perplexity 224 ms (6.8 h), IFD 353 ms (10.6 h), RDS+ 178 ms (5.4 h, mostly embedding the pool), Judge at most 313 ms (9.4 h, including the model download), SemDeDup 9 ms (on the RDS+ index).

No paper edits were made in this step.

## Files

- `pool_manifest.json`, `construction_check_1x.json`, `crosswalk_added.csv`: pool construction.
- `pool_composition_10k_vs_100k.csv`: unique rows per group in both pools.
- `rr_100k_per_seed.csv`: 100k ratios per selector × group × budget × seed.
- `rr_10k_vs_100k.csv`: the comparison, with classes and a small-group flag.
- `rr_tier_10k_to_100k.csv`, `rr_skill_10k_to_100k.csv`: wide tables, "10k → 100k (Δ)".
- `agreement.csv`, `fig_rr_10k_vs_100k.png`: agreement statistics and scatter.
- `scoring_runtime.csv`: as recorded by the runner. Its RDS+ (380 s) and Judge (3 s) rows cover only the resumed runs.
- `scoring_runtime_reconstructed.csv`: RDS+ and Judge times reconstructed from `c1.log` and file timestamps, with the derivation.
