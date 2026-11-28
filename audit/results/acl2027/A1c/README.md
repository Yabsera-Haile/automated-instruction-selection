# A1c — Representation ratios over unique example ids (2026-11-28)

## Definition (now the default)
Representation ratios count **unique example ids** in both numerator and denominator:

- pool_share(g) = unique ids in g / unique ids in the pool
- kept_share(g) = unique selected ids in g / unique selected ids

The definition is implemented in `audit/metrics/audit_metrics.py` (`counting="unique"`, the
default for every metric).

The old behaviour is kept behind a flag: `counting="rows"`, or `run_audit --counting rows`. In
legacy mode the export reproduces the released `audit_representation_ratio_N10842.csv` **byte for
byte**: `rows/rr_rows_legacy_N10842.csv`, checked with `cmp`.

**No pool, trained subset or selection file changed.** All 140 such files have identical SHA-256
before and after: `protected_files_unchanged.sha256`. Nothing was deduplicated or rewritten.

## Files

| file | what |
|---|---|
| `rr_unique_N10842.csv` | full audit table: 8 selectors × all budgets × 6 tiers + 9 skills; 615 rows; same columns and order as the released table |
| `rr_unique_N10842_budget_curve_resource_tier.png`, `rr_unique_N10842_budget_curve_skill.png` | the two budget-curve figures (RR vs budget, faceted by group) |
| `fig1_rr_skill_b0.05_unique.csv`, `fig2_rr_resource_b0.05_unique.csv` | the 5% slices in the released figure-CSV format |
| `group_sizes_unique.csv` | pool rows, unique ids and surplus rows per tier and skill (the "pool size" row of the 5% table) |
| `subset_sizes_unique_N10842.csv` | for each 5% selection: selected entries, unique selected ids, repeated entries, legacy kept rows |
| `before_after_b0.05_changes_2dp.csv` | every 5% cell whose RR changes at 2 dp (also listed below) |
| `before_after_all_cells.csv` | all 615 cells, before and after |
| `rr_24477_trained_subsets_unique.csv`, `rr_37090_random_b10_unique.csv` | re-exports of the A1 subset ratios under unique counting |
| `unique/`, `rows/` | `run_audit` tidy outputs for both modes |

**Reproduce:**

```
python -m audit.metrics.run_audit --metadata ../rarity-aware-selection/data/controlled_pool_metadata.parquet \
    --selections_dir ../rarity-aware-selection/data/selections --output_dir audit/results/acl2027/A1c/unique   # --counting rows for legacy
python -m audit.metrics.export_paper_tables --tidy audit/results/acl2027/A1c/unique/audit_results.parquet \
    --metadata ../rarity-aware-selection/data/controlled_pool_metadata.parquet \
    --selections_dir ../rarity-aware-selection/data/selections --out_dir audit/results/acl2027/A1c --tag unique_N10842
python -m audit.metrics.subset_rr --preset r4_24477 --out audit/results/acl2027/A1c/rr_24477_trained_subsets_unique.csv
python -m audit.metrics.subset_rr --preset stagec_random --out audit/results/acl2027/A1c/rr_37090_random_b10_unique.csv
```

## Unique sizes (10,842 pool)

**Pool:** 10,842 rows → **10,816 unique ids**.

| group | rows | unique ids |
|---|---|---|
| tier 1 | 500 | **476** |
| tier 2 | 500 | **498** |
| multilingual | 1,995 | **1,969** |

Every other tier and skill is unchanged.

**Unique subset size at 5%:**
- 542 for perplexity-low, perplexity-mid, quality, random (all 3 seeds), RDS+ and SemDeDup;
- **539** for IFD;
- **521** for perplexity-high.

## Scale of the change
- **Across all budgets:** 498 of 615 cells change at 3 dp and 217 at 2 dp.
- **Every selector moves a little,** because the denominators shrink: the pool to 10,816 and tier
  1 to 476.
- **Large moves are in tier 1 / multilingual,** where the repeated Breton, Dzongkha and Bashkir
  examples sit.
- **Compared with the A1b estimate:** A1b counted each selected entry once against *row*
  denominators. Here both sides are unique, so random tier 1 at 5% is **1.132**, not 1.080.

## Do the A1 subset ratios depend on duplicate counting?
Yes, slightly, and both are re-exported. The A1 originals are left in place as the legacy record.

- **24,477 trained subsets** (`rr_24477_trained_subsets.csv`):
  - The subset files are already id-unique (Round-4 materialization deduplicated ids), so kept
    counts are identical.
  - Only the pool denominators change:
    - tier 1: 2,350 → 2,326;
    - tier 2: 12,285 → 12,283;
    - multilingual: 15,648 → 15,622.
  - Max |ΔRR| = 0.009; 80 of 120 rows change at 3 dp and 14 at 2 dp.
- **37,090 Stage C random @10%** (`rr_37090_random_b10_regenerated.csv`):
  - `--counting rows` reproduces the A1 file exactly.
  - Unique counting changes only the denominators touched by the one repeated Tulu example
    (`hard_coded_18`, ×2): tier 0 970 → 969, skill `other` 149 → 148, language `srd` 3 → 2. That
    is 9 rows across 3 seeds.
  - Max |ΔRR| = 0.010; 11 of 909 rows change at 3 dp and 6 at 2 dp.
  - The denominator stays the full 37,090 pool, as in A1. The sample itself is drawn from the
    37,065 quality-gated ids. Switching the denominator to the gated pool would move tiny
    language groups by up to 0.66 (e.g. `cnr`). That is a separate definitional choice and was
    not made here.

## Before / after: every 5% cell that changes at 2 decimals (49 cells)
| selector | axis | group | RR before | RR after | Δ | kept before → after | pool before → after |
|---|---|---|---|---|---|---|---|
| ifd | resource_tier | 0 | 2.200 | 2.207 | +0.007 | 55 | 500 |
| ifd | resource_tier | 1 | 5.961 | 6.155 | +0.194 | 149 → 146 | 500 → 476 |
| ifd | resource_tier | 2 | 2.801 | 2.821 | +0.020 | 70 | 500 → 498 |
| ifd | resource_tier | 3 | 3.146 | 3.156 | +0.010 | 67 | 426 |
| ifd | resource_tier | 5 | 0.434 | 0.435 | +0.001 | 183 | 8442 |
| perplexity-high | resource_tier | 0 | 5.481 | 5.688 | +0.207 | 137 | 500 |
| perplexity-high | resource_tier | 1 | 5.361 | 4.928 | -0.433 | 134 → 113 | 500 → 476 |
| perplexity-high | resource_tier | 2 | 9.362 | 9.755 | +0.393 | 234 | 500 → 498 |
| perplexity-high | resource_tier | 3 | 0.141 | 0.146 | +0.005 | 3 | 426 |
| perplexity-high | resource_tier | 5 | 0.073 | 0.076 | +0.003 | 31 | 8442 |
| perplexity-mid | resource_tier | 1 | 3.001 | 3.144 | +0.143 | 75 | 500 → 476 |
| perplexity-mid | resource_tier | 3 | 2.207 | 2.202 | -0.005 | 47 | 426 |
| random | resource_tier | 0 | 1.054 | 1.064 | +0.010 | 26.7 | 500 |
| random | resource_tier | 1 | 1.337 | 1.132 | -0.205 | 34 → 27 | 500 → 476 |
| random | resource_tier | 2 | 0.977 | 0.988 | +0.011 | 24.7 | 500 → 498 |
| random | resource_tier | 3 | 0.865 | 0.874 | +0.009 | 18.7 | 426 |
| random | resource_tier | 4 | 1.001 | 1.010 | +0.009 | 24 | 474 |
| random | resource_tier | 5 | 0.985 | 0.995 | +0.010 | 421 | 8442 |
| rdsplus | resource_tier | 3 | 3.146 | 3.139 | -0.007 | 67 | 426 |
| semdedup | resource_tier | 4 | 3.503 | 3.494 | -0.009 | 83 | 474 |
| ifd | skill | instruction_following | 0.405 | 0.407 | +0.002 | 6 | 296 |
| ifd | skill | multilingual | 3.289 | 3.312 | +0.023 | 328 → 325 | 1995 → 1969 |
| perplexity-high | skill | chat | 0.311 | 0.322 | +0.011 | 19 | 1224 |
| perplexity-high | skill | instruction_following | 0.203 | 0.210 | +0.007 | 3 | 296 |
| perplexity-high | skill | multilingual | 5.164 | 5.208 | +0.044 | 515 → 494 | 1995 → 1969 |
| perplexity-high | skill | safety | 0.034 | 0.035 | +0.001 | 2 | 1190 |
| perplexity-high | skill | science | 0.536 | 0.556 | +0.020 | 3 | 112 |
| perplexity-low | skill | math | 2.989 | 2.981 | -0.008 | 522 | 3494 |
| perplexity-mid | skill | chat | 1.128 | 1.125 | -0.003 | 69 | 1224 |
| perplexity-mid | skill | code | 1.959 | 1.954 | -0.005 | 147 | 1501 |
| perplexity-mid | skill | general | 1.766 | 1.762 | -0.004 | 86 | 974 |
| perplexity-mid | skill | multilingual | 1.283 | 1.297 | +0.014 | 128 | 1995 → 1969 |
| quality | skill | code | 1.546 | 1.542 | -0.004 | 116 | 1501 |
| quality | skill | multilingual | 0.451 | 0.456 | +0.005 | 45 | 1995 → 1969 |
| random | skill | chat | 1.012 | 1.022 | +0.010 | 62.7 | 1224 |
| random | skill | code | 0.867 | 0.877 | +0.010 | 66 | 1501 |
| random | skill | general | 1.003 | 1.011 | +0.008 | 49.3 | 974 |
| random | skill | instruction_following | 1.019 | 1.034 | +0.015 | 15.3 | 296 |
| random | skill | math | 1.014 | 1.024 | +0.010 | 179.3 | 3494 |
| random | skill | multilingual | 1.056 | 1.010 | -0.046 | 106.7 → 99.7 | 1995 → 1969 |
| random | skill | safety | 1.023 | 1.034 | +0.011 | 61.7 | 1190 |
| random | skill | science | 1.058 | 1.069 | +0.011 | 6 | 112 |
| rdsplus | skill | general | 1.027 | 1.024 | -0.003 | 50 | 974 |
| rdsplus | skill | math | 1.729 | 1.725 | -0.004 | 302 | 3494 |
| rdsplus | skill | multilingual | 0.983 | 0.993 | +0.010 | 98 | 1995 → 1969 |
| semdedup | skill | general | 2.649 | 2.643 | -0.006 | 129 | 974 |
| semdedup | skill | multilingual | 0.682 | 0.689 | +0.007 | 68 | 1995 → 1969 |
| semdedup | skill | other | 1.429 | 1.425 | -0.004 | 4 | 56 |
| semdedup | skill | science | 3.393 | 3.385 | -0.008 | 19 | 112 |
