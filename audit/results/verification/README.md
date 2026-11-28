# Verification exports (2026-11-28)

Computed on CPU from files already in `audit/results/`; no new training or evaluation.

| File | What it is | Source |
|---|---|---|
| `../acl2027/A1/sd_recomputed_all_cells.csv` (moved) | Every multi-seed cell × metric (283 rows): per-seed values, mean, sample SD (`sd_ddof1`) and population SD (`sd_ddof0`). `flag` marks rows that need care. | R4 `round4_results.parquet`; Stage C `phase2/results.parquet`; Part B code/XSTest parquets; `crossmodel/results.parquet`. Macros = unweighted mean of the per-language values for each seed. |
| `../acl2027/A1/rr_24477_trained_subsets.csv` (moved) | Representation ratio and kept count by tier and skill for random (s0), perplexity-low, perplexity-high and quality at 10% and 25%. | The trained cells' subset files in `stageb/gemma-3-4b-pt/round4/subsets/`. |
| `../acl2027/A1/rr_37090_random_b10_regenerated.csv` (moved) | Same for Stage C random at 10%, seeds 0–2 (tier, skill, language). | **Rebuilt**, not read: `random.Random(seed).sample` over the quality-gated `stagec_pool.jsonl`, the same code as `materialize_stagec_variants.py`. The trained subset files are on the server. |
| `v4_quality_ifeval_provenance.csv` | All four IFEval metrics for every quality cell and the base, one row per raw lm-eval output. | `phase2/matrix/eval_skill/work/*/ifeval/**/results_*.json`. |

## SD convention
Reported SDs in the summaries and the release package use **population SD (ddof=0)**, except
`ROUND4_SUMMARY.md`, which uses sample SD (ddof=1). Both are in the CSV.

See `../acl2027/A1/integrity_notes.md` for the full list of known problems.

## Flagged rows
- `quality|skill|absolute@0.1`, decisive ppl macro: **corrected here**. `phase2/results.parquet` holds a
  copy of `quality|language|absolute@0.1` (27.04), a side effect of patch `97f75d9`. The values here
  (33.60 / 33.79 / 33.61) come from `phase2/matrix/eval/results.parquet`. The parquet itself is not yet fixed.
- `perplexity-high|skill|absolute@0.1`, all 10 metric rows: s1 is the **pre-reseed** outlier run. The
  reseeded s1 was collected in A2 and applied: decisive 27.71 ± 0.51 (population SD; 0.63 is the sample SD). See ../acl2027/A2/README.md.
