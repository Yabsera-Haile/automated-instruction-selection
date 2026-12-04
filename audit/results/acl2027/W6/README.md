# W6 — tables and figures in the paper's conventions

- **Conventions applied:** Judge = random tie-break (B6/B6b); labels = `lang2tax_muri_config_flagged`; ‡ marks n = 5 cells.
- **What moved:** the pool-order Judge cells moved to "Judge, file order (released)" sensitivity rows (floor recovery, language downstream, skills) and to a column in `audit_rr5`. The figures show a single Judge line, the mean of 3 tie orders, and have no title.
- **Every changed cell:** `changed_cells.csv`, 237 entries (table, row, column, before, after). The entries cover rows added or removed, Judge values replaced by random-tie values, Random@10% and @2% now n = 5, and the figure data.
- **Headline changes:** Random@10% 29.10 → 29.45 ± 0.71‡; Random@2% 32.41 → 32.50 ± 0.69‡.

| Judge cell (target-language ppl) | was (file order) | now (random ties) |
|---|---|---|
| no floor @10% | 35.52 | 32.03 |
| proportional @10% | 31.14 | 30.61 ± 0.26‡ |
| absolute @10% | 27.04 | 27.12 |
| no floor @2% | 34.82 | 34.20 ± 0.57‡ |
| proportional @2% | 31.70 | 32.36 |
| absolute @2% | 26.78 | 27.09 |
| Round 4 @10% | 35.54 | 30.46 |
| Round 4 @25% | 30.23 | 29.61 |
| skill absolute (target-language ppl) | 33.67 | 31.75 |

- **PHASE2_SUMMARY reworded:**
  - Judge headline numbers are random-tie, with file order in parentheses.
  - perplexity-low comparisons are now against the n = 5 Random baselines (proportional@10% 29.21 vs 29.45, p = 0.59; proportional@2% 31.71 vs 32.50, p = 0.079).
  - The math-floor finding now reads: "the floor fills in the selector's own order, so its content (85% vs 30% GSM8K-style) depends on the selector".
