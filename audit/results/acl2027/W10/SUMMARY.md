# W10: paper tables regenerated and diffed against main.tex

`python -m audit.paper.tables` regenerates every table from `audit/results/acl2027/` (plus the Stage B/C result
parquets they cite). When `paper/main.tex` exists, it then diffs every numeric table in it
(`audit/paper/table_diff.py`). The paper-layout generators are `tab_*` in `tables.py` (`PAPER_TABLES` maps each
`\label` to one), written to `tables/tab_*.csv|.tex`. `main.tex` was read, not edited, and is not committed.

**How a cell is checked.** Each cell is split into roles (value, ± SD, interval or range, p, n, extra numbers in
order). Every role the paper prints is compared with the regenerated full-precision value. A mismatch means
|regenerated − paper| is more than half a unit of the paper's last printed digit. Bold is checked where the
table defines it: `tab:rr` (≤ 0.10), `tab:ci` and `tab:singlesource` (interval excludes 1). The star in
`tab:source` is checked as "95% interval excludes 0". A planted-error run caught a removed bold and a removed
star.

## FREEZE re-run (Dec 31 main.tex, commit tagged `acl2027-freeze`)

**Result: 840 cells in 15 numeric tables. All 840 match: 0 mismatches, 0 unmatched, bold and stars all agree.**
`mismatches.csv` is empty (header only).

- **Skipped tables.** `tab:selectors` and `tab:licenses` are skipped; they hold model names and license ids, not results.
- **New generators.** `tab:llama` (16 cells) is now regenerated from `C2/language_pool_gemma_vs_llama.csv`, and
  `tab:families` (12 cells) from `C4/language_pool_models.csv` (held-out ppl means).
  - `tab:families` is printed transposed: its rows are the four contrasts and its columns the three families.
  - Its percentages compare the rounded paper value with the full-precision ratio. For example, Gemma's 29% is 28.9%,
    and its +34% is 33.5%.
- **The five double-rounding values of the Dec 18 run are corrected in the paper.** They were the 4 `tab:rr` cells and
  `tab:allocation` Judge, UniMax grouped, Control ppl.

## Dec 18 run (superseded)

828 cells in 14 tables: 823 matched and 5 were mismatches, all from double rounding:

| table | row | column | paper | regenerated | source |
|---|---|---|---|---|---|
| tab:rr | PPL-high | Safety | 0.04 | 0.03 (0.0349) | pilot selections → `tables/audit_rr5_long.csv` |
| tab:rr | SemDeDup | Sci. | 3.38 | 3.39 (3.3854) | same |
| tab:rr | SemDeDup | Other | 1.42 | 1.43 (1.4254) | same |
| tab:rr | RDS+ | tier 3 | 0.95 | 0.96 (0.9551) | same |
| tab:allocation | Judge, UniMax grouped | Control ppl | 27.70 | 27.69 (27.6949) | `B2/b2_per_seed.csv` |

The paper had taken these five from 3-decimal intermediate files whose values ended in 5. All are corrected in the
Dec 31 paper.

Files: `table_diff.csv` (one row per checked cell: table, row, column, paper value, regenerated value, source,
status, detail) and `mismatches.csv` (the non-matching rows; none in the FREEZE run).
