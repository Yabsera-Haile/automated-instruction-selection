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

**Result: 828 cells in 14 tables (every numeric table except `tab:selectors`, which has none). 823 match,
5 mismatch, 0 unmatched.** Bold and stars all agree.

| table | row | column | paper | regenerated | source |
|---|---|---|---|---|---|
| tab:rr | PPL-high | Safety | 0.04 | 0.03 (0.0349) | pilot selections → `tables/audit_rr5_long.csv` |
| tab:rr | SemDeDup | Sci. | 3.38 | 3.39 (3.3854) | same |
| tab:rr | SemDeDup | Other | 1.42 | 1.43 (1.4254) | same |
| tab:rr | RDS+ | tier 3 | 0.95 | 0.96 (0.9551) | same |
| tab:allocation | Judge, UniMax grouped | Control ppl | 27.70 | 27.69 (27.6949) | `B2/b2_per_seed.csv` |

**All five have one cause: double rounding.** The paper took these values from 3-decimal intermediate files
(`W5/rr5_paper_layout.csv`: 0.035, 3.385, 1.425, 0.955; `B2/b2_comparison.csv`: 27.695). Each of those ends in
5, and the true values lie on the other side of the rounding boundary. Use the regenerated values. The text
repeats one of them: §4 says "science (3.38)", which should be 3.39. PPL-high Safety stays bold at 0.03.

Files: `table_diff.csv` (one row per checked cell: table, row, column, paper value, regenerated value, source,
status, detail), `mismatches.csv` (the 5 rows).
