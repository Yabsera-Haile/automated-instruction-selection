# B8: does the content of the math floor explain SemDeDup's GSM8K failure?

## Cell

SemDeDup skill-axis absolute @10% on the 37,090 pool. Its 150 floor math rows are replaced, in place, by PPL-high's 150 math rows; everything else is unchanged.

Checks (`subset_report.json`), all passed:
- 3,709 rows
- the new math rows equal PPL-high's
- every non-math row unchanged
- 25 of the 150 math rows were already shared
- same subset for every seed

Training: seeds 0-2, 12/12 jobs OK.

## Result: the swap closes little of the gap

| GSM8K | SemDeDup, absolute (own math) | B8 (PPL-high's math) | PPL-high, absolute | Share of the gap closed |
|---|---|---|---|---|
| 200 items | 0.302 ± 0.010 | 0.298 ± 0.018 | 0.407 ± 0.006 | −3% (B8 − SemDeDup p = .79) |
| full, 1,319 | 0.328 ± 0.011 | **0.356 ± 0.006** | 0.418 ± 0.002 | **31%** (B8 − SemDeDup +0.028, p = .027; B8 − PPL-high −0.063, p < .001) |

**What drives the gap.** Swapping in GSM8K-style math rows gives a small full-set gain. Most of the gap comes from the rest of the subset:
- With the same 150 math rows, PPL-high's subset is 3,034 multilingual + 500 IF rows.
- SemDeDup's is spread over chat 967, general 681, safety 558, IF 467, multilingual 500 and code 255.
- So the floor rows alone cannot be what holds SemDeDup's GSM8K at the no-floor level (none: 0.329 full). It is the non-math rows around them.

**How much math is needed.** SemDeDup proportional, which keeps many more math rows, reaches 0.407 (full) without any swap.

## Other metrics (B8 vs SemDeDup absolute)

| Metric | Difference | p |
|---|---|---|
| IFEval, 200 items | −0.032 | .019 |
| IFEval, full set | −0.031 | .09 |
| MBPP | ≈ 0 | |
| MMLU | ≈ 0 | |
| Target ppl | +0.5 | .37 |
| Control ppl | −0.2 | .63 |

The swap changes math only.
