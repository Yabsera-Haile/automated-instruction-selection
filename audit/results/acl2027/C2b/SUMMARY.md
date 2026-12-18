# C2b: Llama-3.1-8B, Judge with random tie-breaking, correction pool

## Setup

The model is Llama-3.1-8B, with the same LoRA configuration as C2 (`stageb_train.yaml`).

**Cells:**
- Pool: the correction pool (37,090 rows), at a 10% budget (3,709 rows).
- Selector: Judge with random tie-breaking. The tie seed equals the training seed (0, 1, 2).
- Floors: none, and proportional (110 rows per target language, 770 in total).

All 12 jobs finished OK (6 train, 6 eval). They ran on GPUs 1–2 from 2026-12-17 21:59 to 2026-12-18 09:19 UTC. That is about 11.3 h of wall-clock time and about 22.6 GPU-hours (`run_times.csv`).

**References used for comparison:**
- **Random @10%:** the C2 Llama correction-pool cells (`../C2/c2_per_seed.csv`). Target ppl 27.647 ± 0.364, control ppl 18.643 ± 0.098.
- **Judge in file order** (the released pool order, a sensitivity analysis only): the existing cross-model Llama cells, with no floor and with the proportional floor.

**Evaluation:**

| Metric | Languages |
|---|---|
| Held-out ppl (FLORES devtest, chat template) | 7 target languages (ceb hau kir mlt plt som zul) and 4 control languages (eng spa cmn arb) |
| Belebele | the 7 target languages |
| chrF++ eng→xx | the 7 target languages |

Means are given ± sample SD (ddof=1). Welch tests use n = 3 per cell. The file-order cells have no chrF++ or Belebele, so those are MISSING.

**Checks** (`subset_report.json`):
- **The random-tie subsets are the B6 subsets.** For all 6 cells, the hash of the selected ids equals B6's.
- **The file-order references are the same subsets as the cross-model runs.** No floor: `431457c919937a0b`. Proportional: `f93a2ad7b950eed2`.
- **Target rows kept:**
  - No floor: 228, 190 and 223 rows (seeds 0/1/2). ceb gets only 4–8 rows.
  - Proportional: 770 rows in every seed, 110 per language.

## Results: each cell against Random @10%

| Cell | Target ppl ↓ | − Random (p) | Control ppl ↓ | − Random (p) | chrF++ eng→xx | − Random (p) | Belebele | − Random (p) | Recovered |
|---|---|---|---|---|---|---|---|---|---|
| Random @10% (C2) | 27.647 ± 0.364 | reference | 18.643 ± 0.098 | reference | 25.045 ± 0.072 | reference | 0.372 ± 0.011 | reference | – |
| Judge, random ties, none | 30.495 ± 0.150 | **+2.85** (.0019) | 19.542 ± 0.277 | +0.90 (.021) | 26.739 ± 0.118 | **+1.69** (.00012) | 0.381 ± 0.008 | +0.010 (.30) | – |
| Judge, random ties, proportional | 28.744 ± 0.448 | +1.10 (.032) | 19.657 ± 0.424 | +1.01 (.047) | 26.315 ± 0.374 | +1.27 (.024) | 0.386 ± 0.004 | +0.014 (.16) | **61%** |
| Judge, file order, none | 32.080 ± 0.284 | +4.43 (.00011) | 19.700 ± 0.068 | +1.06 (.00022) | MISSING | | MISSING | | – |
| Judge, file order, proportional | 28.758 ± 0.065 | +1.11 (.031) | 19.236 ± 0.097 | +0.59 (.0017) | MISSING | | MISSING | | 75% |

"Recovered" is the share of the matching no-floor gap that the floor closes. For random ties: (30.495 − 28.744) / (30.495 − 27.647) = 61%.

## File order minus random ties (`c2b_fileorder_vs_randtie.csv`)

| Floor | Target ppl | Control ppl |
|---|---|---|
| none | +1.58 (p = .0032) | +0.16 (p = .43) |
| proportional | +0.01 (p = .96) | −0.42 (p = .22) |

## Held-out ppl per language, minus Random (Welch p)

Computed from `c2b_per_seed.csv` and `../C2/c2_per_seed.csv`.

| Language | Random | Judge random ties, none | Judge random ties, proportional |
|---|---|---|---|
| ceb | 30.25 | 32.89 (+2.64, p = .003) | 31.36 (+1.11, p = .07) |
| hau | 28.13 | 31.73 (+3.60, p = .0005) | 28.62 (+0.49, p = .21) |
| kir | 7.19 | 7.66 (+0.47, p = .0003) | 7.49 (+0.30, p = .004) |
| mlt | 14.03 | 15.13 (+1.10, p = .0005) | 14.57 (+0.53, p = .10) |
| plt | 31.13 | 37.01 (**+5.87**, p = .002) | 35.29 (**+4.16**, p = .003) |
| som | 47.61 | 52.09 (+4.48, p = .003) | 48.99 (+1.38, p = .15) |
| zul | 35.18 | 36.96 (+1.78, p = .08) | 34.89 (−0.29, p = .71) |
| eng (control) | 23.75 | 24.42 (+0.67, p = .06) | 24.55 (+0.80, p = .046) |
| spa (control) | 13.40 | 14.05 (+0.65, p = .03) | 14.08 (+0.67, p = .03) |
| cmn (control) | 20.15 | 21.81 (+1.66, p = .008) | 22.29 (+2.14, p = .03) |
| arb (control) | 17.26 | 17.88 (+0.62, p = .11) | 17.71 (+0.44, p = .16) |

## Reading

1. **The Judge's erosion replicates on Llama under random ties.**
   - The no-floor cell is +2.85 target ppl above Random (p = .002). The Gemma equivalent is +2.93 (B6, n = 3), and the Llama language-pool gap is +2.51 (C2).
   - Control ppl also rises, by +0.90 (p = .02). So about +1.95 of the gap is specific to the target languages.
   - The erosion is uneven: plt +5.9, som +4.5, hau +3.6, ceb +2.6, zul +1.8, mlt +1.1, kir +0.5.

2. **The metrics disagree again.** The Judge's no-floor cell is *better* than Random on chrF++ eng→xx (+1.69, p < .001), and no different on Belebele (p = .30), while target ppl is worse. This repeats the metric-blindness pattern.

3. **On Llama too, the proportional floor is not enough for the Judge.**
   - Under random ties the floor recovers 61% of the no-floor gap. The remaining +1.10 (p = .03) matches Gemma's +1.15 (B6b, n = 5, p = .019).
   - **The residual is made up differently on the two models:**
     - On Gemma it is mostly specific to the target languages (control +0.49, p = .11).
     - On Llama about +1.0 of it is general: control ppl is up +1.01 (p = .047), led by cmn (+2.1).
     - The rest on Llama is plt, which is still +4.2 (p = .003). The other six target languages average about +0.6, and only kir is individually significant.
   - So on Llama the shortfall is "a general cost plus plt", not an erosion of every target language.

4. **Tie-breaking explains part of the no-floor gap, and none of the floored one.**
   - With no floor, file order adds +1.58 over random ties (p = .003). That is 36% of the 4.43 file-order gap; on Gemma, ties account for 54% (B6).
   - Under the proportional floor the tie-break makes no difference (+0.01, p = .96), because the floor fixes per-language counts at 110 rows whatever order ties are broken in.
   - The earlier "75% recovered" (file order) therefore becomes **61%** under random ties. The floored cell barely moves (28.74 vs 28.76); what shrinks is the no-floor gap it is measured against.

## For the paper

Llama correction-pool results are currently reported for PPL-low only (§6.5 / Appendix E). The random-tie Judge cells can be added alongside them:
- no floor: +2.85 vs Random;
- proportional floor: +1.10 vs Random, 61% recovered.

They can be stated as "Judge erosion, and its incomplete recovery under the proportional floor, replicate across model families", with two caveats:
- On Llama the residual is mostly general (control +1.0) plus plt.
- Any recovery figure taken from file-order runs should use the random-tie value (61%). File order stays a sensitivity analysis only.

No paper edits were made in this step.

## Files

- `c2b_per_seed.csv`: per-seed metrics, including per-language held-out ppl.
- `c2b_vs_random.csv`: each cell against Random @10%, with the share recovered.
- `c2b_fileorder_vs_randtie.csv`: file order minus random ties, by floor.
- `subset_report.json`: subset hashes against B6 and the cross-model subsets; target-row counts per language.
- `run_times.csv`: job timing and status.
