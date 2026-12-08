1. B2b ran clean: 9/9 jobs OK (16.8 GPU-h). PPL-low with the B2 CCS rule (10 equal-width NLL strata, uniform within strata, no pruning; quality gate on), 37,090 pool, 10%, seeds 0–2, full Stage C evaluation.
2. Target rows kept, out of 3,709 (s0 / s1 / s2): 1,750 / 1,736 / 1,751. Seed 0 per language: ceb 92, hau 368, kir 210, mlt 210, plt 226, som 308, zul 336 (`selection_counts.csv`). Uneven, because the strata follow perplexity, not language.
3. **Comparison against Random@10%** (n = 5; mean ± sample SD, Welch p):

| | target ppl ↓ | target Belebele | GSM8K | IFEval | control ppl ↓ |
|---|---|---|---|---|---|
| **PPL-low CCS (n = 3)** | **29.19 ± 0.92 (p = 0.69)** | 0.427 ± 0.005 (p = 0.017) | 0.367 ± 0.020 (p = 0.81) | 0.207 ± 0.003 (p = 0.14) | 28.74 ± 1.23 (p = 0.40) |
| Judge CCS (B2, n = 3) | 29.56 ± 0.15 (p = 0.76) | 0.437 ± 0.026 (p = 0.30) | 0.370 ± 0.013 (p = 0.91) | 0.198 ± 0.025 (p = 0.20) | 28.47 ± 0.44 (p = 0.19) |
| PPL-low, no floor | 36.43 ± 0.93 (p = 8e-4) | 0.405 (n = 1) | MISSING | 0.158 ± 0.008 (p = 0.005) | 30.10 ± 1.13 (p = 0.076) |
| PPL-low proportional | 29.21 ± 0.49 (p = 0.59) | 0.416 ± 0.018 (p = 0.032) | MISSING | MISSING | 27.48 ± 0.55 (p = 0.25) |
| PPL-low absolute | 27.09 ± 0.24 (p = 8e-4) | 0.317 ± 0.014 (p = 4e-5) | MISSING | MISSING | 27.82 ± 0.20 (p = 0.42) |
| Random@10% | 29.46 ± 0.71 (n = 5) | 0.458 ± 0.018 (n = 5) | 0.372 ± 0.025 (n = 2) | 0.225 ± 0.007 (n = 2) | 27.98 ± 0.34 (n = 5) |

4. **CCS removes PPL-low's erosion too:** target ppl goes from 36.4 to 29.2, at Random's level and matching PPL-low proportional (29.21). So CCS's benefit is not specific to the Judge. GSM8K, IFEval and control ppl are at Random's level. Target Belebele is slightly lower (0.427 vs 0.458, p = 0.017), about the same as PPL-low proportional (0.416) and far from absolute's 0.317.
5. Seed 1 is the outlier (target 29.99, control 30.16); seeds 0 and 2 are 29.39 / 28.19 target and 28.03 / 28.04 control. With n = 3 the control-ppl difference is not significant (p = 0.40).
6. Reading, with B2: across both selectors, CCS (coverage over score strata) and proportional fair share both restore Random-level language coverage at 10%, without the absolute floor's format cost. CCS does it with no language information at all, by diluting the selector's ranking.
