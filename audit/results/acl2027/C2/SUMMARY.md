# C2: Llama-3.1-8B language-pool cells and correction-pool Random

## Setup

The model is Llama-3.1-8B, with the same configuration as the existing Llama Stage C runs. Training used the LoRA settings in `stageb_train.yaml`.

All 25 jobs finished OK: 12 train jobs and 13 eval jobs (the base model plus 12 trained cells).

**Evaluation:**

| Metric | Languages |
|---|---|
| Held-out ppl (FLORES devtest, chat template) | 7 target languages (ceb hau kir mlt plt som zul) and 4 control languages (eng spa cmn arb) |
| Belebele | the 7 target languages |
| chrF++ eng→xx | the 7 target languages |

chrF++ xx→eng was not part of C2, so it is marked "not run". Means are given ± sample SD (ddof=1). Welch tests use n = 3 seeds per cell.

**Checks:**
- **The base model reproduces exactly.** C2's base target ppl is 33.294, the same as the cross-model base run's 33.294 (`base_ppl_check.json`). So the existing Llama Stage C cells can be compared directly with C2's Random cells.
- **Subsets:**
  - Random and PPL-low reuse the same R4 subset files as the Gemma runs.
  - The Random subsets hold 2,445–2,447 rows instead of 2,448. This is the same shortfall the Gemma runs had.
  - PPL-low is deterministic, so all three of its seeds train on the same subset. Its SD therefore reflects training noise only.
  - The Judge (random ties) subsets were regenerated and passed the hash check against B6 (`subset_report.json`).

## (a) Language pool (24,477 rows), 10% budget

| | Held-out ppl ↓ | chrF++ eng→xx | Belebele | Control ppl ↓ |
|---|---|---|---|---|
| Llama base | 33.29 | 22.48 | 0.367 | 20.67 |
| Llama Random | 26.26 ± 0.34 | 23.37 ± 1.52 | 0.374 ± 0.007 | 18.53 ± 0.38 |
| Llama PPL-low | **40.20 ± 0.91** | **20.06 ± 1.23** | **0.322 ± 0.002** | **23.64 ± 0.39** |
| Llama Judge | 28.77 ± 0.37 | 25.64 ± 0.49 | 0.384 ± 0.002 | 19.29 ± 0.13 |
| Gemma base | 39.31 | 17.13 | 0.392 | MISSING |
| Gemma Random | 27.94 ± 0.01 | 30.78 ± 0.51 | 0.422 ± 0.016 | MISSING |
| Gemma PPL-low | 37.31 ± 0.88 | 30.09 ± 1.43 | 0.397 ± 0.001 | MISSING |
| Gemma Judge | 30.46 ± 0.11 | 32.26 ± 0.75 | 0.427 ± 0.015 | MISSING |

Bold marks Llama PPL-low values that are worse than the Llama base model.

**Each selector minus Random on Llama:**

| | ppl | Belebele | chrF++ |
|---|---|---|---|
| PPL-low | +13.94 (p = .0004) | −0.052 (p = .003) | −3.31 (p = .045) |
| Judge | +2.51 (p = .001) | +0.011 (p = .10) | +2.27 (p = .11) |

**Reading:**

1. **Judge replicates almost exactly.**
   - Its ppl cost against Random is +2.51 on Llama and +2.52 on Gemma.
   - On both models, Belebele and chrF++ come out slightly above Random, but not significantly.
   - So the pattern of a small language-modelling cost with no task cost holds across models.

2. **PPL-low erodes more on Llama, and goes below the base model.**
   - Its cost against Random is +13.94 ppl on Llama, against +9.37 on Gemma.
   - On Llama it is worse than the untrained base model on all four metrics.
   - On Gemma it stayed better than base: ppl 37.3 vs 39.3, and chrF 30.1 vs 17.1.

3. **Why PPL-low hurts.** Its 10% subset has no rows in any target language: 2,226 of its 2,448 rows are math, and 2,349 are English. Its rows are also long, with a median of 3,140 characters against 1,339 for Random. That is why PPL-low training took 25% longer.
   - **Gemma:** the base model cannot follow the chat format. So any SFT installs the format, and that gain hid the cost of this subset.
   - **Llama:** the base model already handles the format, so nothing hides the cost of training on 2.4k long English math rows.

4. **On Llama, PPL-low's damage is partly general and partly language-specific.** PPL-low ppl divided by Random ppl:

   | Language group | PPL-low / Random |
   |---|---|
   | Control languages | 1.26–1.28 (English 1.27) |
   | Target languages | 1.28–1.67 (mean 1.48; hau 1.67, mlt 1.54, ceb 1.54, kir 1.28) |

   So about a 27% general penalty, plus about 16% more on the target languages. For Judge the same ratios are 1.04 (controls) and 1.07 (targets).

5. **Random beats base by much less on Llama.** On chrF++ the gain is +0.9 on Llama against +13.7 on Gemma; on Belebele it is +0.007, within seed noise.
   - This fits the R3/R4 reading that SFT installs format.
   - Llama-3.1-8B's random-seed chrF SD (1.52) is large relative to the selector differences. So the chrF contrasts are under-powered at n = 3.

## (b) Correction pool (37,090 rows): Random @10% as the necessity reference

C2 Random scores 27.65 ± 0.36 on target ppl, 18.64 ± 0.10 on control ppl, 25.05 ± 0.07 on chrF++ and 0.372 ± 0.011 on Belebele.

The cross-model Stage C cells below are compared against that Random reference. Only held-out ppl is collected for them, so their chrF++ and Belebele are MISSING.

| Cell (cross-model Stage C) | Target ppl | Minus Random | Welch p | Control ppl | Share of erosion recovered |
|---|---|---|---|---|---|
| PPL-low, no floor | 44.23 ± 0.84 | +16.58 | .0001 | 25.34 | — |
| PPL-low, proportional floor | 28.28 ± 0.24 | +0.63 | .076 | 18.98 | 96% |
| PPL-low, absolute floor | 24.69 ± 0.07 | −2.96 | .004 | 18.88 | beyond Random |
| Judge (file order), no floor | 32.08 ± 0.28 | +4.43 | .0001 | 19.70 | — |
| Judge (file order), proportional floor | 28.76 ± 0.07 | +1.11 | .031 | 19.24 | 75% |
| Judge (file order), absolute floor | 24.28 ± 0.17 | −3.37 | .001 | 18.90 | beyond Random |

**Reading:**

- **PPL-low.** The proportional floor brings it back to Random: +0.63, not significant. So on Llama an absolute floor is not needed to undo PPL-low's erosion. This matches Gemma Phase 1, where proportional also cured PPL-low.
- **Judge.** The proportional floor leaves a small but significant residual: +1.11 ppl (p = .031) above Random.
  - This is a weak Llama version of the Gemma Phase 2 result, where proportional quality failed.
  - It qualifies the earlier conclusion that "quality uniquely fails" is Gemma-specific. The direction replicates; the size does not.
  - **Caveat:** these cross-model cells used the Judge with **file-order** ties, not the headline random ties. B1 showed that file-order tie-breaking can carry a tier artefact. So this residual cannot yet be attributed to the Judge itself.
- **The floor also repairs control-language ppl.** PPL-low without a floor reaches 25.3, and both floors bring it back to about 18.9, near Random's 18.6. So Llama's general damage comes from what PPL-low keeps, and the floor dilutes it.
- **Absolute beats Random on both selectors** by about 3 ppl, because it puts more target-language data in the subset than Random does.

## Runtime

- **Wall clock:** 14 h 31 min on 3 × RTX A5000, from 2026-12-16 22:14 to 2026-12-17 12:45 UTC.
- **GPU time:** 41.0 GPU-hours in total.

Mean seconds per job:

| Job | Train (s) | Eval (s) |
|---|---|---|
| base | — | 4,020 |
| lang Random | 4,793 | 7,300 |
| lang PPL-low | 5,983 | 4,757 |
| lang Judge | 4,760 | 6,453 |
| corr Random | 7,037 | 6,743 |

PPL-low evaluation was the fastest, probably because of shorter chrF generations. Generation length was not logged, so this is unconfirmed.

## Files

- `c2_per_seed.csv` — every cell: per-language ppl, Belebele and chrF, plus the macro averages.
- `llama_language_pool_table.csv` — table (a), with the minus-Random contrasts and Welch p.
- `language_pool_gemma_vs_llama.csv` — table (a), with both models side by side.
- `llama_correction_random.csv` — table (b).
- `base_ppl_check.json` — the base-model reproduction check.
- `subset_report.json` — the subset checks.
- `run_times.csv` — runtimes.
