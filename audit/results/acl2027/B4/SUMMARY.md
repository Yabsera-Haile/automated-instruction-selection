# B4: full-set skill evals, PPL-low|-|none skills, base with chat template

Eval only, no training. 55 jobs, all OK (`run_times.csv`); 54/54 adapters resolved at their expected paths (`adapters.csv`).
Mean ± sample SD over seeds 0-2; Welch t-tests.

## (a) GSM8K (all 1,319) and IFEval (all 541) for every skill-table cell (`skills_fullset.csv`)

**Reproduction.** Each full run logs per-item scores, so its first 200 items re-create the 200-item setting.
On the same adapter, the |difference| from the skill table's value is a median of 1 item of 200. The maximum is
4 items on GSM8K (41 cell-seeds) and 5 on IFEval (50). The mean signed difference is about 0. This is eval
nondeterminism (different batch composition in bf16 greedy decoding), so differences under about 0.02 in the
200-item table are within eval noise.

**Full vs 200.**
- The full sets score higher everywhere: GSM8K by +0.020 and IFEval by +0.045 (mean absolute difference over cells).
  The first 200 items are harder than average.
- The shift is nearly uniform. Spearman ρ between the 200-item and full-set cell means is 0.917 for GSM8K
  (16 cells) and 0.961 for IFEval (18 cells).
- The seed SD roughly halves on GSM8K: 0.013 → 0.007 averaged over cells.

**Claims that hold on the full set (same sign, same or smaller p):**

| contrast | 200 items | full set |
|---|---|---|
| PPL-high none vs Random, GSM8K | −0.108, p=0.012 | −0.109, p<0.001 |
| SemDeDup none vs Random, GSM8K | −0.080, p=0.014 | −0.071, p=0.001 |
| SemDeDup proportional vs absolute, GSM8K (absolute floor fails on math) | +0.088, p=0.004 | +0.079, p=0.001 |
| PPL-high none vs Random, IFEval | −0.122, p=0.002 | −0.111, p=0.004 |
| PPL-low none vs Random, IFEval | −0.077, p=0.001 | −0.102, p=0.008 |
| SemDeDup none vs Random, IFEval | +0.117, p=0.008 | +0.114, p<0.001 |
| PPL-low proportional vs absolute, IFEval | −0.138, p=0.014 | −0.126, p<0.001 |
| Judge proportional vs absolute, IFEval | −0.060, p=0.099 | −0.066, p=0.022 |

**Claims that change:**
- **Judge GSM8K floor cost.** At 200 items, Judge none beat its floors (0.418 vs 0.387, p=0.020 vs absolute).
  On the full set the gap is gone: none 0.419, proportional 0.408, absolute 0.418 (p=0.88). It was item noise.
- **PPL-high IFEval, proportional vs absolute.** The gap halves, from −0.063 (p=0.039) to −0.031 (p=0.073).
- **SemDeDup IFEval, proportional vs absolute.** The gap shrinks from −0.070 (p=0.010) to −0.043 (p=0.052).
- **New: PPL-low GSM8K under the skill-axis floors** (no 200-item value existed). Proportional 0.368 ± 0.003,
  absolute 0.390 ± 0.008 (p=0.031), none 0.398 ± 0.005, Random 0.400 ± 0.008.

## (b) PPL-low|-|none@10%, 37,090 pool, Part B adapters (`ppl_low_none_skills.csv`)

- **GSM8K (200, 8-shot strict):** 0.365 ± 0.023. Random@10% (skill-table row) is 0.377 ± 0.025 (p=0.59), so
  there is no math erosion. Full set, arm-C adapters: 0.398 vs 0.400.
- **MBPP (200):** 0.510 ± 0.005, identical per seed to the Part B `eval_code` record (0.51 / 0.505 / 0.515).
  Random is 0.503 ± 0.010, so there is no code erosion.
- **Training nondeterminism.** The arm-C and Part B adapters for this cell are trained on the same subset with
  the same seed (B3 1c check), yet differ on GSM8K-200 by 0, 14 and 3 items (seeds 0/1/2). Retraining at a fixed
  seed is not bit-reproducible. The seed SD already absorbs this.

## (c) Gemma-3-4B base with the chat template (`base_with_template.csv`)

The tokenizer and template are taken from the full-data adapter, i.e. the template every SFT cell is evaluated
with.

| metric | base, no template (paper) | base + template | Δ |
|---|---|---|---|
| GSM8K, 200 | 0.335 | 0.305 | −0.030 |
| GSM8K, full | 0.328 | 0.318 | −0.010 |
| IFEval, 200 | 0.155 | 0.220 | +0.065 |
| IFEval, full | 0.198 | 0.250 | +0.052 |
| Belebele, 7-target macro | 0.392 | 0.229 | −0.163 |
| chrF++ eng→xx, macro | 17.13 | 5.47 | −11.66 |
| chrF++ xx→eng, macro | 47.48 | 9.28 | −38.20 |

- **Language tasks collapse under the template.** Belebele is 0.2289 (206/900) in all 7 languages. Belebele is
  parallel across languages, so this is a constant-answer response. chrF++ of 5–9 is degenerate output.
  Base + template is therefore not a usable language baseline; the paper's no-template base is the right
  reference.
- **For IFEval the template alone is worth +0.05,** about half of Random@10%'s gain over base (0.198 → 0.298, full
  set). The eroded cells sit below base + template: PPL-high none 0.187 and PPL-low none 0.196, against 0.250.
- **For GSM8K the template barely matters** (−0.01 on the full set).

Files: `skills_fullset.csv`, `skills_fullset_per_seed.csv` (adapter path, 200 / full / first-200 per seed, IFEval
loose and inst-level, GSM8K flexible), `skills_fullset_rank_agreement.csv`, `ppl_low_none_skills.csv`,
`base_with_template.csv`, `base_template_config.json`, `items/` (per-item correctness, 51 models × 2 benchmarks),
`adapters.csv`, `run_times.csv`.
Note: `base_template_config.json` records `has_chat_template=false` because the report read only
`tokenizer_config.json`; this run's tokenizer stores the template in `chat_template.jinja`. The report now reads
both. The template was applied: `--apply_chat_template` errors without one, and IFEval/Belebele changed.
