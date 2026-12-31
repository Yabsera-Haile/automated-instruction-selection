# W11: total GPU-hours (fine-tuning, evaluation, selector scoring)

`python -m audit.paper.compute_w11` writes:
- `compute_totals.csv`: totals by kind and period, split into logged, reported-only and estimated hours, with the
  MISSING items listed.
- `compute_by_step.csv`: one row per step, kind, model, number of jobs, GPU-hours, status and source file.

The tally starts from W7's per-step table (to Dec 4) and adds every later step from its committed timing files.

- **Fine-tuning and evaluation.** Each `run_times.csv` gives one row per GPU job. Jobs named `train:*` count as
  fine-tuning; every other job counts as evaluation.
- **Selector scoring.** This comes from the `scoring_runtime*.csv` files and from the `runtime_s` field of the
  selection-JSON metadata.
- **Nothing is estimated here.** W7's estimates are carried over unchanged.
- **Work without a timing record** is listed as MISSING with no hours.

## Totals (GPU-hours, NVIDIA RTX A5000, one GPU per job)

| | Logged | Reported, log not in repo | Estimated (W7) | Total |
|---|---|---|---|---|
| Fine-tuning | 480.8 | – | 260.3 | **741.1** |
| Evaluation | 599.0 | – | 461.8 | **1,060.8** |
| Selector scoring | 40.9 | 1.5 | – | **42.4** (lower bound) |
| **All three** | **1,120.7** | **1.5** | **722.2** | **1,844.3** |

**Change from W7.** W7 counted 1,229.2 h: fine-tuning 627.4 and evaluation 601.7, with scoring not counted. The steps
since then add 113.6 h of fine-tuning, 459.1 h of evaluation and 34.7 h of scoring, all of it logged.

| Step since W7 | Model | Fine-tuning h (jobs) | Evaluation h (jobs) |
|---|---|---|---|
| B2 | Gemma-3-4B | 57.5 (29) | 98.2 (56) |
| B2b | Gemma-3-4B | 5.8 (3) | 11.0 (6) |
| B4 | Gemma-3-4B | – | 135.3 (55) |
| B4b | Gemma-3-4B | – | 16.2 (12) |
| B8 | Gemma-3-4B | 5.6 (3) | 13.1 (9) |
| C2 | Llama-3.1-8B | 18.8 (12) | 22.2 (13) |
| C2b | Llama-3.1-8B | 11.5 (6) | 10.9 (6) |
| C4 | Qwen3-8B-Base | 14.4 (9) | 152.2 (10) |

### Notes

- **B2 is included although it was not on the step list.** It ran Dec 4–7, after W7 was committed, and W7 has no B2
  row, so it is counted here once.
  - Its fine-tuning total includes one failed CCS training job (2.01 h), because the job used the GPU.
  - Every other step has no failed jobs.
- **C4's evaluation (152.2 h) is mostly the uncapped FLORES generation.** Qwen3's generation config overrode the
  256-token cap, and FLORES took 8–18 h per cell. Held-out perplexity took about 2.2 h per cell and Belebele about
  0.25 h.
- **C4 items that are MISSING** (no timing logged; not estimated):
  - the base-model Belebele gate run, which ran before the job queue;
  - the capped chrF++ rerun, which did not finish before the server outage;
  - the cap probe and the two 5-item diagnostic runs.
- **Scoring is a lower bound, and W7 was wrong that none of it was logged.** Pre-W7 scoring was in fact partly logged
  in the selection metadata:

  | Scoring pass | Time |
  |---|---|
  | Audit-pool response loss | 2,058 s |
  | Audit-pool judge | 3,419 s |
  | Correction-pool response loss | 8,165 s |
  | Correction-pool judge | 8,787 s |

- **Two audit-pool scoring times are reported but not logged in the repo.** Appendix E prints IFD (3,232 s) and
  RDS+ (2,164 s), but no committed file holds them. They are counted in the separate "reported, log not in repo"
  column (1.5 h).
- **Scoring that is MISSING** (no timing logged; not estimated):
  - the language pool (24,477): response loss and judge;
  - the correction pool (37,090): IFD, RDS+ and SemDeDup;
  - GlotLID labelling of all pools.
- **The C1 RDS+ and judge times are reconstructed** from log timestamps (`C1/scoring_runtime_reconstructed.csv`). The
  judge's 9.43 h is an upper bound, because it includes downloading and loading the model.
- **Steps without GPU work** (CPU analyses of existing scores): B1-h, B10 and W8.

## Paragraph for Appendix E (Compute)

Replace the sentence "Fine-tuning and evaluation took about 1,230 GPU-hours in total (627 for training and 602 for
evaluation), of which 507 are logged and the rest estimated from logged per-step and per-job times of the same model
and job type; selector scoring and language identification are not included." with:

```latex
Fine-tuning, evaluation, and selector scoring took about 1,844 GPU-hours in total: 741 for fine-tuning, 1,061 for evaluation, and 42 for selector scoring. Of these, 1,121 are logged per job, 722 are estimated for earlier runs without job logs from logged per-step and per-job times of the same model and job type, and 1.5 are the audit-pool \sel{IFD} and \sel{RDS+} scoring times given above. Evaluating Qwen3-8B-Base took 152 hours, most of it translation generation that ran past the intended 256-token cap (Limitations); its gate run and the unfinished capped rerun were not timed. Scoring the language pool, scoring the correction pool with \sel{IFD}, \sel{RDS+}, and \sel{SemDeDup}, and language identification were not timed either, so the scoring figure is a lower bound.
```
