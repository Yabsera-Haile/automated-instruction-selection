# A2 — Server collection (collected 2026-11-28, server commit `6cb6780`)

Collected on the GPU server by `audit.integrity.server_collect`. Files are under
`files/<server path>`; ids-only and score-only tables are under `derived/`. The manifest lists
every file with its server modification time (git does not keep mtimes).

## Manifest status
436 rows: 413 FOUND, 21 SUMMARIZED (adapter weights, metadata only), 2 MISSING. Both MISSING
rows are explained in their `note`.

- **perplexity-low@2% and perplexity-high@2% plain selections:** never materialized on the
  server; the Wave-1 matrix built only quality@2%. **Resolved:** regenerated locally by
  `audit.integrity.regen_selections` from the clean-pool scores in `../A2b/` (server commit
  `82cddd3`). The script first reproduced all 4 collected selections exactly (perplexity-low@10%,
  perplexity-high@10%, quality@10%, quality@2%: same ids, same order).
  - perplexity-low@2% keeps 0 decisive-language rows (691 of 742 are math);
  - perplexity-high@2% keeps 705 decisive rows (741 multilingual).

**Corrections made after collection** (each is noted in the manifest):
- 28 base-model tokenizer files copied out of checkpoint folders were removed. They are not
  results; the collector now skips them.
- The `ppl_nll` column of `derived/scores_N37090.csv` was dropped. The collector took the
  newest `nlls.pkl`, which is the **noised** gate-ablation pool (same 37,090 size, corrupted
  rows). The collector is fixed, and the clean table (`phase1/stage_a_work/ppl_work/nlls.pkl`
  plus judge scores) is in **`../A2b/derived/scores_N37090.csv`**. Use that file for A3, A4 and A6.

## Item by item

| # | Item | Result |
|---|---|---|
| 1 | Round-4 overnight batch | `stageb_seed_results.csv` and `stageb_seed_summary.csv` found. The summary uses population SD. **All seed-batch cells exist**, each with a checkpoint and held-out ppl / FLORES / Belebele evals: quality @10/25% s1–2, perplexity-high @10/25% s1–2 (**incl. @25% s2**), full s1–2 (**full-data seeds 1 and 2 exist**). New seeds were trained 2026-08-25. Per-cell decisive macros: `derived/round4_seed_cells_existence.csv`. |
| 2 | Phase-1 gate ablation (noised pool, absolute floor) | Per seed in `derived/gate_ablation_per_seed.csv`. Gate on 27.46 / 27.34 / 27.16 = **27.32 ± 0.12**; gate off 30.93 / 31.22 / 30.54 = **30.89 ± 0.28** (pop. SD). Reproduces PHASE1_SUMMARY: 27.32 ± 0.12 vs 30.90 ± 0.28, gap +3.57. |
| 3 | Reseeded perplexity-high\|skill\|absolute@0.1 s1 | Found. **Partial reseed** — see the dates below. |
| 3b | Server Stage C parquets | `results.parquet` has 2,239 rows and is identical to `97f75d9^`: the server never had 2,419 rows either. The server's `matrix/eval` (1,974 rows) and `matrix/eval_skill` (230) also hold the reseeded s1 and the 9 SemDeDup Wave-2 cells, which are missing locally. |
| 4 | perplexity-low\|-\|none@0.1 per-seed decisive ppl | **Only s0 exists at 10%: 36.30** (Phase 1; `none` was single-seed by design). The s1/s2 files that matched belong to other conditions: the 2% arm (armA: 35.22 / 34.79 / 35.33) and the isolated-kir arm (armB). Part B trained perplexity-low none@10% s0–s2 on the same pool, but evaluated them only on code and safety. |
| 5a | Llama-3.1-8B training logs | 42 per-cell logs plus `stagec_train_log.json`: 3 epochs, effective batch 64, peak LR 1e-4 with warm-up and cosine decay, 224 LoRA language modules / 0 vision. LoRA r/α are not printed; they come from the shared YAML. |
| 5b | HumanEval lm-eval | 45 runs, all **0-shot** (`n-shot` = 0, `num_fewshot` = 0), all 164 problems. |
| 6 | Base Gemma-3-4B HumanEval | **0.3476** pass@1 in two independent runs (movability 2026-08-17, Part B 2026-08-21). The paper's 0.35 is correct. |
| 7 | Selection ids, 37,090 pool | Found: perplexity-low@10% (Phase 1), perplexity-high@10%, quality@10% and quality@2% (`derived/selection_ids/`). @2% for perplexity-low/high: see MISSING. |
| 7b | 37,090 scores | Use `../A2b/derived/scores_N37090.csv`. It reproduces all four collected plain selections id for id and in order. (A2's copy had noised-pool perplexity; that column was dropped.) |
| 8 | 10,842 scores (`derived/scores_N10842.csv`) | Validated against the released Stage-A selections: ids match the release metadata; perplexity-low @5/25% exact; perplexity-high exact up to the repeated Breton copies; IFD exact at all budgets (IFD < 1 rule); quality keeps only judge = 5; RDS+ round-robin over the per-task maxima reproduces 107/108, 528/542 and 2,532/2,710 at 1/5/25% (the repo's tie handling was not replicated). |

## Reseeded s1 — what was redone

| Output | Server date (UTC) | From |
|---|---|---|
| adapter (`adapter_model.safetensors`) | 2026-08-08 15:53 | reseed |
| skill eval: GSM8K, IFEval, MBPP, full MMLU | 2026-08-09 | reseed |
| held-out ppl (decisive + control) | 2026-08-10 03:33 | reseed |
| Belebele, FLORES chrF++, language-eval MMLU | 2026-08-05 / 06 | **original adapter — never re-run** |
| train log | 2026-08-03 | original run, not rewritten |

## Post-reseed values, perplexity-high\|skill\|absolute@0.1

Values are s0 / s1 / s2, then mean ± population SD.

| Metric | Values | Mean ± SD | Before the reseed |
|---|---|---|---|
| decisive held-out ppl | 28.32 / 27.06 / 27.77 | **27.71 ± 0.51** (sample SD 0.63) | 29.40 ± 1.94 |
| IFEval (prompt-strict) | 0.37 / 0.34 / 0.39 | **0.367 ± 0.020** | 0.368 ± 0.018 |
| GSM8K (strict) | 0.40 / 0.41 / 0.41 | **0.407 ± 0.005** | 0.398 ± 0.010 |

These values are applied to the local Stage C parquets by
`python -m audit.integrity.repair --fix A2-reseed-ppl-high-skill-abs-s1` (diff:
`A2_reseed_s1_diff.csv`). PHASE2_SUMMARY and CROSSMODEL_SUMMARY now agree on them.
