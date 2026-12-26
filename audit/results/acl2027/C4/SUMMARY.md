# C4: Qwen3-8B-Base, a third model family on the language pool

## Setup

- **Model:** Qwen/Qwen3-8B-Base. Training uses the Llama Stage C config (LoRA r64, alpha 32, all 7 projections, 3 epochs, effective batch 64, max_seq_len 1024).
- **Chat template:** plain ChatML. Qwen3's shipped template is not prefix-additive (it puts `<think></think>` only in the last assistant turn), and the SFT label masking needs that property.
- **Cells:** Random, PPL-low and Judge (random ties) at 10% of the 24,477-row language pool, seeds 0, 1 and 2.
- **No rescoring.** The runs reuse the C2 subsets (`subset_report.json`). All checks pass:
  - The Random subsets hold 2,445–2,447 rows, the same shortfall as on Gemma and Llama.
  - PPL-low is deterministic, so its three seeds share one subset and its SD reflects training noise only.
  - The Judge subsets equal B6's.
- **Jobs:** all 19 finished OK (9 train, 10 eval).
- **Evaluation:**
  - Held-out FLORES devtest ppl (chat template) on the 7 targets and the 4 controls.
  - Belebele (0-shot, 900 items) on the passing targets.
  - chrF++ eng→xx (first 200 items) on the passing targets.
  - The base model is scored without the chat template, and its Belebele comes from the gate run.
- **Statistics:** means ± sample SD (ddof=1), n = 3; Welch tests against Random.

## (a) Gate

Rule: base Belebele acc − 1.645·stderr > 0.25 (one-sided 95%), 900 items, 0-shot, no chat template.

| Language | Role | acc | stderr | Lower bound | Passes |
|---|---|---|---|---|---|
| ceb | target | 0.699 | 0.015 | 0.674 | yes |
| mlt | target | 0.659 | 0.016 | 0.633 | yes |
| kir | target | 0.654 | 0.016 | 0.628 | yes |
| plt | target | 0.376 | 0.016 | 0.349 | yes |
| zul | target | 0.336 | 0.016 | 0.310 | yes |
| hau | target | 0.309 | 0.015 | 0.284 | yes |
| som | target | 0.292 | 0.015 | 0.267 | yes |
| tsn | candidate | 0.332 | 0.016 | 0.306 | yes |
| yor | candidate | 0.328 | 0.016 | 0.302 | yes |
| bod | candidate | 0.308 | 0.015 | 0.283 | yes |
| wol | candidate | 0.293 | 0.015 | 0.268 | yes |
| fuv | candidate | 0.270 | 0.015 | 0.246 | **no** |
| eng / spa / cmn / arb | control | 0.85–0.91 | | 0.83–0.90 | yes |

- **All 7 of 7 targets pass**, so the run proceeded (the threshold was 4).
- 11 of 12 candidates pass; only fuv fails.
- som, hau and zul pass with small margins (lower bounds 0.267–0.310).
- Because all 7 targets pass, "passing targets" and "all 7 targets" are the same set: both columns of the tables are identical.

## (b) Language pool, 10% budget (`qwen3_language_pool_table.csv`)

| | Held-out ppl ↓ | chrF++ eng→xx | Belebele | Control ppl ↓ |
|---|---|---|---|---|
| Qwen3 base | 65.02 | 7.37 | 0.475 | 22.86 |
| Qwen3 Random | 47.33 ± 0.51 | 6.33 ± 0.34 | 0.416 ± 0.006 | 21.31 ± 0.09 |
| Qwen3 PPL-low | **70.18 ± 0.48** | 7.00 ± 0.37 | 0.444 ± 0.009 | **23.54 ± 0.19** |
| Qwen3 Judge | 51.79 ± 0.35 | 5.68 ± 1.31 | 0.451 ± 0.002 | 21.59 ± 0.19 |

Bold marks PPL-low values that are worse than the base model.

**Each selector minus Random:**

| | ppl | Belebele | chrF++ | Control ppl |
|---|---|---|---|---|
| PPL-low | +22.85 (p < .001) | +0.027 (p = .018) | +0.67 (p = .08) | +2.23 (p < .001) |
| Judge | +4.47 (p < .001) | +0.035 (p = .004) | −0.64 (p = .49) | +0.28 (p = .10) |

Held-out ppl is per token, and each family has its own tokenizer, so absolute ppl is not comparable across models. The comparisons below use ratios.

### Comparison across the three families (`language_pool_models.csv`)

| | Qwen3-8B | Llama-3.1-8B (C2) | Gemma-3-4B |
|---|---|---|---|
| Random's ppl gain over base | 27% | 21% | 29% |
| Judge minus Random, relative | **+9.4%** | **+9.6%** | **+9.0%** |
| Share of Random's SFT gain that Judge gives back | 25% | 36% | 22% |
| PPL-low minus Random, relative | +48% | +53% | +34% |
| PPL-low minus base | **+5.16 (p = .003)** | **+6.91** | −2.00 |

**Reading:**

1. **The Judge language cost replicates on a third family.**
   - On Qwen3 the cost is +4.47 ppl (p < .001), 9.4% above Random. The other two families give 9.6% (Llama) and 9.0% (Gemma).
   - Control ppl does not move significantly (+0.28, p = .10).
   - So the cost falls on the target languages and is not a general language-modelling loss.

2. **The Judge cost concentrates in the same languages as on Llama.**

   | Judge minus Random, relative | plt | hau | som | kir | zul | mlt | ceb |
   |---|---|---|---|---|---|---|---|
   | Qwen3 | +19.5% | +14.8% | +8.4% | +7.0% | +3.2% | +2.9% | +2.5% |
   | Llama (C2) | +16.7% | +11.7% | +7.1% | +6.9% | +6.4% | +3.9% | +11.1% |

   - plt, hau and som are the three most eroded languages on Qwen3, and plt and hau are the top two on Llama.
   - Spearman ρ = .64 over 7 languages (p = .12). ceb is the outlier: +2.5% on Qwen3 against +11.1% on Llama.
   - Per-language p-values on Qwen3: plt .005, hau .004, som .001, kir .001, ceb .018, mlt .10, zul .08.

3. **PPL-low erodes every language and ends worse than the untrained base, as on Llama.**
   - On the 7 targets it is +22.85 ppl against Random (+48%) and +5.16 against base (one-sample p = .003).
   - Every target is significantly worse than under Random (all p < .001).
   - It also costs the controls: +2.23 against Random, and +0.68 against base (p = .025).
   - Gemma is the only family where PPL-low stayed better than base (37.3 against 39.3).
   - So the "below base" claim now holds on 2 of 3 families, Llama and Qwen3.

4. **Belebele moves opposite to ppl.**
   - All three fine-tuned cells score below the raw base: Random −0.059 (p = .003), PPL-low −0.031 (p = .03), Judge −0.024 (p = .003). On Llama and Gemma, Random was at or above base.
   - Both selectors beat Random on Belebele (+0.027 and +0.035) while being far worse on ppl.
   - On Llama, PPL-low was −0.052 on Belebele.
   - So the sign of the Belebele contrast is not stable across families. This fits R4's finding that Belebele measures the answer format, not language ability (base is scored raw and adapters with the chat template, as on the other two families). Belebele should not carry a language claim here.

5. **chrF++ is at the floor on Qwen3 and is not usable yet.**
   - The base model scores 7.37. Four of the seven languages (hau 2.30, zul 2.37, som 2.80, plt 3.21) sit at 2.2–3.3 in every cell.
   - For comparison, Llama base scores 24.5 on hau with the same task file.
   - No chrF contrast is significant.
   - Judge's ceb score is bimodal across seeds: 20.9 for s0, against 11.1 and 10.7 for s1 and s2. Random's ceb seeds are 17.3–19.7.
   - Scores this low usually mean empty or wrong-script outputs, not weak translations. The per-item generations were not logged, so the cause is **MISSING**.
   - Until the samples are checked, the Qwen3 chrF column should not be cited, in either direction.

## Runtime (`run_times.csv`)

| Job | Qwen3-8B (C4) | Llama-3.1-8B (C2) |
|---|---|---|
| Train, per cell | 88–111 min | (from the earlier Llama Stage C runs) |
| Eval, base (ppl + chrF only; Belebele reused from the gate) | 8.2 h | 1.1 h |
| Eval, per adapter (ppl + Belebele + chrF) | 13.5–18.6 h | 1.3–2.2 h |

- Evaluation per adapter is roughly 8× slower than on Llama, for a model of the same size.
- Which evaluation phase takes the time is **MISSING**: the per-phase timestamps were not reported.
- A plausible link to point 5 is generations that do not stop at the newline and run to the 256-token limit. This is unconfirmed.
- Wall clock, start to finish: 2026-12-21 20:09 to 2026-12-24 05:59 UTC (about 58 h on 3 GPUs).

## Status for the paper

| Claim | Status on Qwen3 |
|---|---|
| Judge costs low-resource ppl (~9% vs Random), controls flat | **Replicates** (3/3 families) |
| The cost concentrates in plt, hau and som | **Replicates** in direction (ρ = .64, n.s. over 7 languages) |
| PPL-low erodes, worse than the untrained base | **Replicates** (2/3 families; Gemma is the exception) |
| Belebele tracks language ability | **Fails again** (moves opposite to ppl) |
| chrF++ eng→xx contrasts | **Not usable** (floor; cause MISSING) |

## Files

- `gate.csv` and `gate.json`: the gate (12 candidates and 4 controls).
- `c4_per_seed.csv`: per-seed ppl for 11 languages, plus Belebele and chrF for the 7 targets.
- `qwen3_language_pool_table.csv`: the table in (b).
- `language_pool_models.csv`: Qwen3 next to Llama (C2) and Gemma (paper table). Gemma control ppl is MISSING, as in C2.
- `subset_report.json` and `c4_plan.txt`: which subsets were used, and the checks on them.
- `run_times.csv`: per-job timings.

The adapters stay on the server under `audit/results/crossmodel/qwen3-8b-base/c4/checkpoints/`.
