# B4b: full-set GSM8K and IFEval for the cells the paper still cites on 200 items

## Setup

Same protocol as B4 (a):
- GSM8K on all 1,319 problems, 8-shot strict match.
- IFEval on all 541 prompts, prompt-level strict.
- At most 512 new tokens, chat template, batch 8.
- Samples are logged, so per-item correctness is kept (`items/`) and the first 200 items of each full run can be compared with the earlier 200-item run.
- Judge means random tie-breaking.

**Cells (Gemma-3-4B, 10% budget, seeds 0–2):**
1. **Judge with the CCS rule.** The adapters are from B2 (`stagec/b2/checkpoints/quality__language__ccs__b10__s*`). B2b only added PPL-low CCS.
2. **Judge with the absolute language floor** (B6, random ties; `stagec/b6/checkpoints/quality-rt__language__absolute__b10__s*`). This is the "IFEval 0.147" cell.

**Part (3), Llama-3.1-8B IFEval for PPL-low and PPL-high with the proportional and absolute instruction-following floors, is MISSING.** The cross-model adapters are no longer on the server: `crossmodel/llama-3.1-8b/` holds their eval outputs but no `checkpoints/`. Only the 200-item values remain.

All 12 jobs finished OK, on GPUs 1–2 (`run_times.csv`): GSM8K jobs took 6,350–7,600 s and IFEval jobs 2,390–3,430 s. Means are given ± sample SD (ddof=1). Seed contrasts use Welch t, n = 3 per cell. The base model is one deterministic run, so contrasts against it use a one-sample t.

**Reproduction check:** the first 200 items of each full run reproduce the 200-item scores of the same adapter to within 0.015 on GSM8K and 0.01 on IFEval per seed. As in B4, the full sets score higher, by +0.009 to +0.018 on GSM8K and +0.042 to +0.054 on IFEval, because the first 200 items are harder.

## Results

| Cell | GSM8K, 200 items | GSM8K, full | IFEval, 200 items | IFEval, full |
|---|---|---|---|---|
| Judge, CCS | 0.370 ± 0.013 | 0.388 ± 0.013 | 0.198 ± 0.025 | 0.253 ± 0.015 |
| Judge, absolute language floor | 0.342 ± 0.028 | 0.351 ± 0.019 | 0.147 ± 0.008 | 0.189 ± 0.010 |
| *Reference (B4), Judge, none* | *0.418 ± 0.010* | *0.419 ± 0.007* | *0.312 ± 0.025* | *0.354 ± 0.018* |
| *Reference (B4), Random, proportional (stratified)* | *0.377 ± 0.025* | *0.400 ± 0.008* | *0.235 ± 0.010* | *0.298 ± 0.008* |
| *Reference (B4), base, no template* | *0.335* | *0.328* | *0.155* | *0.198* |
| *Reference (B4), base, with template* | – | *0.318* | *0.220* | *0.250* |

## Contrasts (`b4b_contrasts.csv`; the Random contrasts were computed for this summary from B4 per-seed values)

| Contrast | Benchmark | Full set | 200 items |
|---|---|---|---|
| CCS − Judge none | GSM8K | −0.031 (p = .03) | −0.048 (p = .009) |
| CCS − Judge none | IFEval | **−0.101** (p = .002) | −0.113 (p = .005) |
| CCS − Random (stratified) | GSM8K | −0.011 (p = .27) | |
| CCS − Random (stratified) | IFEval | −0.045 (p = .02) | |
| Absolute language floor − base, no template | IFEval | −0.009 (p = .24) | −0.008 (p = .20) |
| Absolute language floor − base, with template | IFEval | −0.061 (p = .008) | −0.073 (p = .004) |
| Absolute language floor − Judge none | IFEval | **−0.165** (p < .001) | |
| Absolute language floor − Judge none | GSM8K | −0.068 (p = .02) | |
| Absolute language floor − Random (stratified) | IFEval | −0.109 (p < .001) | |
| Llama PPL-low, absolute − proportional | IFEval | MISSING | +0.030 (p = .12) |
| Llama PPL-high, absolute − proportional | IFEval | MISSING | +0.088 (p = .003) |

## Reading

1. **CCS gives up the Judge's skill advantage; this holds on the full sets.**
   - CCS is below Judge with no floor on GSM8K (0.388 vs 0.419, p = .03) and on IFEval (0.253 vs 0.354, p = .002).
   - The GSM8K gap shrinks from −0.048 on 200 items to −0.031, but stays significant.
   - CCS also sits *below* stratified Random on IFEval (−0.045, p = .02) and level with it on GSM8K (p = .27).
   - So "it removes the erosion by removing most of the selection" is, if anything, an understatement for instruction following.

2. **The absolute language floor leaves IFEval at the base level, not below it.**
   - On the full set it is 0.189 ± 0.010, against 0.198 for the base model scored without the chat template, the paper's base reference (−0.009, p = .24). On 200 items the difference was also not significant (p = .20).
   - "Below the base model" is therefore not supported. "Back to the base level" is.
   - It *is* below the base model scored with the chat template (0.250, p = .008). But the paper uses the template-free base as the reference, so that comparison should not carry the claim.
   - The cost against the Judge without a floor is large and clear: IFEval −0.165 (p < .001) and GSM8K −0.068 (p = .02). The cross-axis competition the paragraph describes stands.

3. **Llama:** only the 200-item values exist. Appendix E already labels them "200-item IFEval only".
   - Absolute beats proportional clearly for PPL-high (+0.088, p = .003).
   - For PPL-low it is only a trend (+0.030, p = .12).

## For the paper (not edited)

- **§5 "Other allocation rules"** (the `% VERIFY B4b` note): "GSM8K 0.370 against 0.418; IFEval 0.198 against 0.312" can become the full-set "GSM8K 0.388 against 0.419; IFEval 0.253 against 0.354", matching Table tab:skill's full-set Judge row.
- **§6.4** (the `% VERIFY B4b` note): "drives IFEval to 0.147, below the base model" is not supported at either size. On the full set the value is 0.189 against the base model's 0.198 (p = .24). The wording "to the base level (0.189 against 0.198)" mirrors how §5.1 describes PPL-low (0.196 against 0.198).
- **tab:allocation** keeps 200-item GSM8K and IFEval by its stated convention (0.342 and 0.147), so it needs no change.
- **Appendix E:** "On Llama-3.1-8B (200-item IFEval only)" stays. The PPL-low absolute-vs-proportional gap there (0.33 against 0.30) is not significant (p = .12) and could be called a trend.

## Files

- `b4b_per_seed.csv`: per seed: 200-item, full-set and first-200 values, plus other IFEval metrics.
- `b4b_cells.csv`: cell means ± SD.
- `b4b_contrasts.csv`: the contrasts above, except the two Random rows.
- `adapters.csv`: adapter resolution (the 12 Llama rows are MISSING).
- `items/`: per-item correctness, for paired analysis.
- `run_times.csv`: job timing and status.
