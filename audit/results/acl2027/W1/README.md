# W1 — local CPU jobs while B6 trains

## (b) Which 150 math rows do the two absolute floors keep? (`math_floor_sets.csv`)
1. PPL-high's 150 math rows are **85% GSM8K-style word problems** (123 OpenMathInstruct-2 GSM8K + 4 persona grade-school), against 29% in the gated math pool. They are short: instruction 44 words (IQR 32–61), response 65 (51–105), against 130 / 365 in the pool. Qwen2.5-1.5B loss is 1.34 (1.28–1.40), against 0.60 in the pool, and judge mean is 4.55.
2. The set is deterministic: the selection ignores the seed, so s0, s1 and s2 train on the same 150 rows. It was recomputed from the saved NLLs and matches the server report exactly (math 150, IF 500, multilingual 3,034).
3. **SemDeDup's 150 rows, and their overlap with PPL-high's, are MISSING locally.** SemDeDup's 37,090 scores and subset files exist only on the server. Running `python -m audit.metrics.math_floor_mechanism` there (CPU, about a minute) fills both, and checks all three seeds from the subset files.
4. Working hypothesis, untested until that run: PPL-high's floor works because it happens to pick GSM8K-format problems. If SemDeDup's least-redundant 150 are competition/proof-style and long, the "selector-dependent floor" is really "which math the floor keeps".
5. PPL-high's proportional share (1,052 math rows) is also mostly GSM8K-style (78%), with median response 102 words.
