# B9: parallel-content probe (FLORES-200 dev)

## Probe

- **Items:** 200 same-article sentence pairs from FLORES-200 dev.
- **Languages:** 30 languages, each pair rendered in every language. English uses the same frame but is left out of the tier comparison.
- **Scorers:** the selectors' own, unchanged.
- **Tier groups** (4-5 languages each): 0 awa bem lus run · 1 jav kir plt som tel · 2 amh hau mlt swh zul · 3 ben ceb ind tha ukr · 4 fin hin kor por rus · 5 arb cmn fra jpn spa.

Because the content is identical across languages, every tier difference is a language effect.

## Item-paired contrasts vs tier 5

Model: `score ~ C(tier, ref 5) + (1 | item)`, REML, 95% CIs, n = 5,800 (`mixed_contrasts.csv`).

| Tier − tier 5 | Judge (tier 5 = 3.01) | Response loss (tier 5 = 3.31) | IFD (tier 5 = 0.63) |
|---|---|---|---|
| 0 | **−0.62** [−0.68, −0.56] | **+1.43** [1.32, 1.53] | −0.13 [−0.14, −0.11] |
| 1 | **−0.46** [−0.52, −0.40] | **+0.96** [0.86, 1.06] | −0.10 [−0.11, −0.08] |
| 2 | **−0.54** [−0.60, −0.48] | **+1.26** [1.16, 1.36] | −0.13 [−0.15, −0.12] |
| 3 | −0.12 [−0.18, −0.06] | −0.46 [−0.56, −0.36] | +0.05 [0.03, 0.06] |
| 4 | −0.07 [−0.13, −0.01] | −0.46 [−0.56, −0.36] | +0.05 [0.03, 0.06] |

**Model fit notes.** The response-loss fit reports non-convergence: the item variance sits at the boundary (≈ 0.002). The design is balanced, so its fixed effects equal the raw tier-mean differences (e.g. 4.733 − 3.308 = 1.425).

## Judge

- The Judge rates the same content about half a point lower in tiers 0-2, despite its prompt telling it not to penalise language.
- Its share of 5s falls from 5.5% in tier 5 to under 1% in tiers 0-2.
- Across the 10 languages with base-Gemma Belebele, mean Judge rating tracks Belebele accuracy: Spearman ρ = 0.87, p = .001 (0.86 with English).
- So the Judge's ratings follow how well models know the language, not the response.

## Response loss

- Loss is higher in tiers 0-2 (+1.0 to +1.4). This is the score PPL-high ranks by, so its low-resource over-selection is a language effect on identical content.
- **Script caveat:** per-token loss is far lower in non-Latin scripts (tel 1.39, ben 1.52, hin 1.67, awa 2.25) than in Latin-script low tiers (4.7-5.7).
- Within Latin script, loss falls steadily with tier: 5.56, 5.34, 5.05, 3.92, 3.35, 2.99.
- Correlation with base Belebele: ρ = −0.72.

## IFD

- IFD is 0.10-0.13 lower in tiers 0-2 and +0.05 higher in tiers 3-4.
- The IFD selector keeps the highest IFD below 1, so on identical content it would under-select low-resource rows.
- In real pools this is outweighed by the source effects (B1/W8), where IFD's direction flips with the source.
- IFD is also script-sensitive: non-Latin scripts sit at 0.73-0.90.

## Scoring time

One RTX A5000, 6,000 examples:

| Scorer | Time |
|---|---|
| Judge | 669 s |
| Response loss | 375 s |
| IFD | 595 s |
