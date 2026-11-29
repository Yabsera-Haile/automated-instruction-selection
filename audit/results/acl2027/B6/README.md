# B6 — quality ("Judge") cells retrained with random tie-breaking

`tie_break="random"`, `tie_seed` = training seed (0, 1, 2). The selection code, the training
config (`train_one_cell`, `stageb_train.yaml`) and the eval config are the originals'. The only
change is the order of tied 1–5 judge ratings.

## Code
- `audit/selectors/quality_reselect.py`: the R4 (24,477) and Stage C (37,090) quality selections with a chosen tie-break.
- `audit/experiments/run_b6.py`: server runner. It runs a priority-ordered GPU queue; after each priority group it collects results, writes the report and (with `--git_push`) commits and pushes this folder.
- `audit/experiments/report_b6.py`: compares pool order with random ties for every metric, and P2 2% with random@2% (B3). SD is sample SD (ddof=1).
- `audit/metrics/quality_ties_audit.py`: the 10,842 audit table and budget curves, CPU only (`audit_10842/`).

## Cells
| | pool | cells (× seeds 0–2) | eval |
|---|---|---|---|
| P1 | 24,477 R4 | quality @10%, @25% | R4: decisive held-out ppl, chrF++ both directions, Belebele (per language) |
| P2 | 37,090 | no floor @10%, @2% | full Stage C (decisive + control ppl, Belebele, chrF++, MMLU, IFEval, GSM8K, MBPP) |
| P3 | 37,090 | language proportional / absolute @10% | full Stage C |
| P4 | 37,090 | skill proportional / absolute @10%; language proportional / absolute @2% | full Stage C |

The runner first recomputes each pool-order selection and compares it with the trained one. A
cell that does not reproduce is not run. Locally, R4 10%/25% and Stage C no-floor 10%/2%
reproduce exactly. The floor cells are checked on the server against `phase2/matrix/subsets_wave1`.

## Target-language rows kept (`selection_counts.csv`, computed locally; the server rewrites it)
| cell | pool order | random ties s0 / s1 / s2 |
|---|---|---|
| R4 @10% | 0 | 598 / 607 / 616 |
| R4 @25% | 1,057 (som 0, zul 0) | 1,520 / 1,512 / 1,521 |
| 37,090 no floor @10% | 0 | 228 / 190 / 223 |
| 37,090 no floor @2% | 0 | 44 / 36 / 47 |
| language proportional @10% / @2% | 770 / 154 | same counts; 14–29% of quota ids change (A4b) |
| language absolute @10% / @2% | 3,500 / 3,500 | same counts |
| skill proportional @10% | 141 (kir–zul 0) | 524 / 531 / 537 |
| skill absolute @10% | 0 | 254 / 254 / 260 |

Each count falls inside A4b's 1,000-order interval.

**Absolute floor at 2% (language axis), recomputed locally:** both perplexity-low and quality
select **3,500 rows (500 per target language) and nothing else**, against k = 742 (overflow
2,758). The server confirms this from the trained subset files (`abs_floor_2pct_sizes.csv`).

## 10,842 audit pool, quality, A5c labels (`audit_10842/`)
5% ratios. Random ties are the mean of tie seeds 0–2, plus the A4b 1,000-order interval on the
same orders.

| group | pool order (trained) | random ties (s0 / s1 / s2) | 1,000 orders |
|---|---|---|---|
| tier 0 (35) | 0.57 | 0.57 (0.57 / 1.14 / 0.00) | 0.54 [0.00, 1.71] |
| tier 1 (1,001) | 0.18 | 0.26 (0.20 / 0.28 / 0.30) | 0.29 [0.16, 0.42] |
| tier 2 (240) | 0.25 | 0.28 (0.33 / 0.08 / 0.42) | 0.41 [0.08, 0.75] |
| tier 5 (8,474) | 1.12 | 1.15 | 1.13 [1.10, 1.16] |
| multilingual | 0.46 | 0.42 | 0.47 [0.35, 0.59] |
| instruction-following | 2.16 | 1.28 | 1.53 [1.01, 2.16] |

Under random ties, tiers 1–2 stay well below 1 at every budget. The pool-order IF peak (3.4 at
1%) and the code excess at small budgets are tie-break artifacts. All tiers, skills and budgets
are in `rr_quality_ties_lang2tax_all_budgets.csv`.
