# W3 — checks on B2 and the pool rebuild

## (a) Is within-group ranking applied? Judge vs PPL-low, 37,090 pool, 10%, seed 0 (`b2_selector_overlap.csv`)
Each rule gives the two selectors the same count per target language; the rows inside each language differ. Jaccard = |Judge ∩ PPL-low| / |Judge ∪ PPL-low|:

| rule | all rows | non-target | ceb | hau | kir | mlt | plt | som | zul | rows per target |
|---|---|---|---|---|---|---|---|---|---|---|
| Temperature, all languages | 0.41 | 0.53 | 0.03 | 0.06 | 0.06 | 0.06 | 0.02 | 0.04 | 0.13 | 98 |
| Temperature, targets + other | 0.18 | 0.02 | 0.16 | 0.31 | 0.25 | 0.30 | 0.23 | 0.30 | 0.31 | 383–384 |
| UniMax, all languages | 0.57 | 0.69 | 0.00 | 0.03 | 0.03 | 0.06 | 0.00 | 0.02 | 0.11 | 65–66 |
| UniMax, targets + other | 0.27 | 0.00 | 0.22 | 0.33 | 0.31 | 0.36 | 0.30 | 0.35 | 0.35 | 463–464 |
| proportional (reference) | 0.06 | 0.06 | 0.02 | 0.06 | 0.07 | 0.07 | 0.03 | 0.05 | 0.15 | 110 |
| absolute (reference) | 0.32 | 0.00 | 0.25 | 0.35 | 0.34 | 0.39 | 0.34 | 0.36 | 0.38 | 500 |

No bug. Within each target language the two selectors keep different rows (Jaccard 0.00–0.39), so ranking by each selector's own score is applied.
- **Why the faithful rules have a high overall overlap:** about 260 of the pool's 288 languages are smaller than their quota, so both selectors take them whole and there is nothing left to rank.
- **Why within-language overlap grows with the quota:** at 383–500 of a language's 1,100 rows, the two selections must overlap more.
