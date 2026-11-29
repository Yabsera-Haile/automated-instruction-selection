# A5c: where the resource tiers come from

Existing selections only, no reselection. Code: `audit/labels/lang2tax.py` (crosswalk),
`audit/labels/relabel.py` (`relabel_lang2tax`, `glotlid_june`), `audit/labels/report_a5c.py` (all tables).
Rerun: `HF_HUB_OFFLINE=1 python -m audit.labels.lang2tax && HF_HUB_OFFLINE=1 python -m audit.labels.report_a5c --v4`.

## (a) The builder's tiers

**Source: a hand-written table, with no URL and no lang2tax behind it.**
- **File:** `audit/configs/joshi_resource.json`, added in commit `e1c59c9` (2026-06-22, "Phase 1: pilot metadata layer") and never changed since. It has 142 codes.
- **Its own comment:** "*Approximate* Joshi et al. (2020) resource classes … boundary membership is approximate and curated for the languages likely to appear in the Tulu-3 Aya split; refine as needed. Any language not listed here defaults to class 0."
- **Lookup** (`audit/metadata/build_metadata.py`, `ResourceMapper.bucket`):
  1. GlotLID returns an ISO 639-3 code (script suffix stripped).
  2. That code is looked up as an exact dictionary key.
  3. There is no macrolanguage fallback and no lookup by name.
  4. A code missing from the table gets the default, 0 (logged); `und` and the empty string get 0 silently.
- **Tier 0 never comes from the table.** The table assigns no code to tier 0, so every tier-0 example in every pool is an unlisted code that defaulted to 0.
- **The same mapper is reused:**
  - `inject_muri.py` (MURI-IT top-up of the 10,842 audit pool);
  - `stageb/build_concentrated_pool.py` (the 24,477 pool);
  - `stagec/build_stagec_pool.py` (the 37,090 pool).
  In the larger pools, a MURI-IT row's code is the dataset config's code, kept only where GlotLID agreed.
- **One script bypasses the mapper:** `stageb/build_plt_pilot.py` hard-codes `PLT_BUCKET = 2`.
- **Agreement with lang2tax: 72 of 142 table codes.**

## (b) The lang2tax crosswalk

**Files:**
- `lang2tax.txt`: 2,485 lines of `name,class`, sorted by class. sha256 `2e182e8f…`; vendored in `audit/configs/reference/`, with the SIL ISO 639-3 tables and their hashes in the README there.
- Crosswalk: `audit/configs/iso_to_joshi_crosswalk.csv`, copied here as `iso_to_joshi_crosswalk.csv`.
- Hand-reviewed matches: `audit/configs/lang2tax_manual.json`, each with a note.

**Coverage:** all 336 codes found in the three pools, plus the builder-table codes that appear in no pool.

| `match_method` | codes in the pools |
|---|---|
| exact_name | 183 |
| macrolanguage | 37 |
| manual | 48 (44 matched, 4 reviewed and left unlisted) |
| unlisted | 66 |
| not_a_language (und, zxx) | 2 |

**Exact match:** an ISO 639-3 reference name, print name or inverted name equals a lang2tax name. ISO parentheticals are dropped; case and diacritics are folded. lang2tax parentheticals are kept: "kurdish (kurmanji)" and "kurdish (sorani)" are separate entries.

**Macrolanguage match:** used only when the code has no exact match. The code's ISO macrolanguage name is matched instead (for example plt → mlg "malagasy").

**Manual matches:** 44 entries. Three kinds:
- Name variants that ISO doesn't list, such as cmn → "mandarin", ell → "greek", pan → "eastern punjabi", nob → "norwegian (bokmål)", yue → "cantonese".
- Retired codes that GlotLID v3 still emits: ajp and eml.
- Collective lang2tax names, which cover four Nahuatl, three Chin and three Makua varieties among others.

**Conflicts:** when one code hits several lang2tax lines with different classes, the highest class is kept and `conflict` lists the others. lang2tax's low-class lines are alias spellings, for example "sinhala" 0 against "sinhalese" 1.

**Disagreements: 218 of the 336 pool codes disagree with the builder** (`tier_disagreements.csv`, row and unique-id counts per pool):
- **48 codes have a different class.** The ones that matter:
  - **ceb 1 → 3**, the only target language moving up;
  - **plt, som and kir 2 → 1**;
  - bak 2 → 1;
  - sin, tel, npi, guj, mal, mya, asm, khm and kan 3 → 1;
  - pan, mar, amh, gle and swh 3 → 2;
  - ind, dan, tha, heb, ukr, bul, ron and ell 4 → 3;
  - nob and nno 4 → 1;
  - hrv, srp and eus 3 → 4.
- **98 codes the builder defaulted to tier 0 are listed in lang2tax.** These include ayr → 1, sco → 1, the Arabic dialects → 5 (arz → 3), wuu, yue and nan → 1, and fuv, jam and frp → 1.
- **70 codes have no lang2tax entry.** See (d).
- **2 codes are und and zxx**, which become "unidentified".

## (c) Hand check against the file

**All twelve of your readings are confirmed; none needs correcting.** Line numbers are from `lang2tax.txt`; full table in `hand_check.csv`.

| code | lang2tax line | class | builder | rows 10,842 / 24,477 / 37,090 |
|---|---|---|---|---|
| ceb | 2434 `cebuano,3` | **3** | 1 | 150 / 2000 / 1100 |
| hau | 2416 `hausa,2` | 2 | 2 | 21 / 2000 / 1100 |
| kir | 2311 `kirghiz,1` | **1** | 2 | 35 / 2000 / 1100 |
| mlt | 2426 `maltese,2` | 2 | 2 | 18 / 2000 / 1100 |
| plt | 2325 `malagasy,1` (by macrolanguage) | **1** | 2 | 87 / 2000 / 1100 |
| som | 2194 `somali,1` | **1** | 2 | 42 / 2000 / 1100 |
| zul | 2421 `zulu,2` | 2 | 2 | 12 / 2000 / 1100 |
| ayr | 2318 `aymara,1` (by macrolanguage) | **1** | 0 (default) | 146 / 146 / 1 |
| sco | 2380 `scots,1` | **1** | 0 (default) | 25 / 25 / 50 |
| pcm | 1968 `nigerian pidgin,0` | 0 | 0 (default) | 14 / 14 / 63 |
| bod | 2238 `tibetan,1` | 1 | 1 | 83 / 83 / 0 |
| tsn | 2422 `tswana,2` | 2 | 2 | 45 / 45 / 3 |
| arb | 2484 `arabic,5` (by macrolanguage) | 5 | 5 | 55 / 55 / 148 |
| arz | 2435 `egyptian arabic,3` | **3** | 0 (default) | 10 / 10 / 12 |
| ary, ars, acm, aeb, apc, arq, ajp | 2484 `arabic,5` (by macrolanguage; ajp manual) | **5** | 0 (default) | 32 / 32 / 82 |
| cmn | 2485 `mandarin,5` (manual) | 5 | 5 | 84 / 84 / 204 |
| yue, wuu, nan, hak, lzh | `cantonese`, `wu`, `min nan`, `hakka`, `classical chinese`, all 1 | **1** | 0 (default) | 7 / 7 / 30 |

**The macro map was right for Arabic and wrong for Chinese.** A5b's macrolanguage map sent the Chinese varieties to cmn (tier 5); lang2tax lists each of them at class 1. It sent the Arabic dialects to arb (5), which lang2tax confirms, except for Egyptian Arabic, which lang2tax lists separately at 3.

**Decisive languages under lang2tax:**
- ceb is class 3, so it is high-resource.
- hau, mlt and zul are class 2.
- plt, som and kir are class 1.

## (d) Codes with no lang2tax entry ("unlisted", not tier 0)

70 codes, listed with row counts in `unlisted_codes.csv`. They cover 58, 58 and 167 rows in the 10,842, 24,477 and 37,090 pools.

**After A5b's flag rule, 28 examples remain in the 10,842 pool** (the others are flagged Tulu-3 rows, which go to "unidentified").

The biggest are:
- anp (Angika), 17;
- bew (Betawi), 4;
- kak (Kalanguya), 4;
- cgc (Kagayanen), 3;
- enm (Middle English), 3;
- wes (Cameroon Pidgin), 2;
- acf (Saint Lucian Creole), 2.

The rest are single-row codes. They include historical languages (fro, gmh, goh, grc, non), creoles (gul, hwc, bzj), and small Bantu, Philippine and Papuan languages.

## (e) Recomputed under lang2tax

All files in this folder. The A5c headline is `lang2tax_flagged_to_unidentified`:
- lang2tax class for each code;
- A5b's rule, unchanged: a Tulu-3 row in tiers 0–2 that is math or code, or has GlotLID confidence below 0.7, or is labelled und/zxx, becomes "unidentified";
- scope: lang2tax tiers 0–2 plus "unlisted", since unlisted replaces the builder's default-0.

The A5b labelings are kept next to it, and its numbers reproduce exactly.

**Tier sizes, 10,842 pool, unique ids:**

| tier | original | A5b | lang2tax (A5c) |
|---|---|---|---|
| 0 | 500 | 260 | **35** |
| 1 | 476 | 471 | **1,001** |
| 2 | 498 | 467 | **240** |
| 3 | 426 | 426 | 394 |
| 4 | 474 | 474 | 408 |
| 5 | 8,442 | 8,462 | 8,474 |
| unlisted | — | — | 28 |
| unidentified | — | 256 | 236 |

- **Tier 1** now holds ayr, dzo, bak, bre, plt, bod, sin, tel, som and kir.
- **Tier 3** now holds ceb, which is 150 of its 394.
- **MURI-IT is 52.0% of tiers 0–2** (663 of 1,276), down from 68.1%.

**5% representation ratios** (`rr5_paper_layout.csv`):

| selector | tier 0 (n = 35) | tier 1 (n = 1,001) | tier 2 (n = 240) | tier 3 (n = 394) |
|---|---|---|---|---|
| perplexity-low | 0.000 | 0.000 | 0.000 | 0.051 |
| perplexity-high | 4.75 | 7.24 | 8.13 | |
| quality | 0.57 | 0.18 | 0.25 | |
| RDS+ | 0.000 | 1.02 (A5b: 0.000) | 0.000 | |
| SemDeDup | | 0.20 | | |

**Judge mean by tier:**

| tier | mean ± SE |
|---|---|
| 0 | 3.771 ± 0.184 |
| 1 | 2.813 ± 0.040 |
| 2 | 3.333 ± 0.078 |
| 3 | 2.987 ± 0.076 |
| 4 | 4.074 ± 0.058 |
| 5 | 4.046 ± 0.014 |
| unlisted | 3.679 ± 0.23 |
| unidentified | 3.551 ± 0.095 |

**Aya same-source test** (`aya_test_relabeled.txt`):
- tiers 0–2 vs tier 5: 3.247 (n = 554) vs 3.990 (n = 197), a difference of −0.74, p = 5 × 10⁻¹², CI [−0.95, −0.54];
- tier 2 vs tier 5: −0.66, p = 6 × 10⁻⁷;
- MURI-IT vs Tulu-3 within tier 2: +0.07, p = 0.67.

**Quoted text numbers** (`text_numbers.csv`):

| cell | original | A5b | lang2tax |
|---|---|---|---|
| perplexity-mid, tier 2, at 1 / 5 / 10 / 25 / 50% | 0 | 0 | 1.25 / 1.00 / 0.96 / 0.67 / 0.42 |
| quality, tier 0, 1% | 0.80 | 0.00 | 0.00 |
| IFD, tier 1, 1% | 12.2 | 12.3 | 6.2 |
| RDS+, tier 1, 5% | | 0.000 | 1.02 |

**Other pools** (`pools_relabeled.csv`):
- 24,477: tier 0 shrinks from 500 to 35; tier 2 shrinks from 12,283 to 6,206; tier 1 grows from 2,326 to 6,840; tier 3 grows from 426 to 2,244.
- 37,090: tier 0 shrinks from 969 to 71; unlisted has 66; unidentified has 663.
- Target-language rows that change tier: 331 in the 10,842 pool, 8,000 in the 24,477 pool and 4,400 in the 37,090 pool. These are ceb, plt, som and kir, plus the same 20 flagged audit-pool rows as in A5b.

**Other files in this folder:**
- `target_language_tiers.csv`: the appendix column.
- `rr_lang2tax_budget_curve_resource_tier.png` and `rr_lang2tax_budget_curve_skill.png`. The skill figure doesn't depend on tier labels.
- `rr_24477_subsets_relabeled.csv`.

**Zero-keep probability** (`zero_keep_probability.csv`): for every group under 100 examples, the hypergeometric P(Random keeps none), next to the observed Random draws.
- Tier 0 (35): 0.70 at 1%, 0.17 at 5%, 0.025 at 10%.
- Unlisted (28): 0.76, 0.24 and 0.05.
- mlt (18): 0.84, 0.40 and 0.15.
- zul (12): 0.89, 0.54 and 0.28.
- At 1–5%, a zero in these cells is consistent with chance. A zero in tier 2 (240) at 5% has P ≈ 4 × 10⁻⁶.
- In the 37,090 pool at 2% (B3 Random, analytic only), P is 0.24 for tier 0 (71) and 0.27 for unlisted (66).

## (f) GlotLID pin

**The model:** GlotLID v3, `cis-lmu/glotlid` `model_v3.bin`, revision `85cd6716494360367b75f642b5bc78667605d0b4` (2024-04-18).
- sha256 `a818b6bd42a628ab47d3dfc1578c7ea615c45381f3494c42535e31e8c4cafc9e`; 1,687,094,687 bytes.
- The local "June snapshot" `model.bin` is byte-identical to it.
- `audit/configs/glotlid_pin.json` records this, and `glotlid_june()` now checks the hash.

**The default changed:** since 2026-11-05 (commit `d232bf2a`) the repo's default `model.bin` is v4 (sha256 `3b262976…`), which does not reproduce the stored labels.

**v4 sensitivity** (`sensitivity_glotlid_v4_rr5.csv`, audit pool, A5c headline):
- **Labels:** v4 agrees with the stored labels on 91.9% of rows.
- **Groups:** tier 0 shrinks from 35 to 4, unidentified grows from 236 to 532, and the remaining tier sizes are within about 20%.
- **Selector pattern holds:** perplexity-low is 0 in tiers 0–2, perplexity-high is 6–8× in tiers 1–2, quality is 0.18 in tier 1, and RDS+ is ≈1 in tier 1 and 0 in tier 2.
