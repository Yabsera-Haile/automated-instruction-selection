# A5b — Relabelled tiers for the paper (existing selections; `python -m audit.labels.report_a5b`)

1. **Variants.** `flagged_to_unidentified` (the HEADLINE) sends all 256 flagged Tulu-3 tier 0–2
   rows to "unidentified", including low-confidence dialect rows. `macro_rescues_flagged` instead
   maps the 31 flagged dialect rows to their macrolanguage tier, leaving 225. Tiers 0–2 are
   identical under both. Flags: `flag_math_or_code_source`, `flag_glotlid_conf_below_0p7`,
   `flag_code_und_or_zxx`.
2. **Provenance.** In the audit pool, MURI-IT and Aya labels are GlotLID's: the June snapshot
   reproduces all 10,842 stored labels and confidences. In the 24,477 / 37,090 pools, MURI-IT labels
   are the dataset's config code, kept only where GlotLID agreed (re-check: 100% agree).
3. **MURI-IT confidence.** Audit-pool MURI-IT median confidence is 0.994, with 13% below 0.7
   (bod, tsn mostly), against 37% for the Tulu-3 tier 0–2 rows. Also flagging those 106 MURI-IT
   rows moves 5% ratios by ≤ 0.4 and crosses no zero or parity (`muri_conf_sensitivity.csv`).
   MURI-IT's own language field is not stored in the audit pool, so GlotLID-vs-field disagreement
   there is MISSING; Aya's field is MISSING everywhere.
4. **Tier 0 after relabel:** 260 examples (184 MURI-IT, 76 Tulu-3). **All 260 are in tier 0 only
   because their code is unlisted in the Joshi table; none is listed at tier 0.** ayr alone is 146.
5. **5% table** (`rr5_paper_layout.csv`), unique ids, relabelled vs original:
   - tier 0: n 260 vs 500; ppl-low 0.00 (0.84), quality 0.38 (0.76), RDS+ 0.15 (0.88), ppl-high 9.98 (5.69).
   - judge means: tier 0 3.058 ± 0.074 (3.358), tier 1 2.208 ± 0.052, tier 2 3.075 ± 0.056,
     unidentified 3.617 ± 0.091.
6. **Same-source test, relabelled.** Aya tiers 0–2 vs tier 5: 3.172 (n = 326) vs 3.967 (n = 184),
   −0.80, p = 7e-12, CI [−1.01, −0.58]. Aya tier 2: −0.89, CI [−1.11, −0.66]. MURI-IT vs Tulu-3 in
   tier 2: −0.04, p = 0.76.
7. **Quoted numbers.** ppl-mid tier 2 is 0 at 1–25% and 0.009 at 50%; Judge tier 0 is 0.000 at 1%
   (was 0.80) and 0.26 at 25%; IFD tier 1 is 12.35 / 1.28; RDS+ tiers 1–2 at 50% are 1.51 / 1.84;
   ppl-low tiers 1–2 at 50% are 0.37 / 0.00; SemDeDup tier 1 at 5% is 0.085. 18 cells cross zero or
   parity (`text_numbers.csv`). Of those, 12 are ppl-low → 0; RDS+ tier 0 at 10% goes 1.16 → 0.12.
8. **Other pools** (`pools_relabeled.csv`): tier 0 shrinks 500 → 260 (24,477) and 969 → 231
   (37,090); "unidentified" holds 236 and 695. **0 of the target-language rows change tier in the
   24,477 and 37,090 pools.** In the audit pool, 20 do; all are flagged Tulu-3 rows that GlotLID
   labelled with a target language.
9. **24,477 training-subset table, relabelled** (`rr_24477_subsets_relabeled.csv`, appendix layout,
   unique ids) is written for random s0, ppl-low, ppl-high and Judge at 10% and 25%.
10. **MURI-IT** is **68.1%** of tiers 0–2 in the audit pool after the relabel (816 of 1,198 unique
    examples).
