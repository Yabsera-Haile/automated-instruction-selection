# Stage C — Phase 2: when is a rarity-aware floor actually necessary?

**What Phase 2 tested.** Phase 1 validated the *mechanism* (a retention floor recovers eroded
low-resource modeling; the quality gate is load-bearing) but its phase gate came back NO-GO on the
*necessity* discriminator: at a 10% budget on the language axis, a **proportional** (fair-share)
floor already cured the erosion, so an **absolute** floor was sufficient-but-not-necessary. Phase 2
re-scoped to the real question — **where does fair-share fail and a floor become required?** — with
proportional and random as first-class baselines, both axes (language / skill), both budgets
(10% / 2%), and a two-dimensional readout (modeling/native-benchmark **recovery** AND
format/cross-axis **cost**). Everything is Gemma-3-4B (artifact-verified target; Qwen/Llama are
selector tools only), multi-seed (≥3) on decisive cells.

Data: `results/stagec/phase2/results.parquet` (2,239 rows; 2,381 after B3 added its cells). The 2,419 quoted earlier = 2,239 + 144 SemDeDup Wave-2 rows + 36 skill-pass MMLU-STEM rows, which were never written to the parquet (reconciled in `acl2027/tables/phase2_row_reconciliation.csv`). Anchors: base (no-SFT) and full-data,
on the identical benchmark set. Movability pre-check (C2-8) restricts skill-*benchmark* necessity
claims to **math (GSM8K)** and **instruction_following (IFEval)**; code/general/science are
MMLU-saturated → ratio-only; multilingual → perplexity.

---

## TL;DR — the map

*Convention (W6, 2026-12-04):* Judge (`quality`) numbers are **random tie-break** (B6/B6b; tie seed = training seed), the paper's headline. The released selections broke the Judge's 1–5 ties by pool-file order; those values are the "file order (released)" variant, given in parentheses. Random@10% and @2% are now n = 5 (B6b): 29.45 ± 0.71 and 32.50 ± 0.69. SDs are sample SDs.

- **Necessity is SELECTOR-DEPENDENT on the language axis.** perplexity-low's fair-share cures the
  erosion at 10% (29.21 vs Random 29.45, p = 0.59) — but **the Judge's does not**: proportional 30.61 ± 0.26
  vs Random 29.46 ± 0.71 (n = 5, +1.15, p = 0.019; file order 31.14 vs 29.10). The absolute floor is
  therefore **necessary** for the Judge even at a moderate budget (27.12).
  Within a 2% budget, fair share recovers to the random baseline; only a floor that exceeds the budget recovers further (random@2% = 32.41, B3).
- **The floor is necessary for small movable skills, across signal families.** IFEval (fair-share =
  96 examples) is recovered only by the absolute floor (500) — for perplexity-low, perplexity-high,
  AND quality. SemDeDup (a *redundancy* signal, not a score threshold) confirms the erosion→floor→
  recovery arc on GSM8K, so the map spans **signal families**, not just perplexity/quality.
- **The floor fills in the selector's own order, so its content depends on the selector.**
  perplexity-high and SemDeDup both remove nearly all math (0 and 3 of 3,709 rows), and both absolute
  cells keep exactly 150 math rows. perplexity-high's 150 are 85% GSM8K-style word problems; SemDeDup's
  are 30% (long, competition-style; only 25 rows in common). The floor restores GSM8K for
  perplexity-high (0.268 → 0.407) but not for SemDeDup (0.297 → 0.302); SemDeDup's proportional share
  (1,052 math rows, 532 of them GSM8K-style) restores it (0.390).
- **Every floor has a cost, and it is never general capability.** MMLU and control-perplexity are
  flat everywhere. The costs are **task format** (Belebele) and **cross-axis starvation** (a hard
  language floor drives IFEval *below base*).

---

## Q1 — Recovery-per-cost map (headline)

Recovery = the worst-eroded group's own metric (↓ perplexity / ↑ native benchmark); cost = format
(control-Belebele ↑) + general (MMLU, flat). Bands are ±SD over 3 seeds. **Winner** = best recovery
at acceptable cost.

### Language axis (recovery = decisive macro perplexity; base 39.31, baseline random/full ≈ 29.1)

| selector @ budget | none | proportional | absolute | control-Belebele (format) abs vs prop | **winner** |
|---|---|---|---|---|---|
| perplexity-low @10% | 36.30 | **29.21** | 27.09 | 0.55 vs 0.68 (−0.13) | **proportional** — cures at no format cost; absolute over-recovers 2 ppl but pays format |
| **Judge @10%** | 32.03 (35.52) | **30.61‡** (31.14) | **27.12** (27.04) | 0.59 vs 0.69 (−0.10) | **absolute** — proportional stays +1.15 over Random (p = 0.019, n = 5); floor required |
| perplexity-low @2% | 35.11 | **31.71** | 27.49 | — | **proportional** within budget — recovers to random@2% (32.50 ± 0.69, n = 5; −0.79, p = 0.079); absolute recovers further only by exceeding the budget |
| Judge @2% | 34.20‡ (34.82) | **32.36** (31.70) | 27.09 (26.78) | 0.49 (abs) vs 0.60 (prop) | **proportional** within budget — matches random@2% (−0.14, p = 0.76); absolute recovers further only by exceeding the budget, at a format cost |

‡ n = 5 seeds (B6b). Judge no-floor @2% is +1.70 over random@2% (p = 0.003), but control ppl also rises +1.29, so most of that cost is general.

(hybrid ≡ absolute where protected: perplexity-low hybrid@10% = 27.09, identical.)

### Skill axis (recovery = native benchmark ↑; movable only)

| selector | skill | none | proportional | absolute | **winner** |
|---|---|---|---|---|---|
| perplexity-low | IFEval (0.155→0.395) | 0.158 | 0.218 | **0.357** | **absolute** — fair-share (96) below threshold |
| perplexity-high | IFEval | 0.113 | 0.303 | **0.367** | **absolute** |
| Judge | IFEval | 0.312 (0.302) | 0.283 (0.245) | **0.343** (0.367) | **absolute** |
| perplexity-high | GSM8K (0.335→0.400) | **0.268** | 0.402 | 0.407 | **either** — dense skill; any floor prevents deletion |
| semdedup | GSM8K | **0.297** | **0.390** | 0.302 | **proportional** — the 150-row math floor is applied (math 3 → 150) but does not restore GSM8K |

**Reading:** the winner is **proportional** in the loose-budget / cross-helped-language / dense-skill
regimes, and **absolute** in the hard-eroder / tight-budget / small-skill regimes — exactly the
partition Phase 2 predicted, now measured.

---

## Q2 — Necessity verdict

**Fair-share FAILS and a floor is REQUIRED in three regimes:**
1. **Hard eroders on the language axis, even at 10%.** The Judge's proportional floor lands at 30.61 ± 0.26 —
   1.15 ppl *above* Random (29.46 ± 0.71, n = 5, p = 0.019) — while absolute reaches 27.12 (−2.33 vs Random,
   p = 0.001). With the released file-order ties the gap looked larger (31.14 vs 29.10). perplexity-low's
   proportional cures (29.21 ≈ Random), so this is selector-dependent, not universal.
2. **Tight budgets (2%), all selectors.** Within a 2% budget, fair share recovers to the random baseline;
   only a floor that exceeds the budget recovers further (proportional ~31.7 vs random@2% 32.41 ± 0.94, B3; absolute ~27).
3. **Small movable skills (IFEval), all selectors.** fair-share (96 examples) recovers IFEval only to
   0.22–0.30; the absolute floor (500) reaches ~0.36 (near full 0.395). Robust across perplexity-low,
   perplexity-high, and quality.

**Fair-share SUFFICES (floor is over-recovery/robustness, not necessity):**
- easy eroder (perplexity-low) at a moderate budget on cross-helping languages;
- dense skills where a selector merely deletes and the fair share is far above threshold (math under
  perplexity-high — proportional 0.402 ≈ absolute 0.407).

**A refinement Phase 2 adds:** the floor fills in the selector's own order, so its content depends on the
selector. perplexity-high and SemDeDup both remove nearly all math (0 and 3 of 3,709 rows), and both
absolute cells keep exactly 150 math rows. perplexity-high's are 85% GSM8K-style word problems (short,
median response 65 words); SemDeDup's are 30% GSM8K-style (median response 352 words); 25 rows are
shared (W1). The floor restores GSM8K for perplexity-high (0.268 → 0.407) but not for SemDeDup
(0.297 → 0.302); SemDeDup's proportional share (1,052 math rows, 532 GSM8K-style) restores it (0.390).
This is supported but not proven: the causal test would swap perplexity-high's 150 rows into SemDeDup's cell. Protected sets: perplexity-high = instruction-following + math, SemDeDup =
math + multilingual (server materialize reports, saved in `acl2027/A2/derived/`).

---

## Q3 — Cross-help magnitude (single-language arm, C2-9 arm B)

Protecting **only kir** (the other 6 decisive languages removed so proportional cannot cross-help),
kir dose held at Phase-1 levels: kir perplexity none 19.22 → proportional 17.18 → absolute 16.00, vs
cross-helped Phase-1 (proportional 16.72 / absolute 15.69). **Cross-help contributes only ~0.3–0.5
ppl** to per-language recovery, and its removal does **not** make proportional fail (isolated
proportional still recovers kir). So per-language recovery is **mostly standalone, not collective** —
cross-help is a minor bonus, not the reason Phase-1's fair-share worked. (kir was chosen as the
least-cross-helped; this bounds the effect from below.)

---

## Q4 — Neutrality check (floors don't distort a fair selector)

On **random** (a non-eroding selector), the floor is near-neutral: random `none` decisive ppl 29.10
≈ random+`proportional` 29.27 (both ≈ baseline), GSM8K 0.377 and IFEval 0.235 sit at the fair-share
level. And the **DRoP-analog** (`proportional-nogate`) matches `proportional` on the clean pool
(29.61 vs 29.21, within band). So the floors restore/keep pool shape without adding distortion to a
selector that isn't eroding — a method-safety result. (Full neutrality would add random+absolute and
perplexity-mid; not run, since Wave 2 was scoped to the one cross-family selector.)

---

## Q5 — Stage A → B → C consistency (the closing arc)

Per selector, on the same axes, what Stage A deleted predicts what eroded downstream and what the
floor repaired:

| selector | Stage A (representation) | Stage B / native (downstream erosion) | Stage C (floor repair) |
|---|---|---|---|
| perplexity-low | deletes decisive langs → 0, IF → 0 | decisive ppl 36.3; IFEval 0.16 | absolute → 27.1; IFEval 0.36 |
| Judge | down-scores low-resource (judge bucket-1/2 ≈ 2–3 vs eng 4.0) → deletes them | decisive ppl 32.0 (file order 35.5) | absolute → 27.1 |
| perplexity-high | deletes low-perplexity math → 0 | GSM8K 0.27 (**below base**) | floor → 0.40 |
| semdedup | removes nearly all math (3 of 3,709 rows) | GSM8K 0.30 (below base) | proportional → 0.39 (150-row floor: 0.30) |

The signal each selector disfavours in Stage A is exactly the capability that erodes in Stage B and
that the Stage-C floor restores — the audit's arc, closed on four selectors across two signal
families.

---

## Q6 — Metric-blindness, generalized

Recovery is visible on the sensitive/native metrics and **invisible or inverted** on the confounded
ones — the R4/Phase-1 finding, now general:
- **Language:** the Judge's absolute floor is best on perplexity (27.1) but **worst on Belebele**
  (0.372 vs proportional 0.443) and control-Belebele (0.594 vs 0.692) — Belebele tracks *format*, not
  the modeling recovery, and points the wrong way. chrF++ likewise flat/inverted.
- **Skill:** math and IF recover on GSM8K/IFEval, but **general and science are MMLU-saturated**
  (full − base ≈ 0.01), so their floors can only be reported by Stage-A representation-ratio
  restoration — a benchmark-recovery claim there would be an instrument null, not a finding.
- **MMLU and control-perplexity are flat across every floor** (0.60–0.62; ~28), confirming the floors
  touch neither general knowledge nor high-resource language *modeling* — the costs are format and
  cross-axis only.

---

## Cross-cost (two-axis trade-off)

At a fixed budget, flooring one axis hard costs the other. The **language absolute floor starves
skills**: the Judge's language absolute floor drives IFEval to **0.147 — below the base model's 0.155** (file order
0.128) — and GSM8K to 0.34 (vs 0.42 at none), because 94% of the budget goes to decisive languages. Conversely,
**skill floors mildly cost languages** (the Judge's skill absolute floor pushes decisive ppl to 31.75 vs
proportional 30.47; file order 33.7 vs 31.2 — flooring IF steals from multilingual). So "which floor wins" is budget-bound: you
cannot maximize both axes at once.

---

## The bottom line

Phase 2 turns the Phase-1 "mechanism, not general method" into a **map with regimes**:

- Use **proportional** (fair-share) when the eroder is mild, the budget loose, and the groups
  cross-help or are dense — it un-erodes at no format cost and doesn't over-concentrate.
- Use **absolute** (or hybrid) when the eroder is aggressive (quality) or the group is small enough
  that its fair share is below learnability (IFEval) — there the floor is *necessary*, and its
  format/cross-axis cost is the price of recovery. At a tight budget (2%), within a 2% budget fair
  share recovers to the random baseline; only a floor that exceeds the budget recovers further (B3).
- **Deletion-prevention** fills in the selector's own order, so what the floor keeps depends on the
  selector: perplexity-high's 150 math rows are 85% GSM8K-style and restore GSM8K; SemDeDup's are 30% and
  do not, so SemDeDup needs the fair share.
- Across all of it, general capability is free; the honest costs are task-format (invisible to
  perplexity, visible on Belebele) and cross-axis starvation.

This resolves Phase 1 rather than contradicting it: fair-share *did* suffice in Phase-1's easy case,
and Phase 2 locates precisely the harder cases where it doesn't.

## Caveats

- **Skill-axis benchmark necessity is restricted to math/IFEval** (movable on 4B); code/general/
  science are ratio-only. multilingual-as-skill is read via perplexity.
- **Absolute at 2% overspends the budget** by design: it selects 3,500 rows (500 per target language,
  nothing else) against k = 742. Within a 2% budget, fair share recovers to the random baseline
  (random@2% = 32.41 ± 0.94, B3); only a floor that exceeds the budget recovers further.
- **Wave 2 was scoped to SemDeDup** (the one mechanistically-distinct selector); perplexity-mid / IFD
  / RDS+ are descriptive coverage that the gate judged would not change a conclusion. `perplexity-
  high__skill__absolute__s1` was reseeded (its inflated language-side SD is gone). *Updated 2026-11-28 (A2):*
  the reseeded s1 was collected from the server; this cell now reads IFEval 0.367 (was 0.368, pre-reseed
  s1), GSM8K 0.407, decisive ppl 27.71 (population SD 0.51). Belebele/chrF++/language-eval MMLU for s1 were
  never re-run after the reseed and still come from the original s1 adapter.
