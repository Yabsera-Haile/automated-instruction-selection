# W1 — local CPU jobs while B6 trains

## (b) Which 150 math rows do the two absolute floors keep? (`math_floor_sets.csv`)
1. PPL-high's 150 math rows are **85% GSM8K-style word problems** (123 OpenMathInstruct-2 GSM8K + 4 persona grade-school), against 29% in the gated math pool. They are short: instruction 44 words (IQR 32–61), response 65 (51–105), against 130 / 365 in the pool. Qwen2.5-1.5B loss is 1.34 (1.28–1.40), against 0.60 in the pool, and judge mean is 4.55.
2. The set is deterministic: the selection ignores the seed, so s0, s1 and s2 train on the same 150 rows. It was recomputed from the saved NLLs and matches the server report exactly (math 150, IF 500, multilingual 3,034).
3. **SemDeDup's 150 math rows (server subsets, identical across s0–s2) are a different kind of math:** 30% GSM8K-style (PPL-high 85%), median response 352 words (65), instruction 68 words (44), judge mean 3.54 (4.55), Qwen loss 0.87 (1.34). Only 25 of the 150 rows are in both sets.
4. **Supported, not proven:** the 150-row floor restores GSM8K when it is filled with short GSM8K-format problems (PPL-high: 0.268 → 0.407) and not when it is filled with long competition-style ones (SemDeDup: 0.297 → 0.302). SemDeDup's proportional share, which does restore GSM8K (0.390), has 532 GSM8K-style rows. So the 'selector-dependent floor' is better read as 'the floor's content depends on the selector's within-group ranking'. A causal test would train SemDeDup's cell with PPL-high's 150 math rows swapped in.
5. PPL-high's proportional share (1,052 math rows) is also mostly GSM8K-style (78%), with median response 102 words.

## (d) Release + anonymization dry run (`python -m audit.release.build_release`; report in `dist/release_report/`, not committed)
- **Sync plan for `audit/metrics`:** 4 files changed and 8 new. Four of the new modules import code the release does not have: `audit.labels` (A5c relabelling), `audit.selectors.tie_break` and two metrics helpers. Shipping the A5c-based tables also needs `audit/labels/`, `configs/iso_to_joshi_crosswalk.csv`, `lang2tax_manual.json`, `glotlid_pin.json` and `configs/reference/`.
- **Zip:** 173 files, 53.2 MB (release package + `results/tables/`).
- **Scan, code/docs/configs/tables:** 0 flags. No emails, user or server paths, account URLs, tokens, or any of the 8 local identity terms.
- **Scan, `data/controlled_pool.jsonl`:** 358 flags, all in third-party instruction text. They include example emails (220), example user paths (81), GitHub URLs (19), the words "Carnegie" and "STUDENT" inside instructions, and two secrets-in-code examples, one of which looks like a real bot token.
- **Stale in the release:** `results/*.csv` predate A1c and A5c; `data/controlled_pool_metadata.parquet` has builder tiers, not A5c; the README describes `joshi_resource.json` as the taxonomy. The local identity terms live in `audit/release/identity_terms.local.txt`, which is git-ignored.
