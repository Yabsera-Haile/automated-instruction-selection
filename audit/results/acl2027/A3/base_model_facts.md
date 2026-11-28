# V8 — Raw files behind two base-model facts

## Fact 1: "Qwen2.5-7B MMLU stayed between 0.745 and 0.753 across all selectors and budgets"

**Confirmed.** Nine Round-1 conditions range from **0.7446** (perplexity-low @5%) to **0.7533**
(full data), which rounds to 0.745–0.753.

- **Metric:** lm-eval \`mmlu\` group accuracy (\`acc,none\`, \`sample_len\` 9,183 = full MMLU).
- **Model:** \`Qwen/Qwen2.5-7B\`, the Round-1 default (\`audit/configs/stageb_train.yaml\` line 2;
  \`run_stageb_train.py\` \`--target_model\`). Round-1 files sit directly in \`audit/results/stageb/\`,
  before per-model folders existed.
- **Commit:** all files below are in git from \`31793cd\` (2026-07-02, "B-4 Wave 1: Belebele+MMLU eval
  for 6 remaining models").

| Selector | Budget | MMLU | Table source (git) | Raw lm-eval output | Check |
|---|---|---|---|---|---|
| full | 1 | 0.7533 | `audit/results/stageb/stageb_results.parquet` | MISSING (raw lm-eval JSON never committed; server only) | — |
| perplexity-high | 0.05 | 0.7475 | `audit/results/stageb/stageb_results.parquet` | MISSING (raw lm-eval JSON never committed; server only) | — |
| perplexity-high | 0.1 | 0.7491 | `audit/results/stageb/stageb_results.parquet` | MISSING (raw lm-eval JSON never committed; server only) | — |
| perplexity-low | 0.05 | 0.7446 | `audit/results/stageb/stageb_results.parquet` | `audit/results/stageb/eval/perplexity-low__b0.05.json` | matches parquet |
| perplexity-low | 0.1 | 0.7503 | `audit/results/stageb/stageb_results.parquet` | `audit/results/stageb/eval/perplexity-low__b0.1.json` | matches parquet |
| quality | 0.05 | 0.7482 | `audit/results/stageb/stageb_results.parquet` | `audit/results/stageb/eval/quality__b0.05.json` | matches parquet |
| quality | 0.1 | 0.7482 | `audit/results/stageb/stageb_results.parquet` | `audit/results/stageb/eval/quality__b0.1.json` | matches parquet |
| random | 0.05 | 0.7484 | `audit/results/stageb/stageb_results.parquet` | `audit/results/stageb/eval/random__b0.05.json` | matches parquet |
| random | 0.1 | 0.7501 | `audit/results/stageb/stageb_results.parquet` | `audit/results/stageb/eval/random__b0.1.json` | matches parquet |

- **Raw outputs:** for six of nine conditions the per-subject lm-eval output is in git and matches
  the parquet exactly. For **perplexity-high @5%, @10% and full data** only the parquet value is in
  git; their raw JSONs were never committed. Those three are marked MISSING (server). The range
  itself does not depend on them, except that its top (0.7533) is the full-data value.
- **Not covered:** the base (untrained) Qwen2.5-7B has no MMLU row in this parquet, so the range is
  across *trained* conditions only.

## Fact 2: "Gemma-3-1B passed the Belebele above-chance gate on 0 of 12 languages"

**Not supported as stated.** Under the rule written in the gate file, the result is **3 of 12**.

- **Source:** \`audit/results/stageb/gemma-3-1b-pt/abovechance_gemma-3-1b-pt.json\` (git; first
  \`8c3f71d\`, re-run with a BOS fix in \`147506b\`, both 2026-07-08).
- **Raw Belebele outputs:** \`audit/results/stageb/gemma-3-1b-pt/eval/base.json\` (git).
- **Stored rule:** \`acc − 1.645·stderr > 0.25\` (one-sided 95%, no multiple-comparison correction).
- **Under that rule:** ceb, mlt and tsn pass, in **both** versions of the file.
- **Under a Bonferroni correction over the 12 languages** (one-sided z = 2.638), or under
  Holm: **0 of 12 pass**.
- **Control languages:** 0 of 4 pass either way. **English is at chance** (0.2489, p = 0.53), so the
  3 uncorrected "passes" are what multiple testing produces: their p-values are 0.011–0.016, and the
  expected number of false passes at α = 0.05 is 0.6.

| Language | acc | stderr | LB (z = 1.645) | pass | LB (Bonferroni) | pass | one-sided p |
|---|---|---|---|---|---|---|---|
| ceb | 0.2833 | 0.0150 | 0.2586 | **yes** | 0.2437 | no | 0.0132 |
| plt | 0.2600 | 0.0146 | 0.2360 | no | 0.2215 | no | 0.2467 |
| bod | 0.2611 | 0.0146 | 0.2371 | no | 0.2226 | no | 0.2235 |
| yor | 0.2333 | 0.0141 | 0.2101 | no | 0.1961 | no | 0.8819 |
| tsn | 0.2822 | 0.0150 | 0.2575 | **yes** | 0.2426 | no | 0.0159 |
| som | 0.2711 | 0.0148 | 0.2468 | no | 0.2321 | no | 0.0770 |
| kir | 0.2522 | 0.0145 | 0.2283 | no | 0.2139 | no | 0.4397 |
| fuv | 0.2433 | 0.0143 | 0.2198 | no | 0.2056 | no | 0.6803 |
| hau | 0.2633 | 0.0147 | 0.2391 | no | 0.2245 | no | 0.1828 |
| wol | 0.2611 | 0.0146 | 0.2371 | no | 0.2226 | no | 0.2235 |
| mlt | 0.2844 | 0.0150 | 0.2597 | **yes** | 0.2448 | no | 0.0109 |
| zul | 0.2744 | 0.0149 | 0.2499 | no | 0.2351 | no | 0.0508 |
| *control:* | | | | | | | |
| eng | 0.2489 | 0.0144 | 0.2252 | no | 0.2109 | no | 0.5304 |
| spa | 0.2700 | 0.0148 | 0.2457 | no | 0.2310 | no | 0.0883 |
| cmn | 0.2611 | 0.0146 | 0.2371 | no | 0.2226 | no | 0.2235 |
| arb | 0.2656 | 0.0147 | 0.2414 | no | 0.2268 | no | 0.1443 |

**Consistency with Gemma-3-4B** (\`audit/results/stageb/gemma-3-4b-pt/abovechance_gemma-3-4b-pt.json\`, git):

| Rule | Gemma-3-1B | Gemma-3-4B |
|---|---|---|
| Uncorrected one-sided 95% (the stored rule; ROUND3_SUMMARY's "10/12") | 3 / 12 | 10 / 12 |
| Bonferroni over 12 | **0 / 12** | **7 / 12** — exactly the 7 decisive languages (ceb, plt, som, kir, hau, mlt, zul) |

**Recommendation:** state the gate as one-sided with a Bonferroni correction across the 12
languages. That rule gives the paper's "0 of 12" for the 1B and reproduces the 4B's 7 decisive
languages. If the paper keeps the uncorrected rule, the 1B result must read 3 of 12 (at chance on
English), and the 4B 10 of 12.
