"""A4: judge scores and quality-selector retention by resource tier x source (10,842 pool).

All counts are over UNIQUE example ids (A1c definition). Inputs are all in git:
  scores   audit/results/acl2027/A2/derived/scores_N10842.csv   (judge_score; server-collected)
  labels   audit/stageb/data/metadata_pilot.parquet               (tier, source, language)
  quality  audit/results/pilot_selections/quality__b{b}__s0.json  (== released selections)

    python -m audit.metrics.judge_by_source --out_dir audit/results/acl2027/A4
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCORES = "audit/results/acl2027/A2/derived/scores_N10842.csv"
LABELS = "audit/stageb/data/metadata_pilot.parquet"
SEL = "audit/results/pilot_selections/quality__b{b}__s0.json"
AYA = "ai2-adapt-dev/tulu_v3.9_aya_100k"
BUDGETS = ["0.01", "0.05", "0.1", "0.25", "0.5"]


def short(src: str) -> str:
    return "MURI-IT" if src == "muri" else src.split("/")[-1]


def load() -> pd.DataFrame:
    md = pd.read_parquet(os.path.join(ROOT, LABELS))
    sc = pd.read_csv(os.path.join(ROOT, SCORES))
    d = md[["pool_row_idx", "id", "source", "language", "resource_bucket"]].merge(
        sc[["pool_row_idx", "id", "judge_score"]], on=["pool_row_idx", "id"], validate="one_to_one")
    assert len(d) == 10842
    # every copy of a repeated id must agree on score and labels before collapsing
    assert (d.groupby("id")[["judge_score", "source", "resource_bucket"]].nunique() <= 1).all().all()
    d = d.sort_values("pool_row_idx").drop_duplicates("id").reset_index(drop=True)
    d["src"] = d.source.map(short)
    d["family"] = np.where(d.src == "MURI-IT", "MURI-IT", "Tulu-3")
    return d


def summarize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = df.groupby(keys).judge_score
    out = g.agg(n="size", mean="mean", sd_ddof0=lambda s: s.std(ddof=0), sd_ddof1=lambda s: s.std(ddof=1)).reset_index()
    for k in range(1, 6):
        out[f"n_rating_{k}"] = df.assign(_r=(df.judge_score == k)).groupby(keys)._r.sum().values
    return out


def welch_and_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0):
    t = stats.ttest_ind(a, b, equal_var=False)
    rng = np.random.default_rng(seed)
    diffs = rng.choice(a, (n_boot, len(a))).mean(1) - rng.choice(b, (n_boot, len(b))).mean(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(diff=a.mean() - b.mean(), welch_t=t.statistic, welch_df=t.df, welch_p=t.pvalue,
                boot_ci_lo=lo, boot_ci_hi=hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="audit/results/acl2027/A4")
    a = ap.parse_args()
    out = os.path.join(ROOT, a.out_dir)
    os.makedirs(out, exist_ok=True)
    d = load()
    src_note = f"{SCORES} (judge_score) + {LABELS} (tier, source, language); unique ids"

    # ---- (a) tier x source, (b) Aya by tier, (c) MURI vs Tulu within tiers 0-2 -> judge_by_tier_source.csv
    parts = []
    s = summarize(d, ["resource_bucket", "src"]); s.insert(0, "view", "a_tier_x_source"); parts.append(s)
    s = summarize(d[d.source == AYA], ["resource_bucket"]); s.insert(0, "view", "b_aya_by_tier"); s["src"] = "tulu_v3.9_aya_100k"; parts.append(s)
    eng = d[(d.source == AYA) & (d.language == "eng")]
    s = summarize(eng, ["resource_bucket"]); s.insert(0, "view", "b_aya_english_only"); s["src"] = "tulu_v3.9_aya_100k (eng)"; parts.append(s)
    low = d[d.resource_bucket.isin([0, 1, 2])]
    s = summarize(low, ["resource_bucket", "family"]).rename(columns={"family": "src"}); s.insert(0, "view", "c_muri_vs_tulu_tier"); parts.append(s)
    s = summarize(low, ["family"]).rename(columns={"family": "src"}); s.insert(0, "view", "c_muri_vs_tulu_tiers0-2"); s["resource_bucket"] = "0-2"; parts.append(s)
    s = summarize(d, ["resource_bucket"]); s.insert(0, "view", "i_tier_all_sources"); s["src"] = "ALL"; parts.append(s)
    J = pd.concat(parts, ignore_index=True)[["view", "resource_bucket", "src", "n", "mean", "sd_ddof0", "sd_ddof1"]
                                            + [f"n_rating_{k}" for k in range(1, 6)]]
    J["source"] = src_note
    J.to_csv(os.path.join(out, "judge_by_tier_source.csv"), index=False, float_format="%.6g")
    Ji = J[J.view == "i_tier_all_sources"][["resource_bucket", "n", "mean", "sd_ddof0", "sd_ddof1"]].copy()
    for c in ["mean", "sd_ddof0", "sd_ddof1"]:
        Ji[c] = Ji[c].map(lambda x: f"{x:.3f}")
    Ji["source"] = src_note
    Ji.to_csv(os.path.join(out, "verify_i_judge_by_tier_unique.csv"), index=False)

    # Aya tiers 0-2 vs Aya tier 5
    aya = d[d.source == AYA]
    test = welch_and_bootstrap(aya[aya.resource_bucket.isin([0, 1, 2])].judge_score.to_numpy(float),
                               aya[aya.resource_bucket == 5].judge_score.to_numpy(float))
    test.update(n_low=int(aya.resource_bucket.isin([0, 1, 2]).sum()), n_hi=int((aya.resource_bucket == 5).sum()),
                mean_low=aya[aya.resource_bucket.isin([0, 1, 2])].judge_score.mean(),
                mean_hi=aya[aya.resource_bucket == 5].judge_score.mean(),
                n_hi_eng=int(((aya.resource_bucket == 5) & (aya.language == "eng")).sum()))
    # Aya tier 0 is mostly Arabic dialects split out by language ID (low-confidence labels); the
    # clearly low-resource Aya languages sit in tier 2 -> also test tier 2 alone against tier 5.
    t2 = welch_and_bootstrap(aya[aya.resource_bucket == 2].judge_score.to_numpy(float),
                             aya[aya.resource_bucket == 5].judge_score.to_numpy(float))
    test = {"aya_tiers0-2_vs_tier5": test, "aya_tier2_vs_tier5": t2}
    json.dump(test, open(os.path.join(out, "aya_test.json"), "w"), indent=2)

    # ---- quality selector: retention by tier x source; tie-break counterfactual -> rr_by_tier_source.csv
    n5_total = int((d.judge_score == 5).sum())
    rows = []
    for b in BUDGETS:
        sel = set(map(str, json.load(open(os.path.join(ROOT, SEL.format(b=b))))["selected_ids"]))
        dd = d.assign(kept=d.id.isin(sel))
        k = int(dd.kept.sum())
        pool_n = len(dd)
        for view, keys in [("a_tier_x_source", ["resource_bucket", "src"]), ("b_aya_by_tier", ["resource_bucket"]),
                           ("tier", ["resource_bucket"]), ("c_family_tier", ["resource_bucket", "family"])]:
            base = dd[dd.source == AYA] if view == "b_aya_by_tier" else dd
            for key, g in base.groupby(keys):
                key = key if isinstance(key, tuple) else (key,)
                n, kept, n5 = len(g), int(g.kept.sum()), int((g.judge_score == 5).sum())
                # Same ratings, ties broken at random instead of by pool order: while k <= #5-ratings,
                # each 5-rated example is kept with probability k / #5-ratings.
                exp_kept = n5 * min(1.0, k / n5_total) if k <= n5_total else np.nan
                rows.append(dict(budget=float(b), view=view, resource_bucket=key[0],
                                 src=(key[1] if len(key) > 1 else ("tulu_v3.9_aya_100k" if view == "b_aya_by_tier" else "ALL")),
                                 pool_n=n, kept=kept, share_kept=kept / n,
                                 rr=(kept / k) / (n / pool_n), n_rated5=n5,
                                 expected_kept_random_tiebreak=exp_kept,
                                 rr_random_tiebreak=(exp_kept / k) / (n / pool_n) if k <= n5_total else np.nan))
    R = pd.DataFrame(rows)
    R["source"] = f"{SEL} (quality selection) + {src_note}"
    R.to_csv(os.path.join(out, "rr_by_tier_source.csv"), index=False, float_format="%.6g")
    print(f"wrote {out}: judge {len(J)} rows, rr {len(R)} rows; 5-rated examples = {n5_total}")
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    main()
