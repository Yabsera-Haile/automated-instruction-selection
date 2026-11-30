"""A6: bootstrap confidence intervals for the 10,842 audit representation ratios.

For every deterministic selector, the pool of UNIQUE ids (A1c; 10,816) is resampled with
replacement B times. In each resample the selector's own rule is re-applied to the saved
per-example scores (audit/results/acl2027/A2/derived/scores_N10842.csv), keeping k = round(b * n)
items, and the representation ratio per group is recomputed:

    RR_g = (selected items in g / k) / (resample items in g / n)

Resample items are counted with multiplicity (a duplicated draw is two items). Groups use the A5c
headline labels (lang2tax_flagged_to_unidentified: tiers 0-5, unlisted, unidentified) and the
skill labels.

Selector rules. Each is verified to reproduce the released selections exactly, in set and in
order, at all five budgets, on the original 10,842 rows:
  quality          judge score descending, stable (ties keep pool order). Also reported as
                   "quality (random ties)", where ties are broken by a fresh random order per resample.
  perplexity-low   NLL ascending, first k          perplexity-high  NLL ascending, last k
  perplexity-mid   NLL ascending, central k (start = (n - k) // 2)
  ifd              drop IFD >= 1 or non-finite; IFD descending, first k
  rdsplus          round-robin over 5 tasks (alpacafarm, gsm8k, bbh, tydiqa, mmlu), each sorted by
                   its max cosine score descending; an item enters at its first pop. Closed form:
                   time(i) = min_t(rank_t(i) * 5 + t), keep the k earliest.
Within a resample, rows keep pool order (draws sorted by pool position), so stable-sort ties
behave as in the released selectors.

random     analytic: kept count ~ Hypergeometric(N, K_g, k) on the unique pool (no resampling).
semdedup   skipped: its selection depends on the pool itself (clustering), so the scores are not
           per-example and fixed.

    python -m audit.metrics.bootstrap_rr --n_boot 1000
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from audit.metrics.quality_ties_audit import load_audit_pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/results/acl2027/A6"
SCORES = "audit/results/acl2027/A2/derived/scores_N10842.csv"
A5C_RR = "audit/results/acl2027/A5c/rr_all_budgets_by_labeling.csv"
LABELING = "lang2tax_flagged_to_unidentified"
BUDGETS = [0.05, 0.10]
RDS_TASKS = ["alpacafarm", "gsm8k_shots", "bbh_shots", "tydiqa_shots", "mmlu_shots"]   # meta eval_datasets order
DETERMINISTIC = ["quality", "perplexity-low", "perplexity-high", "perplexity-mid", "ifd", "rdsplus"]
SCORE_COLS = {"quality": ["judge_score"], "perplexity-low": ["ppl_nll"], "perplexity-high": ["ppl_nll"],
              "perplexity-mid": ["ppl_nll"], "ifd": ["ifd_score"], "rdsplus": [f"rds_max_{t}" for t in RDS_TASKS]}
TIERS = ["0", "1", "2", "3", "4", "5", "unlisted", "unidentified"]


def select(name: str, S: dict, k: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Positions selected by `name`'s rule from score arrays S (rows in pool order)."""
    if name in ("quality", "quality (random ties)"):
        x = S["judge_score"]
        if name == "quality":
            return np.argsort(-x, kind="stable")[:k]
        return np.lexsort((rng.random(len(x)), -x))[:k]
    if name.startswith("perplexity"):
        a = np.argsort(S["ppl_nll"], kind="stable")
        n = len(a)
        if name == "perplexity-low":
            return a[:k]
        if name == "perplexity-high":
            return a[n - k:]
        st = (n - k) // 2
        return a[st:st + k]
    if name == "ifd":
        x = S["ifd_score"]
        v = np.where(np.isfinite(x) & (x < 1.0))[0]
        return v[np.argsort(-x[v], kind="stable")][:k]
    if name == "rdsplus":
        n = len(S[f"rds_max_{RDS_TASKS[0]}"])
        t = np.full(n, np.inf)
        rank = np.empty(n)
        for j, task in enumerate(RDS_TASKS):
            rank[np.argsort(-S[f"rds_max_{task}"], kind="stable")] = np.arange(n)
            t = np.minimum(t, rank * len(RDS_TASKS) + j)
        return np.argsort(t, kind="stable")[:k]
    raise ValueError(name)


def unique_table(label: str | None = None) -> tuple[pd.DataFrame, dict, list[str]]:
    """Unique ids in pool order with the tier labelling (default: headline), skill and every saved score column."""
    d = load_audit_pool(label) if label else load_audit_pool()
    s = pd.read_csv(P(SCORES)).set_index("pool_row_idx").loc[d.pool_row_idx].reset_index()
    assert (s.id.astype(str).to_numpy() == d.id.astype(str).to_numpy()).all()
    d = pd.concat([d.reset_index(drop=True), s.drop(columns=["pool_row_idx", "id"])], axis=1)
    u = d.drop_duplicates("id").reset_index(drop=True)          # first occurrence = A1c unique
    missing = [sel for sel, cols in SCORE_COLS.items() if not all(c in u.columns for c in cols)]
    cols = sorted({c for sel, cs in SCORE_COLS.items() if sel not in missing for c in cs})
    return u, {c: u[c].to_numpy(float) for c in cols}, missing


def rr_vec(sel_pos: np.ndarray, draws: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    pool = np.bincount(codes[draws], minlength=n_groups) / len(draws)
    kept = np.bincount(codes[draws[sel_pos]], minlength=n_groups) / len(sel_pos)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pool > 0, kept / pool, np.nan)


def bootstrap(u: pd.DataFrame, S: dict, selectors: list[str], n_boot: int, seed: int) -> pd.DataFrame:
    axes = {"resource_tier": u.resource_bucket.astype(str).to_numpy(), "skill": u.skill_label.astype(str).to_numpy()}
    enc = {ax: pd.factorize(v, sort=True) for ax, v in axes.items()}
    n = len(u)
    ks = {b: round(b * n) for b in BUDGETS}
    rng = np.random.default_rng(seed)
    tie_rng = np.random.default_rng(seed + 1)
    acc = {}
    point = {}
    full = np.arange(n)
    for name in selectors:                                       # point estimate on the unique pool
        for b, k in ks.items():
            pos = select(name, S, k, np.random.default_rng(seed + 2))
            for ax, (codes, labs) in enc.items():      # random ties: no single point (see B6 / A4b)
                point[(name, b, ax)] = (np.full(len(labs), np.nan) if name == "quality (random ties)"
                                        else rr_vec(pos, full, codes, len(labs)))
    for _ in range(n_boot):
        draws = np.sort(rng.integers(0, n, n))                   # pool order kept within the resample
        Sb = {c: v[draws] for c, v in S.items()}
        for name in selectors:
            for b, k in ks.items():
                pos = select(name, Sb, k, tie_rng)
                for ax, (codes, labs) in enc.items():
                    acc.setdefault((name, b, ax), []).append(rr_vec(pos, draws, codes, len(labs)))
    rows = []
    for (name, b, ax), vals in acc.items():
        V = np.vstack(vals)
        codes, labs = enc[ax]
        for gi, g in enumerate(labs):
            v = V[:, gi]
            ok = v[~np.isnan(v)]
            rows.append(dict(selector=name, axis=ax, group=g, budget=b, method="bootstrap",
                             pool_unique=int((codes == gi).sum()), k=ks[b], rr_point=point[(name, b, ax)][gi],
                             rr_p025=np.percentile(ok, 2.5), rr_p50=np.percentile(ok, 50), rr_p975=np.percentile(ok, 97.5),
                             rr_boot_mean=ok.mean(), share_resamples_rr0=float((ok == 0).mean()),
                             n_valid=len(ok), n_boot=n_boot))
    return pd.DataFrame(rows)


def random_hypergeom(u: pd.DataFrame) -> pd.DataFrame:
    n = len(u)
    rows = []
    for ax, col in {"resource_tier": "resource_bucket", "skill": "skill_label"}.items():
        for g, K in u[col].astype(str).value_counts().items():
            for b in BUDGETS:
                k = round(b * n)
                q = hypergeom.ppf([0.025, 0.5, 0.975], n, K, k)
                scale = (1 / k) / (K / n)
                rows.append(dict(selector="random", axis=ax, group=g, budget=b, method="hypergeometric",
                                 pool_unique=int(K), k=k, rr_point=1.0, rr_p025=q[0] * scale, rr_p50=q[1] * scale,
                                 rr_p975=q[2] * scale, rr_boot_mean=1.0, share_resamples_rr0=float(hypergeom.pmf(0, n, K, k)),
                                 n_valid=np.nan, n_boot=np.nan))
    return pd.DataFrame(rows)


def reported(t: pd.DataFrame) -> pd.DataFrame:
    """Attach the paper's A5c value (selections on the 10,842 rows, unique-id counting; random = seed mean)."""
    r = pd.read_csv(P(A5C_RR))
    r = r[r.labeling == LABELING][["selector", "axis", "group", "budget", "representation_ratio"]]
    r = r.rename(columns={"representation_ratio": "rr_reported_a5c"})
    r["group"] = r.group.astype(str)
    t = t.merge(r, on=["selector", "axis", "group", "budget"], how="left")
    t["ci_excludes_1"] = (t.rr_p975 < 1) | (t.rr_p025 > 1)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default=None, help="tier labelling (default: the headline, relabel.HEADLINE_CURRENT)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.chdir(ROOT)
    out = a.out
    os.makedirs(out, exist_ok=True)
    u, S, missing = unique_table(a.label)
    sels = [s for s in DETERMINISTIC if s not in missing] + (["quality (random ties)"] if "quality" not in missing else [])
    t = pd.concat([bootstrap(u, S, sels, a.n_boot, a.seed), random_hypergeom(u)], ignore_index=True)
    extra = [dict(selector=s, method="MISSING (scores not saved)") for s in missing] + \
            [dict(selector="semdedup", method="SKIPPED (selection depends on the pool itself)")]
    t = reported(pd.concat([t, pd.DataFrame(extra)], ignore_index=True))
    order = {g: i for i, g in enumerate(TIERS)}
    t["_o"] = [order.get(g, 100) for g in t.group.astype(str)]
    t = t.sort_values(["axis", "budget", "selector", "_o", "group"], na_position="last").drop(columns="_o")
    cols = ["selector", "axis", "group", "budget", "method", "pool_unique", "k", "rr_reported_a5c", "rr_point",
            "rr_p025", "rr_p50", "rr_p975", "rr_boot_mean", "ci_excludes_1", "share_resamples_rr0", "n_valid", "n_boot"]
    t["labeling"] = u.labeling.iloc[0]
    t[cols + ["labeling"]].to_csv(f"{out}/rr_bootstrap_ci.csv", index=False, float_format="%.6g")
    print(f"wrote {out}/rr_bootstrap_ci.csv ({len(t)} rows, labeling {u.labeling.iloc[0]}); missing={missing}")


if __name__ == "__main__":
    main()
