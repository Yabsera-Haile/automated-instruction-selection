"""B6 (CPU): the 10,842 audit table and budget curves for quality with RANDOM tie-breaking,
under the A5c headline labels (lang2tax_flagged_to_unidentified).

  pool order       the released quality selections (verified: rank_by_score reproduces them)
  random ties      tie_seed 0, 1, 2 (the B6 training seeds); reported per seed and as their mean
  1,000 orders     tie seeds 0-999, the A4b interval (mean, 2.5 / 97.5 percentiles), recomputed
                   on the A5c labels with the same orders

Ratios use unique ids (A1c) through the audit's own code (build_tidy / rr_table) for pool order
and seeds 0-2; the 1,000-order pass uses a vectorized top-k that is asserted equal to the audit
code on seeds 0-2.

    python -m audit.metrics.quality_ties_audit
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from audit.labels.relabel import HEADLINE_CURRENT, L2T_HEADLINE, relabel, relabel_lang2tax, relabel_muri_config
from audit.labels.report_a5b import load_pool
from audit.metrics.export_paper_tables import rr_table
from audit.metrics.run_audit import build_tidy
from audit.metrics.tiebreak_counterfactual import _topk_masks
from audit.selectors.tie_break import rank_by_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/results/acl2027/B6/audit_10842"
SC10 = "audit/results/acl2027/A2/derived/scores_N10842.csv"
BUDGETS = [0.01, 0.05, 0.10, 0.25, 0.50]
TIE_SEEDS = [0, 1, 2]
TIERS = ["0", "1", "2", "3", "4", "5", "unlisted", "unidentified"]
LABEL = f"tier_{L2T_HEADLINE}"
AXES = {"resource_tier": "resource_bucket", "skill": "skill_label"}


def load_audit_pool(label: str = HEADLINE_CURRENT) -> pd.DataFrame:
    """The 10,842 pool with every labelling; resource_bucket = tier_<label> (default: the W5 headline,
    lang2tax_muri_config_flagged; L2T_HEADLINE = the A5c sensitivity variant)."""
    d = relabel_muri_config(relabel_lang2tax(relabel(load_pool("10842"), conf_col="glotlid_conf"), conf_col="glotlid_conf"))
    return d.assign(resource_bucket=d[f"tier_{label}"].astype(str), labeling=label)         .sort_values("pool_row_idx").reset_index(drop=True)


def selections(d: pd.DataFrame, scores: np.ndarray) -> list[dict]:
    """Pool-order (released, verified) and random-tie (seeds 0-2) quality selections."""
    sdict = dict(zip(d.pool_row_idx, scores))
    idx2id = dict(zip(d.pool_row_idx, d.id.astype(str)))
    out = []
    for tb, seeds in (("pool_order", [0]), ("random", TIE_SEEDS)):
        for s in seeds:
            ranked = rank_by_score(sdict, tie_break=tb, seed=s, pool_keys=list(d.pool_row_idx))
            for b in BUDGETS:
                k = round(b * len(d))
                ids = [idx2id[i] for i in ranked[:k]]
                if tb == "pool_order":
                    ref = json.load(open(P(f"audit/results/pilot_selections/quality__b{b:g}__s0.json")))["selected_ids"]
                    assert sorted(map(str, ref)) == sorted(ids), f"pool order does not reproduce quality@{b}"
                out.append(dict(selector="quality" if tb == "pool_order" else "quality (random ties)",
                                budget=b, seed=s, selected_ids=ids))
    return out


def interval(d: pd.DataFrame, scores: np.ndarray, n_orders: int = 1000) -> pd.DataFrame:
    """Per (axis, group, budget): RR and kept count over tie seeds 0..n_orders-1."""
    ids = d.id.astype(str).to_numpy()
    first = d.drop_duplicates("id")
    pool_u = {ax: first[col].astype(str).value_counts() for ax, col in AXES.items()}
    lab = {ax: d[col].astype(str).to_numpy() for ax, col in AXES.items()}
    n_u = len(first)
    ks = [round(b * len(d)) for b in BUDGETS]
    acc = {}
    for s, masks in _topk_masks(scores, ks, n_orders):
        for b, k in zip(BUDGETS, ks):
            m = masks[k]
            _, keep = np.unique(ids[m], return_index=True)      # unique ids, first occurrence
            n_sel = len(keep)
            for ax in AXES:
                lv = lab[ax][m][keep]
                g, c = np.unique(lv, return_counts=True)
                cnt = dict(zip(g, c))
                for grp, pu in pool_u[ax].items():
                    kc = cnt.get(grp, 0)
                    acc.setdefault((ax, grp, b), []).append((s, (kc / n_sel) / (pu / n_u), kc))
    rows = []
    for (ax, grp, b), v in acc.items():
        rr = np.array([x[1] for x in v])
        kept = np.array([x[2] for x in v])
        rows.append(dict(axis=ax, group=grp, budget=b, pool_unique=int(pool_u[ax][grp]),
                         rr_1000_mean=rr.mean(), rr_1000_p025=np.percentile(rr, 2.5), rr_1000_p975=np.percentile(rr, 97.5),
                         kept_1000_mean=kept.mean(), kept_1000_p025=np.percentile(kept, 2.5),
                         kept_1000_p975=np.percentile(kept, 97.5), n_orders=n_orders,
                         **{f"_rr_s{s}": dict((x[0], x[1]) for x in v).get(s) for s in TIE_SEEDS}))
    return pd.DataFrame(rows)


def build_table(d: pd.DataFrame, sels: list[dict], iv: pd.DataFrame) -> pd.DataFrame:
    tidy = build_tidy(d, sels, list(AXES.values()), counting="unique")
    per = tidy.pivot_table(index=["group_col", "group", "budget"], columns=["selector", "seed"],
                           values=["representation_ratio", "kept_count"])
    rows = []
    for (gc, g, b), r in per.iterrows():
        ax = {v: k for k, v in AXES.items()}[gc]
        row = dict(axis=ax, group=g, budget=b,
                   rr_pool_order=r[("representation_ratio", "quality", 0)],
                   kept_pool_order=r[("kept_count", "quality", 0)])
        for s in TIE_SEEDS:
            row[f"rr_random_tie_s{s}"] = r[("representation_ratio", "quality (random ties)", s)]
            row[f"kept_random_tie_s{s}"] = r[("kept_count", "quality (random ties)", s)]
        row["rr_random_tie_mean_s0_2"] = np.mean([row[f"rr_random_tie_s{s}"] for s in TIE_SEEDS])
        row["kept_random_tie_mean_s0_2"] = np.mean([row[f"kept_random_tie_s{s}"] for s in TIE_SEEDS])
        rows.append(row)
    t = pd.DataFrame(rows).merge(iv, on=["axis", "group", "budget"], how="left", validate="one_to_one")
    for s in TIE_SEEDS:                                   # fast path == audit code on the B6 seeds
        assert np.allclose(t[f"_rr_s{s}"], t[f"rr_random_tie_s{s}"]), f"vectorized RR differs from build_tidy (seed {s})"
    t = t.drop(columns=[f"_rr_s{s}" for s in TIE_SEEDS])
    t["labeling"] = d.labeling.iloc[0]
    order = {g: i for i, g in enumerate(TIERS)}
    t["_o"] = [order.get(g, 100) if a == "resource_tier" else 200 for a, g in zip(t.axis, t.group)]
    cols = ["labeling", "axis", "group", "budget", "pool_unique", "rr_pool_order", "rr_random_tie_mean_s0_2",
            *[f"rr_random_tie_s{s}" for s in TIE_SEEDS], "rr_1000_mean", "rr_1000_p025", "rr_1000_p975",
            "kept_pool_order", "kept_random_tie_mean_s0_2", *[f"kept_random_tie_s{s}" for s in TIE_SEEDS],
            "kept_1000_mean", "kept_1000_p025", "kept_1000_p975", "n_orders"]
    return t.sort_values(["axis", "_o", "group", "budget"])[cols].reset_index(drop=True)


def table5(t: pd.DataFrame) -> pd.DataFrame:
    """The 5% audit table for quality, paper layout: one row per group."""
    x = t[np.isclose(t.budget, 0.05)].copy()
    f = lambda v: f"{v:.2f}"
    x["random ties (mean s0-2)"] = x.rr_random_tie_mean_s0_2.map(f)
    x["1,000 orders: mean [2.5, 97.5]"] = [f"{m:.2f} [{lo:.2f}, {hi:.2f}]" for m, lo, hi in
                                           zip(x.rr_1000_mean, x.rr_1000_p025, x.rr_1000_p975)]
    x["pool order (trained)"] = x.rr_pool_order.map(f)
    x["random ties per seed"] = [" / ".join(f"{r[f'rr_random_tie_s{s}']:.2f}" for s in TIE_SEEDS) for _, r in x.iterrows()]
    return x[["axis", "group", "pool_unique", "pool order (trained)", "random ties (mean s0-2)",
              "random ties per seed", "1,000 orders: mean [2.5, 97.5]"]]


def plot(t: pd.DataFrame, axis: str, path: str) -> None:
    import math
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
    sub = t[t.axis == axis]
    groups = list(dict.fromkeys(sub.group))
    nc = 3 if len(groups) % 3 == 0 else 4
    nr = math.ceil(len(groups) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.6 * nr), squeeze=False, sharex=True)
    for i, g in enumerate(groups):
        ax = axes[i // nc][i % nc]
        d = sub[sub.group == g].sort_values("budget")
        x = d.budget * 100
        ax.fill_between(x, d.rr_1000_p025, d.rr_1000_p975, color=ORANGE, alpha=0.16, lw=0,
                        label="random ties, 1,000 orders (95%)")
        ax.plot(x, d.rr_random_tie_mean_s0_2, color=ORANGE, lw=2, ls="--", marker="s", ms=5,
                markeredgecolor="white", markeredgewidth=1.5, label="random ties, mean of tie seeds 0-2")
        ax.plot(x, d.rr_pool_order, color=BLUE, lw=2, marker="o", ms=5, markeredgecolor="white",
                markeredgewidth=1.5, label="pool order (trained)")
        ax.axhline(1.0, color=MUTED, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50])
        ax.set_xticklabels(["1", "5", "10", "25", "50"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"{'tier ' if axis == 'resource_tier' and g not in ('unlisted', 'unidentified') else ''}{g}"
                     f"  (n={int(d.pool_unique.iloc[0])})", fontsize=9, color=INK)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        if i % nc == 0:
            ax.set_ylabel("representation ratio", fontsize=8, color=MUTED)
        if i // nc == nr - 1:
            ax.set_xlabel("budget (%)", fontsize=8, color=MUTED)
    for j in range(len(groups), nr * nc):
        axes[j // nc][j % nc].axis("off")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(f"Quality selector, 10,842 audit pool, by {axis.replace('_', ' ')} ({t.labeling.iloc[0]} labels)",
                 fontsize=10, color=INK, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(n_orders: int = 1000, label: str = HEADLINE_CURRENT, out: str | None = None):
    global OUT
    OUT = out or OUT
    os.chdir(ROOT)
    os.makedirs(OUT, exist_ok=True)
    d = load_audit_pool(label)
    sc = pd.read_csv(P(SC10)).set_index("pool_row_idx").loc[d.pool_row_idx]
    assert (sc.id.astype(str).to_numpy() == d.id.astype(str).to_numpy()).all()
    scores = sc.judge_score.to_numpy(float)
    sels = selections(d, scores)
    t = build_table(d, sels, interval(d, scores, n_orders))
    t.to_csv(f"{OUT}/rr_quality_ties_lang2tax_all_budgets.csv", index=False, float_format="%.6g")
    table5(t).to_csv(f"{OUT}/rr5_quality_ties_lang2tax.csv", index=False)
    plot(t, "resource_tier", f"{OUT}/rr_quality_ties_budget_curve_resource_tier.png")
    plot(t, "skill", f"{OUT}/rr_quality_ties_budget_curve_skill.png")
    pd.set_option("display.width", 250)
    print(table5(t).to_string(index=False))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=HEADLINE_CURRENT)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(label=a.label, out=a.out)
