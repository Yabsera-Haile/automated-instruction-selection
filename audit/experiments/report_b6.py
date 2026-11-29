"""B6 report: pool-order vs random-tie quality cells, every metric; P2 2% vs random@2% (B3).

Reads  audit/results/acl2027/B6/b6_results.csv     random-tie cells (+ pool-order R4 quality cells,
                                                    collected on the server with the same parser)
       audit/results/stagec/phase2/results.parquet pool-order Stage C quality cells (pre-B3 view)
       audit/results/acl2027/B3/b3_results.csv     random@2%
Writes audit/results/acl2027/B6/b6_per_seed.csv                  per cell x tie_break x seed: macros
       audit/results/acl2027/B6/comparison_pool_vs_random_tie.csv every metric, per language and macro
       audit/results/acl2027/B6/p2_2pct_vs_random2.csv            quality none@2% (both tie-breaks) - random@2%

SD = sample SD (ddof=1). Welch t-test over seeds. A value that is not on disk is left empty
(MISSING), never estimated.

    python -m audit.experiments.report_b6
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

from audit.experiments.report_b3 import DECISIVE, CONTROL, load_phase2_table, load_b3, _per_seed, vs_reference

OUT = "audit/results/acl2027/B6"
DDOF = 1
MACROS = ["dec:heldout_ppl", "con:heldout_ppl", "dec:belebele", "con:belebele",
          "dec:chrf_eng_to_xx", "dec:chrf_xx_to_eng", "mmlu", "gsm8k", "ifeval", "mbpp"]


def stagec_key(cell: str):
    """quality-rt__language__absolute__b10 -> ('quality', 'language', 'absolute', 0.10); none -> axis '-'."""
    parts = cell.split("__")
    b = int(parts[-1][1:]) / 100
    return ("quality", "-", "none", b) if parts[1] == "none" else ("quality", parts[1], parts[2], b)


def load_rows() -> pd.DataFrame:
    """Long rows (cell, tie_break, seed, group, metric, value) for both tie-breaks."""
    p = f"{OUT}/b6_results.csv"
    b6 = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=["cell", "tie_break", "seed", "group", "metric", "value"])
    b6 = b6[["cell", "tie_break", "seed", "group", "metric", "value"]]
    sc_cells = sorted(c for c in b6.cell.unique() if c.count("__") >= 2) if len(b6) else []
    p2 = load_phase2_table()
    po = []
    for c in sc_cells:
        sel, ax, fl, bud = stagec_key(c)
        x = p2[(p2.selector == sel) & (p2.axis == ax) & (p2.floor == fl) & np.isclose(p2.budget, bud)]
        po.append(x.assign(cell=c, tie_break="pool_order")[["cell", "tie_break", "seed", "group", "metric", "value"]])
    return pd.concat([b6] + po, ignore_index=True)


def per_language(rows: pd.DataFrame) -> pd.DataFrame:
    x = rows[rows.group.isin(DECISIVE + CONTROL)].copy()
    x["k"] = x.group + ":" + x.metric
    return x[["cell", "tie_break", "seed", "k", "value"]]


def macros(rows: pd.DataFrame) -> pd.DataFrame:
    """Per-seed macros; a macro is only formed when every language of its set is present."""
    r = rows.assign(cell=rows.cell + "||" + rows.tie_break)
    m = _per_seed(r)
    need = {"dec": len(DECISIVE), "con": len(CONTROL)}
    m = m[[(k.split(":")[0] not in need) or n == need[k.split(":")[0]] for k, n in zip(m.k, m.n_groups)]]
    m[["cell", "tie_break"]] = m.cell.str.split(r"\|\|", expand=True)
    return m[["cell", "tie_break", "seed", "k", "value"]]


def compare(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cell, k), g in long.groupby(["cell", "k"]):
        a = g[g.tie_break == "pool_order"].sort_values("seed")
        b = g[g.tie_break == "random"].sort_values("seed")
        va, vb = a.value.to_numpy(float), b.value.to_numpy(float)
        sd = lambda v: v.std(ddof=DDOF) if len(v) > DDOF else np.nan
        t, p = (stats.ttest_ind(vb, va, equal_var=False) if len(va) > 1 and len(vb) > 1 else (np.nan, np.nan))
        rows.append(dict(cell=cell, metric=k, level="macro" if k.split(":")[0] in ("dec", "con") or ":" not in k else "language",
                         pool_order_mean=va.mean() if len(va) else np.nan, pool_order_sd=sd(va), pool_order_n=len(va),
                         pool_order_seeds=",".join(map(str, a.seed)),
                         random_tie_mean=vb.mean() if len(vb) else np.nan, random_tie_sd=sd(vb), random_tie_n=len(vb),
                         random_tie_seeds=",".join(map(str, b.seed)),
                         diff_random_minus_pool=(vb.mean() - va.mean()) if len(va) and len(vb) else np.nan,
                         welch_t=t, welch_p=p, sd_ddof=DDOF))
    out = pd.DataFrame(rows)
    order = {k: i for i, k in enumerate(MACROS)}
    out["_o"] = out.metric.map(lambda k: order.get(k, 100))
    return out.sort_values(["cell", "level", "_o", "metric"]).drop(columns="_o").reset_index(drop=True)


def vs_random2(mac: pd.DataFrame) -> pd.DataFrame:
    """quality none@2% (pool order, random tie) against random@2% from B3."""
    m = mac[mac.cell == "quality-rt__none__b02"].copy()
    if m.empty:
        return pd.DataFrame()
    m["cell"] = "quality none@2% (" + m.tie_break + ")"
    b3 = load_b3()
    b3 = b3[b3.cell == "random|-|random|0.02"]
    both = pd.concat([m[["cell", "seed", "k", "value"]], b3[["cell", "seed", "k", "value"]]], ignore_index=True)
    import audit.experiments.report_b3 as R
    assert R.DDOF == DDOF
    return vs_reference(both, "random|-|random|0.02", sorted(m.cell.unique()), metrics=MACROS)


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    rows = load_rows()
    if rows.empty:
        print("report_b6: no B6 results yet")
        return
    mac = macros(rows)
    mac.pivot_table(index=["cell", "tie_break", "seed"], columns="k", values="value").reset_index() \
        .to_csv(f"{OUT}/b6_per_seed.csv", index=False)
    cmp_ = compare(pd.concat([mac, per_language(rows)], ignore_index=True))
    cmp_.to_csv(f"{OUT}/comparison_pool_vs_random_tie.csv", index=False)
    v2 = vs_random2(mac)
    if len(v2):
        v2.to_csv(f"{OUT}/p2_2pct_vs_random2.csv", index=False)
    pd.set_option("display.width", 250)
    show = cmp_[cmp_.level == "macro"][["cell", "metric", "pool_order_mean", "pool_order_sd", "pool_order_n",
                                        "random_tie_mean", "random_tie_sd", "random_tie_n", "diff_random_minus_pool", "welch_p"]]
    print("\n=== pool order vs random tie (macros, sample SD) ===\n" + show.round(3).to_string(index=False))
    if len(v2):
        print("\n=== quality none@2% vs random@2% (B3), sample SD ===\n" +
              v2[["cell", "metric", "cell_mean", "cell_sd", "ref_mean", "ref_sd", "diff", "welch_p"]].round(3).to_string(index=False))
    print(f"\nwrote {OUT}/b6_per_seed.csv, comparison_pool_vs_random_tie.csv" + (", p2_2pct_vs_random2.csv" if len(v2) else ""))


if __name__ == "__main__":
    main()
