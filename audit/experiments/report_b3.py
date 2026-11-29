"""B3 report: put the new B3 cells next to the existing Phase-2 cells.

Reads  audit/results/acl2027/B3/b3_results.csv          (server output of run_b3 --collect_only)
       audit/results/stagec/phase2/results.parquet      (existing Phase-1/2 cells, unmodified)
Writes audit/results/acl2027/B3/cell_summary.csv         (cell x metric: mean, population SD, n, seeds)
       audit/results/acl2027/B3/budget2_vs_random.csv   (each 2% cell minus random@2%, Welch t)
       audit/results/acl2027/B3/reseed_s1_lang_diff.csv (pre- vs post-reseed s1 + new cell means)

Macros are recomputed from per-language rows (7 decisive / 4 control), as in the paper.
SD is population (ddof=0), the paper's current convention.

    python -m audit.experiments.report_b3
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

B3 = "audit/results/acl2027/B3"
P2 = "audit/results/stagec/phase2/results.parquet"
DECISIVE = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]
CONTROL = ["eng", "spa", "cmn", "arb"]
SKILLS = ["gsm8k", "ifeval", "mbpp", "mmlu"]
B3_CELLS = {
    "random__b02": "random|-|random|0.02",
    "perplexity-low__none__b10": "perplexity-low|-|none|0.1",
    "perplexity-high__skill__absolute__b10": "perplexity-high|skill|absolute|0.1",
}
METRICS = ["dec:heldout_ppl", "con:heldout_ppl", "dec:belebele", "con:belebele",
           "dec:chrf_eng_to_xx", "dec:chrf_xx_to_eng", "mmlu", "gsm8k", "ifeval", "mbpp"]


def _per_seed(df: pd.DataFrame) -> pd.DataFrame:
    """Long rows (cell, seed, group, metric, value) -> per-seed macros keyed 'dec:/con:metric' or skill."""
    lang = df[df.group.isin(DECISIVE + CONTROL)].copy()
    lang["k"] = np.where(lang.group.isin(DECISIVE), "dec:", "con:") + lang.metric
    sk = df[df.metric.isin(SKILLS) & ~df.group.isin(DECISIVE + CONTROL + ["mmlu_stem"])].copy()
    sk["k"] = sk.metric
    out = pd.concat([lang, sk]).groupby(["cell", "seed", "k"]).value.agg(["mean", "size"]).reset_index()
    return out.rename(columns={"mean": "value", "size": "n_groups"})


def load_phase2(path: str = P2) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["cell"] = d.selector + "|" + d.axis + "|" + d.floor + "|" + d.budget.astype(str)
    return _per_seed(d)


def load_b3(path: str = f"{B3}/b3_results.csv") -> pd.DataFrame:
    b = pd.read_csv(path)
    b["cell"] = b.cell.map(B3_CELLS)
    return _per_seed(b)


def merged(p2: pd.DataFrame, b3: pd.DataFrame) -> pd.DataFrame:
    """B3 rows replace Phase-2 rows for the same (cell, seed, metric); everything else is kept."""
    key = ["cell", "seed", "k"]
    p2 = p2.merge(b3[key], on=key, how="left", indicator=True)
    p2 = p2[p2._merge == "left_only"].drop(columns="_merge").assign(source="phase2")
    return pd.concat([p2, b3.assign(source="B3")], ignore_index=True)


def summarize(m: pd.DataFrame) -> pd.DataFrame:
    g = m.groupby(["cell", "k"])
    s = g.value.agg(mean="mean", sd=lambda x: x.std(ddof=0), n="size").reset_index()
    s["seeds"] = g.seed.apply(lambda x: ",".join(map(str, sorted(x)))).values
    s["sources"] = g.source.apply(lambda x: ",".join(sorted(set(x)))).values
    return s.rename(columns={"k": "metric"})


def vs_reference(m: pd.DataFrame, ref: str, cells: list[str], metrics=METRICS) -> pd.DataFrame:
    rows = []
    for c in cells:
        for k in metrics:
            a = m[(m.cell == c) & (m.k == k)].value.to_numpy()
            r = m[(m.cell == ref) & (m.k == k)].value.to_numpy()
            if len(a) == 0 or len(r) == 0:
                continue
            t, p = stats.ttest_ind(a, r, equal_var=False) if len(a) > 1 and len(r) > 1 else (np.nan, np.nan)
            rows.append(dict(cell=c, metric=k, cell_mean=a.mean(), cell_sd=a.std(ddof=0), n_cell=len(a),
                             ref=ref, ref_mean=r.mean(), ref_sd=r.std(ddof=0), n_ref=len(r),
                             diff=a.mean() - r.mean(), diff_over_ref_sd=(a.mean() - r.mean()) / r.std(ddof=0),
                             welch_t=t, welch_p=p))
    return pd.DataFrame(rows)


def reseed_diff(p2: pd.DataFrame, b3: pd.DataFrame, cell="perplexity-high|skill|absolute|0.1") -> pd.DataFrame:
    old = p2[(p2.cell == cell)]
    new = b3[(b3.cell == cell) & (b3.seed == 1)]
    rows = []
    for k in new.k:
        o = old[old.k == k].set_index("seed").value
        n1 = new[new.k == k].value.iloc[0]
        after = o.copy(); after.loc[1] = n1
        rows.append(dict(metric=k, s1_pre_reseed=o.get(1, np.nan), s1_reseeded=n1, s1_diff=n1 - o.get(1, np.nan),
                         cell_mean_before=o.mean(), cell_sd_before=o.std(ddof=0),
                         cell_mean_after=after.mean(), cell_sd_after=after.std(ddof=0), n=len(after)))
    return pd.DataFrame(rows)


def main():
    p2, b3 = load_phase2(), load_b3()
    m = merged(p2, b3)
    summarize(m).to_csv(f"{B3}/cell_summary.csv", index=False)
    two = sorted(c for c in m.cell.unique() if c.endswith("|0.02") and not c.startswith("random"))
    vs_reference(m, "random|-|random|0.02", two).to_csv(f"{B3}/budget2_vs_random.csv", index=False)
    reseed_diff(p2, b3).to_csv(f"{B3}/reseed_s1_lang_diff.csv", index=False)
    print("wrote", *(f"{B3}/{f}" for f in ["cell_summary.csv", "budget2_vs_random.csv", "reseed_s1_lang_diff.csv"]))


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    main()
