"""Paper exports from a run_audit tidy table (audit_results.parquet).

Writes, into --out_dir:
  rr_<tag>.csv               full audit table: one row per selector x axis x group x budget,
                             representation_ratio / kept_count / pool_count averaged over seeds
                             (columns as the released audit_representation_ratio_N10842.csv)
  group_sizes_<tag>.csv      group sizes per axis: pool rows, unique ids, surplus rows
                             (`--metadata` required)
  subset_sizes_<tag>.csv     per selection at each --budgets value: selected entries, unique
                             selected ids in the pool (`--metadata` + `--selections_dir` required)

    python -m audit.metrics.export_paper_tables --tidy <out>/audit_results.parquet \
        --metadata <pool_metadata.parquet> --selections_dir <selections/> --out_dir <dir> --tag unique_N10842
"""
from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

from audit.metrics import audit_metrics as M
from audit.metrics.run_audit import load_selection

AXIS_NAME = {"resource_bucket": "resource_tier", "skill_label": "skill"}


def rr_table(tidy: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    g = tidy.groupby(["selector", "group_col", "group", "budget"], sort=True)
    t = g.agg(representation_ratio=("representation_ratio", "mean"),
              kept_count=("kept_count", "mean"),
              pool_count=("pool_count", "first"),
              n_seeds=("seed", "nunique")).reset_index()
    gc = t.pop("group_col")
    t.insert(1, "axis", gc.map(lambda c: AXIS_NAME.get(c, c)))
    t["representation_ratio"] = t["representation_ratio"].round(decimals)
    t["kept_count"] = t["kept_count"].round(1)          # released table format
    # released row order: axis, then selector, group, budget
    return t.sort_values(["axis", "selector", "group", "budget"], kind="stable").reset_index(drop=True)


def group_sizes(md: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in group_cols:
        u = M.unique_examples(md, col)
        rows_per = md[col].value_counts()
        uniq_per = u[col].value_counts()
        for grp in sorted(rows_per.index, key=str):
            rows.append(dict(axis=AXIS_NAME.get(col, col), group=str(grp), pool_rows=int(rows_per[grp]),
                             pool_unique_ids=int(uniq_per.get(grp, 0)),
                             surplus_rows=int(rows_per[grp] - uniq_per.get(grp, 0))))
        rows.append(dict(axis=AXIS_NAME.get(col, col), group="TOTAL", pool_rows=len(md),
                         pool_unique_ids=int(md["id"].nunique()), surplus_rows=len(md) - int(md["id"].nunique())))
    return pd.DataFrame(rows)


def subset_sizes(md: pd.DataFrame, selections_dir: str, budgets: list[float]) -> pd.DataFrame:
    idx2id = dict(zip(md["pool_row_idx"], md["id"])) if "pool_row_idx" in md.columns else {}
    pool_ids = set(md["id"])
    rows = []
    for f in sorted(glob.glob(os.path.join(selections_dir, "*.json"))):
        s = load_selection(f, idx2id)
        if not any(abs(s["budget"] - b) < 1e-9 for b in budgets):
            continue
        ids = s["selected_ids"]
        in_pool = [i for i in ids if i in pool_ids]
        rows.append(dict(selector=s["selector"], budget=s["budget"], seed=s["seed"],
                         selected_entries=len(ids), unique_selected_ids=len(set(in_pool)),
                         repeated_entries=len(in_pool) - len(set(in_pool)),
                         kept_rows_legacy=int(md["id"].isin(set(ids)).sum())))
    return pd.DataFrame(rows).sort_values(["selector", "budget", "seed"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tidy", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--metadata")
    ap.add_argument("--selections_dir")
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.05])
    ap.add_argument("--group_cols", nargs="+", default=["resource_bucket", "skill_label"])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tidy = pd.read_parquet(a.tidy)
    modes = tidy["counting"].unique().tolist() if "counting" in tidy else ["rows"]
    print(f"tidy counting mode(s): {modes}")
    t = rr_table(tidy)
    t.to_csv(os.path.join(a.out_dir, f"rr_{a.tag}.csv"), index=False)
    print(f"rr_{a.tag}.csv: {len(t)} rows")
    if a.metadata:
        md = pd.read_parquet(a.metadata)
        group_sizes(md, a.group_cols).to_csv(os.path.join(a.out_dir, f"group_sizes_{a.tag}.csv"), index=False)
        if a.selections_dir:
            subset_sizes(md, a.selections_dir, a.budgets).to_csv(
                os.path.join(a.out_dir, f"subset_sizes_{a.tag}.csv"), index=False)


if __name__ == "__main__":
    main()
