"""Regenerate the per-cell SD export: mean, sample SD (ddof=1) and population SD (ddof=0).

One row per multi-seed cell x metric. Per-seed macros are the unweighted mean of the
per-language values for that seed; a seed counts only if all languages in the macro are present.

    python -m audit.integrity.sd_table --out audit/results/acl2027/A1/sd_recomputed_all_cells.csv

Sources (relative to audit/results/):
  R4        stageb/gemma-3-4b-pt/round4/eval/round4_results.parquet
  Stage C   stagec/phase2/results.parquet          (Phase 1 + Phase 2 cells)
  Part B    stagec/partb/eval_code|eval_safety/*_results.parquet
  Crossmodel crossmodel/results.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
DEC = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]
CTL = ["eng", "spa", "cmn", "arb"]

# Known-problem flags (see audit/results/acl2027/A1/integrity_notes.md). Keyed by (cell, metric);
# metric None = every metric of the cell.
FLAGS = {
    **{("perplexity-high|skill|absolute@0.1", m):
        "PRE-RESEED s1: this metric was not re-run after the s1 reseed (server eval dated 2026-08-05/06, "
        "adapter retrained 2026-08-08); held-out ppl and GSM8K/IFEval/MBPP use the reseeded s1 (A2)"
       for m in ["decisive Belebele macro", "control Belebele macro", "chrF++ eng->xx macro",
                 "chrF++ xx->eng macro", "mmlu"]},
    ("quality|skill|absolute@0.1", "decisive ppl macro"):
        "FIXED in 493bdf3: phase2/results.parquet rows restored from 97f75d9^ (were a copy of "
        "quality|language|absolute@0.1)",
}


def build(results: Path = RESULTS) -> pd.DataFrame:
    out = []

    def add(src, cell, metric, vals):
        v = np.asarray(vals, float)
        if len(v) < 2:
            return
        out.append(dict(source=src, cell=cell, metric=metric, n=len(v), mean=v.mean(),
                        sd_ddof1=v.std(ddof=1), sd_ddof0=v.std(ddof=0),
                        values=" / ".join(f"{x:.4g}" for x in v)))

    # Round 4 (24,477 pool)
    r = pd.read_parquet(results / "stageb/gemma-3-4b-pt/round4/eval/round4_results.parquet")
    for (sel, b), g in r[r.group.isin(DEC)].groupby(["selector", "budget"]):
        for m in ["heldout_ppl", "chrf_eng_to_xx", "chrf_xx_to_eng", "belebele"]:
            add("R4 (24,477)", f"{sel}@{b:g}", m + " [decisive macro]",
                g[g.metric == m].groupby("seed").value.mean().values)

    # Stage C Phase 1 + 2 (37,090 pool)
    d = pd.read_parquet(results / "stagec/phase2/results.parquet")
    specs = [("heldout_ppl", DEC, "decisive ppl macro"), ("heldout_ppl", CTL, "control ppl macro"),
             ("belebele", DEC, "decisive Belebele macro"), ("belebele", CTL, "control Belebele macro"),
             ("chrf_eng_to_xx", DEC, "chrF++ eng->xx macro"), ("chrf_xx_to_eng", DEC, "chrF++ xx->eng macro")]
    for key, g in d.groupby(["selector", "axis", "floor", "budget"]):
        cell = "{}|{}|{}@{:g}".format(*key)
        for m, langs, lab in specs:
            x = g[(g.metric == m) & g.group.isin(langs)]
            if x.empty:
                continue
            cnt = x.groupby("seed").group.nunique()
            add("Stage C (37,090)", cell, lab, x.groupby("seed").value.mean()[cnt == len(langs)].values)
        for m in ["mmlu", "gsm8k", "ifeval", "mbpp", "mmlu_stem"]:
            add("Stage C (37,090)", cell, m, g[g.metric == m].groupby("seed").value.mean().values)

    # Part B
    for f, col in [("stagec/partb/eval_code/skill_cells_results.parquet", "benchmark"),
                   ("stagec/partb/eval_safety/xstest_cells_results.parquet", "subscore")]:
        p = pd.read_parquet(results / f)
        p["c"] = p.cell.str.replace(r"__s\d+$", "", regex=True)
        for (c, m), g in p.groupby(["c", col]):
            add("Part B (37,090)", c, m, g.value.values)

    # Cross-model
    c = pd.read_parquet(results / "crossmodel/results.parquet")
    for (b, s, pu, fl, m), g in c.groupby(["base", "selector", "purpose", "floor", "metric"]):
        add("Cross-model", f"{b}|{s}|{pu}|{fl}", m, g.groupby("seed").value.mean().values)

    t = pd.DataFrame(out)
    t["flag"] = ""
    for (cell, metric), text in FLAGS.items():
        i = (t.cell == cell) & (t.source == "Stage C (37,090)")
        if metric is not None:
            i &= t.metric == metric
        t.loc[i, "flag"] = text
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = build()
    t.to_csv(a.out, index=False)
    print(f"{len(t)} rows -> {a.out}; flagged {(t.flag != '').sum()}")


if __name__ == "__main__":
    main()
