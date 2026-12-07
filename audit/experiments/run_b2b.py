"""B2b [SERVER]: the B2 CCS rule for perplexity-low (37,090 pool, 10%, language axis, seeds 0-2).

Same selection code, training and full Stage C evaluation as B2 (`audit.experiments.run_b2`), with its
own work and results folders so it can run beside other jobs:
    heavy files -> audit/results/stagec/b2b/      results -> audit/results/acl2027/B2b/
CCS = 10 equal-width strata of the perplexity-low score (NLL), uniform sampling within strata, no pruning;
quality gate on; sampling seed = training seed.

Report: target rows kept per language, and the B2 comparison row (target ppl, target Belebele, GSM8K,
IFEval, control ppl; mean ± sample SD, n; Welch p against Random@10%, n = 5).

    python -m audit.experiments.run_b2b --dry_run
    python -m audit.experiments.run_b2b --gpus 0,1 --git_commit
    python -m audit.experiments.run_b2b --report_only
"""
from __future__ import annotations

import argparse
import os

import audit.experiments.run_b2 as B

B.WORK = "audit/results/stagec/b2b"
B.OUT = "audit/results/acl2027/B2b"
B.QUEUE = [("ccs-perplexity-low", "perplexity-low", "ccs")]
METRICS = [("dec:heldout_ppl", "target ppl"), ("dec:belebele", "target Belebele"), ("gsm8k", "GSM8K"),
           ("ifeval", "IFEval"), ("con:heldout_ppl", "control ppl")]


def comparison():
    """PPL-low CCS (B2b) next to Judge CCS (B2), PPL-low none / proportional / absolute, and Random@10%."""
    import numpy as np
    import pandas as pd
    from scipy import stats
    from audit.experiments.report_b3 import _per_seed
    from audit.paper.tables import macros, stagec_long
    ref = macros(stagec_long(), ["selector", "axis", "floor", "budget"])
    ref = ref[np.isclose(ref.budget, 0.10)]
    rnd = ref[(ref.selector == "random") & (ref.axis == "-") & (ref.floor == "random")]

    def b2cells(path, cell):
        if not os.path.exists(path):
            return pd.DataFrame(columns=["seed", "k", "value"])
        d = _per_seed(pd.read_csv(path))
        need = {"dec": 7, "con": 4}
        d = d[[need.get(k.split(":")[0], 1) == n or ":" not in k for k, n in zip(d.k, d.n_groups)]]
        return d[d.cell == cell]

    sources = [
        ("PPL-low", "ccs (B2b)", b2cells(f"{B.OUT}/b2_results.csv", "perplexity-low__language__ccs__b10")),
        ("Judge", "ccs (B2)", b2cells("audit/results/acl2027/B2/b2_results.csv", "quality__language__ccs__b10")),
        ("PPL-low", "none", ref[(ref.selector == "perplexity-low") & (ref.axis == "-") & (ref.floor == "none")]),
        ("PPL-low", "proportional", ref[(ref.selector == "perplexity-low") & (ref.floor == "proportional") & (ref.axis == "language")]),
        ("PPL-low", "absolute", ref[(ref.selector == "perplexity-low") & (ref.floor == "absolute") & (ref.axis == "language")]),
    ]
    rows, per_seed = [], []
    for sel, rule, d in sources:
        r = dict(selector=sel, rule=rule)
        for k, lab in METRICS:
            x = d[d.k == k].value.to_numpy(float)
            y = rnd[rnd.k == k].value.to_numpy(float)
            per_seed += [dict(selector=sel, rule=rule, metric=lab, seed=int(s), value=v)
                         for s, v in zip(d[d.k == k].seed, d[d.k == k].value)]
            p = stats.ttest_ind(x, y, equal_var=False).pvalue if len(x) > 1 and len(y) > 1 else float("nan")
            r[lab] = (f"{x.mean():.3f} ± {x.std(ddof=1):.3f} (n={len(x)}); p={p:.2g}" if len(x) > 1
                      else f"{x.mean():.3f} (n=1)" if len(x) == 1 else "MISSING")
        rows.append(r)
    r = dict(selector="Random", rule="(reference, Phase 2 + B6b)")
    for k, lab in METRICS:
        y = rnd[rnd.k == k].value.to_numpy(float)
        r[lab] = f"{y.mean():.3f} ± {y.std(ddof=1):.3f} (n={len(y)})" if len(y) else "MISSING"
    rows.append(r)
    B._write(f"{B.OUT}/b2b_comparison.csv", rows)
    B._write(f"{B.OUT}/b2b_per_seed.csv", per_seed)
    for x in rows:
        print("  " + " | ".join(str(v) for v in x.values()))


B.comparison = comparison          # the B2 runner calls it after collecting


if __name__ == "__main__":
    import sys
    if "--worker" in sys.argv:
        B.worker(sys.argv[sys.argv.index("--worker") + 1])
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("--gpus", default="0,1")
        ap.add_argument("--dry_run", action="store_true")
        ap.add_argument("--report_only", action="store_true")
        ap.add_argument("--git_commit", action="store_true")
        a = ap.parse_args()
        os.makedirs(B.OUT, exist_ok=True)
        if a.report_only:
            comparison()
        else:
            cells, counts = B.materialize(0.10, "pool_order", write=not a.dry_run)
            B._write(f"{B.OUT}/selection_counts.csv", counts)
            for c in counts:
                print(f"  {c['cell']:52s} n={c['n']:5d} target={c['ALL_TARGET']:5d} "
                      + " ".join(f"{l}={c[l]}" for l in B.DECISIVE))
            if not a.dry_run:
                from audit.experiments.gpu_queue import run_queue
                jobs = B.build_jobs(cells)

                def done(group, ok, failed):
                    B.collect(cells)
                    comparison()
                    if a.git_commit:
                        B.git_commit(f"B2b results: PPL-low CCS ({len(ok)}/{len(ok) + len(failed)} jobs ok)")
                run_queue(jobs, [g.strip() for g in a.gpus.split(",") if g.strip()], "audit.experiments.run_b2b",
                          B.WORK, B.OUT, on_group_done=done)
