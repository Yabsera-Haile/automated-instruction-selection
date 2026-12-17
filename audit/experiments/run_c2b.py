"""C2b [SERVER, train]: Llama-3.1-8B Judge (random ties) on the 37,090 correction pool, no floor vs proportional floor.

C2 found that, on Llama, the proportional language floor leaves Judge +1.11 target ppl above Random @10% (p = .031),
but the existing cross-model Judge cells broke score ties by pool-file order. C2b reruns the two cells with the paper's
Judge (tie_break="random", tie seed = training seed), so the residual can be attributed to the selector or to the ties.

Cells (37,090 pool, 10%, seeds 0-2 = tie seed = training seed; 6 runs):
  corr__quality-rt__none__b10__s{s}           StageCPool.select("language", "none", 0.10, "random", s)
  corr__quality-rt__proportional__b10__s{s}   StageCPool.select("language", "proportional", 0.10, "random", s)
These are B6's Gemma subsets: each selection's id hash is checked against B6/selection_counts.csv before training.
The pool-order (file-order) version of each cell is regenerated too and its hash compared with the trained cross-model
subset (audit/results/crossmodel/subsets/quality__{none,lang__proportional}__s0.jsonl) when that file is on disk, so
"file order minus random ties" is a pure tie-break contrast.

Training and evaluation are C2's (run_c2.do_train / do_eval; same work dir, so the C2 Random cells and these share one
protocol): train_one_cell with stageb_train.yaml on meta-llama/Llama-3.1-8B; held-out FLORES devtest ppl on the 7 target
+ 4 control languages, Belebele (7 targets), chrF++ eng->xx (7 targets, limit 200).

Report -> audit/results/acl2027/C2b/:
  c2b_per_seed.csv           every new cell, per-language values + macros
  c2b_vs_random.csv          each Judge cell (random ties and file order) minus C2's Random @10% on the correction pool,
                             Welch p, share of the no-floor erosion the proportional floor recovers
  c2b_fileorder_vs_randtie.csv  file order minus random ties, per floor (held-out ppl only: the file-order cells were
                             evaluated with --ppl_only, so their chrF++ / Belebele are MISSING)
  subset_report.json, run_times.csv

    python -m audit.experiments.run_c2b --dry_run
    CUDA_VISIBLE_DEVICES=1,2 python -m audit.experiments.run_c2b --gpus 1,2 --git_commit
    python -m audit.experiments.run_c2b --report_only
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from audit.experiments import run_c2 as C2

WORK = f"{C2.WORK}/c2b"                 # jobs, logs, subsets, checkpoints; eval output goes to C2's eval dir
OUT = "audit/results/acl2027/C2b"
SEEDS = [0, 1, 2]
FLOORS = ["none", "proportional"]
CROSS_SUB = "audit/results/crossmodel/subsets"
CROSS_NAME = {"none": "quality__none", "proportional": "quality__lang__proportional"}
B6_CELL = {"none": "quality-rt__none__b10", "proportional": "quality-rt__language__proportional__b10"}
EXPECT = 3709


def cell_name(floor, seed):
    return f"corr__quality-rt__{floor}__b10__s{seed}"


# --------------------------------------------------------------------------- subsets
def b6_sha(floor, tie_break, seed):
    if not os.path.exists(C2.B6_COUNTS):
        return None
    c = pd.read_csv(C2.B6_COUNTS, dtype={"seed": str})
    ref = c[(c.cell == B6_CELL[floor]) & (c.tie_break == tie_break) & (c.seed == str(seed))].ids_sha
    return ref.iloc[0] if len(ref) else None


def plan(write=True):
    from audit.selectors.quality_reselect import StageCPool, language_counts
    sc = StageCPool()
    cells, rep = [], {}
    for floor in FLOORS:
        po = sc.select("language", floor, 0.10, "pool_order", 0)["selected_ids"]
        cross = f"{CROSS_SUB}/{CROSS_NAME[floor]}__s0.jsonl"
        rep[f"file_order__{floor}"] = dict(
            n=len(po), ids_sha=C2.sha(po), b6_sha=b6_sha(floor, "pool_order", "all"),
            crossmodel_subset=cross, crossmodel_sha=C2.sha(C2.read_ids(cross)) if os.path.exists(cross) else None)
        for s in SEEDS:
            ids = sc.select("language", floor, 0.10, "random", s)["selected_ids"]
            rows = sc.subset_rows(ids)
            path = f"{WORK}/subsets/{cell_name(floor, s)}.jsonl"
            if write and not os.path.exists(path):
                C2.write_rows(path, rows)
            rep[cell_name(floor, s)] = dict(subset=path, n_rows=len(rows), ids_sha=C2.sha(ids),
                                            b6_sha=b6_sha(floor, "random", s), **language_counts(rows))
            cells.append(dict(name=cell_name(floor, s), floor=floor, seed=s, subset=path))
    new = {k: v for k, v in rep.items() if k.startswith("corr__")}
    fo = {k: v for k, v in rep.items() if k.startswith("file_order__")}
    rep["checks"] = dict(
        sizes_equal_k=all(v["n_rows"] == EXPECT for v in new.values()),
        selection_equals_b6=all(v["ids_sha"] == v["b6_sha"] for v in new.values()),
        tie_orders_differ=all(len({new[cell_name(f, s)]["ids_sha"] for s in SEEDS}) == 3 for f in FLOORS),
        file_order_equals_b6_pool_order=all(v["ids_sha"] == v["b6_sha"] for v in fo.values()),
        # None = the cross-model subset is not on this machine (checked on the server)
        file_order_equals_crossmodel_subset=(None if any(v["crossmodel_sha"] is None for v in fo.values())
                                             else all(v["ids_sha"] == v["crossmodel_sha"] for v in fo.values())))
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(f"{OUT}/subset_report.json", "w"), indent=1)
    return cells, rep


def build_jobs(cells):
    jobs = {}
    for c in cells:
        n, ck = c["name"], f"{WORK}/checkpoints/{c['name']}"
        jobs[f"train:{n}"] = dict(kind="train", cell=n, subset=c["subset"], seed=c["seed"], out=ck, deps=[], group="C2b")
        jobs[f"eval:{n}"] = dict(kind="eval", cell=n, adapter=ck, deps=[f"train:{n}"], group="C2b")
    return jobs


def worker(job_id):
    os.environ.pop("USE_TORCH", None)
    j = json.load(open(f"{WORK}/jobs.json"))[job_id]
    {"train": C2.do_train, "eval": C2.do_eval}[j["kind"]](j)


# --------------------------------------------------------------------------- report
def file_order_cells(floor):
    """Per-seed target / control macro ppl of the cross-model file-order Judge cells (ppl only)."""
    out = []
    for s in SEEDS:
        p = f"{C2.CROSS}/{CROSS_NAME[floor]}__s{s}.json"
        if not os.path.exists(p):
            continue
        L = json.load(open(p, encoding="utf-8"))["languages"]
        out.append(dict(seed=s,
                        target_ppl=float(np.mean([L[l]["ppl"] for l in C2.DECISIVE])) if all(l in L for l in C2.DECISIVE) else None,
                        control_ppl=float(np.mean([L[l]["ppl"] for l in C2.CONTROL])) if all(l in L for l in C2.CONTROL) else None))
    return pd.DataFrame(out, columns=["seed", "target_ppl", "control_ppl"])


def delta(a, b):
    """(mean(a) - mean(b), Welch p) or (None, None)."""
    a = [v for v in a if v is not None and not pd.isna(v)]
    b = [v for v in b if v is not None and not pd.isna(v)]
    if not a or not b:
        return None, None
    return float(np.mean(a) - np.mean(b)), C2.welch(a, b)


def fd(d, p, dec=2):
    if d is None:
        return "MISSING"
    return f"{d:+.{dec}f}" + (f" (p={p:.2g})" if p is not None else "")


METRICS = [("target_ppl", "Target ppl ↓", 2), ("control_ppl", "Control ppl ↓", 2), ("chrf_eng_to_xx", "chrF++ eng→xx", 2),
           ("belebele", "Belebele", 3)]


def report():
    rows = [dict(cell=cell_name(f, s), floor=f, seed=s, **C2.collect_cell(cell_name(f, s))) for f in FLOORS for s in SEEDS]
    ps = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    if ps.get("target_ppl", pd.Series(dtype=float)).notna().any():
        ps.to_csv(f"{OUT}/c2b_per_seed.csv", index=False)
    elif os.path.exists(f"{OUT}/c2b_per_seed.csv"):          # eval files not on this machine: committed per-seed values
        ps = pd.read_csv(f"{OUT}/c2b_per_seed.csv")
    rnd = pd.DataFrame([C2.collect_cell(f"corr__random__b10__s{s}") for s in SEEDS])
    if not rnd.get("target_ppl", pd.Series(dtype=float)).notna().any() and os.path.exists(f"{C2.OUT}/c2_per_seed.csv"):
        c2 = pd.read_csv(f"{C2.OUT}/c2_per_seed.csv")
        rnd = c2[(c2.pool == "corr") & (c2.selector == "random")].reset_index(drop=True)
    groups = [("Random @10% (C2)", rnd)]
    for f in FLOORS:
        groups.append((f"Judge, random ties, {f}", ps[ps.floor == f]))
        groups.append((f"Judge, file order, {f}", file_order_cells(f)))
    t = []
    for name, g in groups:
        r = {"cell": name, "n": int(g["target_ppl"].notna().sum()) if "target_ppl" in g else 0}
        for k, lab, dec in METRICS:
            r[lab] = C2.fmt(g[k].tolist())[0] if k in g else "MISSING"
        for k, lab, dec in METRICS:
            r[f"{lab} minus Random (Welch p)"] = ("reference" if name.startswith("Random") else
                                                  fd(*delta(g[k].tolist() if k in g else [], rnd[k].tolist()), dec))
        t.append(r)
    # share of the no-floor erosion (target ppl above Random) that the proportional floor recovers
    rm = rnd.target_ppl.mean()
    for tb, getter in (("random ties", lambda f: ps[ps.floor == f].target_ppl), ("file order", lambda f: file_order_cells(f).target_ppl)):
        n0, p0 = getter("none").mean(), getter("proportional").mean()
        share = (n0 - p0) / (n0 - rm) if pd.notna(n0) and pd.notna(p0) and pd.notna(rm) and n0 != rm else None
        for r in t:
            if r["cell"] == f"Judge, {tb}, proportional":
                r["share of no-floor erosion recovered"] = "MISSING" if share is None else f"{100 * share:.0f}%"
    pd.DataFrame(t).fillna("").to_csv(f"{OUT}/c2b_vs_random.csv", index=False)
    # file order minus random ties (same floor, same training seeds)
    c = []
    for f in FLOORS:
        fo, rt = file_order_cells(f), ps[ps.floor == f]
        r = {"floor": f, "n file order": int(fo.target_ppl.notna().sum()), "n random ties": int(rt.target_ppl.notna().sum())}
        for k, lab, dec in METRICS:
            r[f"{lab}: file order minus random ties (Welch p)"] = (fd(*delta(fo[k].tolist(), rt[k].tolist()), dec)
                                                                    if k in fo else "MISSING")
        c.append(r)
    pd.DataFrame(c).to_csv(f"{OUT}/c2b_fileorder_vs_randtie.csv", index=False)
    C2.log(f"report -> {OUT}")


def git_commit(msg):
    import subprocess
    import time
    for c in (["git", "add", "-f", OUT], ["git", "commit", "-m", msg]):
        for _ in range(12):
            r = subprocess.run(c, capture_output=True, text=True)
            if "index.lock" not in (r.stdout + r.stderr):
                break
            time.sleep(5)
        print(f"$ {' '.join(c)} -> {r.returncode} {(r.stdout + r.stderr).strip()[-200:]}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "1,2"),
                    help="physical GPU ids for the workers (each worker gets CUDA_VISIBLE_DEVICES=<one id>)")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--report_only", action="store_true")
    ap.add_argument("--git_commit", action="store_true")
    a = ap.parse_args()
    os.environ.pop("USE_TORCH", None)
    if a.report_only:
        report()
        return
    cells, rep = plan(write=True)
    for k, v in rep.items():
        if k != "checks":
            C2.log(f"{k:40s} " + " ".join(f"{x}={v[x]}" for x in ("n_rows", "n", "ids_sha", "b6_sha", "crossmodel_sha", "ALL_TARGET") if x in v))
    C2.log(f"checks: {rep['checks']}")
    if a.dry_run:
        return
    if not all(v is not False for v in rep["checks"].values()):
        C2.log("ABORT: a subset check failed -- see C2b/subset_report.json")
        return
    from audit.experiments.gpu_queue import run_queue

    def done(group, ok, failed):
        report()
        if a.git_commit:
            git_commit(f"C2b results: Llama-3.1-8B Judge random ties, correction pool none/proportional "
                       f"({len(ok)}/{len(ok) + len(failed)} jobs ok)")
    run_queue(build_jobs(cells), [g.strip() for g in a.gpus.split(",") if g.strip()], "audit.experiments.run_c2b",
              WORK, OUT, on_group_done=done)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker(sys.argv[sys.argv.index("--worker") + 1])
    else:
        main()
