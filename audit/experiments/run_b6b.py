"""B6b [SERVER]: seeds 3 and 4 for the two Judge-vs-Random contrasts that B6 left at n = 3.

Cells on the 37,090 pool (training seed = tie seed = 3, 4), with the B3/B6 train + full Stage C eval
(decisive + control held-out ppl, Belebele, chrF++ both directions, MMLU 100/subject, IFEval, GSM8K, MBPP):
  quality-rt  language proportional @10%   (quality_reselect, tie_break="random")
  random      @10%                         (random.Random(seed).sample(gated ids, k), as Phase 1 drew s0-s2)
  quality-rt  none @2%                     (quality_reselect, tie_break="random")
  random      @2%                          (as B3 drew s0-s2)
Before training, seed 0 of each Random draw is regenerated and compared with the existing trained subset
(Phase-1 random__s0, B3 random__b02__s0) when those files are present; a mismatch stops the run.

Report (n = 5: seeds 0-2 from B6 / Phase 2 / B3, seeds 3-4 from here), mean ± sample SD and Welch p:
  quality-rt proportional@10% vs Random@10%;  quality-rt none@2% vs Random@2%.

    python -m audit.experiments.run_b6b --dry_run
    python -m audit.experiments.run_b6b --gpus 0,1,2
    python -m audit.experiments.run_b6b --report_only      # recompute the comparisons from collected files
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random

import numpy as np
import pandas as pd
from scipy import stats

WORK = "audit/results/stagec/b6b"
OUT = "audit/results/acl2027/B6b"
NEW_SEEDS = [3, 4]
DECISIVE = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]
CELLS = {  # name -> (kind, budget)
    "quality-rt__language__proportional__b10": ("quality", 0.10),
    "random__b10": ("random", 0.10),
    "quality-rt__none__b02": ("quality", 0.02),
    "random__b02": ("random", 0.02),
}
REF_S0 = {"random__b10": "audit/results/stagec/phase1/subsets/random__s0.jsonl",
          "random__b02": "audit/results/stagec/b3/subsets/random__b02__s0.jsonl"}
COMPARE = [("quality-rt__language__proportional__b10", "random__b10"), ("quality-rt__none__b02", "random__b02")]


def random_ids(pool, budget, seed):
    from audit.stagec.rarity_aware import default_quality_gate
    gated = [str(r["id"]) for r in pool if default_quality_gate(r)]
    return random.Random(seed).sample(gated, min(round(budget * len(pool)), len(gated)))


def materialize():
    from audit.selectors.quality_reselect import StageCPool, language_counts
    sc = StageCPool()
    os.makedirs(f"{WORK}/subsets", exist_ok=True)
    checks, counts, cells = {}, [], []
    for name, ref in REF_S0.items():                       # the Random scheme must reproduce s0
        if os.path.exists(ref):
            have = sorted(str(json.loads(l)["id"]) for l in open(ref, encoding="utf-8") if l.strip())
            checks[name] = sorted(random_ids(sc.pool, CELLS[name][1], 0)) == have
            if not checks[name]:
                raise SystemExit(f"{name}: seed-0 draw does not reproduce {ref}; not running")
        else:
            checks[name] = None
    for name, (kind, b) in CELLS.items():
        for s in NEW_SEEDS:
            ids = (sc.select("language", "proportional" if "proportional" in name else "none", b, "random", s)["selected_ids"]
                   if kind == "quality" else random_ids(sc.pool, b, s))
            rows = sc.subset_rows(ids)
            path = f"{WORK}/subsets/{name}__s{s}.jsonl"
            if not os.path.exists(path):
                with open(path, "w", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            counts.append(dict(cell=name, seed=s, n=len(rows), **language_counts(rows)))
            cells.append(dict(name=f"{name}__s{s}", seed=s, subset=path, group=name))
    return cells, counts, checks


def build_jobs(cells):
    jobs = {}
    for c in cells:
        ck = f"{WORK}/checkpoints/{c['name']}"
        t = f"train:{c['name']}"
        jobs[t] = dict(kind="train", cell=c["name"], subset=c["subset"], seed=c["seed"], out=ck, deps=[],
                       train_log_dir=f"{WORK}/train_logs", group=c["group"])
        jobs[f"lang:{c['name']}"] = dict(kind="lang", cell=c["name"], adapter=ck, heldout=True, lm=True, deps=[t],
                                         eval_root=f"{WORK}/eval", group=c["group"])
        jobs[f"skill:{c['name']}"] = dict(kind="skill", cell=c["name"], adapter=ck, deps=[t],
                                          skill_root=f"{WORK}/eval_skill", group=c["group"])
    return jobs


def worker(job_id):
    from audit.experiments.run_b3 import do_lang, do_skill, do_train
    j = json.load(open(f"{WORK}/jobs.json"))[job_id]
    {"train": do_train, "lang": do_lang, "skill": do_skill}[j["kind"]](j)


def collect():
    from audit.experiments.gpu_queue import stagec_rows
    rows = []
    for name in CELLS:
        for s in NEW_SEEDS:
            rows += [dict(cell=name, seed=s, **r) for r in stagec_rows(f"{name}__s{s}", WORK)]
    with open(f"{OUT}/b6b_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "seed", "group", "metric", "value", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"collected {len(rows)} metric rows -> {OUT}/b6b_results.csv")


# --------------------------------------------------------------------------- report (n = 5)
def per_seed_long() -> pd.DataFrame:
    """Per-language rows for all four cells, seeds 0-4, from their sources."""
    from audit.experiments.report_b3 import load_phase2_table
    parts = []
    b6 = pd.read_csv("audit/results/acl2027/B6/b6_results.csv")
    b6 = b6[(b6.tie_break == "random") & b6.cell.isin([c for c in CELLS if c.startswith("quality-rt")])]
    parts.append(b6.assign(source_step="B6")[["cell", "seed", "group", "metric", "value", "source_step"]])
    p2 = load_phase2_table()
    r10 = p2[(p2.selector == "random") & (p2.axis == "-") & (p2.floor == "random") & np.isclose(p2.budget, 0.10)]
    parts.append(r10.assign(cell="random__b10", source_step="Phase 1/2 parquet")[["cell", "seed", "group", "metric", "value", "source_step"]])
    b3 = pd.read_csv("audit/results/acl2027/B3/b3_results.csv")
    parts.append(b3[b3.cell == "random__b02"].assign(source_step="B3")[["cell", "seed", "group", "metric", "value", "source_step"]])
    p = f"{OUT}/b6b_results.csv"
    if os.path.exists(p):
        parts.append(pd.read_csv(p).assign(source_step="B6b")[["cell", "seed", "group", "metric", "value", "source_step"]])
    return pd.concat(parts, ignore_index=True)


def report():
    from audit.experiments.report_b3 import _per_seed
    long = per_seed_long()
    ps = _per_seed(long)                                   # dec:/con: macros + skills, per (cell, seed)
    ps = ps[[(k.split(":")[0] != "dec" or n == 7) and (k.split(":")[0] != "con" or n == 4) for k, n in zip(ps.k, ps.n_groups)]]
    src = long.groupby(["cell", "seed"]).source_step.first()
    ps["source_step"] = [src.get((c, s), "") for c, s in zip(ps.cell, ps.seed)]
    ps.pivot_table(index=["cell", "seed", "source_step"], columns="k", values="value").reset_index() \
        .to_csv(f"{OUT}/b6b_per_seed.csv", index=False)
    rows = []
    for a, b in COMPARE:
        for k in sorted(ps.k.unique()):
            x = ps[(ps.cell == a) & (ps.k == k)].sort_values("seed")
            y = ps[(ps.cell == b) & (ps.k == k)].sort_values("seed")
            if len(x) < 2 or len(y) < 2:
                continue
            t = stats.ttest_ind(x.value, y.value, equal_var=False)
            rows.append(dict(contrast=f"{a} vs {b}", metric=k, judge_mean=x.value.mean(), judge_sd=x.value.std(ddof=1),
                             judge_n=len(x), judge_seeds=",".join(map(str, x.seed)), random_mean=y.value.mean(),
                             random_sd=y.value.std(ddof=1), random_n=len(y), random_seeds=",".join(map(str, y.seed)),
                             diff=x.value.mean() - y.value.mean(), welch_t=t.statistic, welch_p=t.pvalue))
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/b6b_comparisons.csv", index=False)
    pd.set_option("display.width", 220)
    head = out[out.metric == "dec:heldout_ppl"]
    print(head[["contrast", "judge_mean", "judge_sd", "judge_n", "random_mean", "random_sd", "random_n", "diff", "welch_p"]]
          .round(4).to_string(index=False))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--report_only", action="store_true")
    ap.add_argument("--worker", default=None)
    a = ap.parse_args()
    if a.worker:
        worker(a.worker)
        return
    os.makedirs(OUT, exist_ok=True)
    if a.report_only:
        report()
        return
    cells, counts, checks = materialize()
    with open(f"{OUT}/selection_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(counts[0]))
        w.writeheader()
        w.writerows(counts)
    json.dump(dict(seed0_reproduces=checks, seeds=NEW_SEEDS), open(f"{OUT}/plan_notes.json", "w"), indent=2)
    print(f"seed-0 Random draws reproduce the trained subsets: {checks}")
    for r in counts:
        print(f"  {r['cell']:42s} s{r['seed']}  n={r['n']:5d}  target={r['ALL_TARGET']:5d}")
    jobs = build_jobs(cells)
    print(f"B6b: {len(cells)} trainings, {len(jobs)} jobs")
    if a.dry_run:
        return
    from audit.experiments.gpu_queue import run_queue
    run_queue(jobs, [g.strip() for g in a.gpus.split(",") if g.strip()], "audit.experiments.run_b6b", WORK, OUT,
              on_group_done=lambda *_: (collect(), report()))
    collect()
    report()


if __name__ == "__main__":
    main()
