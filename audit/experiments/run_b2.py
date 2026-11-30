"""B2 [SERVER]: temperature, UniMax and CCS allocation rules on the 37,090 Stage C pool.

Cells (language axis, budget 10%, seeds 0-2; scores from A2b/derived/scores_N37090.csv, the
server scores verified in A4b/A2b):
    selectors   perplexity-low (NLL, lower kept), quality (judge 1-5, higher kept)
    rules       temperature (T = 3.33, i.e. alpha = 0.3 as in XLM-R / mT5), unimax, ccs
The proportional / absolute / none cells already exist (Phase 2 + B3), so they are not rerun.
Train + eval = the Phase-2 matrix settings (B3's job functions): train_one_cell with
stageb_train.yaml on gemma-3-4b-pt; decisive + control held-out ppl, Belebele, chrF++ both
directions, MMLU (100/subject, 5-shot), IFEval, GSM8K, MBPP (limit 200).

Selection seed: temperature and unimax are deterministic (the seed varies training only); CCS samples
inside strata with the seed. `--tie_break random` breaks judge ties randomly (B6); the default
keeps pool order, as in every trained quality cell so far.

    python -m audit.experiments.run_b2 --dry_run                 # selections + per-language counts only
    python -m audit.experiments.run_b2 --gpus 0,1,2              # train + eval + collect

Results -> audit/results/acl2027/B2/ (selection_counts.csv, b2_results.csv, run_times.csv).
Heavy files -> audit/results/stagec/b2/. Resumable.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os

WORK = "audit/results/stagec/b2"
OUT = "audit/results/acl2027/B2"
SEEDS = [0, 1, 2]
SELECTORS = {"perplexity-low": ("ppl_nll", False), "quality": ("judge_score", True)}
RULES = {"temperature": {"temperature": 1 / 0.3}, "unimax": {"max_epochs": 1.0},
         "ccs": {"n_strata": 50, "prune_frac": 0.1}}
DECISIVE = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]


def cell_name(selector, rule, budget, seed):
    return f"{selector}__language__{rule}__b{int(round(budget * 100)):02d}__s{seed}"


def select_cell(pool, scores, hib, rule, budget, seed, tie_break="pool_order"):
    """One B2 selection through the wrapper (quality gate on, language axis)."""
    from audit.selectors.tie_break import reorder_rows
    from audit.stagec.rarity_aware import rarity_aware_select
    params = dict(RULES[rule], seed=seed) if rule == "ccs" else dict(RULES[rule])
    p = reorder_rows(pool, tie_break, seed)
    return rarity_aware_select(p, scores, hib, round(budget * len(p)), floor_mode=rule, group_key="language",
                               quality_gate=True, alloc_params=params)


def materialize(budgets, tie_break):
    import pandas as pd
    from audit.selectors.quality_reselect import SC_POOL, SC_SCORES, read_jsonl
    pool = read_jsonl(SC_POOL)
    id2row = {str(r["id"]): r for r in pool}
    s = pd.read_csv(SC_SCORES)
    os.makedirs(f"{WORK}/subsets", exist_ok=True)
    cells, counts = [], []
    for sel, (col, hib) in SELECTORS.items():
        scores = dict(zip(s.id.astype(str), s[col].astype(float)))
        for rule in RULES:
            for b in budgets:
                for seed in SEEDS:
                    name = cell_name(sel, rule, b, seed)
                    path = f"{WORK}/subsets/{name}.jsonl"
                    r = select_cell(pool, scores, hib, rule, b, seed, tie_break)
                    rows = [id2row[i] for i in r["selected_ids"]]
                    if not os.path.exists(path):
                        with open(path, "w", encoding="utf-8") as f:
                            for row in rows:
                                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    lc = collections.Counter(x.get("language") for x in rows)
                    sk = collections.Counter(x.get("skill_label") for x in rows)
                    counts.append(dict(cell=name, selector=sel, rule=rule, budget=b, seed=seed, n=len(rows),
                                       **{l: lc.get(l, 0) for l in DECISIVE},
                                       ALL_TARGET=sum(lc.get(l, 0) for l in DECISIVE),
                                       **{f"skill_{k}": v for k, v in sorted(sk.items())}))
                    cells.append(dict(name=name, seed=seed, subset=path, group=f"{sel}|{rule}|{b:g}"))
    return cells, counts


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


def collect(cells):
    from audit.experiments.gpu_queue import stagec_rows
    rows = []
    for c in cells:
        base, seed = c["name"].rsplit("__s", 1)
        rows += [dict(cell=base, seed=int(seed), **r) for r in stagec_rows(c["name"], WORK)]
    with open(f"{OUT}/b2_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "seed", "group", "metric", "value", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"collected {len(rows)} metric rows -> {OUT}/b2_results.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.10])
    ap.add_argument("--tie_break", choices=["pool_order", "random"], default="pool_order")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--collect_only", action="store_true")
    ap.add_argument("--worker", default=None)
    a = ap.parse_args()
    if a.worker:
        worker(a.worker)
        return
    os.makedirs(OUT, exist_ok=True)
    cells, counts = materialize(a.budgets, a.tie_break)
    keys = list(dict.fromkeys(k for r in counts for k in r))
    with open(f"{OUT}/selection_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=0)
        w.writeheader()
        w.writerows(counts)
    for r in counts:
        print(f"  {r['cell']:52s} n={r['n']:5d} target={r['ALL_TARGET']:5d} " + " ".join(f"{l}={r[l]}" for l in DECISIVE))
    jobs = build_jobs(cells)
    print(f"B2 plan: {len(cells)} cell-seeds, {len(jobs)} jobs (~{len(cells) * 5.7:.0f} GPU-h at the B3/B6 rate)")
    if a.dry_run:
        return
    if not a.collect_only:
        from audit.experiments.gpu_queue import run_queue
        run_queue(jobs, [g.strip() for g in a.gpus.split(",") if g.strip()], "audit.experiments.run_b2", WORK, OUT,
                  on_group_done=lambda *_: collect(cells))
    collect(cells)


if __name__ == "__main__":
    main()
