"""B2 [SERVER]: temperature, UniMax and CCS allocation rules on the 37,090 Stage C pool.

Rules (language axis, budget 10%; alpha = 0.3 for temperature, i.e. q_g ∝ n_g^0.3 as in XLM-R/mT5):
    T-all / U-all          temperature / UniMax over ALL languages of the pool (faithful: 288 groups)
    T-grouped / U-grouped  the 7 target languages + one "other" group (8 groups)
    ccs                    coverage-centric coreset selection over score strata (quality only)
Queue, in priority order, seeds 0-2 (27 trainings):
    1. faithful T and U for quality and perplexity-low   (12)
    2. grouped  T and U for quality and perplexity-low   (12)
    3. CCS for quality                                    (3)
The none / proportional / absolute cells already exist (Phase 2 + B3) and are not rerun.
Scores: A2b/derived/scores_N37090.csv (server scores, verified in A2b/A4b). Train + eval = the
Phase-2 matrix settings (B3's job functions).

Selection seed: T and U are deterministic (the seed varies training only); CCS samples inside
strata with the seed. The Judge (quality) always breaks its 1-5 ties randomly with tie seed = training
seed (B6 convention); perplexity-low has continuous scores (ties do not arise). The Judge's integer scores
fill at most 5 of CCS's 10 equal-width strata, so CCS on the Judge spreads the budget over those 5 levels.

    python -m audit.experiments.run_b2 --dry_run    # selections + kept rows per target language,
                                                     # incl. none/proportional/absolute for reference
    python -m audit.experiments.run_b2 --gpus 0,1,2

Results -> audit/results/acl2027/B2/ (selection_counts.csv, dry_run_allocation.csv, b2_results.csv,
run_times.csv). Heavy files -> audit/results/stagec/b2/. Resumable.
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
ALPHA = 0.3
DECISIVE = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]
SELECTORS = {"quality": ("judge_score", True), "perplexity-low": ("ppl_nll", False)}
RULES = {   # name -> (wrapper floor_mode, alloc_params)
    "T-all": ("temperature", {"alpha": ALPHA, "groups": "all_languages"}),
    "U-all": ("unimax", {"max_epochs": 1.0, "groups": "all_languages"}),
    "T-grouped": ("temperature", {"alpha": ALPHA, "groups": "targets_plus_other", "targets": DECISIVE}),
    "U-grouped": ("unimax", {"max_epochs": 1.0, "groups": "targets_plus_other", "targets": DECISIVE}),
    "ccs": ("ccs", {"n_strata": 10, "prune_frac": 0.0}),     # 10 equal-width score strata, uniform within, no pruning
}
QUEUE = [  # (priority group, selector, rule)
    *[("1-faithful", s, r) for s in SELECTORS for r in ("T-all", "U-all")],
    *[("2-grouped", s, r) for s in SELECTORS for r in ("T-grouped", "U-grouped")],
    ("3-ccs", "quality", "ccs"),
]
REFERENCE = {"none": ("none", {}), "proportional": ("proportional", {}), "absolute": ("absolute", {})}


def cell_name(selector, rule, budget, seed):
    return f"{selector}__language__{rule}__b{int(round(budget * 100)):02d}__s{seed}"


TIE_BREAK = {"quality": "random", "perplexity-low": "pool_order"}


def select_cell(pool, scores, hib, rule, budget, seed, tie_break="pool_order"):
    """One selection through the wrapper (quality gate on, language axis). `rule` is a RULES or
    REFERENCE name; absolute protects the qualifying target languages with N_abs = 500."""
    from audit.selectors.tie_break import reorder_rows
    from audit.stagec.rarity_aware import qualifying_groups, rarity_aware_select
    mode, params = {**RULES, **REFERENCE}[rule]
    params = dict(params, seed=seed) if mode == "ccs" else dict(params)
    p = reorder_rows(pool, tie_break, seed)
    k = round(budget * len(p))
    prot = None
    if mode == "absolute":
        qual, _ = qualifying_groups(p, scores, hib, k, n_abs=500, group_key="language", quality_gate=True)
        prot = [g for g in qual if g in DECISIVE]
    return rarity_aware_select(p, scores, hib, k, floor_mode=mode, n_abs=500, group_key="language",
                               quality_gate=True, protected_groups=prot, alloc_params=params)


def _load():
    import pandas as pd
    from audit.selectors.quality_reselect import SC_POOL, SC_SCORES, read_jsonl
    pool = read_jsonl(SC_POOL)
    s = pd.read_csv(SC_SCORES)
    scores = {sel: dict(zip(s.id.astype(str), s[col].astype(float))) for sel, (col, _) in SELECTORS.items()}
    return pool, {str(r["id"]): r for r in pool}, scores


def _counts(rows):
    lc = collections.Counter(x.get("language") for x in rows)
    return {**{l: lc.get(l, 0) for l in DECISIVE}, "ALL_TARGET": sum(lc.get(l, 0) for l in DECISIVE)}


def materialize(budget, tie_break, write=True):
    pool, id2row, scores = _load()
    os.makedirs(f"{WORK}/subsets", exist_ok=True)
    cells, counts = [], []
    for grp, sel, rule in QUEUE:
        hib = SELECTORS[sel][1]
        for seed in SEEDS:
            name = cell_name(sel, rule, budget, seed)
            path = f"{WORK}/subsets/{name}.jsonl"
            r = select_cell(pool, scores[sel], hib, rule, budget, seed, TIE_BREAK[sel])
            rows = [id2row[i] for i in r["selected_ids"]]
            if write and not os.path.exists(path):
                with open(path, "w", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts.append(dict(cell=name, queue=grp, selector=sel, rule=rule, budget=budget, seed=seed, n=len(rows),
                               **_counts(rows)))
            cells.append(dict(name=name, seed=seed, subset=path, group=grp))
    return cells, counts


def dry_run_table(budget, tie_break):
    """Kept rows per target language, seed 0: none / proportional / T / U / CCS / absolute,
    faithful and grouped, for both selectors."""
    pool, id2row, scores = _load()
    out = []
    order = ["none", "proportional", "T-all", "T-grouped", "U-all", "U-grouped", "ccs", "absolute"]
    for sel, (_, hib) in SELECTORS.items():
        for rule in order:
            r = select_cell(pool, scores[sel], hib, rule, budget, 0, TIE_BREAK[sel])
            rows = [id2row[i] for i in r["selected_ids"]]
            out.append(dict(selector=sel, rule=rule, n=len(rows), **_counts(rows)))
    return out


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
    _write(f"{OUT}/b2_results.csv", rows, ["cell", "seed", "group", "metric", "value", "source"])
    print(f"collected {len(rows)} metric rows -> {OUT}/b2_results.csv")


# --------------------------------------------------------------------------- comparison (acceptance table)
REF_CELLS = {  # rule -> {selector: (selector key in the Stage C long table, axis, floor)}
    "none": {"quality": ("quality-rt", "-", "none"), "perplexity-low": ("perplexity-low", "-", "none")},
    "proportional": {"quality": ("quality-rt", "language", "proportional"),
                     "perplexity-low": ("perplexity-low", "language", "proportional")},
    "absolute": {"quality": ("quality-rt", "language", "absolute"), "perplexity-low": ("perplexity-low", "language", "absolute")},
}
METRICS = [("dec:heldout_ppl", "target ppl"), ("dec:belebele", "target Belebele"), ("ifeval", "IFEval"),
           ("con:heldout_ppl", "control ppl")]


def comparison():
    """none / proportional / T / U / C / absolute (faithful and grouped) vs Random@10% (n = 5): mean ± sample SD,
    n, Welch p. References come from the Stage C tables (Phase 2 + B3 + B6 + B6b; Judge = random ties)."""
    import numpy as np
    from scipy import stats
    from audit.experiments.report_b3 import _per_seed
    from audit.paper.tables import macros, stagec_long
    ref = macros(stagec_long(), ["selector", "axis", "floor", "budget"])
    ref = ref[np.isclose(ref.budget, 0.10)]
    rnd = ref[(ref.selector == "random") & (ref.axis == "-") & (ref.floor == "random")]
    b2p = f"{OUT}/b2_results.csv"
    b2 = None
    if os.path.exists(b2p):
        import pandas as pd
        b2 = _per_seed(pd.read_csv(b2p))
        need = {"dec": 7, "con": 4}
        b2 = b2[[need.get(k.split(":")[0], 1) == n or ":" not in k for k, n in zip(b2.k, b2.n_groups)]]
    rows, per_seed = [], []
    for sel in SELECTORS:
        for rule in ["none", "proportional", "T-all", "U-all", "T-grouped", "U-grouped", "ccs", "absolute"]:
            if rule == "ccs" and sel != "quality":
                continue
            if rule in REF_CELLS:
                s_, ax, fl = REF_CELLS[rule][sel]
                vals = lambda k: ref[(ref.selector == s_) & (ref.axis == ax) & (ref.floor == fl) & (ref.k == k)]
                src = "Stage C tables"
            else:
                name = f"{sel}__language__{rule}__b10"
                vals = lambda k, name=name: (b2[(b2.cell == name) & (b2.k == k)] if b2 is not None else rnd.iloc[0:0])
                src = "B2"
            r = dict(selector="Judge" if sel == "quality" else "PPL-low", rule=rule, source=src)
            for k, lab in METRICS:
                v = vals(k)
                x, y = v.value.to_numpy(float), rnd[rnd.k == k].value.to_numpy(float)
                per_seed += [dict(selector=r["selector"], rule=rule, metric=lab, seed=int(sd), value=val)
                             for sd, val in zip(v.seed, v.value)]
                p = stats.ttest_ind(x, y, equal_var=False).pvalue if len(x) > 1 and len(y) > 1 else float("nan")
                r[lab] = (f"{x.mean():.3f} ± {x.std(ddof=1):.3f} (n={len(x)}); p={p:.2g}" if len(x) > 1
                          else f"{x.mean():.3f} (n=1)" if len(x) == 1 else "MISSING")
            rows.append(r)
    r = dict(selector="Random", rule="(reference)", source="Phase 2 + B6b")
    for k, lab in METRICS:
        y = rnd[rnd.k == k].value.to_numpy(float)
        r[lab] = f"{y.mean():.3f} ± {y.std(ddof=1):.3f} (n={len(y)})" if len(y) else "MISSING"
    rows.append(r)
    _write(f"{OUT}/b2_comparison.csv", rows)
    _write(f"{OUT}/b2_per_seed.csv", per_seed)
    for x in rows:
        print("  " + " | ".join(str(v) for v in x.values()))


def git_commit(msg, push=False):
    import subprocess
    cmds = [["git", "add", "-f", OUT], ["git", "commit", "-m", msg]]
    if push:
        cmds += [["git", "pull", "--rebase", "--autostash", "origin", "audit-project"], ["git", "push", "origin", "HEAD:audit-project"]]
    for c in cmds:
        r = subprocess.run(c, capture_output=True, text=True)
        print(f"$ {' '.join(c)} -> {r.returncode} {(r.stdout + r.stderr).strip()[-200:]}")


def _write(path, rows, keys=None):
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--tie_break", choices=["pool_order", "random"], default="pool_order")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--collect_only", action="store_true")
    ap.add_argument("--worker", default=None)
    ap.add_argument("--report_only", action="store_true")
    ap.add_argument("--only", nargs="+", default=None,
                    help="run only the cell-seeds whose names contain one of these strings (e.g. a failed cell); "
                         "collect + report still cover every cell")
    ap.add_argument("--git_commit", action="store_true", help="git add -f B2/ + commit after each queue group")
    ap.add_argument("--git_push", action="store_true", help="also pull --rebase + push after each group")
    a = ap.parse_args()
    if a.worker:
        worker(a.worker)
        return
    os.makedirs(OUT, exist_ok=True)
    if a.report_only:
        comparison()
        return
    if a.dry_run:
        tab = dry_run_table(a.budget, a.tie_break)
        _write(f"{OUT}/dry_run_allocation.csv", tab)
        print(f"{'selector':15s} {'rule':13s} {'n':>5s} " + " ".join(f"{l:>4s}" for l in DECISIVE) + "  target")
        for r in tab:
            print(f"{r['selector']:15s} {r['rule']:13s} {r['n']:5d} " + " ".join(f"{r[l]:4d}" for l in DECISIVE)
                  + f"  {r['ALL_TARGET']:6d}")
    cells, counts = materialize(a.budget, a.tie_break, write=not a.dry_run)
    _write(f"{OUT}/selection_counts.csv", counts)
    jobs = build_jobs([c for c in cells if not a.only or any(o in c["name"] for o in a.only)])
    print(f"B2 queue: {len(cells)} cell-seeds, {len(jobs)} jobs (~{len(cells) * 5.7:.0f} GPU-h at the B3/B6 rate): "
          + ", ".join(f"{g} {n}" for g, n in collections.Counter(c['group'] for c in cells).items()))
    if a.dry_run:
        return
    if not a.collect_only:
        from audit.experiments.gpu_queue import run_queue
        def done(group, ok, failed):
            collect(cells)
            comparison()
            if a.git_commit or a.git_push:
                git_commit(f"B2 results: {group} ({len(ok)}/{len(ok) + len(failed)} jobs ok)", push=a.git_push)
        run_queue(jobs, [g.strip() for g in a.gpus.split(",") if g.strip()], "audit.experiments.run_b2", WORK, OUT,
                  on_group_done=done)
    collect(cells)
    comparison()


if __name__ == "__main__":
    main()
