"""B6 [SERVER]: re-select and retrain the quality ("Judge") cells with RANDOM tie-breaking.

tie_break="random", tie_seed = training seed (0, 1, 2). Selection code paths, train config and
eval config are the originals' (audit.selectors.quality_reselect; B3's train/eval job functions):

  P1  24,477 R4 pool, quality @10%, @25%                     train + R4 eval (decisive held-out
      ppl, chrF++ both directions, Belebele; per language) -- run_round4_eval.eval_condition
  P2  37,090 pool, no floor, quality @10%, @2%               train + full Stage C eval
  P3  37,090 pool, language floors proportional/absolute @10%  train + full Stage C eval
  P4  (optional) skill floors proportional/absolute @10%; language floors @2%
      Full Stage C eval = decisive + control held-out ppl, Belebele, chrF++ (both), MMLU
      (100/subject, 5-shot) + IFEval, GSM8K, MBPP (limit 200) -- the Phase-2 matrix settings.

Before any job, every POOL-ORDER selection is recomputed and compared with the trained one
(R4 selection JSONs; Phase-2 matrix subsets; A2 selection ids). A cell whose pool-order selection
does not reproduce the trained one is NOT run (its random-tie run would not be a clean counterfactual).

Jobs run on a shared GPU queue in priority order. When every job of a priority group has
finished, results are collected into audit/results/acl2027/B6/, the comparison report is written
(audit.experiments.report_b6) and, with --git_push, B6/ is committed and pushed (results only).
Heavy files (subsets, adapters, lm-eval work dirs) stay in audit/results/stagec/b6/.

    python -m audit.experiments.run_b6 --dry_run                            # plan + checks only
    python -m audit.experiments.run_b6 --gpus 0,1,2 --priorities P1 P2 P3 P4 --git_push
    python -m audit.experiments.run_b6 --collect_only                       # re-collect + report

Resumable: finished trainings/evals are skipped.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

from audit.experiments.run_b3 import log, ts, has_adapter, do_train, do_lang, do_skill, _latest, DECISIVE, CONTROL

WORK = "audit/results/stagec/b6"
OUT = "audit/results/acl2027/B6"
SEEDS = [0, 1, 2]
R4_EVAL = "audit/results/stageb/gemma-3-4b-pt/round4/eval"          # pool-order R4 quality cells live here
PRIORITY = {
    "P1": [("r4", None, "none", 0.10), ("r4", None, "none", 0.25)],
    "P2": [("sc", "language", "none", 0.10), ("sc", "language", "none", 0.02)],
    "P3": [("sc", "language", "proportional", 0.10), ("sc", "language", "absolute", 0.10)],
    "P4": [("sc", "skill", "proportional", 0.10), ("sc", "skill", "absolute", 0.10),
           ("sc", "language", "proportional", 0.02), ("sc", "language", "absolute", 0.02)],
}
ABS2 = {   # existing trained absolute-floor subsets at 2% (language axis) -- size check
    "perplexity-low": "audit/results/stagec/phase2/necessity/armA_langtight/subsets/perplexity-low__absolute__s{s}.jsonl",
    "quality": "audit/results/stagec/phase2/matrix/subsets_wave1/quality__language__absolute__b02__s{s}.jsonl",
}


def cell_name(pool, axis, floor, budget, selector="quality-rt"):
    if pool == "r4":
        return f"{selector}__b{budget:g}"
    from audit.selectors.quality_reselect import cell_name_c
    return cell_name_c(axis, floor, budget, selector)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def sha(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- selections
def materialize(priorities):
    """Write the random-tie subsets; verify pool order; return (cells, count rows, notes)."""
    from audit.selectors.quality_reselect import R4Pool, StageCPool, language_counts, skill_counts, P
    os.makedirs(f"{WORK}/subsets", exist_ok=True)
    r4 = sc = None
    cells, counts, notes = [], [], {}
    for pr in priorities:
        for pool, axis, floor, budget in PRIORITY[pr]:
            name = cell_name(pool, axis, floor, budget)
            if pool == "r4":
                r4 = r4 or R4Pool()
                po = r4.select(budget)
                trained = r4.trained_selection(budget)
                po_rows = r4.subset_rows(po)
                sel = lambda s: (r4.select(budget, "random", s), None)
                rows_of = r4.subset_rows
            else:
                sc = sc or StageCPool()
                r = sc.select(axis, floor, budget)
                po, po_rows = r["selected_ids"], sc.subset_rows(r["selected_ids"])
                trained = sc.trained_selection(axis, floor, budget)
                if trained is None and floor == "none":
                    f = P("audit/results/acl2027/A2/derived/selection_ids", f"quality__none__b{int(round(budget*100)):02d}__s0.ids.json")
                    trained = json.load(open(f))["ids"] if os.path.exists(f) else None

                def sel(s, axis=axis, floor=floor, budget=budget):
                    x = sc.select(axis, floor, budget, "random", s)
                    return x["selected_ids"], x
                rows_of = sc.subset_rows
            verified = None if trained is None else (sorted(po) == sorted(trained))
            notes[name] = dict(priority=pr, pool=pool, axis=axis, floor=floor, budget=budget,
                               pool_order_reproduces_trained=verified, n_pool_order=len(po))
            base = dict(cell=name, priority=pr, pool="24,477" if pool == "r4" else "37,090", axis=axis or "-",
                        floor=floor, budget=budget)
            counts.append(dict(base, tie_break="pool_order", seed="all", n_selected=len(po), n_rows=len(po_rows),
                               ids_sha=sha(po), **language_counts(po_rows), **skill_counts(po_rows)))
            if verified is False:
                log(f"ABORT {name}: pool-order selection does not reproduce the trained one -> not run")
                continue
            for s in SEEDS:
                ids, extra = sel(s)
                rows = rows_of(ids)
                path = f"{WORK}/subsets/{name}__s{s}.jsonl"
                if not os.path.exists(path):
                    with open(path, "w", encoding="utf-8") as f:
                        for row in rows:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts.append(dict(base, tie_break="random", seed=s, n_selected=len(ids), n_rows=len(rows),
                                   ids_sha=sha(ids), overflow=(extra or {}).get("overflow", 0),
                                   ids_changed_vs_pool_order=len(set(po) - set(ids)),
                                   **language_counts(rows), **skill_counts(rows)))
                cells.append(dict(name=name, pool=pool, seed=s, subset=path, priority=pr))
    return cells, counts, notes


def abs2_sizes():
    """Rows in each trained absolute-floor 2% selection (language axis), per seed."""
    from audit.selectors.quality_reselect import language_counts
    out = []
    for sel, pat in ABS2.items():
        for s in SEEDS:
            p = pat.format(s=s)
            if not os.path.exists(p):
                out.append(dict(selector=sel, seed=s, path=p, n_rows="MISSING"))
                continue
            rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            out.append(dict(selector=sel, seed=s, path=p, n_rows=len(rows), **language_counts(rows)))
    return out


# --------------------------------------------------------------------------- jobs
def build_jobs(cells):
    jobs = {}
    for c in cells:
        cn = f"{c['name']}__s{c['seed']}"
        ck = f"{WORK}/checkpoints/{cn}"
        t = f"train:{cn}"
        jobs[t] = dict(kind="train", cell=cn, subset=c["subset"], seed=c["seed"], out=ck, deps=[],
                       train_log_dir=f"{WORK}/train_logs", group=c["priority"])
        if c["pool"] == "r4":
            jobs[f"r4eval:{cn}"] = dict(kind="r4eval", cell=cn, adapter=ck, deps=[t], group=c["priority"])
        else:
            jobs[f"lang:{cn}"] = dict(kind="lang", cell=cn, adapter=ck, heldout=True, lm=True, deps=[t],
                                      eval_root=f"{WORK}/eval", group=c["priority"])
            jobs[f"skill:{cn}"] = dict(kind="skill", cell=cn, adapter=ck, deps=[t],
                                       skill_root=f"{WORK}/eval_skill", group=c["priority"])
    return jobs


def do_r4eval(j):
    from types import SimpleNamespace
    from audit.experiments.run_round4_eval import eval_condition
    ns = SimpleNamespace(base_model="google/gemma-3-4b-pt", out_root=f"{WORK}/r4_eval", batch_size=8,
                         flores_tasks="audit/configs/flores_tasks", flores_limit=200, mmlu_on="__never__")
    eval_condition(j["cell"], j["adapter"], ns)


def worker(job_id):
    j = json.load(open(f"{WORK}/jobs.json"))[job_id]
    {"train": do_train, "lang": do_lang, "skill": do_skill, "r4eval": do_r4eval}[j["kind"]](j)


# --------------------------------------------------------------------------- collect
def _r4_rows(cell, root, add):
    from audit.experiments.run_round4_eval import FLORES, _latest as r4_latest, _num
    hp = f"{root}/metrics/heldout_ppl/{cell}.json"
    if os.path.exists(hp):
        L = json.load(open(hp, encoding="utf-8"))["languages"]
        for l in DECISIVE:
            if l in L:
                add(l, "heldout_ppl", L[l]["ppl"], hp)
    w = f"{root}/metrics/lm_eval/{cell}"
    bel = r4_latest(f"{w}/belebele")
    flo = r4_latest(f"{w}/flores")
    for l in DECISIVE:
        add(l, "belebele", _num(bel.get(f"belebele_{FLORES[l]}", {}), "acc,none", "acc"), f"{w}/belebele")
        add(l, "chrf_eng_to_xx", _num(flo.get(f"flores_eng_{l}", {}), "chrf,none", "chrf"), f"{w}/flores")
        add(l, "chrf_xx_to_eng", _num(flo.get(f"flores_{l}_eng", {}), "chrf,none", "chrf"), f"{w}/flores")


def _sc_rows(cell, add):
    from audit.experiments.run_stagec_eval import FLORES
    hp = f"{WORK}/eval/metrics/heldout_ppl/{cell}.json"
    if os.path.exists(hp):
        L = json.load(open(hp, encoding="utf-8"))["languages"]
        for l in DECISIVE + CONTROL:
            if l in L:
                add(l, "heldout_ppl", L[l]["ppl"], hp)
    w = f"{WORK}/eval/metrics/lm_eval/{cell}"
    bel, src = _latest(f"{w}/belebele")
    for l in DECISIVE + CONTROL:
        add(l, "belebele", bel.get(f"belebele_{FLORES[l]}", {}).get("acc,none"), src)
    flo, src = _latest(f"{w}/flores")
    for l in DECISIVE:
        add(l, "chrf_eng_to_xx", flo.get(f"flores_eng_{l}", {}).get("chrf,none"), src)
        add(l, "chrf_xx_to_eng", flo.get(f"flores_{l}_eng", {}).get("chrf,none"), src)
    mm, src = _latest(f"{w}/mmlu")
    add("mmlu", "mmlu", mm.get("mmlu", {}).get("acc,none"), src)
    sk = f"{WORK}/eval_skill/metrics/{cell}.json"
    if os.path.exists(sk):
        S = json.load(open(sk, encoding="utf-8"))
        add("math", "gsm8k", S.get("gsm8k", {}).get("exact_match,strict-match"), sk)
        add("instruction_following", "ifeval", S.get("ifeval", {}).get("prompt_level_strict_acc,none"), sk)
        add("code", "mbpp", S.get("mbpp", {}).get("pass_at_1,none"), sk)


def collect(cells):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    names = sorted({(c["name"], c["pool"], c["seed"]) for c in cells})
    for name, pool, seed in names:
        cn = f"{name}__s{seed}"

        def add(grp, met, val, src, name=name, seed=seed):
            if val is not None:
                rows.append(dict(cell=name, tie_break="random", seed=seed, group=grp, metric=met, value=val, source=src))
        (_r4_rows(cn, f"{WORK}/r4_eval", add) if pool == "r4" else _sc_rows(cn, add))
    # pool-order R4 quality cells (s0 from R4-Step 10, s1/s2 from the seed-completion batch), same parser
    for b in sorted({c["name"] for c in cells if c["pool"] == "r4"}):
        bud = b.split("__b")[1]
        for s in SEEDS:
            def add(grp, met, val, src, b=b, s=s):
                if val is not None:
                    rows.append(dict(cell=b, tie_break="pool_order", seed=s, group=grp, metric=met, value=val, source=src))
            _r4_rows(f"quality__b{bud}__s{s}", R4_EVAL, add)
    with open(f"{OUT}/b6_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "tie_break", "seed", "group", "metric", "value", "source"])
        w.writeheader()
        w.writerows(rows)
    copied = 0
    for pat in [f"{WORK}/eval/metrics/heldout_ppl/*.json", f"{WORK}/eval/metrics/lm_eval/**/results*.json",
                f"{WORK}/r4_eval/metrics/heldout_ppl/*.json", f"{WORK}/r4_eval/metrics/lm_eval/**/results*.json",
                f"{WORK}/eval_skill/metrics/*.json", f"{WORK}/train_logs/*.log", f"{WORK}/logs/*.log"]:
        for fp in glob.glob(pat, recursive=True):
            if os.path.getsize(fp) <= 20 * 1024 * 1024:
                dst = os.path.join(OUT, "files", os.path.relpath(fp, WORK))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(fp, dst)
                copied += 1
    log(f"collected {len(rows)} metric rows, {copied} files -> {OUT}")
    try:
        from audit.experiments import report_b6
        report_b6.main()
    except Exception as e:                                       # never lose the collected results
        log(f"report_b6 failed: {e!r}")


def git_push(msg):
    for cmd in (["git", "add", "-f", OUT], ["git", "commit", "-m", msg],
                ["git", "pull", "--rebase", "--autostash", "origin", "audit-project"], ["git", "push", "origin", "HEAD:audit-project"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        log(f"$ {' '.join(cmd)} -> {r.returncode} {(r.stdout + r.stderr).strip()[-300:]}")
        if r.returncode != 0 and cmd[1] != "commit":
            log("git step failed; results stay on disk, push by hand")
            return


# --------------------------------------------------------------------------- scheduler
def schedule(jobs, gpus, cells, push):
    os.makedirs(f"{WORK}/logs", exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    tp = f"{OUT}/run_times.csv"
    new = not os.path.exists(tp)
    tf = open(tp, "a", newline="")
    tw = csv.writer(tf)
    if new:
        tw.writerow(["job", "group", "gpu", "start_utc", "end_utc", "seconds", "status"])
    groups = {}
    for k, j in jobs.items():
        groups.setdefault(j["group"], set()).add(k)
    pending, done, failed, closed = dict(jobs), set(), set(), set()
    free, running = list(gpus), []
    while pending or running:
        ready = [k for k, j in pending.items() if all(d in done for d in j["deps"])]
        for k in [k for k, j in pending.items() if any(d in failed for d in j["deps"])]:
            log(f"SKIP {k}: a dependency failed")
            failed.add(k)
            pending.pop(k)
        while free and ready:
            k = ready.pop(0)
            j = pending.pop(k)
            g = free.pop(0)
            lf = open(f"{WORK}/logs/{k.replace(':', '__')}.log", "w")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            p = subprocess.Popen([sys.executable, "-m", "audit.experiments.run_b6", "--worker", k],
                                 env=env, stdout=lf, stderr=subprocess.STDOUT)
            running.append(dict(k=k, g=g, p=p, lf=lf, t0=time.time()))
            log(f"launch {k:56s} GPU{g}")
        still = []
        for r in running:
            if r["p"].poll() is None:
                still.append(r)
                continue
            r["lf"].close()
            free.append(r["g"])
            secs, ok = time.time() - r["t0"], r["p"].returncode == 0
            (done if ok else failed).add(r["k"])
            tw.writerow([r["k"], jobs[r["k"]]["group"], r["g"], ts(r["t0"]), ts(), f"{secs:.0f}",
                         "OK" if ok else f"FAILED({r['p'].returncode})"])
            tf.flush()
            log(f"{'done' if ok else 'FAIL'}   {r['k']:56s} GPU{r['g']}  {secs/60:6.1f} min")
        running = still
        for grp, ks in sorted(groups.items()):
            if grp not in closed and ks <= (done | failed):
                closed.add(grp)
                n_fail = len(ks & failed)
                log(f"=== {grp} finished: {len(ks) - n_fail} ok, {n_fail} failed -> collect")
                collect(cells)
                if push:
                    git_push(f"B6 results: {grp} complete ({len(ks) - n_fail}/{len(ks)} jobs ok)")
        if running:
            time.sleep(10)
    tf.close()
    return done, failed


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--priorities", nargs="+", default=["P1", "P2", "P3"], choices=list(PRIORITY))
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--collect_only", action="store_true")
    ap.add_argument("--git_push", action="store_true", help="commit + push B6/ after each priority group")
    ap.add_argument("--worker", default=None)
    a = ap.parse_args()
    if a.worker:
        worker(a.worker)
        return
    os.makedirs(OUT, exist_ok=True)
    cells, counts, notes = materialize(a.priorities)
    write_csv(f"{OUT}/selection_counts.csv", counts)
    a2 = abs2_sizes()
    write_csv(f"{OUT}/abs_floor_2pct_sizes.csv", a2)
    json.dump(notes, open(f"{OUT}/plan_notes.json", "w"), indent=2)
    jobs = build_jobs(cells)
    json.dump(jobs, open(f"{WORK}/jobs.json", "w"), indent=1)
    log(f"B6 plan: {len(cells)} cell-seeds, {len(jobs)} jobs, priorities {a.priorities}")
    for k, v in notes.items():
        log(f"  {k:44s} {v['priority']}  pool-order reproduces trained: {v['pool_order_reproduces_trained']}")
    log("absolute-floor 2% selection sizes (language axis, trained subsets):")
    for r in a2:
        log(f"  {r['selector']:15s} s{r['seed']}  n_rows={r['n_rows']}  " + (f"target={r.get('ALL_TARGET')}" if 'ALL_TARGET' in r else r["path"]))
    log("random-tie target-language rows kept (selection_counts.csv):")
    for r in counts:
        log(f"  {r['cell']:40s} {r['tie_break']:10s} s{r['seed']}  n={r['n_selected']:5d}  target={r['ALL_TARGET']:5d}  "
            + " ".join(f"{l}={r[l]}" for l in DECISIVE))
    if a.dry_run:
        return
    if not a.collect_only:
        t0 = time.time()
        done, failed = schedule(jobs, [g.strip() for g in a.gpus.split(",") if g.strip()], cells, a.git_push)
        log(f"all jobs finished in {(time.time() - t0) / 3600:.1f} h | ok={len(done)} failed={len(failed)} {sorted(failed)}")
    else:
        collect(cells)


if __name__ == "__main__":
    main()
