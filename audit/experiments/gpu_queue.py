"""A small priority GPU queue shared by the B-step runners (B2 here; B6 has its own copy that is
left untouched while it runs).

Jobs are dicts {kind, group, deps, ...}; they are written to <work>/jobs.json and each runs as
`python -m <worker_module> --worker <job_id>` on one GPU. Ready jobs start in insertion order, so
insert them in priority order. When every job of a group has finished, `on_group_done(group,
ok, failed)` is called (collect + report).
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time

from audit.experiments.run_b3 import _latest, log, ts, DECISIVE, CONTROL


def run_queue(jobs: dict, gpus: list[str], worker_module: str, work: str, out: str, on_group_done=None):
    os.makedirs(f"{work}/logs", exist_ok=True)
    os.makedirs(out, exist_ok=True)
    json.dump(jobs, open(f"{work}/jobs.json", "w"), indent=1)
    tp = f"{out}/run_times.csv"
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
        for k in [k for k, j in pending.items() if any(d in failed for d in j["deps"])]:
            log(f"SKIP {k}: a dependency failed")
            failed.add(k)
            pending.pop(k)
        ready = [k for k, j in pending.items() if all(d in done for d in j["deps"])]
        while free and ready:
            k = ready.pop(0)
            pending.pop(k)
            g = free.pop(0)
            lf = open(f"{work}/logs/{k.replace(':', '__')}.log", "w")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            p = subprocess.Popen([sys.executable, "-m", worker_module, "--worker", k], env=env,
                                 stdout=lf, stderr=subprocess.STDOUT)
            running.append(dict(k=k, g=g, p=p, lf=lf, t0=time.time()))
            log(f"launch {k:60s} GPU{g}")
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
            log(f"{'done' if ok else 'FAIL'}   {r['k']:60s} GPU{r['g']}  {secs / 60:6.1f} min")
        running = still
        for grp, ks in sorted(groups.items()):
            if grp not in closed and ks <= (done | failed):
                closed.add(grp)
                log(f"=== {grp} finished: {len(ks - failed)} ok, {len(ks & failed)} failed")
                if on_group_done:
                    on_group_done(grp, ks - failed, ks & failed)
        if running:
            time.sleep(10)
    tf.close()
    return done, failed


def stagec_rows(cell_seed: str, work: str) -> list[dict]:
    """Per-language Stage C metrics of one trained cell-seed from <work>/eval and <work>/eval_skill
    (the layout run_b3's do_lang / do_skill write)."""
    from audit.experiments.run_stagec_eval import FLORES
    rows = []
    add = lambda g, m, v, src: rows.append(dict(group=g, metric=m, value=v, source=src)) if v is not None else None
    hp = f"{work}/eval/metrics/heldout_ppl/{cell_seed}.json"
    if os.path.exists(hp):
        L = json.load(open(hp, encoding="utf-8"))["languages"]
        for l in DECISIVE + CONTROL:
            if l in L:
                add(l, "heldout_ppl", L[l]["ppl"], hp)
    w = f"{work}/eval/metrics/lm_eval/{cell_seed}"
    bel, src = _latest(f"{w}/belebele")
    for l in DECISIVE + CONTROL:
        add(l, "belebele", bel.get(f"belebele_{FLORES[l]}", {}).get("acc,none"), src)
    flo, src = _latest(f"{w}/flores")
    for l in DECISIVE:
        add(l, "chrf_eng_to_xx", flo.get(f"flores_eng_{l}", {}).get("chrf,none"), src)
        add(l, "chrf_xx_to_eng", flo.get(f"flores_{l}_eng", {}).get("chrf,none"), src)
    mm, src = _latest(f"{w}/mmlu")
    add("mmlu", "mmlu", mm.get("mmlu", {}).get("acc,none"), src)
    sk = f"{work}/eval_skill/metrics/{cell_seed}.json"
    if os.path.exists(sk):
        S = json.load(open(sk, encoding="utf-8"))
        add("math", "gsm8k", S.get("gsm8k", {}).get("exact_match,strict-match"), sk)
        add("instruction_following", "ifeval", S.get("ifeval", {}).get("prompt_level_strict_acc,none"), sk)
        add("code", "mbpp", S.get("mbpp", {}).get("pass_at_1,none"), sk)
    return rows
