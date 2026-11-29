"""B3 [SERVER]: fill the missing Stage C cells with the exact Stage B/C train + eval config.

  (1)  random @2% on the 37,090 pool, seeds 0-2: train, then the full Stage C eval
       (decisive + control held-out ppl, Belebele, chrF++ both directions, MMLU; IFEval, GSM8K, MBPP).
  (1b) eval only: Belebele, chrF++ (both directions), MMLU for the RESEEDED
       perplexity-high__skill__absolute__b10__s1 (its existing copies predate the reseed).
  (1c) eval only: decisive + control held-out ppl for perplexity-low|-|none@0.1 seeds 1, 2
       (Part B adapters). A missing adapter is retrained (same subset, same seed) first.

Config reused, not copied:
  train  audit.stageb.train_one_cell --config audit/configs/stageb_train.yaml --model google/gemma-3-4b-pt
  eval   audit.stageb.heldout_ppl (11 langs, full devtest) + run_stagec_eval.run_lm_eval
         (Belebele 0-shot; FLORES chrF++ limit 200; MMLU 5-shot limit 100/subject; batch 4)
         + run_skill_cells_eval.eval_cell (gsm8k 8-shot, ifeval, mbpp; limit 200;
           add_bos_token=True,attn_implementation=eager) -- the Phase-2 matrix settings.
  random subsets: random.Random(seed).sample(quality-gated ids, round(0.02 * N)), exactly as
         materialize_stagec_variants drew random @10%.

Heavy files (subsets, adapters, lm-eval work dirs) go to audit/results/stagec/b3/ (not committed).
Results only go to audit/results/acl2027/B3/. Resumable: finished steps are skipped on re-run.

    python -m audit.experiments.run_b3 --gpus 0,1,2            # run everything, then collect
    python -m audit.experiments.run_b3 --dry_run               # plan only
    python -m audit.experiments.run_b3 --collect_only          # re-collect results into B3/
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

GEMMA = "google/gemma-3-4b-pt"
CONFIG = "audit/configs/stageb_train.yaml"
POOL = "audit/results/stagec/phase1/pools/stagec_pool.jsonl"
WORK = "audit/results/stagec/b3"
B3 = "audit/results/acl2027/B3"
RESEED_CELL = "perplexity-high__skill__absolute__b10__s1"
RESEED_ADAPTER = f"audit/results/stagec/phase2/matrix/checkpoints/{RESEED_CELL}"
RESEED_MIN_MTIME = dt.datetime(2026, 8, 8, tzinfo=dt.timezone.utc).timestamp()   # reseed retrained 2026-08-08
PARTB_CKPT = "audit/results/stagec/partb/checkpoints/perplexity-low__none__s{seed}"
PARTB_SUBSET = "audit/results/stagec/partb/subsets/perplexity-low__none__s{seed}.jsonl"
P1_SUBSET = "audit/results/stagec/phase1/subsets/perplexity-low__none__s0.jsonl"
DECISIVE = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]
CONTROL = ["eng", "spa", "cmn", "arb"]
SKILL_BENCH = ["gsm8k", "ifeval", "mbpp"]
SKILL_EXTRA = "add_bos_token=True,attn_implementation=eager"


def ts(t=None):
    return dt.datetime.fromtimestamp(t or time.time(), dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}", flush=True)


def has_adapter(d):
    return os.path.exists(os.path.join(d, "adapter_config.json"))


# --------------------------------------------------------------------------- plan
def materialize_random_b02():
    from audit.stagec.rarity_aware import default_quality_gate
    pool = [json.loads(l) for l in open(POOL, encoding="utf-8") if l.strip()]
    id2row = {str(r["id"]): r for r in pool}
    gated = [str(r["id"]) for r in pool if default_quality_gate(r)]
    k = round(0.02 * len(pool))
    out = {}
    os.makedirs(f"{WORK}/subsets", exist_ok=True)
    for seed in (0, 1, 2):
        path = f"{WORK}/subsets/random__b02__s{seed}.jsonl"
        sel = random.Random(seed).sample(gated, min(k, len(gated)))
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                for i in sel:
                    f.write(json.dumps(id2row[i], ensure_ascii=False) + "\n")
        out[seed] = dict(path=path, n=len(sel), ids_head=sel[:3],
                         decisive_kept=sum(id2row[i].get("language") in DECISIVE for i in sel))
    return out


def build_plan():
    jobs, notes = {}, {}
    rnd = materialize_random_b02()
    notes["random_b02_subsets"] = rnd
    for seed in (0, 1, 2):
        cell = f"random__b02__s{seed}"
        ck = f"{WORK}/checkpoints/{cell}"
        jobs[f"train:{cell}"] = dict(kind="train", cell=cell, subset=rnd[seed]["path"], seed=seed, out=ck, deps=[])
        jobs[f"lang:{cell}"] = dict(kind="lang", cell=cell, adapter=ck, heldout=True, lm=True, deps=[f"train:{cell}"])
        jobs[f"skill:{cell}"] = dict(kind="skill", cell=cell, adapter=ck, deps=[f"train:{cell}"])
    # (1b) reseeded s1: lm-eval only, into a fresh out_root so stale pre-reseed outputs are not reused
    if not has_adapter(RESEED_ADAPTER):
        notes["1b"] = f"ABORT: adapter missing at {RESEED_ADAPTER}"
    else:
        mt = os.path.getmtime(os.path.join(RESEED_ADAPTER, "adapter_model.safetensors"))
        notes["1b"] = dict(adapter=RESEED_ADAPTER, adapter_mtime=ts(mt), is_reseeded=mt >= RESEED_MIN_MTIME)
        if mt >= RESEED_MIN_MTIME:
            jobs[f"lang:{RESEED_CELL}"] = dict(kind="lang", cell=RESEED_CELL, adapter=RESEED_ADAPTER,
                                               heldout=False, lm=True, deps=[])
    # (1c) perplexity-low none @10% s1, s2: held-out ppl only; retrain if the Part B adapter is gone
    p1_ids = ([json.loads(l)["id"] for l in open(P1_SUBSET, encoding="utf-8")] if os.path.exists(P1_SUBSET) else None)
    for seed in (1, 2):
        cell = f"perplexity-low__none__b10__s{seed}"
        ck = PARTB_CKPT.format(seed=seed)
        sub = PARTB_SUBSET.format(seed=seed)
        sub_ids = [json.loads(l)["id"] for l in open(sub, encoding="utf-8")] if os.path.exists(sub) else None
        n = notes.setdefault("1c", {})
        n[cell] = dict(partb_adapter=ck, adapter_present=has_adapter(ck),
                       partb_subset=sub if sub_ids else None,
                       partb_subset_equals_phase1_none_s0=(sorted(sub_ids) == sorted(p1_ids)) if (sub_ids and p1_ids) else None)
        deps = []
        if not has_adapter(ck):
            ck = f"{WORK}/checkpoints/{cell}"
            src = sub if sub_ids else P1_SUBSET
            n[cell].update(retrain=True, retrain_subset=src, retrain_out=ck)
            jobs[f"train:{cell}"] = dict(kind="train", cell=cell, subset=src, seed=seed, out=ck, deps=[])
            deps = [f"train:{cell}"]
        n[cell]["adapter_used"] = ck
        jobs[f"lang:{cell}"] = dict(kind="lang", cell=cell, adapter=ck, heldout=True, lm=False, deps=deps)
    return jobs, notes


# --------------------------------------------------------------------------- workers
def do_train(j):
    if has_adapter(j["out"]):
        log(f"skip train {j['cell']} (adapter exists)")
        return
    logs = j.get("train_log_dir", f"{WORK}/train_logs")
    os.makedirs(logs, exist_ok=True)
    cmd = [sys.executable, "-m", "audit.stageb.train_one_cell", "--train", j["subset"], "--output_dir", j["out"],
           "--config", CONFIG, "--model", GEMMA, "--seed", str(j["seed"])]
    log("$ " + " ".join(cmd))
    with open(f"{logs}/{j['cell']}.log", "w") as lf:
        subprocess.run(cmd, check=True, stdout=lf, stderr=subprocess.STDOUT)


def do_lang(j):
    from audit.experiments.run_stagec_eval import run_lm_eval, FLORES
    cell, adapter, root = j["cell"], j["adapter"], j.get("eval_root", f"{WORK}/eval")
    if j["heldout"]:
        ppl_dir = f"{root}/metrics/heldout_ppl"
        if not os.path.exists(f"{ppl_dir}/{cell}.json"):
            cmd = [sys.executable, "-m", "audit.stageb.heldout_ppl", "--base", GEMMA, "--condition", cell,
                   "--langs", *DECISIVE, *CONTROL, "--out_dir", ppl_dir, "--adapter", adapter]
            log("$ " + " ".join(cmd))
            subprocess.run(cmd, check=True)
    if not j["lm"]:
        return
    margs = f"pretrained={GEMMA},dtype=bfloat16,add_bos_token=True,attn_implementation=eager,peft={adapter},tokenizer={adapter}"
    work = f"{root}/metrics/lm_eval/{cell}"
    done = lambda sub: glob.glob(os.path.join(work, sub, "**", "results*.json"), recursive=True)
    if not done("belebele"):
        run_lm_eval(margs, [f"belebele_{FLORES[l]}" for l in DECISIVE + CONTROL], f"{work}/belebele", 4, 0, True)
    if not done("flores"):
        run_lm_eval(margs, [f"flores_eng_{l}" for l in DECISIVE] + [f"flores_{l}_eng" for l in DECISIVE],
                    f"{work}/flores", 4, 200, True, include_path="audit/configs/flores_tasks")
    if not done("mmlu"):
        run_lm_eval(margs, ["mmlu"], f"{work}/mmlu", 4, 100, True, num_fewshot=5)


def do_skill(j):
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from audit.experiments.run_skill_cells_eval import eval_cell
    ns = SimpleNamespace(base_model=GEMMA, model_args_extra=SKILL_EXTRA, out_root=j.get("skill_root", f"{WORK}/eval_skill"),
                         benchmarks=SKILL_BENCH, limit=200, batch_size=8, loglik_batch_size=2)
    eval_cell(j["cell"], j["adapter"], ns)


def worker(job_id):
    jobs, _ = build_plan()
    j = jobs[job_id]
    {"train": do_train, "lang": do_lang, "skill": do_skill}[j["kind"]](j)


# --------------------------------------------------------------------------- scheduler
def schedule(jobs, gpus):
    os.makedirs(f"{WORK}/logs", exist_ok=True)
    os.makedirs(B3, exist_ok=True)
    times_path = f"{B3}/run_times.csv"
    new = not os.path.exists(times_path)
    tf = open(times_path, "a", newline="")
    tw = csv.writer(tf)
    if new:
        tw.writerow(["job", "gpu", "start_utc", "end_utc", "seconds", "status"])
    pending, done, failed = dict(jobs), set(), set()
    free, running = list(gpus), []
    while pending or running:
        ready = [k for k, j in pending.items() if all(d in done for d in j["deps"])]
        blocked = [k for k, j in pending.items() if any(d in failed for d in j["deps"])]
        for k in blocked:
            log(f"SKIP {k}: a dependency failed")
            failed.add(k)
            pending.pop(k)
        while free and ready:
            k = ready.pop(0)
            j = pending.pop(k)
            g = free.pop(0)
            lf = open(f"{WORK}/logs/{k.replace(':', '__')}.log", "w")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            p = subprocess.Popen([sys.executable, "-m", "audit.experiments.run_b3", "--worker", k],
                                 env=env, stdout=lf, stderr=subprocess.STDOUT)
            running.append(dict(k=k, g=g, p=p, lf=lf, t0=time.time()))
            log(f"launch {k:48s} GPU{g}")
        still = []
        for r in running:
            if r["p"].poll() is None:
                still.append(r)
                continue
            r["lf"].close()
            free.append(r["g"])
            secs = time.time() - r["t0"]
            ok = r["p"].returncode == 0
            (done if ok else failed).add(r["k"])
            tw.writerow([r["k"], r["g"], ts(r["t0"]), ts(), f"{secs:.0f}", "OK" if ok else f"FAILED({r['p'].returncode})"])
            tf.flush()
            log(f"{'done' if ok else 'FAIL'}   {r['k']:48s} GPU{r['g']}  {secs/60:6.1f} min"
                + ("" if ok else f"  (log: {WORK}/logs/{r['k'].replace(':', '__')}.log)"))
        running = still
        if running:
            time.sleep(10)
    tf.close()
    return done, failed


# --------------------------------------------------------------------------- collect
def _latest(d):
    fs = sorted(glob.glob(os.path.join(d, "**", "results*.json"), recursive=True), key=os.path.getmtime)
    return (json.load(open(fs[-1], encoding="utf-8")).get("results", {}), fs[-1]) if fs else ({}, None)


def collect(notes):
    from audit.experiments.run_stagec_eval import FLORES
    os.makedirs(B3, exist_ok=True)
    copied = []
    for pat in [f"{WORK}/eval/metrics/heldout_ppl/*.json", f"{WORK}/eval/metrics/lm_eval/**/results*.json",
                f"{WORK}/eval_skill/metrics/*.json", f"{WORK}/eval_skill/work/**/results*.json",
                f"{WORK}/train_logs/*.log", f"{WORK}/logs/*.log"]:
        for f in glob.glob(pat, recursive=True):
            if os.path.getsize(f) > 20 * 1024 * 1024:
                continue
            dst = os.path.join(B3, "files", os.path.relpath(f, WORK))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(f, dst)
            copied.append(dst)
    rows = []
    cells = sorted({os.path.basename(p)[:-5] for p in glob.glob(f"{WORK}/eval/metrics/heldout_ppl/*.json")}
                   | {os.path.basename(p) for p in glob.glob(f"{WORK}/eval/metrics/lm_eval/*")}
                   | {os.path.basename(p)[:-5] for p in glob.glob(f"{WORK}/eval_skill/metrics/*.json")})
    for cell in cells:
        seed = int(cell.rsplit("__s", 1)[1])
        add = lambda grp, met, val, src: rows.append(dict(cell=cell.rsplit("__s", 1)[0], seed=seed, group=grp,
                                                          metric=met, value=val, source=src)) if val is not None else None
        hp = f"{WORK}/eval/metrics/heldout_ppl/{cell}.json"
        if os.path.exists(hp):
            L = json.load(open(hp, encoding="utf-8"))["languages"]
            for l in DECISIVE + CONTROL:
                if l in L:
                    add(l, "heldout_ppl", L[l]["ppl"], hp)
        w = f"{WORK}/eval/metrics/lm_eval/{cell}"
        bel, src = _latest(f"{w}/belebele")
        for l in DECISIVE + CONTROL:
            v = bel.get(f"belebele_{FLORES[l]}", {}).get("acc,none")
            add(l, "belebele", v, src)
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
    with open(f"{B3}/b3_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "seed", "group", "metric", "value", "source"])
        w.writeheader()
        w.writerows(rows)
    # per-seed macros (the numbers the tables use)
    macro = {}
    for r in rows:
        key = (r["cell"], r["seed"])
        m = macro.setdefault(key, {})
        if r["metric"] in ("heldout_ppl", "belebele"):
            side = "decisive" if r["group"] in DECISIVE else "control"
            m.setdefault(f"{side}_{r['metric']}", []).append(r["value"])
        elif r["metric"].startswith("chrf"):
            m.setdefault(r["metric"], []).append(r["value"])
        else:
            m[r["metric"]] = [r["value"]]
    out = []
    for (cell, seed), m in sorted(macro.items()):
        row = dict(cell=cell, seed=seed)
        for k, v in m.items():
            full = (k.startswith("decisive") and len(v) == 7) or (k.startswith("control") and len(v) == 4) \
                or (k.startswith("chrf") and len(v) == 7) or len(v) == 1
            row[k + ("_macro" if len(v) > 1 else "")] = sum(v) / len(v) if full else ""
        out.append(row)
    keys = sorted({k for r in out for k in r}, key=lambda k: (k not in ("cell", "seed"), k))
    with open(f"{B3}/b3_per_seed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    json.dump(notes, open(f"{B3}/plan_notes.json", "w"), indent=2)
    log(f"collected {len(copied)} files, {len(rows)} metric rows, {len(out)} cell-seeds -> {B3}")
    for r in out:
        log("  " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--collect_only", action="store_true")
    ap.add_argument("--worker", default=None)
    a = ap.parse_args()
    if a.worker:
        worker(a.worker)
        return
    jobs, notes = build_plan()
    log(f"B3 plan: {len(jobs)} jobs")
    for k, j in jobs.items():
        log(f"  {k:48s} deps={j['deps']}")
    log("notes: " + json.dumps(notes, default=str)[:1500])
    if a.dry_run:
        return
    if not a.collect_only:
        t0 = time.time()
        done, failed = schedule(jobs, [g.strip() for g in a.gpus.split(",") if g.strip()])
        log(f"all jobs finished in {(time.time() - t0) / 60:.1f} min | ok={len(done)} failed={len(failed)} {sorted(failed)}")
    collect(notes)


if __name__ == "__main__":
    main()
