"""C4 [SERVER, train]: a third model family, Qwen3-8B-Base, on the 24,477 language pool.

(a) Gate. Base Qwen3-8B-Base on Belebele (all 900 items, 0-shot, scored raw as every base model is) for the 12 candidate
    low-resource languages of the original gate (ceb plt bod yor tsn som kir fuv hau wol mlt zul) and the 4 controls,
    with the same one-sided test: acc - 1.645 * stderr > 0.25. If fewer than 4 of the 7 target languages
    (ceb hau kir mlt plt som zul) pass, C4 stops after writing the gate table.
(b) If >= 4 pass: the Llama Stage C training config (audit/configs/stageb_train.yaml: LoRA r64 on all 7 projections,
    3 epochs, effective batch 64, max_seq_len 1024) for Random, PPL-low and Judge (random ties) at 10% on the
    24,477 pool, seeds 0-2 (9 runs). The selections are C2's (run_c2.source_subset: R4 Random draws, the deterministic
    R4 PPL-low subset, B6's random-tie Judge subsets) -- no rescoring. Base + 9 cells are evaluated on held-out FLORES
    ppl (all 7 targets + 4 controls; macros over the PASSING targets and over all 7), Belebele and FLORES chrF++
    eng->xx (limit 200) for the passing target languages. Adapters use their saved template (--apply_chat_template);
    the base is scored raw. The base's Belebele reuses the gate run.

Qwen3's shipped chat template is not prefix-additive (it puts an empty <think></think> block in the last assistant turn
only), so audit.common.ensure_chat_template replaces it with plain ChatML for Qwen3 at train and eval time.
Adapters are kept (WORK/checkpoints) -- do not delete until the paper is decided.

    python -m audit.experiments.run_c4 --dry_run          # subset checks only
    python -m audit.experiments.run_c4 --gpus 0,1,2       # gate, then (if it passes) train + eval
    python -m audit.experiments.run_c4 --report_only

Results -> audit/results/acl2027/C4/: gate.csv, gate.json, subset_report.json, c4_per_seed.csv,
qwen3_language_pool_table.csv, language_pool_models.csv, run_times.csv.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from audit.experiments import run_c2 as C2

MODEL = "Qwen/Qwen3-8B-Base"
CONFIG = C2.CONFIG
WORK = "audit/results/crossmodel/qwen3-8b-base/c4"
OUT = "audit/results/acl2027/C4"
SEEDS = C2.SEEDS
DECISIVE, CONTROL = C2.DECISIVE, C2.CONTROL
CANDIDATES = ["ceb", "plt", "bod", "yor", "tsn", "som", "kir", "fuv", "hau", "wol", "mlt", "zul"]
ISO_TO_FLORES = {"ceb": "ceb_Latn", "plt": "plt_Latn", "bod": "bod_Tibt", "yor": "yor_Latn", "tsn": "tsn_Latn",
                 "som": "som_Latn", "kir": "kir_Cyrl", "fuv": "fuv_Latn", "hau": "hau_Latn", "wol": "wol_Latn",
                 "mlt": "mlt_Latn", "zul": "zul_Latn", "eng": "eng_Latn", "spa": "spa_Latn", "cmn": "zho_Hans",
                 "arb": "arb_Arab"}
CHANCE, Z, MIN_PASS = 0.25, 1.645, 4
SELECTORS = ["random", "perplexity-low", "quality-rt"]
LABEL = C2.LABEL
GATE_DIR = f"{WORK}/gate/belebele"
LLAMA_PER_SEED = "audit/results/acl2027/C2/c2_per_seed.csv"
GEMMA_TABLE = C2.GEMMA_TABLE
log = C2.log


# --------------------------------------------------------------------------- (a) gate
def margs(adapter=None):
    return f"pretrained={MODEL},dtype=bfloat16" + (f",peft={adapter},tokenizer={adapter}" if adapter else "")


def gate_tasks():
    return [f"belebele_{ISO_TO_FLORES[l]}" for l in CANDIDATES + CONTROL]


def run_gate(gpu):
    from audit.experiments.run_stagec_eval import run_lm_eval
    res = C2._latest(GATE_DIR)
    if all(t in res for t in gate_tasks()):
        log("gate: Belebele results present, skip")
        return
    env_before = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    try:
        run_lm_eval(margs(), gate_tasks(), GATE_DIR, 4, 0, False)
    finally:
        if env_before is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = env_before


def gate_table(res=None):
    """[{iso, role, acc, stderr, lower_bound, passes}] from the base Belebele results."""
    res = C2._latest(GATE_DIR) if res is None else res
    rows = []
    for l in CANDIDATES + CONTROL:
        r = res.get(f"belebele_{ISO_TO_FLORES[l]}") or {}
        acc, se = r.get("acc,none"), r.get("acc_stderr,none")
        lb = acc - Z * se if (acc is not None and se is not None) else None
        role = "control" if l in CONTROL else ("target" if l in DECISIVE else "candidate (not a target)")
        rows.append(dict(iso=l, role=role, acc=acc, stderr=se, lower_bound=lb,
                         passes=None if lb is None else bool(lb > CHANCE)))
    return rows


def gate_decision(rows):
    passing = [r["iso"] for r in rows if r["role"] == "target" and r["passes"]]
    missing = [r["iso"] for r in rows if r["role"] == "target" and r["passes"] is None]
    return dict(rule=f"base Belebele acc - {Z} * stderr > {CHANCE} (one-sided 95%), 900 items, 0-shot, no chat template",
                passing_targets=passing, n_passing_targets=len(passing), missing_targets=missing,
                candidates_passing=[r["iso"] for r in rows if r["role"] != "control" and r["passes"]],
                controls_passing=[r["iso"] for r in rows if r["role"] == "control" and r["passes"]],
                min_targets_to_continue=MIN_PASS, proceed=len(passing) >= MIN_PASS and not missing)


def write_gate(rows, dec):
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/gate.csv", index=False, float_format="%.4f")
    json.dump(dict(model=MODEL, **dec), open(f"{OUT}/gate.json", "w"), indent=1)


# --------------------------------------------------------------------------- (b) subsets, jobs
def plan(write=True):
    """C2's language-pool subsets (no rescoring) + the C2 checks restricted to the language pool."""
    cells, rep = [], {}
    for sel in SELECTORS:
        for s in SEEDS:
            name = f"lang__{sel}__b10__s{s}"
            path, src = C2.source_subset("lang", sel, s, write)
            ok = os.path.exists(path)
            ids = C2.read_ids(path) if ok else []
            rep[name] = dict(subset=path, source=src, exists=ok, n_rows=len(ids),
                             ids_sha=C2.sha(ids) if ok else None, expected=C2.EXPECT["lang"])
            cells.append(dict(name=name, selector=sel, seed=s, subset=path))
    shas = lambda sel: {rep[f"lang__{sel}__b10__s{k}"]["ids_sha"] for k in SEEDS}
    rep["checks"] = dict(
        all_subsets_exist=all(v["exists"] for k, v in rep.items() if k != "checks"),
        sizes_within_5_of_expected=all(abs(v["n_rows"] - v["expected"]) <= 5 for k, v in rep.items() if k != "checks"),
        random_draws_differ=len(shas("random")) == 3,
        judge_tie_orders_differ=len(shas("quality-rt")) == 3,
        judge_selection_equals_b6=all(C2.judge_selection_matches_b6(s) for s in SEEDS),
        ppl_low_one_subset=len(shas("perplexity-low")) == 1)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(f"{OUT}/subset_report.json", "w"), indent=1)
    return cells, rep


def build_jobs(cells, langs):
    jobs = {"eval:base": dict(kind="eval", cell="base", adapter=None, langs=langs, deps=[], group="C4")}
    for c in cells:
        n, ck = c["name"], f"{WORK}/checkpoints/{c['name']}"
        jobs[f"train:{n}"] = dict(kind="train", cell=n, subset=c["subset"], seed=c["seed"], out=ck, deps=[], group="C4")
        jobs[f"eval:{n}"] = dict(kind="eval", cell=n, adapter=ck, langs=langs, deps=[f"train:{n}"], group="C4")
    return jobs


def do_train(j):
    if os.path.exists(os.path.join(j["out"], "adapter_config.json")):
        log(f"skip train {j['cell']} (adapter exists)")
        return
    os.makedirs(f"{WORK}/train_logs", exist_ok=True)
    cmd = [sys.executable, "-m", "audit.stageb.train_one_cell", "--train", j["subset"], "--output_dir", j["out"],
           "--config", CONFIG, "--model", MODEL, "--seed", str(j["seed"])]
    log("$ " + " ".join(cmd))
    with open(f"{WORK}/train_logs/{j['cell']}.log", "w") as lf:
        subprocess.run(cmd, check=True, stdout=lf, stderr=subprocess.STDOUT)


def do_eval(j):
    from audit.experiments.run_stagec_eval import run_lm_eval
    cell, adapter, langs, root = j["cell"], j["adapter"], j["langs"], f"{WORK}/eval"
    ppl_dir = f"{root}/metrics/heldout_ppl"
    if not os.path.exists(f"{ppl_dir}/{cell}.json"):
        cmd = [sys.executable, "-m", "audit.stageb.heldout_ppl", "--base", MODEL, "--condition", cell,
               "--langs", *DECISIVE, *CONTROL, "--out_dir", ppl_dir] + (["--adapter", adapter] if adapter else [])
        log("$ " + " ".join(cmd))
        subprocess.run(cmd, check=True)
    work = f"{root}/metrics/lm_eval/{cell}"
    done = lambda sub: glob.glob(os.path.join(work, sub, "**", "results*.json"), recursive=True)
    if adapter is not None and not done("belebele"):              # the base's Belebele is the gate run
        run_lm_eval(margs(adapter), [f"belebele_{ISO_TO_FLORES[l]}" for l in langs], f"{work}/belebele", 4, 0, True)
    if not done("flores"):
        run_lm_eval(margs(adapter), [f"flores_eng_{l}" for l in langs], f"{work}/flores", 4, 200, adapter is not None,
                    include_path="audit/configs/flores_tasks")


def worker(job_id):
    os.environ.pop("USE_TORCH", None)
    j = json.load(open(f"{WORK}/jobs.json"))[job_id]
    {"train": do_train, "eval": do_eval}[j["kind"]](j)


# --------------------------------------------------------------------------- report
def collect_cell(cell, langs, root=f"{WORK}/eval"):
    r = {}
    p = f"{root}/metrics/heldout_ppl/{cell}.json"
    if os.path.exists(p):
        L = json.load(open(p, encoding="utf-8"))["languages"]
        for l in DECISIVE + CONTROL:
            r[f"ppl_{l}"] = (L.get(l) or {}).get("ppl")
    bel = C2._latest(GATE_DIR if cell == "base" else f"{root}/metrics/lm_eval/{cell}/belebele")
    flo = C2._latest(f"{root}/metrics/lm_eval/{cell}/flores")
    for l in langs:
        r[f"belebele_{l}"] = (bel.get(f"belebele_{ISO_TO_FLORES[l]}") or {}).get("acc,none")
        r[f"chrf_eng_{l}"] = (flo.get(f"flores_eng_{l}") or {}).get("chrf,none")
    r.update(macros(r, langs))
    return r


def macros(r, langs):
    m = lambda pre, ls: float(np.mean([r[f"{pre}{l}"] for l in ls])) if ls and all(
        r.get(f"{pre}{l}") is not None for l in ls) else None
    return dict(target_ppl=m("ppl_", langs), target_ppl_all7=m("ppl_", DECISIVE), control_ppl=m("ppl_", CONTROL),
                chrf_eng_to_xx=m("chrf_eng_", langs), belebele=m("belebele_", langs))


COLS = [("target_ppl", "Held-out ppl ↓"), ("chrf_eng_to_xx", "chrF++ eng→xx"), ("belebele", "Belebele"),
        ("control_ppl", "Control ppl ↓"), ("target_ppl_all7", "Held-out ppl, all 7 targets ↓")]


def language_table(ps, label_model):
    t = []
    rnd = ps[ps.selector == "random"]
    for sel in ["base"] + SELECTORS:
        g = ps[ps.selector == sel]
        r = {"model": label_model, "selector": "Base" if sel == "base" else LABEL[sel], "budget": "—" if sel == "base" else "10%"}
        ns = []
        for k, lab in COLS:
            r[lab], n = C2.fmt(g[k].tolist()) if k in g else ("MISSING", 0)
            ns.append(n)
        r["n seeds"] = max(ns) if ns else 0
        if sel in ("perplexity-low", "quality-rt"):
            for k, lab in (("target_ppl", "ppl"), ("belebele", "belebele"), ("chrf_eng_to_xx", "chrF"), ("control_ppl", "control ppl")):
                a, b = g[k].dropna(), rnd[k].dropna()
                d = a.mean() - b.mean() if len(a) and len(b) else None
                p = C2.welch(a.tolist(), b.tolist())
                r[f"{lab}: minus Random (Welch p)"] = ("MISSING" if d is None else
                                                       f"{d:+.3f} (p={p:.2g})" if p is not None else f"{d:+.3f}")
        t.append(r)
    return pd.DataFrame(t)


def report():
    if not os.path.exists(f"{OUT}/gate.json"):
        log("report: no gate.json yet")
        return
    dec = json.load(open(f"{OUT}/gate.json", encoding="utf-8"))
    langs = dec["passing_targets"]
    if not dec["proceed"]:
        log(f"report: gate did not pass ({dec['n_passing_targets']} of 7 targets) -- gate table only")
        return
    rows = [dict(cell="base", selector="base", seed=0, **collect_cell("base", langs))]
    for sel in SELECTORS:
        for s in SEEDS:
            n = f"lang__{sel}__b10__s{s}"
            rows.append(dict(cell=n, selector=sel, seed=s, **collect_cell(n, langs)))
    ps = pd.DataFrame(rows)
    ps.to_csv(f"{OUT}/c4_per_seed.csv", index=False)
    q = language_table(ps, "Qwen3-8B-Base")
    q.to_csv(f"{OUT}/qwen3_language_pool_table.csv", index=False)
    # the same layout for Llama (C2 per-seed values, restricted to the passing languages) and Gemma (all 7 only)
    side = [q]
    if os.path.exists(LLAMA_PER_SEED):
        lp = pd.read_csv(LLAMA_PER_SEED)
        lp = lp[lp.pool.isin(["lang", "-"])].copy()
        mac = lp.apply(lambda r: pd.Series(macros(r.to_dict(), langs)), axis=1)
        lp = pd.concat([lp.drop(columns=[c for c in mac.columns if c in lp]), mac], axis=1)
        side.append(language_table(lp, "Llama-3.1-8B (C2)"))
    if len(langs) == 7 and os.path.exists(GEMMA_TABLE):
        gm = pd.read_csv(GEMMA_TABLE)
        gm = gm[gm.selector.isin(["Base", "Random", "PPL-low", "Judge"]) & gm.budget.isin(["—", "10%"])]
        side.append(gm.assign(model="Gemma-3-4B-pt (paper table)"))
    s = pd.concat(side, ignore_index=True)
    keep = ["model", "selector", "budget"] + [lab for _, lab in COLS if lab in s] + ["n seeds"] + \
           [c for c in s.columns if "minus Random" in c]
    s[keep].fillna("MISSING").to_csv(f"{OUT}/language_pool_models.csv", index=False)
    log(f"report -> {OUT}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--report_only", action="store_true")
    a = ap.parse_args()
    os.environ.pop("USE_TORCH", None)
    os.makedirs(OUT, exist_ok=True)
    if a.report_only:
        report()
        return
    cells, rep = plan(write=True)
    for k, v in rep.items():
        if k != "checks":
            log(f"{k:34s} {v['n_rows']:5d} rows  sha {v['ids_sha']}  [{v['source']}]  {v['subset']}")
    log(f"checks: {rep['checks']}")
    if a.dry_run:
        return
    if not all(rep["checks"].values()):
        log("ABORT: a subset check failed -- see C4/subset_report.json")
        return
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    run_gate(gpus[0])
    rows = gate_table()
    dec = gate_decision(rows)
    write_gate(rows, dec)
    for r in rows:
        lb = "MISSING" if r["lower_bound"] is None else f"{r['lower_bound']:.3f}"
        log(f"  gate {r['iso']:4s} {r['role']:26s} acc {r['acc']}  lower bound {lb}  pass {r['passes']}")
    log(f"GATE: {dec['n_passing_targets']} of 7 targets pass {dec['passing_targets']} -> "
        f"{'PROCEED' if dec['proceed'] else 'STOP'}")
    if not dec["proceed"]:
        return
    from audit.experiments.gpu_queue import run_queue
    run_queue(build_jobs(cells, dec["passing_targets"]), gpus, "audit.experiments.run_c4", WORK, OUT,
              on_group_done=lambda grp, ok, failed: report())
    report()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker(sys.argv[sys.argv.index("--worker") + 1])
    else:
        main()
