"""W7: GPU-hour accounting for Appendix E / the ARR checklist.

Sources, in order of preference (each row says which it used):
  logged      run_times.csv (B3, B6, B6b: every train + eval job, failures included), per-cell training
              JSON logs (runtime_s) and per-cell HF Trainer logs ('train_runtime').
  estimated   runs with no timing on disk. Training: a least-squares fit of runtime on optimizer steps
              from the logged runs of the same model; steps = ceil(n / 64) * 3 epochs. Evaluation:
              the measured mean duration of the same eval job type in B3/B6/B6b; eval types with no
              measured twin are flagged as proxies.
  not counted Stage A scoring (perplexity / IFD / judge / RDS+ / SemDeDup on the three pools) and the
              GlotLID labelling: no timing was logged anywhere, so it is reported as missing rather
              than guessed.
All runs used one NVIDIA RTX A5000 (24 GB) per job.

    python -m audit.paper.compute_budget
"""
from __future__ import annotations

import glob
import json
import math
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/results/acl2027/W7"
A2 = "audit/results/acl2027/A2/files/audit/results"
R4 = "audit/results/stageb/gemma-3-4b-pt/round4"
N37090 = 37090


def steps(n: int) -> int:
    return math.ceil(n / 64) * 3


# --------------------------------------------------------------------------- logged
def json_cells(path):
    d = json.load(open(P(path), encoding="utf-8"))
    cs = d["cells"] if isinstance(d["cells"], list) else list(d["cells"].values())
    return [dict(cell=c.get("cell") or c.get("condition"), seconds=c.get("runtime_s"), steps=c.get("steps"),
                 n=c.get("n_examples"), model=c.get("model")) for c in cs]


def log_cells(pattern):
    out = []
    for f in glob.glob(P(pattern)):
        m = re.findall(r"'train_runtime': ([0-9.]+)", open(f, encoding="utf-8", errors="replace").read())
        if m:
            name = os.path.basename(f).replace(".log", "").replace("seedlog_", "")
            out.append(dict(cell=name, seconds=float(m[-1])))
    return out


def fit(cells):
    x = np.array([c["steps"] for c in cells if c.get("seconds") and c.get("steps")], float)
    y = np.array([c["seconds"] for c in cells if c.get("seconds") and c.get("steps")], float)
    b, a = np.polyfit(x, y, 1)
    return lambda s: a + b * s, (a, b, len(x))


def run_times(step):
    t = pd.read_csv(P(f"audit/results/acl2027/{step}/run_times.csv"))
    t["kind"] = t.job.str.split(":").str[0]
    return t


# --------------------------------------------------------------------------- main
def main():
    os.chdir(ROOT)
    os.makedirs(P(OUT), exist_ok=True)
    rows = []

    def add(step, model, kind, n_jobs, hours, basis, status):
        rows.append(dict(step=step, model=model, kind=kind, n_jobs=n_jobs, gpu_hours=round(hours, 2), basis=basis, status=status))

    g_r3 = json_cells("audit/results/stageb/gemma-3-4b-pt/train_log.json")
    g_r4 = json_cells(f"{R4}/round4_matrix_train_log.json")
    g_pilot = json_cells(f"{R4}/pilot/pilot_train_log.json")
    q15 = json_cells("audit/results/stageb/qwen2.5-1.5b/train_log.json")
    aya = json_cells(f"{A2}/crossmodel/aya-expanse-8b/stagec_train_log.json")
    llama_json = json_cells(f"{A2}/crossmodel/llama-3.1-8b/stagec_train_log.json")
    gemma_fit, gfit = fit(g_r3 + g_r4 + g_pilot)
    llama_fit, lfit = fit(llama_json + aya)

    # ---- logged training
    for step, model, cells in [("Stage B R2", "Qwen2.5-1.5B", q15), ("Stage B R3", "Gemma-3-4B", g_r3),
                               ("Round 4 pilot (plt dose)", "Gemma-3-4B", g_pilot), ("Round 4 matrix", "Gemma-3-4B", g_r4),
                               ("Cross-model", "Aya-Expanse-8B", aya)]:
        add(step, model, "train", len(cells), sum(c["seconds"] for c in cells) / 3600, "training JSON log (runtime_s)", "logged")
    ll = {c["cell"]: c["seconds"] for c in llama_json}
    ll.update({c["cell"]: c["seconds"] for c in log_cells(f"{A2}/crossmodel/llama-3.1-8b/train_logs/*.log")})
    add("Cross-model", "Llama-3.1-8B", "train", len(ll), sum(ll.values()) / 3600, "JSON + per-cell trainer logs", "logged")
    sc = log_cells(f"{A2}/stageb/gemma-3-4b-pt/round4/seedlog_*.log")
    add("Round 4 seed completion", "Gemma-3-4B", "train", len(sc), sum(c["seconds"] for c in sc) / 3600, "per-cell trainer logs", "logged")

    # ---- Stage C training: logged where a trainer log exists, else estimated from the Gemma fit
    def stagec_cells(name, conds, n_of, logs_pattern):
        conds = [c for c in conds if c != "base"]
        logged = {c["cell"]: c["seconds"] for c in log_cells(logs_pattern)} if logs_pattern else {}
        lo = [c for c in conds if any(c in k or k in c for k in logged)]
        est = [c for c in conds if c not in lo]
        hours_logged = sum(v for k, v in logged.items()) / 3600
        hours_est = sum(gemma_fit(steps(n_of(c))) for c in est) / 3600
        if lo:
            add(name, "Gemma-3-4B", "train", len(logged), hours_logged, "per-cell trainer logs", "logged")
        if est:
            add(name, "Gemma-3-4B", "train", len(est), hours_est,
                f"Gemma fit: {gfit[0]:.0f} s + {gfit[1]:.1f} s/step (n={gfit[2]}), steps from subset size", "estimated")
        return conds

    cond = lambda p, col="condition": sorted(set(pd.read_parquet(P(p))[col]))
    k10, k2 = round(0.10 * N37090), round(0.02 * N37090)
    p1 = cond(f"{A2}/stagec/phase1/eval/results.parquet")
    stagec_cells("Stage C Phase 1", p1, lambda c: 37065 if c.startswith("full") else k10, f"{A2}/stagec/phase1/train_logs/*.log")
    noised = cond(f"{A2}/stagec/phase1/eval_noised/results.parquet")
    stagec_cells("Stage C gate ablation (noised)", noised, lambda c: k10, None)
    mx = cond(f"{A2}/stagec/phase2/matrix/eval/results.parquet")
    n_mx = lambda c: (3500 if "absolute" in c else k2) if "__b02" in c else k10
    stagec_cells("Stage C Phase 2 matrix", mx, n_mx, f"{A2}/stagec/phase2/matrix/train_logs/*.log")
    for arm, n_of in [("armA_langtight", lambda c: 3500 if "absolute" in c else k2),
                      ("armB_kir_isolated", lambda c: round(0.10 * (N37090 - 6 * 1100))),
                      ("armC_if_skill", lambda c: k10)]:
        sub = "eval/skill_cells_results.parquet" if arm == "armC_if_skill" else "eval/results.parquet"
        cs = cond(f"{A2}/stagec/phase2/necessity/{arm}/{sub}", "cell" if arm == "armC_if_skill" else "condition")
        stagec_cells(f"Stage C necessity {arm}", cs, n_of, f"{A2}/stagec/phase2/necessity/{arm}/train_logs/*.log")
    add("Stage C Phase 2 reseed (rerun of perplexity-high|skill|absolute s1)", "Gemma-3-4B", "train", 1,
        gemma_fit(steps(k10)) / 3600, "known rerun, no log; Gemma fit", "estimated")
    pb = cond("audit/results/stagec/partb/eval_code/skill_cells_results.parquet", "cell")
    stagec_cells("Part B (code / safety)", pb, lambda c: k10, f"{A2}/stagec/partb/train_logs/*.log")

    # ---- Stage B R1 (Qwen2.5-7B): no training log on disk
    r1 = pd.read_parquet(P("audit/results/stageb/stageb_results.parquet"))
    r1c = r1[r1.condition != "base"].drop_duplicates(["condition", "budget"])
    est = sum(llama_fit(steps(10842 if c == "full" else round(b * 10842))) for c, b in zip(r1c.condition, r1c.budget))
    add("Stage B R1", "Qwen2.5-7B", "train", len(r1c), est / 3600,
        f"8B-class fit (Llama + Aya logs): {lfit[0]:.0f} s + {lfit[1]:.1f} s/step; steps from budget x 10,842", "estimated")

    # ---- B3 / B6 / B6b: everything logged (train + eval, incl. failures)
    for s in ("B3", "B6", "B6b"):
        t = run_times(s)
        for kind, g in t.groupby("kind"):
            add(s, "Gemma-3-4B", "train" if kind == "train" else f"eval ({kind})", len(g), g.seconds.sum() / 3600,
                f"run_times.csv ({(g.status != 'OK').sum()} failed jobs included)", "logged")

    # ---- evaluation of earlier steps: measured means of the same job type in B3/B6/B6b
    bt = pd.concat([run_times(s).assign(step=s) for s in ("B3", "B6", "B6b")])
    lang = bt[(bt.kind == "lang") & (bt.seconds > 9000)].seconds.mean() / 3600          # held-out ppl + Belebele + chrF + MMLU
    ppl_only = bt[(bt.step == "B3") & bt.job.str.contains("perplexity-low__none")].seconds.mean() / 3600
    skill = bt[bt.kind == "skill"].seconds.mean() / 3600
    r4e = bt[bt.kind == "r4eval"].seconds.mean() / 3600
    rates = dict(lang_eval_h=lang, heldout_ppl_only_h=ppl_only, skill_eval_h=skill, r4_eval_h=r4e)
    ev = [
        ("Stage B R1", "Qwen2.5-7B", len(r1c) + 1, r4e * 2, "proxy: R4 eval x2 for 7B (Belebele + MMLU + skills); not measured"),
        ("Stage B R2", "Qwen2.5-1.5B", len(q15) + 1, r4e, "proxy: R4 eval rate (Belebele / MMLU / skills); not measured"),
        ("Stage B R3", "Gemma-3-4B", len(g_r3) + 1, r4e, "proxy: R4 eval rate (Belebele / MMLU / skills); not measured"),
        ("Round 4 matrix eval", "Gemma-3-4B", 18, r4e, "measured twin: B6 r4eval (18 cell-seeds incl. base)"),
        ("Round 4 seed completion eval", "Gemma-3-4B", len(sc), r4e, "measured twin: B6 r4eval"),
        ("Round 4 pilot eval", "Gemma-3-4B", len(g_pilot) + 1, ppl_only * 7 / 11 + 0.2, "proxy: held-out ppl (7 langs) + Belebele"),
        ("Stage C Phase 1 eval", "Gemma-3-4B", len(p1), lang, "measured twin: B6 lang eval"),
        ("Stage C gate ablation eval", "Gemma-3-4B", len(noised), ppl_only, "measured twin: B3 held-out-ppl-only job"),
        ("Stage C Phase 2 matrix eval (language)", "Gemma-3-4B", len([c for c in mx if not c.startswith("semdedup")]), lang, "measured twin: B6 lang eval"),
        ("Stage C Phase 2 matrix eval (SemDeDup W2, ppl only)", "Gemma-3-4B", len([c for c in mx if c.startswith("semdedup")]), ppl_only, "measured twin: B3 held-out-ppl-only job"),
        ("Stage C Phase 2 matrix eval (skills)", "Gemma-3-4B", len(cond(f"{A2}/stagec/phase2/matrix/eval_skill/skill_cells_results.parquet", "cell")), skill, "measured twin: B6 skill eval"),
        ("Stage C necessity arms A/B eval", "Gemma-3-4B", 20, ppl_only, "measured twin: B3 held-out-ppl-only job"),
        ("Stage C necessity arm C + GSM8K checks", "Gemma-3-4B", 13, skill / 3, "proxy: one benchmark = 1/3 of a skill eval"),
        ("Part B eval (code)", "Gemma-3-4B", len(pb), skill, "proxy: skill-eval rate (HumanEval + MBPP)"),
        ("Part B eval (safety, XSTest)", "Gemma-3-4B", len(pb), skill / 3, "proxy: 1/3 of a skill eval"),
        ("Movability check", "Gemma-3-4B", 2, skill, "proxy: skill-eval rate"),
        ("Cross-model eval", "Aya-Expanse-8B", len(aya) + 1, ppl_only * 2, "proxy: held-out ppl only, x2 for 8B"),
        ("Cross-model eval", "Llama-3.1-8B", len(ll) + 1, ppl_only * 2 + skill * 2 * 2 / 3, "proxy: ppl + GSM8K + IFEval, x2 for 8B"),
    ]
    for step, model, n, h, basis in ev:
        add(step, model, "eval", n, n * h, basis, "estimated")
    add("Stage A scoring + GlotLID labelling (all pools)", "Qwen2.5-1.5B / Qwen2.5-7B-Instruct / Llama-2-7B / GlotLID",
        "score", 0, 0.0, "no timing logged anywhere; not estimated", "MISSING")

    t = pd.DataFrame(rows)
    t.to_csv(P(OUT, "gpu_hours_by_step.csv"), index=False)
    tot = t.groupby("status").gpu_hours.sum().round(1).to_dict()
    kind = t.groupby(t.kind.str.split(" ").str[0]).gpu_hours.sum().round(1).to_dict()
    facts = dict(total_gpu_hours=round(t.gpu_hours.sum(), 1), by_status=tot, by_kind=kind, rates_h=rates,
                 gemma_fit=dict(intercept_s=gfit[0], s_per_step=gfit[1], n=gfit[2]),
                 eightb_fit=dict(intercept_s=lfit[0], s_per_step=lfit[1], n=lfit[2]), gpu="NVIDIA RTX A5000 24 GB, one per job")
    json.dump(facts, open(P(OUT, "gpu_hours_facts.json"), "w"), indent=2)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(t.to_string(index=False))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
