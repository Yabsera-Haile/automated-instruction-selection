"""B8 [SERVER, train]: causal swap test for the math floor.

Cell: semdedup|skill|absolute@10% on the 37,090 pool (protects math + multilingual; 3,709 rows), with its
150-row math floor filled by PERPLEXITY-HIGH's 150 math rows instead of SemDeDup's own. W1 found that the two
floors keep different math (25/150 shared; PPL-high's are 85% short GSM8K-style problems, SemDeDup's 30%),
and that only PPL-high's floor restores GSM8K (0.407 vs 0.302). If the swapped cell recovers GSM8K, the floor's
*content* is causal; if not, the rest of SemDeDup's selection is.

Subset: the trained SemDeDup subset (phase2/matrix/subsets_wave2), each math row replaced IN PLACE by
PPL-high's math rows (phase2/matrix/subsets_wave1, in their own order). Every non-math row and its position is
unchanged. Both selections ignore the seed (W1), so s0-s2 share one subset; the seed varies training only. If a
subset file is missing, it is recomputed with materialize_matrix's own rule and checked against the server
materialize report.

Train: run_b3.do_train (audit.stageb.train_one_cell, stageb_train.yaml, gemma-3-4b-pt), seeds 0-2.
Eval (the original cells' settings):
  held-out ppl, 7 target + 4 control languages, full devtest      (run_b3.do_lang, ppl only)
  GSM8K (8-shot strict), IFEval, MBPP, MMLU (5-shot) -- the skill pass (eval_cell, limit 200; MMLU as
      SemDeDup Wave 2's "MMLU (full, skill pass)")
  GSM8K (all 1,319) + IFEval (all 541), the paper's full-set columns (B4 harness)

    python -m audit.experiments.run_b8 --dry_run           # build + verify the swapped subset only
    python -m audit.experiments.run_b8 --gpus 1,2 --git_commit
    python -m audit.experiments.run_b8 --report_only

Results -> audit/results/acl2027/B8/ (subset_report.json, b8_per_seed.csv, b8_comparison.csv,
gsm8k_threeway.csv, run_times.csv). Heavy files -> audit/results/stagec/b8/. Resumable.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

from audit.experiments.run_b3 import CONTROL, DECISIVE, GEMMA, SKILL_EXTRA, log

WORK = "audit/results/stagec/b8"
OUT = "audit/results/acl2027/B8"
SEEDS = [0, 1, 2]
POOL = "audit/results/stagec/phase1/pools/stagec_pool.jsonl"
SD_SUBSET = "audit/results/stagec/phase2/matrix/subsets_wave2/semdedup__skill__absolute__b10__s{s}.jsonl"
PH_SUBSET = "audit/results/stagec/phase2/matrix/subsets_wave1/perplexity-high__skill__absolute__b10__s{s}.jsonl"
REPORTS = {"semdedup": "audit/results/acl2027/A2/derived/semdedup_wave2_materialize_report.json",
           "perplexity-high": "audit/results/acl2027/A2/derived/wave1_materialize_report_skill_excerpt.json"}
CELL = "semdedup-mathswap__skill__absolute__b10"
SKILL_BENCH = ["gsm8k", "ifeval", "mbpp", "mmlu"]


# --------------------------------------------------------------------------- subset
def _read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _sha(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]


def _recompute(selector):
    """materialize_matrix's rule for selector|skill|absolute@0.1 (only if the trained subset file is gone)."""
    from audit.stagec.materialize_matrix import MOVABLE_SKILLS, load_scores
    from audit.stagec.rarity_aware import load_nabs, qualifying_groups, rarity_aware_select
    pool = _read(POOL)
    id2row = {str(r["id"]): r for r in pool}
    scores, hib = load_scores(selector, "audit/results/stagec/phase2/stage_a", pool, 0,
                              "audit/results/stagec/phase1/stage_a_work/ppl_work/nlls.pkl")
    n_abs, k = load_nabs("skill"), round(0.10 * len(pool))
    qual, _ = qualifying_groups(pool, scores, hib, k, n_abs=n_abs, group_key="skill", quality_gate=True)
    r = rarity_aware_select(pool, scores, hib, k, floor_mode="absolute", n_abs=n_abs, group_key="skill",
                            quality_gate=True, protected_groups=[g for g in qual if g in MOVABLE_SKILLS])
    return [id2row[i] for i in r["selected_ids"]]


def source_rows(selector, seed):
    path = (SD_SUBSET if selector == "semdedup" else PH_SUBSET).format(s=seed)
    if os.path.exists(path):
        return _read(path), path
    return _recompute(selector), "recomputed (materialize_matrix rule)"


def swap(sd_rows, ph_rows):
    """SemDeDup's rows with each math row replaced, in place, by PPL-high's math rows (in PPL-high's order)."""
    ph_math = [r for r in ph_rows if r.get("skill_label") == "math"]
    n_sd_math = sum(r.get("skill_label") == "math" for r in sd_rows)
    if len(ph_math) != n_sd_math:
        raise SystemExit(f"ABORT: math rows differ (SemDeDup {n_sd_math}, PPL-high {len(ph_math)}); swap not 1:1")
    it = iter(ph_math)
    out = [next(it) if r.get("skill_label") == "math" else r for r in sd_rows]
    ids = [str(r["id"]) for r in out]
    if len(set(ids)) != len(ids):
        raise SystemExit("ABORT: the swapped subset has duplicate ids")
    return out


def build_subsets(write=True):
    os.makedirs(f"{WORK}/subsets", exist_ok=True)
    rep, cells = {}, []
    for seed in SEEDS:
        sd, sd_src = source_rows("semdedup", seed)
        ph, ph_src = source_rows("perplexity-high", seed)
        new = swap(sd, ph)
        path = f"{WORK}/subsets/{CELL}__s{seed}.jsonl"
        if write and not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                for r in new:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        math = lambda rows: {str(r["id"]) for r in rows if r.get("skill_label") == "math"}
        sk = lambda rows: dict(collections.Counter(r.get("skill_label") for r in rows))
        lg = lambda rows: {l: sum(r.get("language") == l for r in rows) for l in DECISIVE}
        rep[f"s{seed}"] = dict(
            semdedup_source=sd_src, ppl_high_source=ph_src, n_rows=len(new), n_semdedup_rows=len(sd),
            math_rows_swapped=len(math(sd)), math_overlap_semdedup_pplhigh=len(math(sd) & math(ph)),
            new_math_equals_pplhigh_math=math(new) == math(ph),
            non_math_rows_unchanged=[r["id"] for r in sd if r.get("skill_label") != "math"]
            == [r["id"] for r in new if r.get("skill_label") != "math"],
            skills_semdedup=sk(sd), skills_swapped=sk(new), target_langs_semdedup=lg(sd), target_langs_swapped=lg(new),
            ids_sha_semdedup=_sha([str(r["id"]) for r in sd]), ids_sha_swapped=_sha([str(r["id"]) for r in new]))
        cells.append(dict(name=f"{CELL}__s{seed}", seed=seed, subset=path))
    for sel, p in REPORTS.items():                                   # check against the server materialize reports
        if os.path.exists(p):
            r = json.load(open(p, encoding="utf-8")).get(f"{sel}__skill__absolute__b10", {})
            rep[f"server_report_{sel}"] = r
    s0 = rep["s0"]
    rep["checks"] = dict(
        semdedup_math_150=s0["math_rows_swapped"] == 150, n_rows_3709=s0["n_rows"] == 3709,
        semdedup_matches_report=s0["skills_semdedup"].get("math") == rep.get("server_report_semdedup", {}).get("focus_kept", {}).get("math"),
        same_subset_all_seeds=len({rep[f"s{s}"]["ids_sha_swapped"] for s in SEEDS}) == 1)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(f"{OUT}/subset_report.json", "w"), indent=1)
    return cells, rep


# --------------------------------------------------------------------------- jobs
def build_jobs(cells):
    jobs = {}
    for c in cells:
        n, ck = c["name"], f"{WORK}/checkpoints/{c['name']}"
        t = f"train:{n}"
        jobs[t] = dict(kind="train", cell=n, subset=c["subset"], seed=c["seed"], out=ck, deps=[],
                       train_log_dir=f"{WORK}/train_logs", group="B8")
        jobs[f"ppl:{n}"] = dict(kind="ppl", cell=n, adapter=ck, heldout=True, lm=False, deps=[t],
                                eval_root=f"{WORK}/eval", group="B8")
        jobs[f"skill:{n}"] = dict(kind="skill", cell=n, adapter=ck, deps=[t], group="B8")
        jobs[f"full:{n}"] = dict(kind="full", cell=n, adapter=ck, deps=[t], group="B8")
    return jobs


def do_skill(j):
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    from audit.experiments.run_skill_cells_eval import eval_cell
    eval_cell(j["cell"], j["adapter"], SimpleNamespace(base_model=GEMMA, model_args_extra=SKILL_EXTRA,
              out_root=f"{WORK}/eval_skill", benchmarks=SKILL_BENCH, limit=200, batch_size=8, loglik_batch_size=2))


def do_full(j):
    from audit.experiments.run_b4 import BENCH, lm_eval, margs_for
    for b in ("gsm8k", "ifeval"):
        task, nfs, genkw, *_ = BENCH[b]
        lm_eval(margs_for(j["adapter"]), [task], f"{WORK}/full/{j['cell']}/{b}", nfs, genkw, 0, True, 8)


def worker(job_id):
    from audit.experiments.run_b3 import do_lang, do_train
    j = json.load(open(f"{WORK}/jobs.json"))[job_id]
    {"train": do_train, "ppl": do_lang, "skill": do_skill, "full": do_full}[j["kind"]](j)


# --------------------------------------------------------------------------- report
def per_seed():
    from audit.experiments.run_b4 import BENCH, _latest_results
    rows = []
    for seed in SEEDS:
        n = f"{CELL}__s{seed}"
        r = dict(cell=CELL, seed=seed)
        hp = f"{WORK}/eval/metrics/heldout_ppl/{n}.json"
        if os.path.exists(hp):
            L = json.load(open(hp, encoding="utf-8"))["languages"]
            for l in DECISIVE + CONTROL:
                r[f"ppl_{l}"] = L.get(l, {}).get("ppl")
            dec, con = [r[f"ppl_{l}"] for l in DECISIVE], [r[f"ppl_{l}"] for l in CONTROL]
            r["dec:heldout_ppl"] = sum(dec) / 7 if None not in dec else None
            r["con:heldout_ppl"] = sum(con) / 4 if None not in con else None
        sk = f"{WORK}/eval_skill/metrics/{n}.json"
        if os.path.exists(sk):
            S = json.load(open(sk, encoding="utf-8"))
            r["gsm8k"] = S.get("gsm8k", {}).get("exact_match,strict-match")
            r["ifeval"] = S.get("ifeval", {}).get("prompt_level_strict_acc,none")
            r["mbpp"] = S.get("mbpp", {}).get("pass_at_1,none")
            r["mmlu_full"] = S.get("mmlu", {}).get("acc,none")
        for b in ("gsm8k", "ifeval"):
            res, _ = _latest_results(f"{WORK}/full/{n}/{b}")
            r[f"{b}_full"] = res.get(BENCH[b][0], {}).get(BENCH[b][3])
        rows.append(r)
    return rows


def _ms(x):
    import numpy as np
    x = [v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not x:
        return "MISSING", None
    return (f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f} (n={len(x)})" if len(x) > 1 else f"{x[0]:.3f} (n=1)"), x


def report():
    import pandas as pd
    from scipy import stats
    from audit.paper.tables import macros, stagec_long
    ps = per_seed()
    _write(f"{OUT}/b8_per_seed.csv", ps)
    ref = macros(stagec_long(), ["selector", "axis", "floor", "budget"])
    ref = ref[(abs(ref.budget - 0.1) < 1e-9)]
    full = pd.read_csv("audit/results/acl2027/B4/skills_fullset_per_seed.csv")
    comps = [("SemDeDup, absolute (own math floor)", "semdedup", "skill", "absolute"),
             ("PPL-high, absolute", "perplexity-high", "skill", "absolute"),
             ("SemDeDup, none", "semdedup", "-", "none"), ("SemDeDup, proportional", "semdedup", "skill", "proportional"),
             ("Random, proportional", "random", "skill", "proportional")]
    metrics = [("gsm8k", "GSM8K (200)"), ("gsm8k_full", "GSM8K (full 1,319)"), ("ifeval", "IFEval (200)"),
               ("ifeval_full", "IFEval (full 541)"), ("mbpp", "MBPP (200)"), ("mmlu_full", "MMLU (full, skill pass)"),
               ("dec:heldout_ppl", "Target ppl ↓"), ("con:heldout_ppl", "Control ppl ↓")]

    def ref_vals(lab, s, ax, fl, k):
        if k in ("gsm8k_full", "ifeval_full"):                   # the paper's full-set columns (B4)
            b = k.replace("_full", "")
            return full[full.cell == lab.replace(" (own math floor)", "")][f"{b}_full"].dropna().tolist()
        return ref[(ref.selector == s) & (ref.axis == ax) & (ref.floor == fl) & (ref.k == k)].value.tolist()

    x_of = {k: [r.get(k) for r in ps] for k, _ in metrics}
    rows = [dict(cell="SemDeDup, absolute, PPL-high's math rows (B8)", **{lab: _ms(x_of[k])[0] for k, lab in metrics})]
    three = []
    for lab, s, ax, fl in comps:
        r = dict(cell=lab)
        for k, mlab in metrics:
            txt, y = _ms(ref_vals(lab, s, ax, fl, k))
            _, x = _ms(x_of[k])
            p = stats.ttest_ind(x, y, equal_var=False).pvalue if (x and y and len(x) > 1 and len(y) > 1) else None
            r[mlab] = txt + (f"; B8 − this = {sum(x) / len(x) - sum(y) / len(y):+.3f}, p={p:.2g}" if p is not None else "")
            if k in ("gsm8k", "gsm8k_full") and lab in (comps[0][0], comps[1][0]):
                three.append(dict(benchmark=mlab, comparator=lab, comparator_value=txt, b8_value=_ms(x)[0] if x else "MISSING",
                                  b8_minus_comparator=(sum(x) / len(x) - sum(y) / len(y)) if (x and y) else None, welch_p=p))
        rows.append(r)
    if "MMLU (full, skill pass)" in rows[2]:
        rows[2]["MMLU (full, skill pass)"] += " [PPL-high MMLU: language-eval MMLU (limit 100), not comparable]"
    _write(f"{OUT}/b8_comparison.csv", rows)
    # where B8 sits between the two: 0 = SemDeDup's own floor, 1 = PPL-high's
    for bench in ("GSM8K (200)", "GSM8K (full 1,319)"):
        t = {d["comparator"]: d for d in three if d["benchmark"] == bench}
        a, b = t.get(comps[0][0]), t.get(comps[1][0])
        if a and b and a["b8_minus_comparator"] is not None and b["b8_minus_comparator"] is not None:
            gap = a["b8_minus_comparator"] - b["b8_minus_comparator"]      # = PPL-high − SemDeDup
            three.append(dict(benchmark=bench, comparator="fraction of the SemDeDup→PPL-high gap closed",
                              b8_minus_comparator=round(a["b8_minus_comparator"] / gap, 3) if gap else None))
    _write(f"{OUT}/gsm8k_threeway.csv", three)
    for r in three:
        print("  ", r)


def git_commit(msg):
    for c in (["git", "add", "-f", OUT], ["git", "commit", "-m", msg]):
        for _ in range(12):                                          # B1 may be committing at the same moment
            r = subprocess.run(c, capture_output=True, text=True)
            if "index.lock" not in (r.stdout + r.stderr):
                break
            time.sleep(5)
        print(f"$ {' '.join(c)} -> {r.returncode} {(r.stdout + r.stderr).strip()[-200:]}", flush=True)


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="1,2")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--report_only", action="store_true")
    ap.add_argument("--git_commit", action="store_true")
    a = ap.parse_args()
    os.environ.pop("USE_TORCH", None)
    os.makedirs(OUT, exist_ok=True)
    if a.report_only:
        report()
        return
    cells, rep = build_subsets(write=not a.dry_run)
    s0 = rep["s0"]
    print(f"swapped subset: {s0['n_rows']} rows; {s0['math_rows_swapped']} math rows swapped "
          f"(overlap with PPL-high's {s0['math_overlap_semdedup_pplhigh']}); non-math unchanged: {s0['non_math_rows_unchanged']}")
    print(f"skills: SemDeDup {s0['skills_semdedup']}\n        swapped  {s0['skills_swapped']}")
    print("checks:", rep["checks"])
    if not all(rep["checks"].values()):
        print("WARNING: a check failed -- see subset_report.json before training")
    if a.dry_run:
        return
    from audit.experiments.gpu_queue import run_queue

    def done(group, ok, failed):
        report()
        if a.git_commit:
            git_commit(f"B8 results: SemDeDup skill-absolute with PPL-high's math rows ({len(ok)}/{len(ok) + len(failed)} jobs ok)")
    run_queue(build_jobs(cells), [g.strip() for g in a.gpus.split(",") if g.strip()], "audit.experiments.run_b8",
              WORK, OUT, on_group_done=done)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker(sys.argv[sys.argv.index("--worker") + 1])
    else:
        main()
