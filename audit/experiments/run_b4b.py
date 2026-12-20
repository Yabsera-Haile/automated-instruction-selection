"""B4b [SERVER, eval only, no training]: full-set GSM8K / IFEval for the cells the paper still cites on 200 items.

Same protocol as B4 (a): GSM8K on all 1,319 test problems (8-shot strict match) and IFEval on all 541 prompts
(prompt-level strict), max_gen_toks 512, chat template, batch 8, samples logged so that the first 200 items of each
full run reproduce the 200-item setting and per-item correctness is kept (items/*.csv.gz). Judge = random ties.

  (1) Judge with the CCS rule, 10%, seeds 0-2 (the Judge CCS adapters were trained in B2; B2b added PPL-low CCS).
      Gemma-3-4B, GSM8K + IFEval.   Cited in Sec. 5 "Other allocation rules" (0.370 / 0.198 on 200 items).
  (2) Judge with the absolute LANGUAGE floor, 10%, seeds 0-2 (B6, random ties; the IFEval 0.147 cell of Sec. 6.4 and
      tab:allocation). Gemma-3-4B, GSM8K + IFEval.
  (3) Llama-3.1-8B, IFEval only: PPL-low and PPL-high with the proportional and absolute instruction-following floors
      (the cross-model cells cited in Sec. 6.5 / Appendix E), every seed found on disk. Llama model args as in the
      cross-model skill evals (no add_bos_token / eager: the Llama template adds BOS itself).

Contrasts (Welch t over seeds, ddof=1 SDs; base is a single deterministic run, so "vs base" is a one-sample t):
  CCS vs Judge none (GSM8K, IFEval; Judge none = B4 full-set per-seed values)
  absolute language floor vs base (IFEval; base without template = the paper's reference, and with template)
  Llama absolute vs proportional (IFEval; PPL-low and PPL-high)

    python -m audit.experiments.run_b4b --dry_run
    python -m audit.experiments.run_b4b --gpus 1,2
    python -m audit.experiments.run_b4b --report_only

Results -> audit/results/acl2027/B4b/ ; heavy files -> audit/results/stagec/b4b/. Resumable per (adapter, benchmark).
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import os
import re
import sys

from audit.experiments import run_b4 as B4
from audit.experiments.run_b3 import has_adapter, log

WORK = "audit/results/stagec/b4b"
OUT = "audit/results/acl2027/B4b"
SEEDS = [0, 1, 2]
S = "audit/results/stagec"
B2_CK = f"{S}/b2/checkpoints"
B6_CK = f"{S}/b6/checkpoints"
LLAMA = "meta-llama/Llama-3.1-8B"
LLAMA_ROOT = "audit/results/crossmodel/llama-3.1-8b"
LLAMA_SKILL_200 = f"{LLAMA_ROOT}/eval_skill/skill_cells_results.parquet"
B4_PER_SEED = "audit/results/acl2027/B4/skills_fullset_per_seed.csv"
B4_BASE_TMPL = "audit/results/acl2027/B4/base_with_template.csv"
B2_PER_SEED = "audit/results/acl2027/B2/b2_per_seed.csv"
GEMMA_CELLS = [  # (part, label, tag prefix, checkpoint name prefix, checkpoint dir)
    ("1", "Judge, CCS", "quality__language__ccs", "quality__language__ccs__b10", B2_CK),
    ("2", "Judge, absolute language floor", "quality-rt__language__absolute", "quality-rt__language__absolute__b10", B6_CK),
]
LLAMA_CELLS = [(sel, fl) for sel in ("perplexity-low", "perplexity-high") for fl in ("proportional", "absolute")]
LLAMA_LABEL = {"perplexity-low": "PPL-low", "perplexity-high": "PPL-high"}
BENCH_LABEL = {"gsm8k": "GSM8K", "ifeval": "IFEval"}


# --------------------------------------------------------------------------- adapters
def find_llama(name, root=LLAMA_ROOT):
    """Directories named `name` with an adapter under the Llama cross-model root; a 'checkpoints' parent first."""
    hits = [h for h in glob.glob(f"{root}/**/{name}", recursive=True) if has_adapter(h)]
    return sorted(hits, key=lambda h: (os.path.basename(os.path.dirname(h)) != "checkpoints", h))


def llama_seeds(sel, fl, root=LLAMA_ROOT):
    """Every seed on disk for {sel}__ifeval__{fl}__s<k>."""
    pat = re.compile(rf"^{re.escape(sel)}__ifeval__{fl}__s(\d+)$")
    seeds = set()
    for h in glob.glob(f"{root}/**/{sel}__ifeval__{fl}__s*", recursive=True):
        m = pat.match(os.path.basename(h))
        if m and has_adapter(h):
            seeds.add(int(m.group(1)))
    return sorted(seeds) or SEEDS                 # nothing found -> the 3 expected seeds, reported MISSING


def plan(root=LLAMA_ROOT):
    """[dict(part, model, label, tag, seed, adapter, resolved, benches, n_hits)]."""
    out = []
    for part, lab, tpre, cpre, ck in GEMMA_CELLS:
        for s in SEEDS:
            d = f"{ck}/{cpre}__s{s}"
            ok = has_adapter(d)
            out.append(dict(part=part, model="Gemma-3-4B", label=lab, tag=f"{tpre}__s{s}", seed=s,
                            adapter=d if ok else "", resolved="expected path" if ok else "MISSING",
                            benches="gsm8k ifeval", n_hits=int(ok)))
    for sel, fl in LLAMA_CELLS:
        for s in llama_seeds(sel, fl, root):
            name = f"{sel}__ifeval__{fl}__s{s}"
            hits = find_llama(name, root)
            out.append(dict(part="3", model="Llama-3.1-8B", label=f"Llama {LLAMA_LABEL[sel]}, {fl} IF floor",
                            tag=f"llama__{name}", seed=s, adapter=hits[0] if hits else "",
                            resolved=("search" + (f" (first of {len(hits)})" if len(hits) > 1 else "")) if hits else "MISSING",
                            benches="ifeval", n_hits=len(hits)))
    return out


def margs(p):
    if p["model"] == "Gemma-3-4B":
        return B4.margs_for(p["adapter"])               # Gemma + add_bos_token=True,attn_implementation=eager
    return f"pretrained={LLAMA},dtype=bfloat16,peft={p['adapter']},tokenizer={p['adapter']}"


def build_jobs(adapters):
    jobs = {}
    grp = {"1": "1-gemma-ccs", "2": "2-gemma-abs-language", "3": "3-llama-ifeval"}
    for p in adapters:
        if not p["adapter"]:
            continue
        for b in p["benches"].split():
            jobs[f"{b}:{p['tag']}"] = dict(tag=p["tag"], bench=b, margs=margs(p), deps=[], group=grp[p["part"]])
    return jobs


# --------------------------------------------------------------------------- eval (one adapter x benchmark)
def items_path(tag, bench):
    return f"{OUT}/items/{tag}__{bench}.csv.gz"


def save_items(tag, bench, workdir):
    """Per-item correctness (small, committed); the large samples file (prompts + generations) is then removed."""
    os.makedirs(f"{OUT}/items", exist_ok=True)
    path = items_path(tag, bench)
    if os.path.exists(path):
        return
    it = B4.item_scores(workdir, bench)
    if not it:
        return
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", B4.BENCH[bench][4]])
        w.writerows(sorted(it.items()))
    for s in glob.glob(os.path.join(workdir, "**", f"samples_{B4.BENCH[bench][0]}_*.jsonl"), recursive=True):
        os.remove(s)


def read_items(tag, bench):
    path = items_path(tag, bench)
    if not os.path.exists(path):
        return {}
    with gzip.open(path, "rt") as f:
        r = csv.reader(f)
        next(r)
        return {int(a): float(b) for a, b in r}


def worker(job_id):
    import json
    j = json.load(open(f"{WORK}/jobs.json"))[job_id]
    task, nfs, genkw, *_ = B4.BENCH[j["bench"]]
    wd = f"{WORK}/full/{j['tag']}/{j['bench']}"
    B4.lm_eval(j["margs"], [task], wd, nfs, genkw, 0, True, 8, log_samples=True)
    save_items(j["tag"], j["bench"], wd)


# --------------------------------------------------------------------------- reports
def full_value(tag, bench):
    res, _ = B4._latest_results(f"{WORK}/full/{tag}/{bench}")
    r = res.get(B4.BENCH[bench][0], {})
    return r.get(B4.BENCH[bench][3]), r


def ref_200(adapters):
    """200-item values already reported for each adapter: {(tag, bench): (value, source)}."""
    import pandas as pd
    out = {}
    if os.path.exists(B2_PER_SEED):
        b2 = pd.read_csv(B2_PER_SEED)
        b2 = b2[(b2.selector == "Judge") & (b2.rule.astype(str).str.startswith("ccs"))]
        for _, r in b2.iterrows():
            b = {"GSM8K": "gsm8k", "IFEval": "ifeval"}.get(r.metric)
            if b:
                out[(f"quality__language__ccs__s{int(r.seed)}", b)] = (float(r.value), B2_PER_SEED)
    if ("quality__language__ccs__s0", "gsm8k") not in out and os.path.exists("audit/results/acl2027/B2/b2_results.csv"):
        res = pd.read_csv("audit/results/acl2027/B2/b2_results.csv")
        g = res[(res.metric == "gsm8k") & res.cell.astype(str).str.startswith("quality__language__ccs__b10")]
        for _, r in g.iterrows():
            out[(f"quality__language__ccs__s{int(r.seed)}", "gsm8k")] = (float(r.value), "B2/b2_results.csv")
    try:
        from audit.paper.tables import stagec_long
        L = stagec_long()
        m = L[(L.selector == "quality-rt") & (L.axis == "language") & (L.floor == "absolute") & ((L.budget - 0.1).abs() < 1e-9)]
        for _, r in m[m.metric.isin(["gsm8k", "ifeval"])].iterrows():
            out[(f"quality-rt__language__absolute__s{int(r.seed)}", r.metric)] = (float(r.value), "B6 skill eval (stagec_long)")
    except Exception as e:                                       # noqa: BLE001 -- reported as MISSING
        log(f"stagec_long unavailable: {type(e).__name__}: {e}")
    if os.path.exists(LLAMA_SKILL_200):
        d = pd.read_parquet(LLAMA_SKILL_200)
        for _, r in d[d.benchmark == "ifeval"].iterrows():
            out[(f"llama__{r.cell}", "ifeval")] = (float(r.value), LLAMA_SKILL_200)
    return out


def per_seed_rows(adapters):
    ref = ref_200(adapters)
    rows = []
    for p in adapters:
        r = dict(part=p["part"], model=p["model"], cell=p["label"], tag=p["tag"], seed=p["seed"], adapter=p["adapter"])
        for b in ("gsm8k", "ifeval"):
            if b not in p["benches"].split():
                continue
            v200, src = ref.get((p["tag"], b), (None, "MISSING"))
            vf, allm = full_value(p["tag"], b)
            it = read_items(p["tag"], b)
            first = B4._mean([v for d, v in it.items() if d < 200]) if it else None
            r.update({f"{b}_200": v200, f"{b}_200_source": src, f"{b}_full": vf, f"{b}_full_n_items": len(it) or None,
                      f"{b}_full_first200": first,
                      f"{b}_first200_minus_200": (first - v200) if (first is not None and v200 is not None) else None,
                      f"{b}_full_minus_200": (vf - v200) if (vf is not None and v200 is not None) else None})
            if b == "ifeval":
                for k in B4.IFEVAL_ALL[1:]:
                    r[f"ifeval_full_{k.split(',')[0]}"] = allm.get(k)
            else:
                r["gsm8k_full_flexible"] = allm.get("exact_match,flexible-extract")
        rows.append(r)
    return rows


def _vals(rows, cell, key):
    return [r[key] for r in rows if r["cell"] == cell and r.get(key) is not None]


def b4_judge_none():
    """Judge (random ties) without a floor, B4 full-set + 200-item per seed."""
    import pandas as pd
    if not os.path.exists(B4_PER_SEED):
        return []
    d = pd.read_csv(B4_PER_SEED)
    d = d[d.cell == "Judge, none"]
    return [dict(cell="Judge, none (B4)", seed=int(r.seed), gsm8k_200=r.gsm8k_200, gsm8k_full=r.gsm8k_full,
                 ifeval_200=r.ifeval_200, ifeval_full=r.ifeval_full) for _, r in d.iterrows()]


def base_ifeval():
    """Gemma base IFEval: {(setting, template): value} from B4 (no template = the paper's reference)."""
    import pandas as pd
    out = {}
    if os.path.exists(B4_PER_SEED):
        d = pd.read_csv(B4_PER_SEED)
        b = d[d.cell == "Base"]
        if len(b):
            out[("full", "no template")] = float(b.ifeval_full.iloc[0])
            out[("200", "no template")] = float(b.ifeval_200.iloc[0])
    if os.path.exists(B4_BASE_TMPL):
        t = pd.read_csv(B4_BASE_TMPL)
        for setting, met in (("full", "ifeval (full, 541)"), ("200", "ifeval (200 items)")):
            x = t[t.metric == met].base_with_template
            if len(x) and pd.notna(x.iloc[0]):
                out[(setting, "with template")] = float(x.iloc[0])
    return out


def welch(a, b):
    from scipy import stats
    if len(a) < 2 or len(b) < 2:
        return None
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def one_sample(a, mu):
    from scipy import stats
    if len(a) < 2 or mu is None:
        return None
    return float(stats.ttest_1samp(a, mu).pvalue)


def contrasts(rows):
    import numpy as np
    out = []

    def add(name, bench, setting, a_lab, a, b_lab, b, p, test):
        out.append(dict(contrast=name, benchmark=BENCH_LABEL[bench], items=setting, a=a_lab, a_mean_sd=B4._ms(a),
                        b=b_lab, b_mean_sd=B4._ms(b) if isinstance(b, list) else (f"{b:.3f} (single run)" if b is not None else "MISSING"),
                        a_minus_b=(np.mean(a) - (np.mean(b) if isinstance(b, list) else b))
                        if (a and b is not None and (not isinstance(b, list) or b)) else None, p=p, test=test))
    jn = b4_judge_none()
    for bench in ("gsm8k", "ifeval"):
        for setting, key in (("full", f"{bench}_full"), ("200", f"{bench}_200")):
            a = _vals(rows, "Judge, CCS", key)
            b = [r[key] for r in jn if r.get(key) is not None and r[key] == r[key]]
            add("CCS vs Judge none", bench, setting, "Judge, CCS", a, "Judge, none (B4)", b, welch(a, b), "Welch t over seeds")
    base = base_ifeval()
    for setting in ("full", "200"):
        a = _vals(rows, "Judge, absolute language floor", f"ifeval_{setting}")
        for tmpl in ("no template", "with template"):
            mu = base.get((setting, tmpl))
            add("absolute language floor vs base", "ifeval", setting, "Judge, absolute language floor", a,
                f"Gemma base ({tmpl})", mu, one_sample(a, mu), "one-sample t (base is one deterministic run)")
    for sel in ("perplexity-low", "perplexity-high"):
        L = LLAMA_LABEL[sel]
        for setting in ("full", "200"):
            a = _vals(rows, f"Llama {L}, absolute IF floor", f"ifeval_{setting}")
            b = _vals(rows, f"Llama {L}, proportional IF floor", f"ifeval_{setting}")
            add(f"Llama {L}: absolute vs proportional", "ifeval", setting, "absolute IF floor", a,
                "proportional IF floor", b, welch(a, b), "Welch t over seeds")
    return out


def summary_rows(rows):
    out = []
    for cell in dict.fromkeys(r["cell"] for r in rows):
        g = [r for r in rows if r["cell"] == cell]
        s = {"model": g[0]["model"], "cell": cell, "n seeds": len(g)}
        for b in ("gsm8k", "ifeval"):
            n = B4.N_FULL[b]
            if f"{b}_200_source" not in g[0]:                    # by design (Llama: IFEval only)
                for k in ("(200 items)", f"(full, {n})", "full − 200 (paired)", "first 200 of full run (reproduction check)"):
                    s[f"{BENCH_LABEL[b]} {k}"] = "not run"
                continue
            s[f"{BENCH_LABEL[b]} (200 items)"] = B4._ms([r[f"{b}_200"] for r in g])
            s[f"{BENCH_LABEL[b]} (full, {n})"] = B4._ms([r[f"{b}_full"] for r in g])
            s[f"{BENCH_LABEL[b]} full − 200 (paired)"] = B4._ms([r[f"{b}_full_minus_200"] for r in g])
            s[f"{BENCH_LABEL[b]} first 200 of full run (reproduction check)"] = B4._ms([r[f"{b}_full_first200"] for r in g])
        out.append(s)
    return out


def report(adapters):
    os.makedirs(OUT, exist_ok=True)
    rows = per_seed_rows(adapters)
    B4._write(f"{OUT}/b4b_per_seed.csv", rows)
    B4._write(f"{OUT}/b4b_cells.csv", summary_rows(rows))
    try:
        B4._write(f"{OUT}/b4b_contrasts.csv", contrasts(rows))
    except Exception as e:                                       # noqa: BLE001 -- one table failing must not block the others
        log(f"REPORT contrasts failed: {type(e).__name__}: {e}")
    log(f"wrote {OUT}/b4b_per_seed.csv, b4b_cells.csv, b4b_contrasts.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="1,2")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--report_only", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.environ.pop("USE_TORCH", None)
    adapters = plan()
    B4._write(f"{OUT}/adapters.csv", adapters)
    jobs = build_jobs(adapters)
    miss = [p for p in adapters if not p["adapter"]]
    print(f"B4b: {len(jobs)} jobs; adapters resolved {len(adapters) - len(miss)}/{len(adapters)}")
    for p in adapters:
        print(f"  {p['part']}  {p['tag']:55s} {p['resolved']:22s} {p['adapter']}")
    if miss:
        print("MISSING (skipped, reported as MISSING):", ", ".join(p["tag"] for p in miss))
    if a.dry_run:
        return
    if a.report_only:
        report(adapters)
        return
    from audit.experiments.gpu_queue import run_queue
    run_queue(jobs, [g.strip() for g in a.gpus.split(",") if g.strip()], "audit.experiments.run_b4b", WORK, OUT,
              on_group_done=lambda grp, ok, failed: report(adapters))
    report(adapters)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker(sys.argv[sys.argv.index("--worker") + 1])
    else:
        main()
