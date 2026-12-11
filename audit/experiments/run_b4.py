"""B4 [SERVER, eval only, no training]: full-set skill evals, the missing PPL-low|-|none skill cells,
and the base model under the chat template.

(a) Every cell of the paper's skill table (Stage C skill axis, 10%, seeds 0-2; Judge = random ties,
    B6 adapters; the file-order Judge sensitivity rows last): GSM8K on all 1,319 test problems and
    IFEval on all 541 prompts, existing adapters, same harness as the skill table (8-shot GSM8K strict
    match, max_gen_toks 512, chat template, add_bos_token, eager attention, batch 8) except --limit.
    Samples are logged, so the first 200 items of each full run reproduce the 200-item setting
    (a reproduction check) and per-item correctness is kept (items/*.csv.gz) for paired analysis.
(b) PPL-low|-|none@0.1 on the 37,090 pool, seeds 0-2 (the Part B adapters B3 used for this row's
    target ppl): GSM8K (200 items, 8-shot strict) + MBPP (200), via the skill table's own eval_cell.
(c) Gemma-3-4B base WITH the chat template (the -pt tokenizer has none, so the tokenizer -- and its
    template -- is taken from the full-data adapter, i.e. the template every SFT cell was evaluated
    with): GSM8K + IFEval (200-item and full), Belebele (7 target languages) and FLORES chrF++ (both
    directions, limit 200) -- each with the Stage C settings.

Queue (2 GPUs, priority order; commit after each group):
    1-ppl-low-none (b)  2-base-template (c)  3-full-headline  4-full-ppl-low  5-full-judge-file-order

    python -m audit.experiments.run_b4 --dry_run              # adapter resolution only
    python -m audit.experiments.run_b4 --gpus 0,1 --git_commit
    python -m audit.experiments.run_b4 --report_only          # rebuild the CSVs from what exists

Results -> audit/results/acl2027/B4/ (skills_fullset.csv, ppl_low_none_skills.csv, base_with_template.csv,
adapters.csv, per-seed long files, items/). Heavy files -> audit/results/stagec/b4/. Resumable.
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

from audit.experiments.run_b3 import GEMMA, SKILL_EXTRA, DECISIVE, has_adapter, log

WORK = "audit/results/stagec/b4"
OUT = "audit/results/acl2027/B4"
SEEDS = [0, 1, 2]
S = "audit/results/stagec"
MATRIX = f"{S}/phase2/matrix/checkpoints"
ARMC = f"{S}/phase2/necessity/armC_if_skill/checkpoints"
B6 = f"{S}/b6/checkpoints"
P1 = f"{S}/phase1/checkpoints"
PARTB = f"{S}/partb/checkpoints"
TEMPLATE_SRC = f"{P1}/full__s0"          # tokenizer + chat template for the base-with-template runs
FLORES = {"ceb": "ceb_Latn", "hau": "hau_Latn", "kir": "kir_Cyrl", "mlt": "mlt_Latn",
          "plt": "plt_Latn", "som": "som_Latn", "zul": "zul_Latn"}
# benchmark -> (task, num_fewshot, gen_kwargs, primary metric key, per-item sample key, sample filter)
BENCH = {"gsm8k": ("gsm8k", 8, "max_gen_toks=512", "exact_match,strict-match", "exact_match", "strict-match"),
         "ifeval": ("ifeval", None, "max_gen_toks=512", "prompt_level_strict_acc,none", "prompt_level_strict_acc", "none")}
IFEVAL_ALL = ["prompt_level_strict_acc,none", "inst_level_strict_acc,none", "prompt_level_loose_acc,none",
              "inst_level_loose_acc,none"]
N_FULL = {"gsm8k": 1319, "ifeval": 541}


# --------------------------------------------------------------------------- (a) skill-table cells
def table_rows():
    """[(group, tag, label, (selector, axis, floor, budget), seed, candidate adapter dirs)] -- the skill table's
    rows in its order; base has adapter None."""
    rows = [("3-full-headline", "base", "Base", ("base", "-", "base", 0.0), 0, None),
            ("3-full-headline", "full__s0", "Full data", ("full", "-", "full", 1.0), 0, [f"{P1}/full__s0"])]
    spec = [("3-full-headline", "random", "Random, proportional", ("random", "skill", "proportional"), MATRIX,
             "random__skill__proportional__b10")]
    for sel, lab, d, pref, grp in [("perplexity-high", "PPL-high", MATRIX, "perplexity-high", "3-full-headline"),
                                   ("quality-rt", "Judge", B6, "quality-rt", "3-full-headline"),
                                   ("semdedup", "SemDeDup", MATRIX, "semdedup", "3-full-headline"),
                                   ("perplexity-low", "PPL-low", ARMC, "perplexity-low", "4-full-ppl-low"),
                                   ("quality", "Judge, file order (released)", MATRIX, "quality", "5-full-judge-file-order")]:
        for fl in ("none", "proportional", "absolute"):
            if d == ARMC:
                name = f"{pref}__{fl}"                                       # arm C naming: {sel}__{floor}__s{seed}
            else:
                name = f"{pref}__none__b10" if fl == "none" else f"{pref}__skill__{fl}__b10"
            spec.append((grp, sel, f"{lab}, {fl}", (sel, "-" if fl == "none" else "skill", fl), d, name))
    for grp, sel, lab, (s, ax, fl), d, name in spec:
        for seed in SEEDS:
            cands = [f"{d}/{name}__s{seed}"]
            if sel == "perplexity-low" and fl == "none":
                cands.append(f"{PARTB}/perplexity-low__none__s{seed}")          # same selection (B3 1c check)
            rows.append((grp, f"{sel}__{ax}__{fl}__s{seed}", lab, (s, ax, fl, 0.1), seed, cands))
    return rows


def resolve(cands):
    """First candidate with an adapter; else a unique search hit for the basename under stagec/**/checkpoints."""
    if cands is None:
        return None, "base (no adapter)"
    for c in cands:
        if has_adapter(c):
            return c, "expected path" if c == cands[0] else "fallback path"
    hits = [h for h in glob.glob(f"{S}/**/checkpoints/{os.path.basename(cands[0])}", recursive=True) if has_adapter(h)]
    if len(hits) == 1:
        return hits[0], "search (unique basename)"
    return None, f"MISSING ({len(hits)} search hits)"


# --------------------------------------------------------------------------- lm-eval
def _latest_results(workdir):
    fs = sorted(glob.glob(os.path.join(workdir, "**", "results*.json"), recursive=True), key=os.path.getmtime)
    return (json.load(open(fs[-1], encoding="utf-8")).get("results", {}), fs[-1]) if fs else ({}, None)


def lm_eval(margs, tasks, workdir, nfs=None, genkw=None, limit=0, apply_ct=True, bs=8, include=None,
            log_samples=False, code=False):
    res, _ = _latest_results(workdir)
    if res:
        log(f"  present, skip: {workdir}")
        return res
    os.makedirs(workdir, exist_ok=True)
    cmd = [sys.executable, "-m", "lm_eval", "--model", "hf", "--model_args", margs, "--tasks", ",".join(tasks),
           "--batch_size", str(bs), "--output_path", workdir]
    if include:
        cmd += ["--include_path", include]
    if apply_ct:
        cmd.append("--apply_chat_template")
    if code:
        cmd.append("--confirm_run_unsafe_code")
    if nfs is not None:
        cmd += ["--num_fewshot", str(nfs)]
    if genkw:
        cmd += ["--gen_kwargs", genkw]
    if limit and limit > 0:
        cmd += ["--limit", str(limit)]
    if log_samples:
        cmd.append("--log_samples")
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    return _latest_results(workdir)[0]


def margs_for(adapter, tokenizer=None):
    m = f"pretrained={GEMMA},dtype=bfloat16,{SKILL_EXTRA}"
    if adapter:
        m += f",peft={adapter},tokenizer={adapter}"
    elif tokenizer:
        m += f",tokenizer={tokenizer}"
    return m


def item_scores(workdir, bench):
    """Per-item correctness from the logged samples: {doc_id: value}."""
    task, _, _, _, key, filt = BENCH[bench]
    fs = sorted(glob.glob(os.path.join(workdir, "**", f"samples_{task}_*.jsonl"), recursive=True), key=os.path.getmtime)
    out = {}
    if not fs:
        return out
    for line in open(fs[-1], encoding="utf-8"):
        r = json.loads(line)
        if r.get("filter", filt) != filt or key not in r:
            continue
        out[int(r["doc_id"])] = float(r[key])
    return out


def save_items(tag, bench, workdir):
    """Keep per-item correctness (small, committed) and drop the large samples file (prompts + generations)."""
    os.makedirs(f"{OUT}/items", exist_ok=True)
    path = f"{OUT}/items/{tag}__{bench}.csv.gz"
    if os.path.exists(path):
        return
    it = item_scores(workdir, bench)
    if not it:
        return
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", BENCH[bench][4]])
        w.writerows(sorted(it.items()))
    for s in glob.glob(os.path.join(workdir, "**", f"samples_{BENCH[bench][0]}_*.jsonl"), recursive=True):
        os.remove(s)


def read_items(tag, bench):
    path = f"{OUT}/items/{tag}__{bench}.csv.gz"
    if not os.path.exists(path):
        return {}
    with gzip.open(path, "rt") as f:
        r = csv.reader(f)
        next(r)
        return {int(a): float(b) for a, b in r}


# --------------------------------------------------------------------------- jobs
def do_full(j):
    """(a) + (c-full): GSM8K (1,319) and IFEval (541), samples logged."""
    for b in ("gsm8k", "ifeval"):
        task, nfs, genkw, *_ = BENCH[b]
        wd = f"{WORK}/full/{j['tag']}/{b}"
        lm_eval(margs_for(j["adapter"], j.get("tokenizer")), [task], wd, nfs, genkw, 0, j["apply_ct"], 8,
                log_samples=True)
        save_items(j["tag"], b, wd)


def do_ppl_low_none(j):
    """(b): the skill table's eval_cell, GSM8K + MBPP, limit 200."""
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    from audit.experiments.run_skill_cells_eval import eval_cell
    ns = SimpleNamespace(base_model=GEMMA, model_args_extra=SKILL_EXTRA, out_root=f"{WORK}/ppl_low_none",
                         benchmarks=["gsm8k", "mbpp"], limit=200, batch_size=8, loglik_batch_size=2)
    eval_cell(j["tag"], j["adapter"], ns)


def do_base_template(j):
    """(c): base + chat template -- GSM8K, IFEval (200), Belebele (targets), FLORES chrF++ (limit 200)."""
    m = margs_for(None, TEMPLATE_SRC)
    w = f"{WORK}/base_template"
    for b in ("gsm8k", "ifeval"):
        task, nfs, genkw, *_ = BENCH[b]
        lm_eval(m, [task], f"{w}/{b}_200", nfs, genkw, 200, True, 8)
    lm_eval(m, [f"belebele_{FLORES[l]}" for l in DECISIVE], f"{w}/belebele", bs=4, apply_ct=True)
    lm_eval(m, [f"flores_eng_{l}" for l in DECISIVE] + [f"flores_{l}_eng" for l in DECISIVE], f"{w}/flores",
            limit=200, bs=4, apply_ct=True, include="audit/configs/flores_tasks")


def build_jobs(dry=False):
    jobs, adapters = {}, []
    for seed in SEEDS:                                                           # (b)
        tag = f"perplexity-low__none__b10__s{seed}"
        ad, how = resolve([f"{PARTB}/perplexity-low__none__s{seed}", f"{ARMC}/perplexity-low__none__s{seed}"]
                          + ([f"{P1}/perplexity-low__none__s0"] if seed == 0 else []))
        adapters.append(dict(part="b", tag=tag, seed=seed, adapter=ad or "", resolved=how))
        if ad:
            jobs[f"b:{tag}"] = dict(kind="b", tag=tag, adapter=ad, deps=[], group="1-ppl-low-none")
    tmpl_ok = has_adapter(TEMPLATE_SRC) and os.path.exists(os.path.join(TEMPLATE_SRC, "tokenizer_config.json"))
    adapters.append(dict(part="c", tag="base-template", seed=0, adapter=f"tokenizer from {TEMPLATE_SRC}",
                         resolved="ok" if tmpl_ok else "MISSING tokenizer"))
    if tmpl_ok:
        jobs["c:base-template"] = dict(kind="c", tag="base-template", deps=[], group="2-base-template")
        jobs["full:base-template"] = dict(kind="full", tag="base-template", adapter=None, tokenizer=TEMPLATE_SRC,
                                          apply_ct=True, deps=[], group="2-base-template")
    for grp, tag, lab, key, seed, cands in table_rows():                        # (a)
        ad, how = resolve(cands)
        adapters.append(dict(part="a", tag=tag, label=lab, seed=seed, adapter=ad or "", resolved=how))
        if cands is None or ad:
            jobs[f"full:{tag}"] = dict(kind="full", tag=tag, adapter=ad, apply_ct=ad is not None, deps=[], group=grp)
    return jobs, adapters


def worker(job_id):
    j = json.load(open(f"{WORK}/jobs.json"))[job_id]
    {"full": do_full, "b": do_ppl_low_none, "c": do_base_template}[j["kind"]](j)


# --------------------------------------------------------------------------- reports
def _ms(x, dec=3):
    import numpy as np
    x = [v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not x:
        return "MISSING"
    if len(x) == 1:
        return f"{x[0]:.{dec}f} (n=1)"
    return f"{np.mean(x):.{dec}f} ± {np.std(x, ddof=1):.{dec}f} (n={len(x)})"


def _mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def full_value(tag, bench):
    res, src = _latest_results(f"{WORK}/full/{tag}/{bench}")
    r = res.get(BENCH[bench][0], {})
    return r.get(BENCH[bench][3]), r, src


def b_values():
    """(b) per seed: {seed: {gsm8k, mbpp}}."""
    out = {}
    for seed in SEEDS:
        p = f"{WORK}/ppl_low_none/metrics/perplexity-low__none__b10__s{seed}.json"
        if os.path.exists(p):
            R = json.load(open(p, encoding="utf-8"))
            out[seed] = dict(gsm8k=R.get("gsm8k", {}).get("exact_match,strict-match"),
                             mbpp=R.get("mbpp", {}).get("pass_at_1,none"))
    return out


def report_fullset(adapters):
    import pandas as pd
    from audit.paper.tables import stagec_long
    L = stagec_long()
    used = {a["tag"]: a for a in adapters if a["part"] == "a"}
    bv = b_values()
    per_seed, rows = [], []
    order = []
    for grp, tag, lab, key, seed, cands in table_rows():
        s, ax, fl, b = key
        m = L[(L.selector == s) & (L.axis == ax) & (L.floor == fl) & (abs(L.budget - b) < 1e-9) & (L.seed == seed)]
        r = dict(cell=lab, group=grp, tag=tag, seed=seed, adapter=used.get(tag, {}).get("adapter", ""))
        for bench in ("gsm8k", "ifeval"):
            v200 = m[m.metric == bench].value
            v200 = float(v200.iloc[0]) if len(v200) else None
            src200 = "skill table"
            if v200 is None and bench == "gsm8k" and s == "perplexity-low" and fl == "none" and seed in bv:
                v200, src200 = bv[seed]["gsm8k"], "B4 (b), Part B adapter"
            vf, allm, _ = full_value(tag, bench)
            it = read_items(tag, bench)
            first = _mean([v for d, v in it.items() if d < 200]) if it else None
            r.update({f"{bench}_200": v200, f"{bench}_200_source": src200 if v200 is not None else "MISSING",
                      f"{bench}_full": vf, f"{bench}_full_n_items": len(it) or None,
                      f"{bench}_full_first200": first, f"{bench}_full_minus_200": (vf - v200) if (vf is not None and v200 is not None) else None})
            if bench == "ifeval":
                for k in IFEVAL_ALL[1:]:
                    r[f"ifeval_full_{k.split(',')[0]}"] = allm.get(k)
            if bench == "gsm8k":
                r["gsm8k_full_flexible"] = allm.get("exact_match,flexible-extract")
        per_seed.append(r)
        if lab not in order:
            order.append(lab)
    ps = pd.DataFrame(per_seed)
    for c in ps.columns:
        if c.startswith(("gsm8k_", "ifeval_")) and not c.endswith("_source"):
            ps[c] = pd.to_numeric(ps[c], errors="coerce")
    _write(f"{OUT}/skills_fullset_per_seed.csv", per_seed)
    for lab in order:
        g = ps[ps.cell == lab]
        r = {"cell": lab}
        for bench, name in (("gsm8k", "GSM8K"), ("ifeval", "IFEval")):
            r[f"{name} (200 items)"] = _ms(g[f"{bench}_200"].tolist())
            r[f"{name} (full, {N_FULL[bench]})"] = _ms(g[f"{bench}_full"].tolist())
            r[f"{name} full − 200 (paired)"] = _ms(g[f"{bench}_full_minus_200"].tolist())
            r[f"{name} first 200 of full run (reproduction check)"] = _ms(g[f"{bench}_full_first200"].tolist())
        r["n seeds"] = int(g.seed.nunique())
        rows.append(r)
    _write(f"{OUT}/skills_fullset.csv", rows)
    # rank agreement of the table's cell means, 200 vs full
    from scipy import stats
    agree = []
    for bench in ("gsm8k", "ifeval"):
        mm = ps.groupby("cell")[[f"{bench}_200", f"{bench}_full"]].mean().dropna()
        if len(mm) > 2:
            rho, p = stats.spearmanr(mm[f"{bench}_200"], mm[f"{bench}_full"])
            agree.append(dict(benchmark=bench, n_cells=len(mm), spearman_rho=round(rho, 3), p=p,
                              mean_abs_diff=round((mm[f"{bench}_full"] - mm[f"{bench}_200"]).abs().mean(), 4)))
    _write(f"{OUT}/skills_fullset_rank_agreement.csv", agree or [dict(note="not enough cells yet")])
    return rows


def report_ppl_low_none(adapters):
    import pandas as pd
    used = {a["seed"]: a for a in adapters if a["part"] == "b"}
    bv = b_values()
    prev_g = "audit/results/acl2027/A2/files/audit/results/stagec/phase2/necessity_ppllow_gsm8k/skill_cells_results.parquet"
    prev_m = "audit/results/stagec/partb/eval_code/skill_cells_results.parquet"
    pg = pd.read_parquet(prev_g) if os.path.exists(prev_g) else None
    pm = pd.read_parquet(prev_m) if os.path.exists(prev_m) else None

    def prev(df, bench, seed):
        if df is None:
            return None
        x = df[(df.cell == f"perplexity-low__none__s{seed}") & (df.benchmark == bench)].value
        return float(x.iloc[0]) if len(x) else None
    rows = []
    for seed in SEEDS:
        v = bv.get(seed, {})
        rows.append(dict(cell="PPL-low, none (10%, 37,090 pool)", seed=seed, adapter=used.get(seed, {}).get("adapter", ""),
                         gsm8k_200_strict=v.get("gsm8k"), mbpp_200_pass1=v.get("mbpp"),
                         prev_gsm8k_200_armC_adapter_2026_08_24=prev(pg, "gsm8k", seed),
                         prev_mbpp_partb_eval_code=prev(pm, "mbpp", seed)))
    rows.append(dict(cell="PPL-low, none (10%, 37,090 pool)", seed="mean ± SD",
                     gsm8k_200_strict=_ms([r["gsm8k_200_strict"] for r in rows]),
                     mbpp_200_pass1=_ms([r["mbpp_200_pass1"] for r in rows]),
                     prev_gsm8k_200_armC_adapter_2026_08_24=_ms([r["prev_gsm8k_200_armC_adapter_2026_08_24"] for r in rows]),
                     prev_mbpp_partb_eval_code=_ms([r["prev_mbpp_partb_eval_code"] for r in rows])))
    _write(f"{OUT}/ppl_low_none_skills.csv", rows)
    return rows


def report_base_template():
    from audit.paper.tables import stagec_long
    L = stagec_long()
    base = L[L.selector == "base"]

    def bval(metric, group):
        x = base[(base.metric == metric) & (base.group == group)].value
        return float(x.iloc[0]) if len(x) else None
    w = f"{WORK}/base_template"
    rows = []
    add = lambda metric, group, no_t, with_t, note="": rows.append(dict(
        metric=metric, group=group, base_no_template=no_t, base_with_template=with_t,
        with_minus_without=(with_t - no_t) if (no_t is not None and with_t is not None) else None, note=note))
    for b in ("gsm8k", "ifeval"):
        r200 = _latest_results(f"{w}/{b}_200")[0].get(BENCH[b][0], {})
        add(f"{b} (200 items)", "skill", bval(b, "math" if b == "gsm8k" else "instruction_following"), r200.get(BENCH[b][3]),
            "no-template value = the skill table's Base row")
        vf_t = full_value("base-template", b)[0]
        vf_n = full_value("base", b)[0]
        add(f"{b} (full, {N_FULL[b]})", "skill", vf_n, vf_t, "both from B4 full-set runs")
    bel = _latest_results(f"{w}/belebele")[0]
    flo = _latest_results(f"{w}/flores")[0]
    vals = {"belebele": [], "chrf_eng_to_xx": [], "chrf_xx_to_eng": []}
    for l in DECISIVE:
        for metric, res, task, key in (("belebele", bel, f"belebele_{FLORES[l]}", "acc,none"),
                                       ("chrf_eng_to_xx", flo, f"flores_eng_{l}", "chrf,none"),
                                       ("chrf_xx_to_eng", flo, f"flores_{l}_eng", "chrf,none")):
            v = res.get(task, {}).get(key)
            vals[metric].append((bval(metric, l), v))
            add(metric, l, bval(metric, l), v)
    for metric, pairs in vals.items():
        n = [a for a, b in pairs if a is not None and b is not None]
        t = [b for a, b in pairs if a is not None and b is not None]
        add(metric, "target macro (7)", _mean(n) if len(n) == 7 else None, _mean(t) if len(t) == 7 else None,
            "macro over the 7 target languages; MISSING unless all 7 are present")
    _write(f"{OUT}/base_with_template.csv", rows)
    tok = json.load(open(os.path.join(TEMPLATE_SRC, "tokenizer_config.json"), encoding="utf-8")) \
        if os.path.exists(os.path.join(TEMPLATE_SRC, "tokenizer_config.json")) else {}
    jinja = os.path.join(TEMPLATE_SRC, "chat_template.jinja")      # newer transformers save the template here
    tmpl = tok.get("chat_template") or (open(jinja, encoding="utf-8").read() if os.path.exists(jinja) else None)
    json.dump(dict(template_source=TEMPLATE_SRC, has_chat_template=bool(tmpl),
                   chat_template_file="tokenizer_config.json" if tok.get("chat_template") else
                   ("chat_template.jinja" if tmpl else None), chat_template=tmpl,
                   model_args=margs_for(None, TEMPLATE_SRC), apply_chat_template=True),
              open(f"{OUT}/base_template_config.json", "w"), indent=1)
    return rows


def report(adapters):
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("ppl_low_none_skills", lambda: report_ppl_low_none(adapters)),
                     ("base_with_template", report_base_template), ("skills_fullset", lambda: report_fullset(adapters))):
        try:
            rows = fn()
            log(f"wrote {OUT}/{name}.csv ({len(rows)} rows)")
        except Exception as e:                                   # one table failing must not block the others
            log(f"REPORT {name} failed: {type(e).__name__}: {e}")


def git_commit(msg):
    for c in (["git", "add", "-f", OUT], ["git", "commit", "-m", msg]):
        for _ in range(12):                                      # B1 may be committing at the same moment
            r = subprocess.run(c, capture_output=True, text=True)
            if "index.lock" not in (r.stdout + r.stderr):
                break
            time.sleep(5)
        print(f"$ {' '.join(c)} -> {r.returncode} {(r.stdout + r.stderr).strip()[-200:]}", flush=True)


def _write(path, rows, keys=None):
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--report_only", action="store_true")
    ap.add_argument("--git_commit", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.environ.pop("USE_TORCH", None)
    jobs, adapters = build_jobs()
    _write(f"{OUT}/adapters.csv", adapters)
    miss = [x for x in adapters if not x["adapter"] and x["tag"] != "base" or "MISSING" in x["resolved"]]
    print(f"B4: {len(jobs)} jobs; adapters resolved {len(adapters) - len(miss)}/{len(adapters)}")
    for x in adapters:
        print(f"  {x['part']}  {x['tag']:45s} {x['resolved']:26s} {x['adapter']}")
    if miss:
        print("MISSING (these cells are skipped and reported as MISSING):", ", ".join(x["tag"] for x in miss))
    if a.dry_run:
        return
    if a.report_only:
        report(adapters)
        return
    from audit.experiments.gpu_queue import run_queue

    def done(group, ok, failed):
        report(adapters)
        if a.git_commit:
            git_commit(f"B4 results: {group} ({len(ok)}/{len(ok) + len(failed)} jobs ok)")
    run_queue(jobs, [g.strip() for g in a.gpus.split(",") if g.strip()], "audit.experiments.run_b4", WORK, OUT,
              on_group_done=done)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker(sys.argv[sys.argv.index("--worker") + 1])
    else:
        main()
