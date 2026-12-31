"""W11: total GPU-hours for fine-tuning, evaluation and selector scoring, logged vs estimated.

Starts from W7's tally (W7/gpu_hours_by_step.csv, Stage B through B6b, Dec 4) and adds every later step from its
committed timing files:
  - run_times.csv (one row per GPU job): B2, B2b, B4, B4b, B8, C2, C2b, C4
  - scoring_runtime*.csv: B1 (aya, muri), B9, C1 (+ scoring_runtime_reconstructed.csv for RDS+ and the judge)
  - selection-JSON meta (runtime_s): audit-pool and correction-pool scoring, which W7 did not count
Job kind comes from the job-name prefix (train:* -> training; every other prefix of a run_times job -> evaluation).
Failed jobs are counted (they used the GPU) and flagged. Nothing is estimated here: W7's estimates are carried over
as W7 made them, and work without a timing record is listed with gpu_hours empty and status MISSING.

    python -m audit.paper.compute_w11      ->  audit/results/acl2027/W11/compute_totals.csv (+ compute_by_step.csv)
"""
from __future__ import annotations

import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = "audit/results/acl2027"
OUT = f"{R}/W11"
RUN_TIMES = ["B2", "B2b", "B4", "B4b", "B8", "C2", "C2b", "C4"]
MODEL = {"B2": "Gemma-3-4B", "B2b": "Gemma-3-4B", "B4": "Gemma-3-4B", "B4b": "Gemma-3-4B", "B8": "Gemma-3-4B",
         "C2": "Llama-3.1-8B", "C2b": "Llama-3.1-8B", "C4": "Qwen3-8B-Base"}
KIND = {"train": "fine-tuning", "eval": "evaluation", "score": "selector scoring"}


def P(*a):
    return os.path.join(ROOT, *a)


def w7_rows():
    d = pd.read_csv(P(R, "W7/gpu_hours_by_step.csv"))
    d = d[d.kind != "score"]                                     # W7's scoring row was a MISSING placeholder
    return [dict(period="W7 tally (to Dec 4)", step=r.step, model=r.model,
                 kind="fine-tuning" if r.kind == "train" else "evaluation", jobs=int(r.n_jobs),
                 gpu_hours=float(r.gpu_hours), status=r.status, basis=f"W7/gpu_hours_by_step.csv: {r.basis}")
            for r in d.itertuples()]


def run_time_rows():
    rows = []
    for s in RUN_TIMES:
        d = pd.read_csv(P(R, s, "run_times.csv"))
        d["k"] = d.job.str.split(":").str[0].map(lambda x: "fine-tuning" if x == "train" else "evaluation")
        for k, g in d.groupby("k"):
            bad = g[g.status != "OK"]
            note = f"; includes {len(bad)} failed job(s), {bad.seconds.sum() / 3600:.2f} h" if len(bad) else ""
            rows.append(dict(period="since W7", step=s, model=MODEL[s], kind=k, jobs=len(g),
                             gpu_hours=g.seconds.sum() / 3600, status="logged", basis=f"{s}/run_times.csv{note}"))
    return rows


def meta_runtime(path_glob, selectors):
    """{selector: (runtime_s, vram_peak_mib, file)} from selection JSON meta (one scoring pass per selector)."""
    out = {}
    for f in sorted(glob.glob(P(path_glob))):
        o = json.load(open(f, encoding="utf-8"))
        m = o.get("meta") or {}
        if o.get("selector") in selectors and m.get("runtime_s") is not None and o["selector"] not in out:
            out[o["selector"]] = (float(m["runtime_s"]), m.get("vram_peak_mib"), os.path.relpath(f, ROOT).replace("\\", "/"))
    return out


def scoring_rows():
    rows = []
    add = lambda period, step, model, secs, status, basis, jobs=1: rows.append(
        dict(period=period, step=step, model=model, kind="selector scoring", jobs=jobs,
             gpu_hours=None if secs is None else secs / 3600, status=status, basis=basis))
    # audit pool (10,842): PPL scoring pass is shared by PPL-high/low/mid; the judge scores once
    a = meta_runtime("audit/stageb/data/sel/*.json", {"perplexity-high", "quality"})
    add("before W7 (not counted by W7)", "audit pool 10,842: response loss (PPL-high/low/mid)", "Qwen2.5-1.5B",
        a["perplexity-high"][0], "logged", f"selection meta runtime_s ({a['perplexity-high'][2]})")
    add("before W7 (not counted by W7)", "audit pool 10,842: judge", "Qwen2.5-7B-Instruct",
        a["quality"][0], "logged", f"selection meta runtime_s ({a['quality'][2]})")
    for nm, model, secs in (("IFD", "Qwen2.5-1.5B", 3232.0), ("RDS+ embeddings", "Llama-2-7B", 2164.0)):
        add("before W7 (not counted by W7)", f"audit pool 10,842: {nm}", model, secs, "reported, log not in repo",
            "value printed in main.tex Appendix E; no committed timing file found")
    # correction pool (37,090), Stage C phase 1 / phase 2 stage A selections (server copies in A2)
    c = meta_runtime(f"{R}/A2/files/audit/results/stagec/phase1/selections/*.json", {"perplexity-high"})
    q = meta_runtime(f"{R}/A2/files/audit/results/stagec/phase2/stage_a/selections/*.json", {"quality"})
    add("before W7 (not counted by W7)", "correction pool 37,090: response loss", "Qwen2.5-1.5B",
        c["perplexity-high"][0], "logged", f"selection meta runtime_s ({c['perplexity-high'][2]})")
    add("before W7 (not counted by W7)", "correction pool 37,090: judge", "Qwen2.5-7B-Instruct",
        q["quality"][0], "logged", f"selection meta runtime_s ({q['quality'][2]})")
    for nm in ("language pool 24,477: response loss and judge", "correction pool 37,090: IFD, RDS+, SemDeDup",
               "GlotLID language labelling (all pools)"):
        add("before W7 (not counted by W7)", nm, "", None, "MISSING", "no timing logged; not estimated", jobs=0)
    # B1 single-source pools, B9 identical content
    for pool in ("aya", "muri"):
        d = pd.read_csv(P(R, "B1", pool, "scoring_runtime.csv"))
        add("since W7", f"B1 single-source pool ({pool})", "Qwen2.5-1.5B / Qwen2.5-7B-Instruct / Llama-2-7B",
            d.seconds.sum(), "logged", f"B1/{pool}/scoring_runtime.csv (all selectors)", jobs=len(d))
    d = pd.read_csv(P(R, "B9", "scoring_runtime.csv"))
    add("since W7", "B9 identical FLORES content (6,000 examples)", "Qwen2.5-1.5B / Qwen2.5-7B-Instruct",
        d.seconds.sum(), "logged", "B9/scoring_runtime.csv", jobs=len(d))
    # C1 (108,616): logged rows, RDS+ and judge from the reconstruction
    d = pd.read_csv(P(R, "C1", "scoring_runtime.csv"))
    rec = pd.read_csv(P(R, "C1", "scoring_runtime_reconstructed.csv"))
    keep = d[~d.selector.str.startswith(("rdsplus", "quality"))]
    add("since W7", "C1 ten-times pool 108,616: PPL, IFD, SemDeDup, Random", "Qwen2.5-1.5B / RDS+ index",
        keep.seconds.sum(), "logged", "C1/scoring_runtime.csv (RDS+ and judge rows replaced by the reconstruction)",
        jobs=len(keep))
    for r in rec.itertuples():
        add("since W7", f"C1 ten-times pool 108,616: {r.selector}", r.model, r.seconds,
            "logged (reconstructed from log timestamps)", f"C1/scoring_runtime_reconstructed.csv: {r.kind}")
    return rows


def missing_rows():
    m = lambda step, model, kind, why: dict(period="since W7", step=step, model=model, kind=kind, jobs=0,
                                            gpu_hours=None, status="MISSING", basis=why)
    return [m("C4 gate (Belebele, 16 languages, base model)", "Qwen3-8B-Base", "evaluation",
              "ran before the job queue; not in C4/run_times.csv"),
            m("C4 chrF++ rerun with the 256-token cap", "Qwen3-8B-Base", "evaluation",
              "did not finish (server outage); no timing; the probe and the two 5-item diagnostics are not logged either")]


def main():
    os.chdir(ROOT)
    by = pd.DataFrame(w7_rows() + run_time_rows() + scoring_rows() + missing_rows())
    os.makedirs(P(OUT), exist_ok=True)
    by.to_csv(P(OUT, "compute_by_step.csv"), index=False, float_format="%.3f")
    t = by.dropna(subset=["gpu_hours"]).copy()
    t["logged"] = t.status.str.startswith("logged") | t.status.eq("reported, log not in repo")
    t["status2"] = t.status.map(lambda s: "estimated" if s == "estimated" else
                                ("reported, log not in repo" if s.startswith("reported") else "logged"))
    rows = []
    for k in ("fine-tuning", "evaluation", "selector scoring"):
        g = t[t.kind == k]
        for per in ("W7 tally (to Dec 4)", "before W7 (not counted by W7)", "since W7", "all"):
            h = g if per == "all" else g[g.period == per]
            if h.empty:
                continue
            rows.append(dict(kind=k, period=per,
                             logged=round(h[h.status2 == "logged"].gpu_hours.sum(), 2),
                             reported_not_in_repo=round(h[h.status2 == "reported, log not in repo"].gpu_hours.sum(), 2),
                             estimated=round(h[h.status2 == "estimated"].gpu_hours.sum(), 2),
                             total=round(h.gpu_hours.sum(), 2)))
    tot = pd.DataFrame(rows)
    allr = tot[tot.period == "all"]
    tot = pd.concat([tot, pd.DataFrame([dict(kind="all three", period="all",
                                             **{c: round(allr[c].sum(), 2) for c in
                                                ("logged", "reported_not_in_repo", "estimated", "total")})])])
    miss = by[by.status == "MISSING"]
    tot["missing_items"] = tot.apply(lambda r: "; ".join(miss[(miss.kind == r.kind) | (r.kind == "all three")].step)
                                     if r.period in ("all",) else "", axis=1)
    tot.to_csv(P(OUT, "compute_totals.csv"), index=False)
    print(tot.to_string(index=False))


if __name__ == "__main__":
    main()
