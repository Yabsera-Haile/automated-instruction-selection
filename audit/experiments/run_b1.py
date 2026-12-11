"""B1 [SERVER, scoring only, no training]: single-source audit pools, so language is not confounded with source.

  P-MURI  MURI-IT only. Every MURI-IT config (except `code`) is a language; its tier is the lang2tax class
          of the config language (the headline labelling, lang2tax_muri_config_flagged). Up to 500 rows per
          tier 0-5, spread as evenly as possible over that tier's languages (round-robin), drawn from a seeded
          shuffle of each config at the pinned MURI-IT revision.
  P-AYA   Tulu 3's Aya subset (`ai2-adapt-dev/tulu_v3.9_aya_100k`, pinned Tulu 3 revision) only. Language =
          pinned GlotLID v3, tier = headline labelling (lang2tax class + the flagged_to_unidentified rule);
          up to 500 rows per tier 0-5, round-robin over languages. Unlisted / unidentified rows are left out.

For each pool: the 8 selectors at 1/5/10/25/50% with the 10,842 audit's models and settings (run_stage_a's
selector calls), each timed; Judge also with random ties (tie seeds 0-2); Random with 3 seeds. Then the
representation ratio per tier (unique ids), bootstrap 95% intervals at 5% and 10% (A6 method: resample the
pool, re-apply each selector's rule; Random hypergeometric), and the budget-curve figure.

    CUDA_VISIBLE_DEVICES=2 python -m audit.experiments.run_b1                  # build + score + audit, both pools
    python -m audit.experiments.run_b1 --steps build --pools muri              # one step / one pool
    python -m audit.experiments.run_b1 --steps audit                           # recompute tables from caches

Heavy files (pools, score caches, selections) -> audit/results/b1/<pool>/; results -> audit/results/acl2027/B1/.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd

WORK = "audit/results/b1"
OUT = "audit/results/acl2027/B1"
TIERS = ["0", "1", "2", "3", "4", "5"]
PER_TIER = 500
SEED = 0
AYA = "ai2-adapt-dev/tulu_v3.9_aya_100k"
POOLS = ("muri", "aya")


# --------------------------------------------------------------------------- generic helpers (tested)
def reservoir(iterable, n: int, seed: int, keep=lambda ex: True) -> list:
    """Uniform sample of n items among those with keep(item), in one pass (Algorithm R)."""
    rng = random.Random(seed)
    out, seen = [], 0
    for ex in iterable:
        if not keep(ex):
            continue
        seen += 1
        if len(out) < n:
            out.append(ex)
        else:
            j = rng.randrange(seen)
            if j < n:
                out[j] = ex
    return out


def round_robin(by_group: dict, n: int, seed: int = SEED) -> list:
    """Up to n items spread as evenly as possible over groups (each group's list shuffled with `seed`)."""
    rng = random.Random(seed)
    queues = {g: rng.sample(v, len(v)) for g, v in sorted(by_group.items())}
    out = []
    while len(out) < n and any(queues.values()):
        for g in list(queues):
            if queues[g] and len(out) < n:
                out.append(queues[g].pop())
    return out


def build_pool(examples: list[dict], source: str, lid, skill_mapper=None):
    """Rows + metadata for a single-source pool, headline-labelled. `lid.predict(text) -> (iso, prob)`;
    MURI-IT examples may carry `muri_config` (then the tier follows the config language)."""
    from audit.labels.a5c_labels import label_frame
    from audit.metadata.build_metadata import instruction_text
    rows = []
    for i, ex in enumerate(examples):
        iso, prob = lid.predict(instruction_text(ex))
        rows.append({"messages": ex["messages"], "id": str(ex.get("id") or f"{source}:{i}"), "source": source,
                     "skill_label": skill_mapper.map(source) if skill_mapper else "multilingual",
                     "language": iso, "glotlid_conf": prob, "muri_config": ex.get("muri_config", ""),
                     "quality_score": 1.0, "is_clean": True, "is_noised": False, "pool_row_idx": i})
    md = pd.DataFrame([{k: v for k, v in r.items() if k != "messages"} for r in rows])
    md, added = label_frame(md)
    for r, t in zip(rows, md.resource_bucket):
        r["resource_bucket"] = t
    assert md.id.is_unique, "duplicate ids in a single-source pool"
    assert (md.pool_row_idx.to_numpy() == range(len(md))).all()
    return rows, md, added


# --------------------------------------------------------------------------- pool builders
def muri_candidates(per_config: dict, seed: int = SEED):
    """{tier: {config: [examples]}} from every MURI-IT config at the pinned revision. `per_config[tier]` rows
    are drawn per config (a seeded shuffle); a row already taken from an earlier config is skipped, because
    MURI-IT stores some rows under several configs."""
    from datasets import load_dataset
    from audit.labels.a5c_labels import extended_crosswalk
    from audit.metadata.rebuild_pools import MURI, MURI_REVISION, _muri_configs, _retry, mint_muri_id
    configs = [c for c in _retry(_muri_configs) if c != "code"]
    xw, _ = extended_crosswalk(configs)
    by_tier = collections.defaultdict(dict)
    skipped = {}
    taken = set()
    for cfg in configs:
        tier = xw[cfg]
        if tier not in TIERS:
            skipped[cfg] = tier
            continue
        ds = _retry(lambda: load_dataset(MURI, cfg, split="train", streaming=True, revision=MURI_REVISION))
        got, seen = [], set()
        for ex in ds.shuffle(seed=seed, buffer_size=2000):
            inp, out = (ex.get("input") or "").strip(), (ex.get("output") or "").strip()
            mid = mint_muri_id(inp, out)
            if not inp or not out or mid in seen or mid in taken:
                continue
            seen.add(mid)
            got.append({"id": mid, "muri_config": cfg, "messages": [{"role": "user", "content": inp},
                                                                     {"role": "assistant", "content": out}]})
            if len(got) >= per_config[tier]:
                break
        by_tier[tier][cfg] = got
        taken |= seen
        print(f"  MURI {cfg:5s} tier {tier}: {len(got)}")
    return by_tier, skipped


def build_muri(lid):
    from audit.labels.a5c_labels import extended_crosswalk
    from audit.metadata.rebuild_pools import _muri_configs, _retry
    configs = [c for c in _retry(_muri_configs) if c != "code"]
    xw, _ = extended_crosswalk(configs)
    n_cfg = collections.Counter(xw[c] for c in configs if xw[c] in TIERS)
    per_config = {t: max(3 * math.ceil(PER_TIER / n), 30) for t, n in n_cfg.items()}   # >= 3x each config's fair share
    by_tier, skipped = muri_candidates(per_config)
    examples = []
    for t in TIERS:
        examples += round_robin(by_tier.get(t, {}), PER_TIER)
    rows, md, added = build_pool(examples, "muri", lid)
    return rows, md, added, dict(skipped_configs_not_tier_0_5=skipped, configs_per_tier=dict(n_cfg))


def build_aya(lid):
    from datasets import load_dataset
    from audit.labels.a5c_labels import label_frame
    from audit.metadata.build_metadata import instruction_text
    from audit.metadata.rebuild_pools import TULU, TULU_REVISION
    ds = load_dataset(TULU, split="train", streaming=True, revision=TULU_REVISION)
    aya = [ex for ex in ds if ex.get("source") == AYA]
    lab = [lid.predict(instruction_text(ex)) for ex in aya]
    md = pd.DataFrame(dict(id=[str(ex["id"]) for ex in aya], source=AYA, language=[l for l, _ in lab],
                           glotlid_conf=[c for _, c in lab]))
    md, _ = label_frame(md)
    md = md.drop_duplicates("id")
    keep = {str(e["id"]): e for e in aya}
    examples = []
    for t in TIERS:
        sub = md[md.resource_bucket == t]
        by_lang = {l: [keep[i] for i in g.id] for l, g in sub.groupby("language")}
        examples += round_robin(by_lang, PER_TIER)
    from audit.metadata.build_metadata import SkillMapper
    rows, md2, added = build_pool(examples, AYA, lid, SkillMapper("audit/configs/dataset_to_skill.json"))
    full = md.resource_bucket.value_counts().to_dict()
    return rows, md2, added, dict(aya_rows_streamed=len(aya), aya_rows_by_tier_before_sampling=full)


def write_pool(name, rows, md, notes):
    wd, od = f"{WORK}/{name}", f"{OUT}/{name}"
    os.makedirs(wd, exist_ok=True)
    os.makedirs(od, exist_ok=True)
    with open(f"{wd}/pool.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md.to_parquet(f"{wd}/metadata.parquet", index=False)
    comp = md.groupby("resource_bucket").agg(rows=("id", "size"), languages=("language" if name == "aya" else "muri_config", "nunique")).reset_index()
    comp.to_csv(f"{od}/pool_composition.csv", index=False)
    lang_col = "language" if name == "aya" else "muri_config"
    md.groupby(["resource_bucket", lang_col]).size().rename("rows").reset_index().to_csv(f"{od}/pool_languages.csv", index=False)
    json.dump(notes, open(f"{od}/pool_notes.json", "w"), indent=2, default=str)
    print(f"[{name}] {len(md)} rows -> {wd}; by tier: {md.resource_bucket.value_counts().sort_index().to_dict()}")


# --------------------------------------------------------------------------- scoring (timed)
def _steps(name: str):
    """run_stage_a's selector calls in order: (label, fn, model). Judge also with random ties (seeds 0-2)."""
    from audit.selectors import run_ifd, run_perplexity, run_quality, run_random, run_rdsplus, run_semdedup
    wd = f"{WORK}/{name}"
    pool, md, sel = f"{wd}/pool.jsonl", f"{wd}/metadata.parquet", f"{wd}/selections"
    os.makedirs(sel, exist_ok=True)
    q = run_quality.QUALITY_REAL_MODEL
    steps = [
        ("random (3 seeds)", lambda: run_random.generate(md, sel, dev=False), "none"),
        ("perplexity (high/low/mid; one scoring pass)", lambda: run_perplexity.generate(
            pool, md, sel, f"{wd}/ppl_work", model=run_perplexity.PPL_REAL_MODEL, dev=False), run_perplexity.PPL_REAL_MODEL),
        ("ifd", lambda: run_ifd.generate(pool, md, sel, f"{wd}/ifd_work", model=run_ifd.PPL_REAL_MODEL, dev=False),
         run_ifd.PPL_REAL_MODEL),
        ("rdsplus", lambda: run_rdsplus.generate(pool, md, sel, f"{wd}/rds_work", model=run_rdsplus.RDS_REAL_MODEL,
                                                 dev=False), run_rdsplus.RDS_REAL_MODEL),
        ("semdedup (reuses the RDS+ index)", lambda: run_semdedup.generate(
            md, f"{wd}/rds_work/cosine_train_reps.pt", sel, False), "RDS+ embeddings"),
        ("quality (Judge scoring + pool-order selection)", lambda: run_quality.generate(
            pool, md, sel, f"{wd}/quality_work", model=q, dev=False), q),
    ]
    steps += [(f"quality random ties s{s} (cached scores)", lambda s=s: run_quality.generate(
        pool, md, sel, f"{wd}/quality_work", model=q, dev=False, tie_break="random", tie_seed=s), q) for s in (0, 1, 2)]
    return steps


def _gpu_name() -> str | None:
    """GPU model via nvidia-smi, so the parent never opens a CUDA context."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def score(name: str):
    """Each selector runs in its OWN subprocess (`--score_step`), timed by the parent. IFD and the Judge load their
    model in-process; run inside one long-lived parent, that memory stayed reserved and the next scorer (RDS+,
    Llama-2-7B) ran out of GPU memory. A subprocess returns all GPU memory when it exits.
    Resumable: a selector with a row in scoring_runtime.csv finished earlier and is skipped (its timing kept)."""
    # The pool builder imports audit.metadata.build_metadata, which sets USE_TORCH=0 (a local-CPU workaround).
    # Subprocesses inherit it and transformers then disables PyTorch, so clear it before any scorer runs.
    os.environ.pop("USE_TORCH", None)
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    path = f"{OUT}/{name}/scoring_runtime.csv"
    rt = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    finished = {r["selector"] for r in rt}
    gpu = _gpu_name()
    for i, (label, _, model) in enumerate(_steps(name)):
        if label in finished:
            print(f"[{name}] {label}: finished earlier, skip (kept its timing)", flush=True)
            continue
        t0 = time.time()
        subprocess.run([sys.executable, "-u", "-m", "audit.experiments.run_b1", "--score_step", name, str(i)], check=True)
        rt.append(dict(pool=name, selector=label, model=model, seconds=round(time.time() - t0, 1), gpu=gpu))
        print(f"[{name}] {label}: {rt[-1]['seconds']:.0f} s", flush=True)
        pd.DataFrame(rt).to_csv(path, index=False)


def score_step(name: str, i: int):
    os.environ.pop("USE_TORCH", None)
    _steps(name)[i][1]()


def scores_table(name: str) -> pd.DataFrame:
    """pool_row_idx, id + every selector's per-row score from the caches (the A2 scores_N10842 layout)."""
    import glob
    import re
    from audit.integrity.server_collect import flat_scores, load_pickle_scores, max_over_queries
    wd = f"{WORK}/{name}"
    md = pd.read_parquet(f"{wd}/metadata.parquet")[["pool_row_idx", "id"]]
    t = md.copy()
    for col, path in [("judge_score", f"{wd}/quality_work/quality_scores.pkl"), ("ppl_nll", f"{wd}/ppl_work/nlls.pkl"),
                      ("ifd_score", f"{wd}/ifd_work/ifd_scores.pkl")]:
        if os.path.exists(path):
            per = flat_scores(load_pickle_scores(path))
            t[col] = md.pool_row_idx.map({int(k): v for k, v in per.items()})
    for f in sorted(glob.glob(f"{wd}/rds_work/*_cossim.pkl")):
        task = re.sub(r"_cossim.*$", "", os.path.basename(f))
        per = max_over_queries(load_pickle_scores(f)) or flat_scores(load_pickle_scores(f))
        t[f"rds_max_{task}"] = md.pool_row_idx.map({int(k): v for k, v in per.items()})
    t.to_csv(f"{OUT}/{name}/scores.csv", index=False)
    return t


# --------------------------------------------------------------------------- audit
def audit(name: str, n_boot: int = 1000):
    import glob
    from audit.metrics import bootstrap_rr as BR
    from audit.metrics.export_paper_tables import rr_table
    from audit.metrics.run_audit import build_tidy, load_selection
    wd, od = f"{WORK}/{name}", f"{OUT}/{name}"
    md = pd.read_parquet(f"{wd}/metadata.parquet").sort_values("pool_row_idx").reset_index(drop=True)
    sels = [load_selection(f, dict(zip(md.pool_row_idx, md.id))) for f in sorted(glob.glob(f"{wd}/selections/*.json"))]
    tidy = build_tidy(md, sels, ["resource_bucket"], counting="unique")
    rr = rr_table(tidy)
    rr["selector"] = rr.selector.replace({"quality-randtie": "Judge (random ties)", "quality": "Judge, file order"})
    rr.to_csv(f"{od}/rr_by_tier_all_budgets.csv", index=False)
    # bootstrap at 5% and 10% (A6): re-apply each rule on resampled pools; Random hypergeometric
    sc = scores_table(name)
    u = md.merge(sc, on=["pool_row_idx", "id"]).drop_duplicates("id").reset_index(drop=True)
    S = {c: u[c].to_numpy(float) for c in u.columns if c in ("judge_score", "ppl_nll", "ifd_score") or c.startswith("rds_max_")}
    have = {s for s, cols in BR.SCORE_COLS.items() if all(c in S for c in cols)}
    det = [s for s in BR.DETERMINISTIC if s in have] + (["quality (random ties)"] if "quality" in have else [])
    # check each rule reproduces this pool's own 5% selection
    check = []
    for s in [x for x in BR.DETERMINISTIC if x in have]:
        k = round(0.05 * len(u))
        mine = set(u.id.to_numpy()[BR.select(s, S, k)])
        f = f"{wd}/selections/{s}__b0.05__s0.json"
        if os.path.exists(f):
            ref = set(map(str, json.load(open(f))["selected_ids"]))
            check.append(dict(selector=s, rule_reproduces_selection=(mine == ref), overlap=len(mine & ref) / max(1, len(ref))))
    pd.DataFrame(check).to_csv(f"{od}/bootstrap_rule_check.csv", index=False)
    u = u.assign(skill_label=u.skill_label.fillna("multilingual"))
    boot = pd.concat([BR.bootstrap(u, S, det, n_boot, 0), BR.random_hypergeom(u)], ignore_index=True)
    boot = boot[boot.axis == "resource_tier"]
    boot.to_csv(f"{od}/rr_bootstrap_ci.csv", index=False, float_format="%.6g")
    # 5% table: point (selection files; Random and Judge random ties = mean of 3 seeds) + interval
    r5 = rr[np.isclose(rr.budget, 0.05) & (rr.axis == "resource_tier")]
    bmap = {"Judge (random ties)": "quality (random ties)", "Judge, file order": "quality"}
    t = []
    for g in sorted(r5.group.astype(str).unique()):
        row = {"tier": g, "pool_unique": int((u.resource_bucket == g).sum())}
        for s in sorted(r5.selector.unique()):
            x = r5[(r5.selector == s) & (r5.group.astype(str) == g)]
            b = boot[(boot.selector == bmap.get(s, s)) & (boot.group.astype(str) == g) & np.isclose(boot.budget, 0.05)]
            ci = f" [{b.rr_p025.iloc[0]:.2f}, {b.rr_p975.iloc[0]:.2f}]" if len(b) else ""
            row[s] = f"{x.representation_ratio.iloc[0]:.2f}{ci}" if len(x) else ""
        t.append(row)
    pd.DataFrame(t).to_csv(f"{od}/rr5_with_intervals.csv", index=False)
    plot(tidy, f"{od}/fig_budget_curve_resource_tier.png", name)
    print(f"[{name}] audit -> {od}")


def plot(tidy, path, name):
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from audit.paper.tables import FIG_ORDER, SEL, tier_name
    agg = tidy.groupby(["selector", "group", "budget"]).agg(rr=("representation_ratio", "mean"),
                                                            n=("pool_count", "first")).reset_index()
    agg["selector"] = agg.selector.replace({"quality-randtie": "quality-rt"})
    agg = agg[agg.selector != "quality"]
    groups = [g for g in TIERS if g in set(agg.group.astype(str))]
    COL = dict(zip(FIG_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
    MK = dict(zip(FIG_ORDER, ["o", "s", "^", "v", "D", "P", "X", "*"]))
    LS = dict(zip(FIG_ORDER, ["-", "--", "-", "--", "-", "--", "-", "--"]))
    nc = 3
    nr = math.ceil(len(groups) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.6 * nr), squeeze=False, sharex=True)
    for i, g in enumerate(groups):
        ax = axes[i // nc][i % nc]
        gg = agg[agg.group.astype(str) == g]
        for s in FIG_ORDER:
            d = gg[gg.selector == s].sort_values("budget")
            if len(d):
                ax.plot(d.budget * 100, d.rr, color=COL[s], ls=LS[s], marker=MK[s], ms=5, lw=1.6, markeredgecolor="white",
                        markeredgewidth=0.8, label=SEL[s] + (" (mean of 3 seeds)" if s == "random" else
                                                             " (mean of 3 tie orders)" if s == "quality-rt" else ""))
        ax.axhline(1.0, color="#6b6b6b", lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50])
        ax.set_xticklabels(["1", "5", "10", "25", "50"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"{tier_name(g)} (n={int(gg.n.iloc[0]):,})", fontsize=9)
        ax.tick_params(labelsize=8, labelbottom=True)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for j in range(len(groups), nr * nc):
        axes[j // nc][j % nc].axis("off")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def git_commit(msg):
    for c in (["git", "add", "-f", OUT], ["git", "commit", "-m", msg]):
        r = subprocess.run(c, capture_output=True, text=True)
        print(f"$ {' '.join(c)} -> {r.returncode} {(r.stdout + r.stderr).strip()[-200:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", nargs="+", default=list(POOLS), choices=list(POOLS))
    ap.add_argument("--steps", nargs="+", default=["build", "score", "audit"], choices=["build", "score", "audit"])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--git_commit", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in a.pools:
        if "build" in a.steps and not os.path.exists(f"{WORK}/{name}/metadata.parquet"):
            from audit.labels.a5c_labels import PinnedGlotLID
            lid = PinnedGlotLID()
            rows, md, added, notes = (build_muri if name == "muri" else build_aya)(lid)
            if len(added):
                os.makedirs(f"{OUT}/{name}", exist_ok=True)
                added.to_csv(f"{OUT}/{name}/crosswalk_added.csv", index=False)
            write_pool(name, rows, md, notes)
        if "score" in a.steps:
            score(name)
        if "audit" in a.steps:
            audit(name, a.n_boot)
        if a.git_commit:
            git_commit(f"B1 results: {name} pool ({', '.join(a.steps)})")


if __name__ == "__main__":
    if "--score_step" in sys.argv:
        k = sys.argv.index("--score_step")
        score_step(sys.argv[k + 1], int(sys.argv[k + 2]))
    else:
        main()
