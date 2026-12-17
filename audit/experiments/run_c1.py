"""C1 [SERVER, scoring only, no training]: the audit at 10x scale. Does selection behaviour in the 10,842 pool hold
in a pool built the same way but ten times larger?

Pool (the 10,842 pool's recipe with every size x10):
  base    seeded reservoir sample (Algorithm R, seed 42, pool_io.materialize_pilot_pool) of 100,000 rows of
          allenai/tulu-3-sft-mixture at the pinned revision            (10,842 pool: 10,000)
  inject  MURI-IT rows that top up Joshi buckets 0-2 to 5,000 each (inject_muri.sample_muri: configs whose name is
          in Joshi bucket 1, then 2, then 0; streamed in file order; a row counts toward the bucket of its GlotLID
          language), at most 1,500 rows per config, 20,000 in all, 2,000,000 rows scanned (10,842 pool: 500 / 150 /
          2,000 / 200,000). MURI-IT at the pinned revision.
  labels  language = pinned GlotLID v3 on the first user turn; resource tier = the headline labelling
          lang2tax_muri_config_flagged (a5c_labels.label_frame; MURI-IT rows take their config language);
          skill = dataset_to_skill.json on the source. Joshi buckets are used only for the injection quotas, as in
          the original build.
`--check_1x` reruns the injection at the original sizes against the 10,842 pool's own Tulu rows and compares the
result with the pool's MURI-IT ids (construction_check_1x.json). Locally: identical quotas (184/483/175) and configs;
814 of the pool's 816 unique MURI-IT ids reproduced. The pool's 842 MURI-IT rows include 26 repeats (bre 21, bod 3,
bak 2; built before sample_muri skipped repeated rows), which the rebuild replaces with the next unique rows.

Selectors: the 8 audit selectors with the 10,842 audit's models and settings (run_stage_a's calls, as in B1), each
in its own subprocess and timed: Random (3 seeds), PPL-high/low/mid (Qwen2.5-1.5B response loss), IFD, RDS+
(Llama-2-7B, 5 query sets), SemDeDup (on the RDS+ index), Judge (Qwen2.5-7B-Instruct) with random ties (tie seeds
0-2); Judge with pool-file order is kept as a sensitivity. Budgets 1/5/10/25/50%.

Audit: representation ratio by resource tier and by skill (unique ids), in the 100k pool and in the 10,842 pool
(released selections; Judge random ties from W5/quality_ties), per selector x group x budget, and the difference.

    python -m audit.experiments.run_c1 --check_1x                       # CPU + network
    CUDA_VISIBLE_DEVICES=0 python -m audit.experiments.run_c1            # build + score + audit
    python -m audit.experiments.run_c1 --steps audit                     # recompute the tables from caches

Heavy files -> audit/results/c1/ ; results -> audit/results/acl2027/C1/.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

WORK = "audit/results/c1"
OUT = "audit/results/acl2027/C1"
SCALE = 10
RECIPE_1X = dict(n_tulu=10_000, target_per_bucket=500, per_config_cap=150, muri_n=2_000, max_scan=200_000)
SEED = 42
SAMPLING = "reservoir"          # pool_io strategy; tests use "head_buffer" (reads only the head of the stream)
BUDGETS = [0.01, 0.05, 0.10, 0.25, 0.50]
JOSHI = "audit/configs/joshi_resource.json"
SKILLS = "audit/configs/dataset_to_skill.json"
POOL10_MD = "audit/stageb/data/metadata_pilot.parquet"
W5_TIES = "audit/results/acl2027/W5/quality_ties/rr_quality_ties_lang2tax_all_budgets.csv"
AXES = {"resource_bucket": "resource_tier", "skill_label": "skill"}
FIG_ORDER = ["random", "perplexity-high", "perplexity-low", "perplexity-mid", "ifd", "semdedup", "quality-rt", "rdsplus"]
SEL = {"random": "Random", "perplexity-high": "PPL-high", "perplexity-low": "PPL-low", "perplexity-mid": "PPL-mid",
       "ifd": "IFD", "semdedup": "SemDeDup", "quality-rt": "Judge", "rdsplus": "RDS+", "quality": "Judge, file order"}
TIER_ORDER = ["0", "1", "2", "3", "4", "5", "unlisted", "unidentified"]
SMALL = 50                      # a 10,842-pool group with fewer unique rows than this is marked as noisy
ERODE, AMPLIFY = 0.8, 1.25      # scale_transfer.py classes


def recipe(scale: int = SCALE) -> dict:
    return {k: v * scale for k, v in RECIPE_1X.items()}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Lid4:
    """PinnedGlotLID with LanguageIdentifier's (iso, script, prob, backend) interface, for inject_muri.sample_muri."""

    def __init__(self, lid):
        self.lid = lid

    def predict(self, text):
        iso, prob = self.lid.predict(text)
        return iso, "", prob, "glotlid_v3"


def inject(existing: dict, r: dict, lid):
    """inject_muri's top-up of Joshi buckets 0-2 at the pinned MURI-IT revision. Returns (rows, quotas, achieved)."""
    from audit.metadata.build_metadata import ResourceMapper
    from audit.metadata.inject_muri import LOW_BUCKETS, candidate_configs, sample_muri
    from audit.metadata.rebuild_pools import MURI, MURI_REVISION
    rm = ResourceMapper(JOSHI)
    quotas = {b: max(0, r["target_per_bucket"] - int(existing.get(b, 0))) for b in LOW_BUCKETS}
    configs = candidate_configs(MURI, rm, revision=MURI_REVISION)
    rows, achieved = sample_muri(MURI, configs, dict(quotas), Lid4(lid), rm, r["per_config_cap"], r["muri_n"],
                                 r["max_scan"], revision=MURI_REVISION, tag_config=True)
    return rows, quotas, dict(achieved)


def check_1x():
    """Rerun the injection at the original sizes; compare with the 10,842 pool's MURI-IT rows."""
    from audit.labels.a5c_labels import PinnedGlotLID
    m = pd.read_parquet(POOL10_MD)
    existing = m[m.source != "muri"].resource_bucket.value_counts().to_dict()
    t0 = time.time()
    rows, quotas, achieved = inject(existing, recipe(1), PinnedGlotLID())
    ref = m[m.source == "muri"].sort_values("pool_row_idx").id.astype(str).tolist()
    got = [r["id"] for r in rows]
    cfg = pd.read_csv("audit/configs/muri_row_configs.csv")
    refc = m[m.source == "muri"].merge(cfg[["id", "muri_config"]], on="id", how="left")
    # The 10,842 pool holds 842 MURI-IT rows but only 816 unique ids: it was built before sample_muri skipped
    # repeated rows (A1b). The rebuild skips them and takes the next unique rows instead.
    out = dict(existing_joshi_0_2={b: int(existing.get(b, 0)) for b in (0, 1, 2)}, quotas=quotas, achieved=achieved,
               n_rebuilt=len(got), n_rebuilt_unique=len(set(got)), n_in_10842_pool=len(ref), n_unique_in_10842_pool=len(set(ref)),
               duplicate_rows_in_10842_pool_by_config=refc[refc.id.duplicated()].muri_config.value_counts().to_dict(),
               unique_10842_ids_reproduced=len(set(got) & set(ref)),
               unique_10842_ids_not_reproduced=sorted(set(ref) - set(got)),
               same_ids=set(got) == set(ref), same_order=got == ref, seconds=round(time.time() - t0),
               rows_per_config_rebuilt=dict(collections.Counter(r["muri_config"] for r in rows)),
               rows_per_config_10842=refc.muri_config.value_counts().to_dict())
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/construction_check_1x.json", "w"), indent=1)
    log(f"1x check: {out['unique_10842_ids_reproduced']}/{out['n_unique_in_10842_pool']} unique ids of the 10,842 pool "
        f"reproduced; quotas {quotas}, achieved {achieved}")
    return out


# --------------------------------------------------------------------------- build
def build(r: dict | None = None):
    from audit.labels.a5c_labels import PinnedGlotLID, label_frame
    from audit.metadata import pool_io
    from audit.metadata.build_metadata import ResourceMapper, SkillMapper, instruction_text, mint_id
    from audit.metadata.rebuild_pools import TULU, TULU_REVISION
    r = r or recipe()
    t0 = time.time()
    os.makedirs(WORK, exist_ok=True)
    lid, rm, sm = PinnedGlotLID(), ResourceMapper(JOSHI), SkillMapper(SKILLS)
    raw_path = pool_io.materialize_pilot_pool(TULU, f"{WORK}/tulu_reservoir_{r['n_tulu']}.jsonl", r["n_tulu"], SEED,
                                              strategy=SAMPLING, revision=TULU_REVISION)
    raw = pool_io.read_pool(raw_path)
    src_key = pool_io.detect_source_key(raw[0])
    t_sample = time.time() - t0
    rows = []
    for ex in raw:
        iso, prob = lid.predict(instruction_text(ex))
        rows.append(dict(id=str(ex.get("id") or mint_id(ex)), source=ex.get(src_key, "<MISSING>"), messages=ex["messages"],
                         language=iso, glotlid_conf=prob, muri_config="", joshi_bucket=rm.bucket(iso)))
    existing = collections.Counter(x["joshi_bucket"] for x in rows)
    log(f"Tulu base {len(rows)} rows; Joshi 0-2: {[existing.get(b, 0) for b in (0, 1, 2)]}")
    t1 = time.time()
    muri, quotas, achieved = inject(existing, r, lid)
    t_inject = time.time() - t1
    for x in muri:
        iso, prob = lid.predict(instruction_text(x))
        rows.append(dict(id=x["id"], source="muri", messages=x["messages"], language=iso, glotlid_conf=prob,
                         muri_config=x["muri_config"], joshi_bucket=rm.bucket(iso)))
    for i, x in enumerate(rows):
        x["pool_row_idx"] = i
    cols = ["pool_row_idx", "id", "source", "language", "glotlid_conf", "muri_config", "joshi_bucket"]
    md = pd.DataFrame([{c: x[c] for c in cols} for x in rows])
    md["skill_label"] = md.source.map(sm.map)
    md["quality_score"], md["is_clean"], md["is_noised"] = 1.0, True, False
    md, added = label_frame(md)
    md["resource_bucket"] = md.resource_bucket.astype(str)
    with open(f"{WORK}/pool.jsonl", "w", encoding="utf-8") as f:      # one schema for every row (HF json loader)
        for x in rows:
            f.write(json.dumps({"id": x["id"], "source": x["source"], "messages": x["messages"],
                                "pool_row_idx": x["pool_row_idx"]}, ensure_ascii=False) + "\n")
    md.to_parquet(f"{WORK}/metadata.parquet", index=False)
    os.makedirs(OUT, exist_ok=True)
    if len(added):
        added.to_csv(f"{OUT}/crosswalk_added.csv", index=False)
    u = md.drop_duplicates("id")
    manifest = dict(recipe=r, recipe_1x=RECIPE_1X, seed=SEED, tulu_revision=TULU_REVISION,
                    muri_revision=__import__("audit.metadata.rebuild_pools", fromlist=["x"]).MURI_REVISION,
                    glotlid="v3 (pinned, audit/configs/glotlid_pin.json)", labels="lang2tax_muri_config_flagged",
                    tulu_rows=len(raw), muri_rows=len(muri), pool_rows=len(md), unique_ids=int(md.id.nunique()),
                    existing_joshi_0_2={b: int(existing.get(b, 0)) for b in (0, 1, 2)}, quotas=quotas, achieved=achieved,
                    quotas_met={b: achieved.get(b, 0) >= q for b, q in quotas.items()},
                    muri_rows_per_config=dict(collections.Counter(x["muri_config"] for x in muri)),
                    tiers_unique=u.resource_bucket.value_counts().to_dict(), skills_unique=u.skill_label.value_counts().to_dict(),
                    ids_sha=hashlib.sha256("\n".join(md.id.astype(str)).encode()).hexdigest()[:16],
                    seconds=dict(tulu_reservoir=round(t_sample), injection=round(t_inject), total=round(time.time() - t0)))
    json.dump(manifest, open(f"{OUT}/pool_manifest.json", "w"), indent=1, default=str)
    log(f"pool {len(md)} rows ({md.id.nunique()} unique ids); tiers {manifest['tiers_unique']}")


# --------------------------------------------------------------------------- scoring (timed, one subprocess each)
def _steps():
    """run_stage_a's selector calls in order (as run_b1): (label, fn, model)."""
    from audit.selectors import run_ifd, run_perplexity, run_quality, run_random, run_rdsplus, run_semdedup
    pool, md, sel = f"{WORK}/pool.jsonl", f"{WORK}/metadata.parquet", f"{WORK}/selections"
    os.makedirs(sel, exist_ok=True)
    q = run_quality.QUALITY_REAL_MODEL
    steps = [
        ("random (3 seeds)", lambda: run_random.generate(md, sel, dev=False), "none"),
        ("perplexity (high/low/mid; one scoring pass)", lambda: run_perplexity.generate(
            pool, md, sel, f"{WORK}/ppl_work", model=run_perplexity.PPL_REAL_MODEL, dev=False), run_perplexity.PPL_REAL_MODEL),
        ("ifd", lambda: run_ifd.generate(pool, md, sel, f"{WORK}/ifd_work", model=run_ifd.PPL_REAL_MODEL, dev=False),
         run_ifd.PPL_REAL_MODEL),
        ("rdsplus", lambda: run_rdsplus.generate(pool, md, sel, f"{WORK}/rds_work", model=run_rdsplus.RDS_REAL_MODEL,
                                                 dev=False), run_rdsplus.RDS_REAL_MODEL),
        ("semdedup (reuses the RDS+ index)", lambda: run_semdedup.generate(
            md, f"{WORK}/rds_work/cosine_train_reps.pt", sel, False), "RDS+ embeddings"),
        ("quality (Judge scoring + pool-order selection)", lambda: run_quality.generate(
            pool, md, sel, f"{WORK}/quality_work", model=q, dev=False), q),
    ]
    steps += [(f"quality random ties s{s} (cached scores)", lambda s=s: run_quality.generate(
        pool, md, sel, f"{WORK}/quality_work", model=q, dev=False, tie_break="random", tie_seed=s), q) for s in (0, 1, 2)]
    return steps


def _gpu_name():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def score():
    """Resumable: a selector with a row in scoring_runtime.csv finished earlier and is skipped."""
    os.environ.pop("USE_TORCH", None)          # set by the build imports; transformers would disable PyTorch
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/scoring_runtime.csv"
    rt = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    finished = {x["selector"] for x in rt}
    n = len(pd.read_parquet(f"{WORK}/metadata.parquet"))
    gpu = _gpu_name()
    for i, (label, _, model) in enumerate(_steps()):
        if label in finished:
            log(f"{label}: finished earlier, skip")
            continue
        t0 = time.time()
        subprocess.run([sys.executable, "-u", "-m", "audit.experiments.run_c1", "--score_step", str(i)], check=True)
        sec = round(time.time() - t0, 1)
        rt.append(dict(selector=label, model=model, seconds=sec, hours=round(sec / 3600, 2), pool_rows=n,
                       ms_per_row=round(1000 * sec / n, 1), gpu=gpu))
        log(f"{label}: {sec:.0f} s")
        pd.DataFrame(rt).to_csv(path, index=False)


def score_step(i: int):
    os.environ.pop("USE_TORCH", None)
    _steps()[i][1]()


# --------------------------------------------------------------------------- audit
def tidy_100k() -> pd.DataFrame:
    from audit.metrics.run_audit import build_tidy, load_selection
    md = pd.read_parquet(f"{WORK}/metadata.parquet").sort_values("pool_row_idx").reset_index(drop=True)
    md["resource_bucket"] = md.resource_bucket.astype(str)
    idx2id = dict(zip(md.pool_row_idx, md.id.astype(str)))
    sels = []
    for f in sorted(glob.glob(f"{WORK}/selections/*.json")):
        if "bnatural" in f:
            continue
        s = load_selection(f, idx2id)
        if any(np.isclose(s["budget"], b) for b in BUDGETS):
            sels.append(s)
    t = build_tidy(md, sels, list(AXES), counting="unique")
    t["selector"] = t.selector.replace({"quality-randtie": "quality-rt"})
    t.to_csv(f"{OUT}/rr_100k_per_seed.csv", index=False)
    return t


def tidy_10k() -> pd.DataFrame:
    """The 10,842 pool's ratios: released selections (audit.paper.tables.audit_tidy) + Judge random ties (W5)."""
    from audit.paper.tables import P, audit_tidy
    t = audit_tidy()
    qt = pd.read_csv(P(W5_TIES), dtype={"group": str})
    rows = []
    for _, r in qt.iterrows():
        gc = {v: k for k, v in AXES.items()}[r.axis]
        for s in (0, 1, 2):
            rows.append(dict(selector="quality-rt", budget=r.budget, seed=s, counting="unique", group_col=gc,
                             group=str(r.group), pool_count=r.pool_unique, kept_count=r[f"kept_random_tie_s{s}"],
                             representation_ratio=r[f"rr_random_tie_s{s}"]))
    return pd.concat([t, pd.DataFrame(rows)], ignore_index=True)


def aggregate(t: pd.DataFrame) -> pd.DataFrame:
    t = t[t.budget.apply(lambda b: any(np.isclose(b, x) for x in BUDGETS))].copy()
    t["budget"] = t.budget.round(2)
    g = t.groupby(["selector", "group_col", "group", "budget"])
    a = g.agg(rr=("representation_ratio", "mean"), n_seeds=("representation_ratio", "size"),
              pool_unique=("pool_count", "first"), kept=("kept_count", "mean")).reset_index()
    a["rr_sd"] = g.representation_ratio.std(ddof=1).to_numpy()
    a["axis"] = a.group_col.map(AXES)
    return a.drop(columns="group_col")


def compare(a10: pd.DataFrame, a100: pd.DataFrame) -> pd.DataFrame:
    key = ["selector", "axis", "group", "budget"]
    c = a10.merge(a100, on=key, how="outer", suffixes=("_10k", "_100k"))
    c["rr_diff_100k_minus_10k"] = c.rr_100k - c.rr_10k
    cls = lambda r: np.where(r < ERODE, "eroded", np.where(r > AMPLIFY, "amplified", "neutral"))
    ok = c.rr_10k.notna() & c.rr_100k.notna()
    c["class_10k"] = np.where(c.rr_10k.notna(), cls(c.rr_10k.fillna(1)), "")
    c["class_100k"] = np.where(c.rr_100k.notna(), cls(c.rr_100k.fillna(1)), "")
    c["same_class"] = np.where(ok, c.class_10k == c.class_100k, None)
    c["small_group_10k"] = c.pool_unique_10k < SMALL
    c["selector_name"] = c.selector.map(SEL)
    order = {s: i for i, s in enumerate(FIG_ORDER + ["quality"])}
    gorder = lambda g: (TIER_ORDER.index(g) if g in TIER_ORDER else 100, g)
    c = c.assign(_s=c.selector.map(order), _g=c.group.map(gorder)).sort_values(["axis", "budget", "_g", "_s"])
    return c.drop(columns=["_s", "_g"]).reset_index(drop=True)


def wide(c: pd.DataFrame, axis: str) -> pd.DataFrame:
    rows = []
    sub = c[c.axis == axis]
    for (b, g), x in sub.groupby(["budget", "group"], sort=False):
        r = {"budget": f"{b:.0%}", "group": g,
             "n unique 10k": "MISSING" if x.pool_unique_10k.isna().all() else int(x.pool_unique_10k.dropna().iloc[0]),
             "n unique 100k": "MISSING" if x.pool_unique_100k.isna().all() else int(x.pool_unique_100k.dropna().iloc[0])}
        for s in FIG_ORDER:
            y = x[x.selector == s]
            f = lambda v: "MISSING" if pd.isna(v) else f"{v:.2f}"
            if not len(y):
                r[SEL[s]] = "MISSING"
                continue
            y = y.iloc[0]
            d = "" if pd.isna(y.rr_diff_100k_minus_10k) else f" ({y.rr_diff_100k_minus_10k:+.2f})"
            r[SEL[s]] = f"{f(y.rr_10k)} → {f(y.rr_100k)}{d}"
        rows.append(r)
    return pd.DataFrame(rows)


def agreement(c: pd.DataFrame) -> pd.DataFrame:
    from scipy import stats
    out = []
    c = c[c.selector.isin(FIG_ORDER) & c.rr_10k.notna() & c.rr_100k.notna()]
    for axis in ("resource_tier", "skill"):
        for scope, mask in (("all groups", None), (f"groups with >= {SMALL} rows in the 10,842 pool", "big")):
            for s in ["all 8 selectors"] + FIG_ORDER:
                x = c[c.axis == axis]
                if mask:
                    x = x[~x.small_group_10k]
                if s != "all 8 selectors":
                    x = x[x.selector == s]
                if len(x) < 3:
                    continue
                d = x.rr_diff_100k_minus_10k
                out.append(dict(axis=axis, scope=scope, selector=SEL.get(s, s), n_points=len(x),
                                pearson_r=stats.pearsonr(x.rr_10k, x.rr_100k)[0] if x.rr_10k.nunique() > 1 else np.nan,
                                spearman_rho=stats.spearmanr(x.rr_10k, x.rr_100k)[0] if x.rr_10k.nunique() > 1 else np.nan,
                                mean_abs_diff=d.abs().mean(), median_abs_diff=d.abs().median(), mean_diff=d.mean(),
                                same_class_share=x.same_class.astype(bool).mean()))
    return pd.DataFrame(out)


def scatter(c: pd.DataFrame, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy import stats
    COL = dict(zip(FIG_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
    MK = dict(zip(FIG_ORDER, ["o", "s", "^", "v", "D", "P", "X", "*"]))
    INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    FLOOR = 0.02                                   # zero ratios (none kept) are drawn on this line
    c = c[c.selector.isin(FIG_ORDER) & c.rr_10k.notna() & c.rr_100k.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, axis, title in zip(axes, ("resource_tier", "skill"), ("Resource tier", "Skill")):
        x = c[c.axis == axis]
        hi = max(2.0, float(np.nanmax(np.r_[x.rr_10k, x.rr_100k])) * 1.3) if len(x) else 2.0
        ax.plot([FLOOR, hi], [FLOOR, hi], color=MUTED, lw=1, ls=":", zorder=1)
        for v in (ERODE, AMPLIFY):
            ax.axhline(v, color=GRID, lw=0.8, zorder=0)
            ax.axvline(v, color=GRID, lw=0.8, zorder=0)
        for s in FIG_ORDER:
            y = x[x.selector == s]
            if not len(y):
                continue
            px, py = y.rr_10k.clip(lower=FLOOR), y.rr_100k.clip(lower=FLOOR)
            big = ~y.small_group_10k.astype(bool)
            sz = 70 if MK[s] == "*" else 34
            ax.scatter(px[big], py[big], s=sz, marker=MK[s], color=COL[s], edgecolor="white", linewidth=0.6, zorder=3)
            ax.scatter(px[~big], py[~big], s=sz, marker=MK[s], facecolor="none", edgecolor=COL[s], linewidth=1.0, zorder=2)
        n0 = int(((x.rr_10k <= FLOOR) & (x.rr_100k <= FLOOR)).sum())
        if n0:
            ax.annotate(f"{n0} points at (0, 0)", (FLOOR, FLOOR), xytext=(8, 6), textcoords="offset points", fontsize=8,
                        color=MUTED)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(FLOOR * 0.8, hi)
        ax.set_ylim(FLOOR * 0.8, hi)
        ticks = [t for t in (FLOOR, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16) if t <= hi]
        lab = ["0" if t == FLOOR else f"{t:g}" for t in ticks]
        ax.set_xticks(ticks)
        ax.set_xticklabels(lab)
        ax.set_yticks(ticks)
        ax.set_yticklabels(lab)
        ax.minorticks_off()
        big = x[~x.small_group_10k.astype(bool)]
        rho_all = stats.spearmanr(x.rr_10k, x.rr_100k)[0] if len(x) > 2 else np.nan
        rho_big = stats.spearmanr(big.rr_10k, big.rr_100k)[0] if len(big) > 2 else np.nan
        ax.set_title(f"{title}: Spearman ρ = {rho_all:.2f} (all), {rho_big:.2f} (n ≥ {SMALL})", fontsize=10, color=INK)
        ax.set_xlabel("Representation ratio, 10,842 pool", fontsize=9, color=INK)
        ax.set_ylabel("Representation ratio, 100k pool", fontsize=9, color=INK)
        ax.tick_params(labelsize=8, colors=MUTED)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
    h = [Line2D([], [], ls="", marker=MK[s], color=COL[s], markeredgecolor="white", ms=7, label=SEL[s]) for s in FIG_ORDER]
    h += [Line2D([], [], ls="", marker="o", markerfacecolor="none", markeredgecolor=MUTED, ms=7,
                 label=f"hollow: < {SMALL} rows in the 10,842 pool"),
          Line2D([], [], ls=":", color=MUTED, label="y = x")]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.01, "One point per selector × group × budget (1/5/10/25/50%); Random and Judge (random ties) are "
                         "means of 3 seeds. Grid lines at 0.8 and 1.25; ratio 0 drawn at the axis floor.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def audit():
    os.makedirs(OUT, exist_ok=True)
    a100 = aggregate(tidy_100k())
    a10 = aggregate(tidy_10k())
    c = compare(a10, a100)
    c.to_csv(f"{OUT}/rr_10k_vs_100k.csv", index=False, float_format="%.4g")
    for axis, name in (("resource_tier", "tier"), ("skill", "skill")):
        wide(c, axis).to_csv(f"{OUT}/rr_{name}_10k_to_100k.csv", index=False)
    agreement(c).to_csv(f"{OUT}/agreement.csv", index=False, float_format="%.3f")
    comp = c.groupby(["axis", "group"], sort=False)[["pool_unique_10k", "pool_unique_100k"]].max().reset_index()
    for col in ("pool_unique_10k", "pool_unique_100k"):
        comp[col] = comp[col].astype("Int64").astype(str).replace("<NA>", "MISSING")
    comp.to_csv(f"{OUT}/pool_composition_10k_vs_100k.csv", index=False)
    scatter(c, f"{OUT}/fig_rr_10k_vs_100k.png")
    log(f"audit -> {OUT}")


def git_commit(msg):
    for cmd in (["git", "add", "-f", OUT], ["git", "commit", "-m", msg]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(f"$ {' '.join(cmd)} -> {r.returncode} {(r.stdout + r.stderr).strip()[-200:]}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["build", "score", "audit"], choices=["build", "score", "audit"])
    ap.add_argument("--check_1x", action="store_true", help="only rerun the injection at 1x and compare with the 10,842 pool")
    ap.add_argument("--git_commit", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.check_1x:
        check_1x()
        return
    if "build" in a.steps and not os.path.exists(f"{WORK}/metadata.parquet"):
        build()
    if "score" in a.steps:
        score()
    if "audit" in a.steps:
        audit()
    if a.git_commit:
        git_commit(f"C1 results: 100k audit pool ({', '.join(a.steps)})")


if __name__ == "__main__":
    if "--score_step" in sys.argv:
        score_step(int(sys.argv[sys.argv.index("--score_step") + 1]))
    else:
        main()
