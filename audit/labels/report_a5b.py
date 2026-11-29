"""A5b: relabelled tiers for the paper, from the EXISTING selections (no reselection).

    python -m audit.labels.report_a5b --out_dir audit/results/acl2027/A5b

Pools: 10,842 audit pool (metadata in git), 24,477 Round-4 pool (metadata in git; pool text local),
37,090 Stage C pool (metadata + text local, verified against the server in A2). GlotLID
confidences for the two larger pools are computed with the June snapshot, which reproduces the
10,842 metadata exactly.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from audit.labels.relabel import (FLAGS, HEADLINE, LABELINGS, ROOT, glotlid_june, glotlid_predict,
                                  relabel)
from audit.metadata.build_metadata import instruction_text
from audit.metrics import audit_metrics as M
from audit.metrics.export_paper_tables import rr_table
from audit.metrics.judge_by_source import welch_and_bootstrap
from audit.metrics.run_audit import build_tidy, load_selection

P = lambda p: os.path.join(ROOT, p)
R4 = "audit/results/stageb/gemma-3-4b-pt/round4"
POOLS = {
    "10842": dict(md="audit/stageb/data/metadata_pilot.parquet", text="audit/stageb/data/pilot_pool.jsonl"),
    "24477": dict(md=f"{R4}/pools/concentrated_metadata.parquet", text=f"{R4}/pools/concentrated_pool.jsonl"),
    "37090": dict(md="audit/results/stagec/phase1/pools/stagec_metadata.parquet",
                  text="audit/results/stagec/phase1/pools/stagec_pool.jsonl"),
}
TARGET = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]
AYA = "ai2-adapt-dev/tulu_v3.9_aya_100k"
SELECTORS = ["ifd", "perplexity-high", "perplexity-low", "perplexity-mid", "quality", "random", "rdsplus", "semdedup"]
TIERS = ["0", "1", "2", "3", "4", "5", "unidentified"]


# --------------------------------------------------------------------------- loading
def load_pool(name: str, model=None, cache: str | None = None) -> pd.DataFrame:
    """Pool metadata + GlotLID (June = v3) label/confidence recomputed from the text, row-aligned.
    `cache`: parquet (pool_row_idx, id, glotlid_label, glotlid_conf) read if present, else written."""
    spec = POOLS[name]
    md = pd.read_parquet(P(spec["md"])).sort_values("pool_row_idx").reset_index(drop=True)
    if name == "10842":
        md["glotlid_label"], md["glotlid_conf"] = md.language, md.language_prob
        return md
    if cache and os.path.exists(cache):
        c = pd.read_parquet(cache)
        assert (c.pool_row_idx.to_numpy() == md.pool_row_idx.to_numpy()).all() and (c.id.astype(str).to_numpy() == md.id.astype(str).to_numpy()).all()
        md["glotlid_label"], md["glotlid_conf"] = c.glotlid_label.to_numpy(), c.glotlid_conf.to_numpy()
        return md
    model = model or glotlid_june()
    lab, conf = [], []
    with open(P(spec["text"]), encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            assert int(r["pool_row_idx"]) == i and str(r["id"]) == str(md.id[i]), (name, i)
            l, c = glotlid_predict(model, instruction_text(r))
            lab.append(l)
            conf.append(c)
    md["glotlid_label"], md["glotlid_conf"] = lab, conf
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        md[["pool_row_idx", "id", "glotlid_label", "glotlid_conf"]].to_parquet(cache, index=False)
    return md


# --------------------------------------------------------------------------- (b) provenance
def label_provenance(pools: dict) -> pd.DataFrame:
    yields = json.load(open(P("audit/configs/round4_decisive.json"), encoding="utf-8"))["muri_coverage"]
    rows = []
    for name, md in pools.items():
        u = md.drop_duplicates("id")
        for fam, mask in [("MURI-IT", u.source == "muri"), ("Aya", u.source == AYA)]:
            g = u[mask]
            low = g[g.resource_bucket.isin([0, 1, 2])]
            if name == "10842":
                src = "GlotLID (June snapshot) on the first user turn; dataset language field not stored"
                agree, n_cmp, note = "", 0, ("MISSING: MURI-IT config not stored in this pool (inject_muri.py); "
                                             "needs MURI-IT re-download to compare" if fam == "MURI-IT" else
                                             "MISSING: Tulu-3 Aya rows carry no Aya language field")
            elif fam == "MURI-IT":
                src = "MURI-IT config language (dataset field), kept only where GlotLID agreed at build time"
                n_cmp = len(g)
                agree = float((g.glotlid_label == g.language).mean())
                note = ("disagreement = rows whose June-GlotLID label differs from the dataset field. Build-time "
                        "GlotLID yield (share of config rows GlotLID assigned to the config): "
                        + ", ".join(f"{k} {v['yield']:.0%}" for k, v in yields.items() if k in TARGET))
            else:
                src = "GlotLID at build time (same pipeline as 10,842); dataset language field not stored"
                n_cmp, agree = len(g), float((g.glotlid_label == g.language).mean())
                note = "agreement here = recomputed June GlotLID vs stored label (consistency check, not vs Aya's field)"
            rows.append(dict(pool=name, family=fam, label_source=src, n_unique=len(g), n_tiers0_2=len(low),
                             median_conf_tiers0_2=float(low.glotlid_conf.median()) if len(low) else np.nan,
                             share_conf_below_0p7_tiers0_2=float((low.glotlid_conf < 0.7).mean()) if len(low) else np.nan,
                             median_conf_all=float(g.glotlid_conf.median()) if len(g) else np.nan,
                             share_conf_below_0p7_all=float((g.glotlid_conf < 0.7).mean()) if len(g) else np.nan,
                             n_compared=n_cmp, share_agree=agree, note=note))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- (d) 5% table, judge
def rr_all(d: pd.DataFrame, sels, labeling: str) -> pd.DataFrame:
    dd = d.assign(resource_bucket=d[f"tier_{labeling}"])
    t = rr_table(build_tidy(dd, sels, ["resource_bucket", "skill_label"], counting="unique"))
    t.insert(0, "labeling", labeling)
    return t


def judge_table(d: pd.DataFrame, judge: pd.Series, labelings=LABELINGS) -> pd.DataFrame:
    u = d.drop_duplicates("id").assign(judge=lambda x: x.id.map(judge))
    out = []
    for lab in labelings:
        for t, g in u.groupby(f"tier_{lab}"):
            s = g.judge
            out.append(dict(labeling=lab, tier=t, n=len(s), mean=round(s.mean(), 3), sd_ddof1=round(s.std(ddof=1), 3),
                            se=round(s.std(ddof=1) / np.sqrt(len(s)), 3),
                            **{f"n_rating_{k}": int((s == k).sum()) for k in range(1, 6)}))
    return pd.DataFrame(out)


def paper_layout(rr: pd.DataFrame, d: pd.DataFrame, J: pd.DataFrame,
                 cols=((HEADLINE, "relabeled"), ("original", "original")), tiers=TIERS) -> pd.DataFrame:
    """One row per group (tiers, unidentified, skills): n, 5% RR per selector, judge; one column block
    per (labeling, tag) in `cols` (default: A5b headline vs original)."""
    u = d.drop_duplicates("id")
    r5 = rr[rr.budget == 0.05]
    rows = []
    groups = [("resource_tier", t) for t in tiers] + [("skill", s) for s in sorted(u.skill_label.unique())]
    for axis, g in groups:
        row = dict(axis=axis, group=g)
        for lab, tag in cols:
            col = f"tier_{lab}" if axis == "resource_tier" else "skill_label"
            n = int((u[col] == g).sum())
            row[f"n_unique_{tag}"] = n if n else ""
            x = r5[(r5.labeling == lab) & (r5.axis == axis) & (r5.group.astype(str) == g)].set_index("selector").representation_ratio
            for s in SELECTORS:
                row[f"rr_{s}_{tag}"] = round(float(x[s]), 3) if s in x.index else ""
            if axis == "resource_tier":
                j = J[(J.labeling == lab) & (J.tier == g)]
                row[f"judge_mean_{tag}"] = float(j["mean"].iloc[0]) if len(j) else ""
                row[f"judge_se_{tag}"] = float(j["se"].iloc[0]) if len(j) else ""
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- (e) Aya test
def aya_tests(d: pd.DataFrame, judge: pd.Series, lab: str) -> list[str]:
    u = d.drop_duplicates("id").assign(judge=lambda x: x.id.map(judge))
    t = u[f"tier_{lab}"]
    aya = u[u.source == AYA]
    at = aya[f"tier_{lab}"]
    lines = [f"labeling = {lab}"]

    def fmt(name, a, b):
        r = welch_and_bootstrap(a.to_numpy(float), b.to_numpy(float))
        return (f"{name}: {a.mean():.3f} (n={len(a)}) vs {b.mean():.3f} (n={len(b)}); diff {r['diff']:+.3f}; "
                f"Welch t={r['welch_t']:.2f}, df={r['welch_df']:.0f}, p={r['welch_p']:.2g}; "
                f"95% bootstrap CI [{r['boot_ci_lo']:+.3f}, {r['boot_ci_hi']:+.3f}]")
    lines.append(fmt("Aya tiers 0-2 vs Aya tier 5", aya[at.isin(["0", "1", "2"])].judge, aya[at == "5"].judge))
    lines.append(fmt("Aya tier 2 vs Aya tier 5   ", aya[at == "2"].judge, aya[at == "5"].judge))
    lines.append(fmt("MURI-IT vs Tulu-3, tier 2  ", u[(t == "2") & (u.source == "muri")].judge,
                     u[(t == "2") & (u.source != "muri")].judge))
    return lines


# --------------------------------------------------------------------------- (f) text numbers
QUOTED = [("perplexity-mid", "2", b) for b in (0.01, 0.05, 0.1, 0.25, 0.5)] + \
         [("quality", "0", 0.01), ("quality", "0", 0.25), ("ifd", "1", 0.01), ("ifd", "1", 0.5),
          ("rdsplus", "1", 0.5), ("rdsplus", "2", 0.5), ("perplexity-low", "1", 0.5), ("perplexity-low", "2", 0.5),
          ("semdedup", "1", 0.05)]


def text_numbers(rr: pd.DataFrame, new: str = HEADLINE, extra: dict | None = None) -> pd.DataFrame:
    """Quoted cells (QUOTED) and every tier cell that crosses zero or parity, original vs `new`.
    `extra` = {column name: labeling} adds more labelings to the quoted rows."""
    t = rr[rr.axis == "resource_tier"].copy()
    t["group"] = t.group.astype(str)
    ix = lambda lab: t[t.labeling == lab].set_index(["selector", "group", "budget"]).representation_ratio
    o, n = ix("original"), ix(new)
    ex = {k: ix(v) for k, v in (extra or {}).items()}
    rows = [dict(kind="quoted", selector=s, tier=g, budget=b, rr_original=o.get((s, g, b)),
                 **{k: v.get((s, g, b)) for k, v in ex.items()}, rr_relabeled=n.get((s, g, b)))
            for s, g, b in QUOTED]
    for (s, g, b), ov in o.items():
        if g not in ("0", "1", "2", "3", "4", "5") or (s, g, b) not in n.index:
            continue
        nv = n[(s, g, b)]
        why = []
        if (ov - 1) * (nv - 1) < 0:
            why.append("crosses parity (1.0)")
        if (ov == 0) != (nv == 0):
            why.append("crosses zero")
        if why:
            rows.append(dict(kind="crossing", selector=s, tier=g, budget=b, rr_original=ov, rr_relabeled=nv, note="; ".join(why)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- (g) other pools
def pool_sizes(pools: dict, labelings=LABELINGS, tiers=TIERS, headline: str = HEADLINE) -> pd.DataFrame:
    rows = []
    for name, d in pools.items():
        u = d.drop_duplicates("id")
        for lab in labelings:
            for t in tiers:
                rows.append(dict(pool=name, labeling=lab, tier=t, rows=int((d[f"tier_{lab}"] == t).sum()),
                                 unique_examples=int((u[f"tier_{lab}"] == t).sum())))
        tgt = d[d.language.isin(TARGET)]
        rows.append(dict(pool=name, labeling=headline, tier="TARGET_ROWS_CHANGING_TIER",
                         rows=int((tgt.tier_original != tgt[f"tier_{headline}"]).sum()),
                         unique_examples=int(len(tgt))))
    return pd.DataFrame(rows)


def rr_24477_subsets(d: pd.DataFrame, labeling: str = HEADLINE) -> pd.DataFrame:
    out = []
    for b in (0.1, 0.25):
        for sel in ("random", "perplexity-low", "perplexity-high", "quality"):
            ids = [str(json.loads(l)["id"]) for l in open(P(f"{R4}/subsets/{sel}__b{b:g}__s0.jsonl"), encoding="utf-8")]
            for axis, col in [("tier", f"tier_{labeling}"), ("skill", "skill_label")]:
                s = M.summarise(d, ids, col, "unique")
                for r in s.to_dict("records"):
                    out.append(dict(budget=b, selector=sel, n_subset=len(set(ids)), axis=axis, group=str(r["group"]),
                                    pool=int(r["pool_count"]), kept=int(r["kept_count"]), rr=r["representation_ratio"]))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="audit/results/acl2027/A5b")
    a = ap.parse_args()
    out = P(a.out_dir)
    os.makedirs(out, exist_ok=True)
    model = glotlid_june()
    pools = {k: relabel(load_pool(k, model), conf_col="glotlid_conf") for k in POOLS}
    d10 = pools["10842"]
    judge = pd.read_csv(P("audit/results/acl2027/A2/derived/scores_N10842.csv")).drop_duplicates("id").set_index("id").judge_score

    # (a) variant sizes
    u = d10.drop_duplicates("id")
    variants = {lab: int((u[f"tier_{lab}"] == "unidentified").sum()) for lab in LABELINGS}
    # (b)
    label_provenance(pools).to_csv(os.path.join(out, "label_provenance.csv"), index=False)
    # (c) tier-0 composition after relabel
    classes = json.load(open(P("audit/configs/joshi_resource.json"), encoding="utf-8"))["classes"]
    t0 = u[u[f"tier_{HEADLINE}"] == "0"].copy()
    t0["joshi_status"] = np.where(t0.language.isin(classes), "listed_at_tier_0", "unlisted_default_0")
    comp = pd.concat([
        t0.groupby(["source", "joshi_status"]).size().rename("n").reset_index().assign(view="by_source"),
        t0[t0.joshi_status == "unlisted_default_0"].groupby(["language", "source"]).size().rename("n").reset_index()
          .assign(view="unlisted_codes_remaining")])
    comp.to_csv(os.path.join(out, "tier0_composition_relabeled.csv"), index=False)
    # (d)
    sels = [load_selection(f, dict(zip(d10.pool_row_idx, d10.id))) for f in sorted(glob.glob(P("audit/results/pilot_selections/*.json")))]
    rr = pd.concat([rr_all(d10, sels, lab) for lab in ["original", HEADLINE, "macro_rescues_flagged"]], ignore_index=True)
    rr.to_csv(os.path.join(out, "rr_all_budgets_by_labeling.csv"), index=False)
    J = judge_table(d10, judge)
    J.to_csv(os.path.join(out, "judge_by_tier_relabeled.csv"), index=False)
    paper_layout(rr, d10, J).to_csv(os.path.join(out, "rr5_paper_layout.csv"), index=False)
    # (e)
    lines = aya_tests(d10, judge, HEADLINE) + [""] + aya_tests(d10, judge, "original")
    open(os.path.join(out, "aya_test_relabeled.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    # (f)
    text_numbers(rr).to_csv(os.path.join(out, "text_numbers.csv"), index=False)
    # (g)
    pool_sizes(pools).to_csv(os.path.join(out, "pools_relabeled.csv"), index=False)
    rr_24477_subsets(pools["24477"]).to_csv(os.path.join(out, "rr_24477_subsets_relabeled.csv"), index=False)
    # (h)
    low = u[u[f"tier_{HEADLINE}"].isin(["0", "1", "2"])]
    muri_share = (low.source == "muri").mean()
    json.dump(dict(unidentified_by_labeling=variants, muri_share_tiers0_2_headline=muri_share,
                   muri_n=int((low.source == "muri").sum()), tiers0_2_n=len(low)),
              open(os.path.join(out, "facts.json"), "w"), indent=2)
    print(json.dumps(dict(unidentified=variants, muri_share=round(muri_share, 4))), "\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
