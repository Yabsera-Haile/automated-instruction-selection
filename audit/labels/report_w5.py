"""W5: regenerate the paper's label-dependent numbers under the new headline labelling
lang2tax_muri_config_flagged (MURI-IT rows -> their MURI-IT config language; Tulu 3 rows -> GlotLID v3 +
flagged_to_unidentified), with the A5c headline (lang2tax_flagged_to_unidentified) beside each value.

Run after the bootstrap (W5/rr_bootstrap_ci.csv), so the text numbers can carry intervals:
    python -m audit.metrics.bootstrap_rr --out audit/results/acl2027/W5
    python -m audit.labels.report_w5 [--v4]

Writes to audit/results/acl2027/W5/: rr5_paper_layout.csv, rr_all_budgets_by_labeling.csv,
judge_by_tier.csv, aya_tests.txt, pools_relabeled.csv, rr_24477_subsets_relabeled.csv,
target_rows_tier_check.csv, text_numbers.csv, facts.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from audit.labels.relabel import (HEADLINE_CURRENT as NEW, L2T_HEADLINE as A5C, glotlid_predict, relabel,
                                  relabel_lang2tax, relabel_muri_config)
from audit.labels.report_a5b import (AYA, POOLS, TARGET, aya_tests, judge_table, load_pool, paper_layout, pool_sizes,
                                     rr_24477_subsets)
from audit.metrics.export_paper_tables import rr_table
from audit.metrics.run_audit import build_tidy, load_selection

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/results/acl2027/W5"
TIERS = ["0", "1", "2", "3", "4", "5", "unlisted", "unidentified"]
LABS = [NEW, A5C]


def labelled(name: str) -> pd.DataFrame:
    cache = None if name == "10842" else P(f"audit/results/acl2027/A5c/derived/glotlid_v3_N{name}.parquet")
    return relabel_muri_config(relabel_lang2tax(relabel(load_pool(name, cache=cache), conf_col="glotlid_conf"),
                                                conf_col="glotlid_conf"))


def rr_all(d: pd.DataFrame, sels) -> pd.DataFrame:
    return pd.concat([rr_table(build_tidy(d.assign(resource_bucket=d[f"tier_{lab}"]), sels, ["resource_bucket", "skill_label"],
                                          counting="unique")).assign(labeling=lab) for lab in LABS], ignore_index=True)


def muri_vs_aya(d: pd.DataFrame, judge: pd.Series, lab: str, tiers=("1", "3")) -> list[str]:
    u = d.drop_duplicates("id").assign(j=lambda x: x.id.map(judge))
    out = [f"== MURI-IT vs Aya within tier ({lab}); unique ids, Welch t-test"]
    for t in tiers:
        a = u[(u[f"tier_{lab}"] == t) & (u.source == "muri")].j.dropna()
        b = u[(u[f"tier_{lab}"] == t) & (u.source == AYA)].j.dropna()
        p = stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 1 and len(b) > 1 else float("nan")
        out.append(f"tier {t}: MURI-IT {a.mean():.3f} (n={len(a)}) vs Aya {b.mean():.3f} (n={len(b)}); "
                   f"diff {a.mean() - b.mean():+.3f}; Welch p = {p:.3g}")
    return out


def v4_rr(d10: pd.DataFrame, sels, model=None) -> pd.DataFrame:
    """5% tier ratios with Tulu 3 rows relabelled by GlotLID v4 (MURI-IT rows keep their config)."""
    from audit.labels import lang2tax as L
    from audit.labels.relabel import glotlid_v4
    from audit.metadata.build_metadata import instruction_text
    m = model or glotlid_v4()
    lab, conf = [], []
    with open(P(POOLS["10842"]["text"]), encoding="utf-8") as f:
        for line in f:
            l, c = glotlid_predict(m, instruction_text(json.loads(line)))
            lab.append(l)
            conf.append(c)
    v4 = d10[["pool_row_idx", "id", "source", "skill_label"]].copy()
    v4["language"], v4["language_prob"] = lab, conf
    xw = L.load_crosswalk()
    new = sorted(set(lab) - set(xw))
    if new:
        add = L.crosswalk(new)
        xw.update(dict(zip(add.iso639_3, add.lang2tax_class)))
    v4 = relabel_muri_config(relabel_lang2tax(v4, "language_prob", crosswalk=xw), crosswalk=xw)
    rows = []
    for tag, d in (("v3", d10), ("v4", v4)):
        for lab_ in LABS:
            t = rr_table(build_tidy(d.assign(resource_bucket=d[f"tier_{lab_}"]), sels, ["resource_bucket"], counting="unique"))
            t = t[np.isclose(t.budget, 0.05)]
            rows += [dict(glotlid=tag, labeling=lab_, selector=r.selector, group=str(r.group), rr=r.representation_ratio)
                     for r in t.itertuples()]
    return pd.DataFrame(rows)


def text_numbers(rr: pd.DataFrame, J: pd.DataFrame, d10: pd.DataFrame, v4: pd.DataFrame | None) -> pd.DataFrame:
    ci = {lab: pd.read_csv(P(f), dtype={"group": str}) for lab, f in
          ((NEW, f"{OUT}/rr_bootstrap_ci.csv"), (A5C, "audit/results/acl2027/A6/rr_bootstrap_ci.csv")) if os.path.exists(P(f))}

    def rr_row(item, sel, group, budget, kept=False):
        r = dict(item=item, selector=sel, group=group, budget=budget)
        for lab, tag in ((NEW, "w5"), (A5C, "a5c")):
            x = rr[(rr.labeling == lab) & (rr.selector == sel) & (rr.axis == "resource_tier") & (rr.group.astype(str) == group)
                   & np.isclose(rr.budget, budget)]
            r[f"value_{tag}"] = float(x.representation_ratio.iloc[0]) if len(x) else np.nan
            if kept:
                r[f"kept_{tag}"] = float(x.kept_count.iloc[0]) if len(x) else np.nan
            c = ci.get(lab)
            if c is not None:
                y = c[(c.selector == sel) & (c.axis == "resource_tier") & (c.group == group) & np.isclose(c.budget, budget)]
                r[f"ci_{tag}"] = f"[{y.rr_p025.iloc[0]:.2f}, {y.rr_p975.iloc[0]:.2f}]" if len(y) else ""
        return r

    out = []
    out += [rr_row("PPL-high", "perplexity-high", g, 0.05) for g in ("1", "2")]
    out += [rr_row("PPL-low", "perplexity-low", g, 0.05) for g in ("0", "1", "2", "unidentified")]
    out += [rr_row("PPL-mid", "perplexity-mid", g, 0.05) for g in ("1", "2", "3", "4")]
    out += [rr_row("Judge (kept count + ratio)", "quality", g, 0.05, kept=True) for g in ("1", "2")]
    out += [rr_row("RDS+", "rdsplus", g, b) for b in (0.05, 0.5) for g in ("0", "1", "2")]
    out += [rr_row("IFD", "ifd", "1", b) for b in (0.01, 0.5)]
    out += [rr_row("SemDeDup", "semdedup", "1", 0.05)]
    for g in TIERS:
        r = dict(item="judge mean (SE, n)", selector="", group=g, budget="")
        for lab, tag in ((NEW, "w5"), (A5C, "a5c")):
            x = J[(J.labeling == lab) & (J.tier == g)]
            r[f"value_{tag}"] = float(x["mean"].iloc[0]) if len(x) else np.nan
            r[f"ci_{tag}"] = f"SE {x.se.iloc[0]:.3f}, n {int(x.n.iloc[0])}" if len(x) else ""
        out.append(r)
    u = d10.drop_duplicates("id")
    N = len(u)
    for g in TIERS:
        out.append(dict(item="tier size (unique ids)", group=g, value_w5=int((u[f"tier_{NEW}"] == g).sum()),
                        value_a5c=int((u[f"tier_{A5C}"] == g).sum())))
    r = dict(item="MURI-IT share of tiers 0-2 (unique ids)", group="0-2")
    for lab, tag in ((NEW, "w5"), (A5C, "a5c")):
        low = u[u[f"tier_{lab}"].isin(["0", "1", "2"])]
        r[f"value_{tag}"] = float((low.source == "muri").mean())
        r[f"ci_{tag}"] = f"{int((low.source == 'muri').sum())} of {len(low)}"
    out.append(r)
    k5 = round(0.05 * N)
    out.append(dict(item="P(Random keeps none of tier 0) at 5%", group="0", budget=0.05,
                    value_w5=float(stats.hypergeom.pmf(0, N, int((u[f"tier_{NEW}"] == "0").sum()), k5)),
                    value_a5c=float(stats.hypergeom.pmf(0, N, int((u[f"tier_{A5C}"] == "0").sum()), k5)),
                    ci_w5=f"N={N} unique, k={k5}"))
    if v4 is not None:
        for sel, name in (("perplexity-low", "PPL-low"), ("perplexity-high", "PPL-high")):
            for g in ("1", "2"):
                r = dict(item=f"GlotLID v4 sensitivity: {name} (v3 -> v4)", selector=sel, group=g, budget=0.05)
                for lab, tag in ((NEW, "w5"), (A5C, "a5c")):
                    x = v4[(v4.labeling == lab) & (v4.selector == sel) & (v4.group == g)].set_index("glotlid").rr
                    r[f"value_{tag}"] = float(x.get("v4", np.nan))
                    r[f"ci_{tag}"] = f"v3 {x.get('v3', np.nan):.2f}"
                out.append(r)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4", action="store_true", help="also the GlotLID v4 sensitivity (loads the v4 model)")
    a = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(P(OUT), exist_ok=True)
    pools = {k: labelled(k) for k in POOLS}
    d10 = pools["10842"]
    judge = pd.read_csv(P("audit/results/acl2027/A2/derived/scores_N10842.csv")).drop_duplicates("id").set_index("id").judge_score
    sels = [load_selection(f, dict(zip(d10.pool_row_idx, d10.id))) for f in sorted(glob.glob(P("audit/results/pilot_selections/*.json")))]
    rr = rr_all(d10, sels)
    rr.to_csv(P(OUT, "rr_all_budgets_by_labeling.csv"), index=False)
    J = judge_table(d10, judge, LABS)
    J.to_csv(P(OUT, "judge_by_tier.csv"), index=False)
    paper_layout(rr, d10, J, cols=((NEW, "w5"), (A5C, "a5c")), tiers=TIERS).to_csv(P(OUT, "rr5_paper_layout.csv"), index=False)
    lines = aya_tests(d10, judge, NEW) + [""] + aya_tests(d10, judge, A5C) + [""] + muri_vs_aya(d10, judge, NEW) + [""] + \
        muri_vs_aya(d10, judge, A5C)
    open(P(OUT, "aya_tests.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    pool_sizes(pools, LABS, TIERS, NEW).to_csv(P(OUT, "pools_relabeled.csv"), index=False)
    rr_24477_subsets(pools["24477"], NEW).to_csv(P(OUT, "rr_24477_subsets_relabeled.csv"), index=False)
    chk = []
    for k, d in pools.items():
        t = d[d.language.isin(TARGET)]
        chk.append(dict(pool=k, target_rows=len(t), rows_tier_changed=int((t[f"tier_{NEW}"] != t[f"tier_{A5C}"]).sum()),
                        all_rows_tier_changed=int((d[f"tier_{NEW}"] != d[f"tier_{A5C}"]).sum())))
    pd.DataFrame(chk).to_csv(P(OUT, "target_rows_tier_check.csv"), index=False)
    v4 = v4_rr(d10, sels) if a.v4 else None
    if v4 is not None:
        v4.to_csv(P(OUT, "sensitivity_glotlid_v4_rr5.csv"), index=False)
    tn = text_numbers(rr, J, d10, v4)
    tn.to_csv(P(OUT, "text_numbers.csv"), index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    print("\n".join(lines))
    print(pd.DataFrame(chk).to_string(index=False))
    print(tn.to_string(index=False))


if __name__ == "__main__":
    main()
