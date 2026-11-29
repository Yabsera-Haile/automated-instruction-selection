"""A5c: where the resource tiers come from, and every A5b result recomputed under the Joshi
classes of the authors' own lang2tax.txt (EXISTING selections only; no reselection).

    python -m audit.labels.report_a5c --out_dir audit/results/acl2027/A5c [--v4]

Labelings compared (column `labeling`):
  original                          builder tiers as released (audit/configs/joshi_resource.json,
                                    unlisted codes default to 0)
  flagged_to_unidentified           A5b headline (builder + macro map + flags)
  lang2tax                          lang2tax class via audit/configs/iso_to_joshi_crosswalk.csv
  lang2tax_flagged_to_unidentified  A5c HEADLINE: lang2tax + A5b's flag rule (Tulu-3 rows in
                                    lang2tax 0-2 or unlisted that are flagged -> "unidentified")
Groups: tiers "0".."5", "unlisted" (no lang2tax entry; not tier 0), "unidentified".
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random

import numpy as np
import pandas as pd

from audit.labels import lang2tax as L
from audit.labels.relabel import HEADLINE, L2T_HEADLINE, PIN, glotlid_predict, relabel, relabel_lang2tax
from audit.labels.report_a5b import (AYA, POOLS, R4, SELECTORS, TARGET, aya_tests, judge_table, load_pool,
                                     paper_layout, pool_sizes, rr_24477_subsets, text_numbers)
from audit.metadata.build_metadata import instruction_text
from audit.metrics.export_paper_tables import rr_table
from audit.metrics.run_audit import build_tidy, load_selection, plot_faceted

P = lambda p: os.path.join(L.ROOT, p)
TIERS_C = ["0", "1", "2", "3", "4", "5", "unlisted", "unidentified"]
LABS_C = ["original", HEADLINE, "lang2tax", L2T_HEADLINE]
CONTROL = ["eng", "spa", "cmn", "arb"]
ARABIC = ["arb", "arz", "ary", "ars", "acm", "aeb", "apc", "ajp", "arq"]
CHINESE = ["cmn", "yue", "wuu", "nan", "hak", "lzh"]
HAND = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul", "ayr", "sco", "pcm", "bod", "tsn"] + ARABIC + CHINESE
# the user's reading of lang2tax (step A5c (c)), by lang2tax name
READING = {"cebuano": 3, "hausa": 2, "kirghiz": 1, "maltese": 2, "malagasy": 1, "somali": 1, "zulu": 2,
           "aymara": 1, "scots": 1, "nigerian pidgin": 0, "egyptian arabic": 3, "arabic": 5}
SMALL = 100


# --------------------------------------------------------------------------- (a)-(d)
def lang2tax_lines() -> dict:
    """normalized lang2tax name -> list of (line number, class, raw line)."""
    out: dict[str, list] = {}
    with open(L.LANG2TAX, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            name, _, cls = line.strip().rpartition(",")
            if name:
                out.setdefault(L.norm(name), []).append((i, int(cls), line.strip()))
    return out


def code_counts(pools: dict) -> pd.DataFrame:
    """per code: rows and unique ids in each pool."""
    parts = []
    for k, d in pools.items():
        parts += [d.language.value_counts().rename(f"rows_{k}"),
                  d.drop_duplicates("id").language.value_counts().rename(f"unique_{k}")]
    return pd.concat(parts, axis=1).fillna(0).astype(int)


def disagreements(xw: pd.DataFrame, cnt: pd.DataFrame) -> pd.DataFrame:
    """Every pool code whose builder tier differs from its lang2tax class, with row counts."""
    x = xw[xw.in_pools].set_index("iso639_3").join(cnt)
    x["builder_tier"] = x.builder_tier.astype(str)
    x = x[x.builder_tier != x.lang2tax_class].copy()
    x["kind"] = np.select(
        [x.lang2tax_class == "unidentified", x.lang2tax_class == "unlisted", ~x.builder_listed],
        ["not_a_language (builder default 0)", "no lang2tax entry (builder default 0 or listed)",
         "builder default 0 (code not in builder table), lang2tax lists it"], "different class")
    x.loc[(x.lang2tax_class == "unlisted") & x.builder_listed, "kind"] = "builder lists it, lang2tax does not"
    x.loc[(x.lang2tax_class == "unlisted") & ~x.builder_listed, "kind"] = "no lang2tax entry (builder default 0)"
    x["direction"] = [("" if not (a.isdigit() and b.isdigit()) else ("lang2tax higher" if int(b) > int(a) else "lang2tax lower"))
                      for a, b in zip(x.builder_tier, x.lang2tax_class)]
    cols = ["iso_ref_name", "builder_listed", "builder_tier", "lang2tax_name", "lang2tax_class", "direction", "kind",
            "match_method", "matched_via", "conflict", "note"] + list(cnt.columns)
    return x[cols].reset_index().sort_values(["kind", "rows_10842"], ascending=[True, False])


def hand_check(xw: pd.DataFrame, cnt: pd.DataFrame) -> pd.DataFrame:
    lines = lang2tax_lines()
    x = xw.set_index("iso639_3")
    rows = []
    for c in HAND:
        if c not in x.index:
            rows.append(dict(iso639_3=c, note="not in any pool or the builder table"))
            continue
        r = x.loc[c]
        nm = r.lang2tax_name
        hit = lines.get(nm, [])
        reading = READING.get(nm)
        rows.append(dict(
            iso639_3=c, iso_ref_name=r.iso_ref_name, builder_tier=r.builder_tier, lang2tax_name=nm,
            lang2tax_file_lines="; ".join(f"line {i}: '{raw}'" for i, _, raw in hit),
            lang2tax_class=r.lang2tax_class, match_method=r.match_method, your_reading=reading if reading is not None else "",
            verdict=("" if reading is None else ("CONFIRMED" if str(reading) == r.lang2tax_class else f"CORRECTED: file says {r.lang2tax_class}")),
            builder_vs_lang2tax="same" if str(r.builder_tier) == r.lang2tax_class else "DIFFERENT",
            **{k: int(cnt.loc[c, k]) if c in cnt.index else 0 for k in cnt.columns if k.startswith("rows_")}))
    return pd.DataFrame(rows)


def target_tiers(xw: pd.DataFrame, pools: dict) -> pd.DataFrame:
    """Appendix column: tier of each target (and control) language under builder vs lang2tax."""
    x = xw.set_index("iso639_3")
    lines = lang2tax_lines()
    rows = []
    for c in TARGET + CONTROL:
        r = x.loc[c]
        row = dict(group="target" if c in TARGET else "control", iso639_3=c, iso_ref_name=r.iso_ref_name,
                   lang2tax_name=r.lang2tax_name, lang2tax_line=";".join(str(i) for i, _, _ in lines.get(r.lang2tax_name, [])),
                   match_method=r.match_method, tier_builder=r.builder_tier, tier_lang2tax=r.lang2tax_class,
                   band_builder="low (0-2)" if int(r.builder_tier) <= 2 else "high (3-5)",
                   band_lang2tax="low (0-2)" if r.lang2tax_class in ("0", "1", "2") else "high (3-5)")
        for k, d in pools.items():
            g = d[d.language == c]
            row[f"rows_{k}"] = len(g)
            row[f"rows_{k}_unidentified_headline"] = int((g[f"tier_{L2T_HEADLINE}"] == "unidentified").sum())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- (e) zero-keep probability
def p_zero(N: int, K: int, n: int) -> float:
    """Hypergeometric P(a uniform n-of-N draw without replacement contains none of K)."""
    from scipy.stats import hypergeom
    return float(hypergeom.pmf(0, N, K, n))


def zero_keep(pools: dict, sels10: list[dict]) -> pd.DataFrame:
    """For every group with < 100 unique examples (A5c headline tiers, target languages) in each pool:
    analytic P(Random keeps none) at each Random budget, and how many observed Random draws kept none."""
    from audit.stagec.rarity_aware import default_quality_gate
    out = []

    def groups(d):
        u = d.drop_duplicates("id")
        g = [("tier", t, set(u.id[u[f"tier_{L2T_HEADLINE}"] == t])) for t in TIERS_C]
        g += [("language", c, set(u.id[u.language == c])) for c in TARGET]
        return [x for x in g if 0 < len(x[2]) < SMALL]

    # 10,842: the pilot Random selections (3 seeds), sampled over rows
    d = pools["10842"]
    rnd = [s for s in sels10 if s["selector"] == "random"]
    for axis, g, ids in groups(d):
        K = int(d.id.isin(ids).sum())
        for b in sorted({s["budget"] for s in rnd}):
            ss = [s for s in rnd if s["budget"] == b]
            n = len(ss[0]["selected_ids"])
            out.append(dict(pool="10842", universe=f"all {len(d)} rows", axis=axis, group=g, group_unique=len(ids),
                            group_rows_in_universe=K, budget=b, n_drawn=n, p_random_keeps_none=p_zero(len(d), K, n),
                            observed_draws=len(ss), observed_draws_keeping_none=sum(not (set(s["selected_ids"]) & ids) for s in ss)))
    # 24,477: the trained Random subsets (seed 0)
    d = pools["24477"]
    for axis, g, ids in groups(d):
        K = int(d.id.isin(ids).sum())
        for b in (0.1, 0.25):
            sub = set(str(json.loads(l)["id"]) for l in open(P(f"{R4}/subsets/random__b{b:g}__s0.jsonl"), encoding="utf-8"))
            n = round(b * len(d))
            out.append(dict(pool="24477", universe=f"all {len(d)} rows", axis=axis, group=g, group_unique=len(ids),
                            group_rows_in_universe=K, budget=b, n_drawn=n, p_random_keeps_none=p_zero(len(d), K, n),
                            observed_draws=1, observed_draws_keeping_none=int(not (sub & ids))))
    # 37,090: Random samples k = round(b * 37,090) from the quality-gated id list (materialize_stagec_variants)
    d = pools["37090"]
    with open(P(POOLS["37090"]["text"]), encoding="utf-8") as f:
        gated = [str(r["id"]) for r in map(json.loads, f) if default_quality_gate(r)]
    for axis, g, ids in groups(d):
        K = sum(i in ids for i in gated)
        for b, seeds in ((0.02, ()), (0.1, (0, 1, 2))):
            k = round(b * len(d))
            obs = [not (set(random.Random(s).sample(gated, k)) & ids) for s in seeds]
            out.append(dict(pool="37090", universe=f"{len(gated)} quality-gated rows", axis=axis, group=g,
                            group_unique=len(ids), group_rows_in_universe=K, budget=b, n_drawn=k, p_random_keeps_none=p_zero(len(gated), K, k),
                            observed_draws=len(seeds), observed_draws_keeping_none=sum(obs) if seeds else ""))
    t = pd.DataFrame(out)
    t["p_random_keeps_none"] = t.p_random_keeps_none.map(lambda v: float(f"{v:.4g}"))
    return t


# --------------------------------------------------------------------------- (f) v4 sensitivity
def v4_sensitivity(d10: pd.DataFrame, sels: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    """5% tier RRs (A5c headline) with the audit pool relabelled by GlotLID v4 instead of v3."""
    from audit.labels.relabel import glotlid_v4
    m = glotlid_v4()
    lab, conf = [], []
    with open(P(POOLS["10842"]["text"]), encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            assert int(r["pool_row_idx"]) == i
            l, c = glotlid_predict(m, instruction_text(r))
            lab.append(l)
            conf.append(c)
    v4 = d10[["pool_row_idx", "id", "source", "skill_label"]].copy()
    v4["language"], v4["language_prob"] = lab, conf
    xw = L.load_crosswalk()
    new = sorted(set(lab) - set(xw))
    if new:                                          # codes only v4 emits: same automatic + manual rules
        add = L.crosswalk(new)
        xw.update(dict(zip(add.iso639_3, add.lang2tax_class)))
    v4 = relabel_lang2tax(v4, "language_prob", crosswalk=xw)
    rows = []
    for tag, d in (("glotlid_v3 (stored)", d10), ("glotlid_v4", v4)):
        t = rr_table(build_tidy(d.assign(resource_bucket=d[f"tier_{L2T_HEADLINE}"]), sels, ["resource_bucket"], counting="unique"))
        t = t[t.budget == 0.05]
        u = d.drop_duplicates("id")
        for g in TIERS_C:
            row = dict(model=tag, tier=g, n_unique=int((u[f"tier_{L2T_HEADLINE}"] == g).sum()))
            x = t[t.group.astype(str) == g].set_index("selector").representation_ratio
            row.update({f"rr_{s}": round(float(x[s]), 3) if s in x.index else "" for s in SELECTORS})
            rows.append(row)
    agree = float((np.array(lab) == d10.language.to_numpy()).mean())
    return pd.DataFrame(rows), [f"v4 label = stored (v3) label on {agree:.1%} of 10,842 rows",
                                f"codes only v4 emits, crosswalked automatically: {new}"]


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="audit/results/acl2027/A5c")
    ap.add_argument("--v4", action="store_true", help="also the GlotLID v4 sensitivity row")
    a = ap.parse_args()
    out = P(a.out_dir)
    os.makedirs(out, exist_ok=True)
    cache = lambda k: os.path.join(out, "derived", f"glotlid_v3_N{k}.parquet") if k != "10842" else None
    pools = {k: relabel_lang2tax(relabel(load_pool(k, cache=cache(k)), conf_col="glotlid_conf"), conf_col="glotlid_conf")
             for k in POOLS}
    d10 = pools["10842"]
    judge = pd.read_csv(P("audit/results/acl2027/A2/derived/scores_N10842.csv")).drop_duplicates("id").set_index("id").judge_score

    # (a)-(d) tier source, crosswalk, disagreements, hand check, unlisted
    xw = pd.read_csv(L.CROSSWALK, dtype=str, keep_default_na=False)
    xw["in_pools"], xw["builder_listed"] = xw.in_pools == "True", xw.builder_listed == "True"
    cnt = code_counts(pools)
    xw.to_csv(os.path.join(out, "iso_to_joshi_crosswalk.csv"), index=False)
    dis = disagreements(xw, cnt)
    dis.to_csv(os.path.join(out, "tier_disagreements.csv"), index=False)
    hand_check(xw, cnt).to_csv(os.path.join(out, "hand_check.csv"), index=False)
    unl = xw[xw.in_pools & (xw.lang2tax_class == "unlisted")].set_index("iso639_3").join(cnt)
    unl[["iso_ref_name", "builder_listed", "builder_tier", "match_method", "note"] + list(cnt.columns)].reset_index() \
        .sort_values("rows_10842", ascending=False).to_csv(os.path.join(out, "unlisted_codes.csv"), index=False)
    target_tiers(xw, pools).to_csv(os.path.join(out, "target_language_tiers.csv"), index=False)

    # (e) everything A5b produced, under lang2tax
    sels = [load_selection(f, dict(zip(d10.pool_row_idx, d10.id))) for f in sorted(glob.glob(P("audit/results/pilot_selections/*.json")))]
    rr = pd.concat([rr_table(build_tidy(d10.assign(resource_bucket=d10[f"tier_{lab}"]), sels, ["resource_bucket", "skill_label"],
                                        counting="unique")).assign(labeling=lab) for lab in LABS_C], ignore_index=True)
    rr = rr[["labeling"] + [c for c in rr.columns if c != "labeling"]]
    rr.to_csv(os.path.join(out, "rr_all_budgets_by_labeling.csv"), index=False)
    J = judge_table(d10, judge, LABS_C)
    J.to_csv(os.path.join(out, "judge_by_tier_relabeled.csv"), index=False)
    paper_layout(rr, d10, J, cols=((L2T_HEADLINE, "lang2tax"), (HEADLINE, "a5b"), ("original", "original")),
                 tiers=TIERS_C).to_csv(os.path.join(out, "rr5_paper_layout.csv"), index=False)
    lines = aya_tests(d10, judge, L2T_HEADLINE) + [""] + aya_tests(d10, judge, HEADLINE) + [""] + aya_tests(d10, judge, "original")
    open(os.path.join(out, "aya_test_relabeled.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    text_numbers(rr, new=L2T_HEADLINE, extra={"rr_a5b": HEADLINE}).rename(columns={"rr_relabeled": "rr_lang2tax"}) \
        .to_csv(os.path.join(out, "text_numbers.csv"), index=False)
    pool_sizes(pools, LABS_C, TIERS_C, L2T_HEADLINE).to_csv(os.path.join(out, "pools_relabeled.csv"), index=False)
    rr_24477_subsets(pools["24477"], L2T_HEADLINE).to_csv(os.path.join(out, "rr_24477_subsets_relabeled.csv"), index=False)
    tidy = build_tidy(d10.assign(resource_bucket=d10[f"tier_{L2T_HEADLINE}"]), sels, ["resource_bucket", "skill_label"], counting="unique")
    plot_faceted(tidy, "resource_bucket", os.path.join(out, "rr_lang2tax_budget_curve_resource_tier.png"))
    plot_faceted(tidy, "skill_label", os.path.join(out, "rr_lang2tax_budget_curve_skill.png"))
    zero_keep(pools, sels).to_csv(os.path.join(out, "zero_keep_probability.csv"), index=False)
    u = d10.drop_duplicates("id")
    comp = u.groupby([f"tier_{L2T_HEADLINE}", "language", "source"]).size().rename("n_unique").reset_index()
    comp[comp[f"tier_{L2T_HEADLINE}"].isin(["0", "unlisted"])].sort_values("n_unique", ascending=False) \
        .to_csv(os.path.join(out, "tier0_unlisted_composition.csv"), index=False)
    low = u[u[f"tier_{L2T_HEADLINE}"].isin(["0", "1", "2"])]
    facts = dict(glotlid=PIN, crosswalk_methods=xw[xw.in_pools].match_method.value_counts().to_dict(),
                 pool_codes=int(xw.in_pools.sum()), disagreeing_codes=len(dis),
                 disagreements_by_kind=dis.kind.value_counts().to_dict(),
                 unidentified_headline=int((u[f"tier_{L2T_HEADLINE}"] == "unidentified").sum()),
                 muri_share_tiers0_2_headline=float((low.source == "muri").mean()), tiers0_2_n=len(low),
                 lang2tax_sha256=L.sha256(L.LANG2TAX))
    if a.v4:
        v4, notes = v4_sensitivity(d10, sels)
        v4.to_csv(os.path.join(out, "sensitivity_glotlid_v4_rr5.csv"), index=False)
        facts["v4_notes"] = notes
    json.dump(facts, open(os.path.join(out, "facts.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in facts.items() if k != "glotlid"}, indent=1, ensure_ascii=False), "\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
