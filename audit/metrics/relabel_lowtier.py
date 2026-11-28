"""A5: audit the language labels behind tiers 0-2 and recompute representation ratios under
corrected tiers, from the EXISTING selections (no reselection).

Inputs (all in git): audit/stageb/data/metadata_pilot.parquet (GlotLID code + confidence, tier,
source), audit/stageb/data/pilot_pool.jsonl (text, for previews), audit/configs/joshi_resource.json,
audit/configs/macrolanguage_map.json, audit/results/pilot_selections/*.json.

Labelings (column `labeling`):
  original    the released tiers (codes missing from the Joshi table default to tier 0)
  macro       dialect / individual codes mapped to their macrolanguage's tier (macrolanguage_map.json)
  relabeled   macro, then Tulu-3 rows still in tiers 0-2 that are flagged move to tier "unidentified".
              Flagged = math/code source, or GlotLID confidence < 0.7, or code und/zxx.
  strict      every flagged Tulu-3 tier 0-2 row -> "unidentified" FIRST (macro map only for the rest)

Counting: unique example ids (A1c). Ratios are averaged over seeds (random has 3).

    python -m audit.metrics.relabel_lowtier --out_dir audit/results/acl2027/A5
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd

from audit.metrics import audit_metrics as M
from audit.metrics.export_paper_tables import rr_table
from audit.metrics.run_audit import build_tidy, load_selection, plot_faceted

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MD = "audit/stageb/data/metadata_pilot.parquet"
POOL = "audit/stageb/data/pilot_pool.jsonl"
JOSHI = "audit/configs/joshi_resource.json"
MACRO = "audit/configs/macrolanguage_map.json"
SEL = "audit/results/pilot_selections"
MATH_CODE = {
    "ai2-adapt-dev/personahub_math_v5_regen_149960", "ai2-adapt-dev/numinamath_tir_math_decontaminated",
    "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k", "allenai/tulu-3-sft-personas-math-grade",
    "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k",
    "ai2-adapt-dev/evol_codealpaca_heval_decontaminated", "ai2-adapt-dev/personahub_code_v2_34999"}
AYA = "ai2-adapt-dev/tulu_v3.9_aya_100k"
CONF = 0.7
P = lambda p: os.path.join(ROOT, p)


def preview(messages, n=100):
    for m in messages or []:
        if m.get("role") == "user":
            return " ".join((m.get("content") or "").split())[:n]
    return ""


def labelings(md: pd.DataFrame) -> pd.DataFrame:
    classes = json.load(open(P(JOSHI), encoding="utf-8"))["classes"]
    mp = json.load(open(P(MACRO), encoding="utf-8"))
    mm, notlang = mp["map"], set(mp["not_a_language"])
    d = md.copy()
    d["original"] = d.resource_bucket.astype(str)
    d["in_joshi_table"] = d.language.isin(classes)
    d["macro_code"] = d.language.map(lambda c: mm[c]["to"] if c in mm else None)
    d["macro"] = [str(classes[m]) if m else o for m, o in zip(d.macro_code, d.original)]
    tulu_low = (d.source != "muri") & d.resource_bucket.isin([0, 1, 2])
    d["flag_math_code"] = tulu_low & d.source.isin(MATH_CODE)
    d["flag_low_conf"] = tulu_low & (d.language_prob < CONF)
    d["flag_not_a_language"] = tulu_low & d.language.isin(notlang)
    d["flagged"] = d.flag_math_code | d.flag_low_conf | d.flag_not_a_language
    d["relabeled"] = d.macro.where(~(d.flagged & d.macro.isin(["0", "1", "2"])), "unidentified")
    d["strict"] = d.macro.where(~d.flagged, "unidentified")
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="audit/results/acl2027/A5")
    a = ap.parse_args()
    out = P(a.out_dir)
    os.makedirs(out, exist_ok=True)
    md = pd.read_parquet(P(MD)).sort_values("pool_row_idx").reset_index(drop=True)
    text = {}
    with open(P(POOL), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            text[int(r["pool_row_idx"])] = preview(r.get("messages"))
    d = labelings(md)
    d["preview_100"] = d.pool_row_idx.map(text)

    # ---- lowtier_lid_audit.csv: the 658 unique Tulu-3 rows in tiers 0-2
    u = d.drop_duplicates("id")
    low = u[(u.source != "muri") & u.resource_bucket.isin([0, 1, 2])].copy()
    low["source_short"] = low.source.str.split("/").str[-1]
    cols = ["pool_row_idx", "id", "source_short", "skill_label", "resource_bucket", "language",
            "language_script", "language_prob", "in_joshi_table", "macro_code", "flag_math_code",
            "flag_low_conf", "flag_not_a_language", "flagged", "macro", "relabeled", "strict", "preview_100"]
    low[cols].rename(columns={"resource_bucket": "tier_original", "language": "glotlid_label",
                              "language_prob": "glotlid_confidence", "source_short": "source",
                              "macro": "tier_macro", "relabeled": "tier_relabeled", "strict": "tier_strict"}
                     ).sort_values(["tier_original", "glotlid_label", "pool_row_idx"]).to_csv(
        os.path.join(out, "lowtier_lid_audit.csv"), index=False)

    # ---- Aya tier-0 rows by GlotLID code
    aya0 = u[(u.source == AYA) & (u.resource_bucket == 0)]
    aya_tab = aya0.groupby("language").agg(n=("id", "size"), mean_conf=("language_prob", "mean"),
                                           in_joshi_table=("in_joshi_table", "first"),
                                           macro_code=("macro_code", "first"),
                                           tier_macro=("macro", "first")).reset_index().sort_values("n", ascending=False)
    aya_tab.to_csv(os.path.join(out, "aya_tier0_by_code.csv"), index=False)

    # ---- representation ratios, all selectors x budgets, from the existing selections
    idx2id = dict(zip(md.pool_row_idx, md.id))
    sels = [load_selection(f, idx2id) for f in sorted(glob.glob(P(f"{SEL}/*.json")))]
    tables = []
    for lab in ["original", "macro", "relabeled", "strict"]:
        dd = d.assign(resource_bucket=d[lab])
        tidy = build_tidy(dd, sels, ["resource_bucket"], counting="unique")
        t = rr_table(tidy)
        t.insert(0, "labeling", lab)
        tables.append(t)
        if lab == "relabeled":                                   # the two budget-curve figures
            tidy_all = build_tidy(dd, sels, ["resource_bucket", "skill_label"], counting="unique")
            plot_faceted(tidy_all, "resource_bucket", os.path.join(out, "rr_relabeled_budget_curve_resource_tier.png"))
            plot_faceted(tidy_all, "skill_label", os.path.join(out, "rr_relabeled_budget_curve_skill.png"))
    R = pd.concat(tables, ignore_index=True)
    R.to_csv(os.path.join(out, "rr_relabeled_all_budgets.csv"), index=False)

    # ---- group sizes per labeling (unique ids)
    sizes = pd.concat([u[lab].value_counts().rename("pool_unique_ids").rename_axis("tier").reset_index().assign(labeling=lab)
                       for lab in ["original", "macro", "relabeled", "strict"]])
    sizes.to_csv(os.path.join(out, "tier_sizes_by_labeling.csv"), index=False)
    print(f"low-tier Tulu rows: {len(low)} | flagged {int(low.flagged.sum())} "
          f"(math/code {int(low.flag_math_code.sum())}, conf<{CONF} {int(low.flag_low_conf.sum())}, "
          f"und/zxx {int(low.flag_not_a_language.sum())}) | macro-mapped {int(low.macro_code.notna().sum())}")
    print(sizes.pivot_table(index="tier", columns="labeling", values="pool_unique_ids").to_string())


if __name__ == "__main__":
    main()
