"""W4: MURI-IT rows whose dataset config language differs from their GlotLID (v3) label.

Step 1 [network]: find the MURI-IT config of every MURI-IT row of a pool (pinned revision, streaming;
         Tulu 3 is not touched) -> audit/results/acl2027/W4/muri_configs_<pool>.csv
Step 2 [CPU]: config language vs GlotLID label with counts; A5c tier under each; and, if any row
         changes tier, the 5% tier ratios of every selector with the config language used instead.

    python -m audit.labels.muri_config_check --find      # step 1 (once)
    python -m audit.labels.muri_config_check             # step 2
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/results/acl2027/W4"
POOL = "audit/stageb/data/pilot_pool.jsonl"


def find_configs(pool_path: str = POOL, out_csv: str = f"{OUT}/muri_configs_controlled_10842.csv"):
    from audit.metadata.rebuild_pools import msg_sha, rebuild
    rows = [json.loads(l) for l in open(P(pool_path), encoding="utf-8") if l.strip()]
    ids = [dict(pool_row_idx=i, id=str(r["id"]), origin="muri", muri_config_hint=r.get("language", ""),
                msg_sha=msg_sha(r["messages"])) for i, r in enumerate(rows) if str(r["id"]).startswith("muri:")]
    lang = pd.read_parquet(P("audit/stageb/data/metadata_pilot.parquet")).drop_duplicates("id").set_index("id").language
    _, rep = rebuild(ids, tulu_iter=iter([]))
    os.makedirs(P(OUT), exist_ok=True)
    with open(P(out_csv), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "glotlid_label", "muri_config"])
        for i in dict.fromkeys(r["id"] for r in ids):
            w.writerow([i, lang.get(i, ""), rep["muri_config_of"].get(i, "NOT_FOUND")])
    print(f"configs found for {len(rep['muri_config_of'])} of {len({r['id'] for r in ids})} MURI-IT ids; "
          f"missing {rep['missing']}, checksum mismatches {rep['checksum_mismatch']}")


def analyse(cfg_csv: str = f"{OUT}/muri_configs_controlled_10842.csv"):
    from audit.labels.a5c_labels import extended_crosswalk
    from audit.labels.relabel import L2T_HEADLINE
    from audit.metrics.export_paper_tables import rr_table
    from audit.metrics.quality_ties_audit import load_audit_pool
    from audit.metrics.run_audit import build_tidy, load_selection
    c = pd.read_csv(P(cfg_csv), dtype=str, keep_default_na=False)
    d = load_audit_pool()                                     # A5c labels, resource_bucket = headline tier
    tier = d.drop_duplicates("id").set_index("id")[f"tier_{L2T_HEADLINE}"]
    xw, added = extended_crosswalk(set(c.muri_config) - {"NOT_FOUND"})
    c["tier_glotlid"] = c.id.map(tier)
    c["tier_config"] = c.muri_config.map(xw)
    diff = c[c.glotlid_label != c.muri_config].copy()
    pairs = diff.groupby(["muri_config", "glotlid_label", "tier_config", "tier_glotlid"]).size().rename("n").reset_index() \
        .sort_values("n", ascending=False)
    pairs["tier_changes"] = pairs.tier_config != pairs.tier_glotlid
    pairs.to_csv(P(OUT, "config_vs_glotlid.csv"), index=False)
    if len(added):
        added.to_csv(P(OUT, "crosswalk_added_for_configs.csv"), index=False)
    n_change = int(pairs.loc[pairs.tier_changes, "n"].sum())
    facts = dict(muri_ids=len(c), config_differs=len(diff), tier_changes=n_change,
                 not_found=int((c.muri_config == "NOT_FOUND").sum()))
    if n_change:
        sels = [load_selection(f, dict(zip(d.pool_row_idx, d.id))) for f in sorted(glob.glob(P("audit/results/pilot_selections/*.json")))]
        newtier = c.set_index("id").tier_config
        v = d.assign(resource_bucket=[newtier.get(i, t) if s == "muri" else t
                                      for i, s, t in zip(d.id, d.source, d.resource_bucket)])
        rr = lambda df: rr_table(build_tidy(df, sels, ["resource_bucket"], counting="unique"))
        a, b = rr(d), rr(v)
        m = a.merge(b, on=["selector", "axis", "group", "budget"], how="outer", suffixes=("_glotlid", "_config"))
        m = m[(m.budget - 0.05).abs() < 1e-9]
        m["delta"] = m.representation_ratio_config - m.representation_ratio_glotlid
        m.sort_values("delta", key=abs, ascending=False).to_csv(P(OUT, "rr5_tier_config_variant.csv"), index=False)
        top = m.loc[m.delta.abs().idxmax()]
        facts["largest_rr5_change"] = {k: (float(top[k]) if isinstance(top[k], float) else str(top[k]))
                                       for k in ["selector", "group", "representation_ratio_glotlid",
                                                 "representation_ratio_config", "delta"]}
        facts["pool_unique_by_tier"] = {"glotlid": d.drop_duplicates("id").resource_bucket.value_counts().to_dict(),
                                        "config": v.drop_duplicates("id").resource_bucket.value_counts().to_dict()}
    json.dump(facts, open(P(OUT, "facts.json"), "w"), indent=2)
    pd.set_option("display.width", 200)
    print(pairs.to_string(index=False))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--find", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    find_configs() if a.find else analyse()
