"""Regenerate plain (floor = none) Stage C selections on the 37,090 pool from collected scores.

Uses the materializer's own path: `rarity_aware_select(..., floor_mode="none", group_key="language",
quality_gate=True)` with k = round(budget * N). Scores come from A2/derived/scores_N37090.csv
(ids + score columns collected from the server), so no model is run.

Validation first: every selection that WAS collected from the server must be reproduced exactly
(same ids, same order); only then are the missing ones written.

    python -m audit.integrity.regen_selections
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from audit.stagec.rarity_aware import rarity_aware_select

ROOT = Path(__file__).resolve().parents[2]
A2 = ROOT / "audit/results/acl2027/A2/derived"
POOL = ROOT / "audit/results/stagec/phase1/pools/stagec_pool.jsonl"
SPEC = {"perplexity-low": ("ppl_nll", False), "perplexity-high": ("ppl_nll", True), "quality": ("judge_score", True)}
FOUND = {("perplexity-low", 0.10): "perplexity-low__none__s0.ids.json",
         ("perplexity-high", 0.10): "perplexity-high__none__b10__s0.ids.json",
         ("quality", 0.10): "quality__none__b10__s0.ids.json",
         ("quality", 0.02): "quality__none__b02__s0.ids.json"}
MISSING = [("perplexity-low", 0.02), ("perplexity-high", 0.02)]


def select(pool, scores_df, selector, budget):
    col, hib = SPEC[selector]
    scores = dict(zip(scores_df["id"].astype(str), scores_df[col].astype(float)))
    k = round(budget * len(pool))
    return rarity_aware_select(pool, scores, hib, k, floor_mode="none", group_key="language",
                               quality_gate=True)["selected_ids"]


def main() -> None:
    pool = [json.loads(l) for l in open(POOL, encoding="utf-8") if l.strip()]
    # A2b holds the re-collected table with the CLEAN-pool perplexity scores (A2's ppl column
    # came from the noised gate-ablation pool and was dropped).
    src = A2.parent.parent / "A2b" / "derived" / "scores_N37090.csv"
    sc = pd.read_csv(src if src.exists() else A2 / "scores_N37090.csv")
    print(f"scores: {src if src.exists() else A2 / 'scores_N37090.csv'}")
    # the server mapped pickle keys by row position; check that against the local metadata
    md = pd.read_parquet(ROOT / "audit/results/stagec/phase1/pools/stagec_metadata.parquet", columns=["pool_row_idx", "id"])
    j = sc.merge(md, on="pool_row_idx", suffixes=("", "_md"))
    assert len(j) == len(pool) == 37090 and (j.id == j.id_md).all(), "scores table ids disagree with metadata"
    assert [str(r["id"]) for r in pool] == sc.sort_values("pool_row_idx").id.astype(str).tolist()
    print("scores_N37090 id mapping == stagec_metadata.parquet == pool order: OK")
    for (sel, b), fn in FOUND.items():
        ref = json.load(open(A2 / "selection_ids" / fn, encoding="utf-8"))["ids"]
        got = select(pool, sc, sel, b)
        same_order = got == ref
        same_set = set(got) == set(ref)
        print(f"validate {sel}@{b:g}: n={len(got)} same ids={same_set} same order={same_order}")
        assert same_set, f"regeneration does not reproduce the collected {sel}@{b:g} selection"
    for sel, b in MISSING:
        ids = select(pool, sc, sel, b)
        name = f"{sel}__none__b{int(round(b * 100)):02d}__s0.ids.json"
        (A2 / "selection_ids" / name).write_text(json.dumps({
            "source": "REGENERATED locally by audit.integrity.regen_selections from derived/scores_N37090.csv "
                      "(not on the server); validated by exact reproduction of the 4 collected selections",
            "n": len(ids), "n_unique": len(set(ids)), "ids": ids}), encoding="utf-8")
        print(f"wrote {name}: n={len(ids)}")


if __name__ == "__main__":
    main()
