"""Representation ratios of trained / materialized subsets against their pool.

Uses `audit_metrics` counting (default "unique": unique example ids in numerator and
denominator). Read-only: pools and subset files are never modified.

Presets:
  r4_24477         Round-4 trained subsets (random s0, perplexity-low/high, quality @10%/25%)
                   vs the 24,477 concentrated pool.
  stagec_random    Stage C random @10% (seeds 0-2), regenerated exactly as
                   materialize_stagec_variants.py does (random.Random(seed).sample over the
                   quality-gated id list, k = round(0.1 * N)), vs the full 37,090 pool.

    python -m audit.metrics.subset_rr --preset r4_24477 --out <csv> [--counting unique|rows]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from audit.metrics import audit_metrics as M

RESULTS = Path(__file__).resolve().parents[1] / "results"
AXES = {"tier": "resource_bucket", "skill": "skill_label", "lang": "language"}


def rr_rows(pool_md: pd.DataFrame, subset_ids: list[str], axes: list[str], counting: str) -> list[dict]:
    rows = []
    for ax in axes:
        s = M.summarise(pool_md, subset_ids, AXES[ax], counting)
        for r in s.to_dict("records"):
            rows.append(dict(axis=ax, group=str(r["group"]), pool=int(r["pool_count"]),
                             kept=int(r["kept_count"]), rr=r["representation_ratio"]))
    return rows


def _read_ids(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [str(json.loads(line)["id"]) for line in f]


def r4_24477(counting: str) -> pd.DataFrame:
    base = RESULTS / "stageb/gemma-3-4b-pt/round4"
    md = pd.read_parquet(base / "pools/concentrated_metadata.parquet")
    out = []
    for b in (0.1, 0.25):
        for sel in ("random", "perplexity-low", "perplexity-high", "quality"):
            ids = _read_ids(base / f"subsets/{sel}__b{b:g}__s0.jsonl")
            n = len(set(ids)) if counting == "unique" else len(ids)
            for r in rr_rows(md, ids, ["tier", "skill"], counting):
                out.append(dict(budget=b, selector=sel, n_subset=n, **r))
    return pd.DataFrame(out)


def stagec_random(counting: str, seeds=(0, 1, 2), budget: float = 0.1) -> pd.DataFrame:
    from audit.stagec.rarity_aware import default_quality_gate
    with open(RESULTS / "stagec/phase1/pools/stagec_pool.jsonl", encoding="utf-8") as f:
        pool = [json.loads(line) for line in f]
    k = round(budget * len(pool))
    # Denominator = the full 37,090 pool (as in the A1 export); the sample is drawn from the
    # quality-gated id list exactly as materialize_stagec_variants.py does.
    md = pd.DataFrame([{"id": str(r["id"]), "resource_bucket": r.get("resource_bucket"),
                        "skill_label": r.get("skill_label"), "language": r.get("language")} for r in pool])
    ids = [str(r["id"]) for r in pool if default_quality_gate(r)]
    out = []
    for seed in seeds:
        sel = random.Random(seed).sample(ids, min(k, len(ids)))
        for r in rr_rows(md, sel, ["tier", "skill", "lang"], counting):
            out.append(dict(seed=seed, n_subset=len(set(sel)) if counting == "unique" else len(sel), **r))
    return pd.DataFrame(out)


PRESETS = {"r4_24477": r4_24477, "stagec_random": stagec_random}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--counting", choices=list(M.COUNTING_MODES), default=M.DEFAULT_COUNTING)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = PRESETS[a.preset](a.counting)
    t.to_csv(a.out, index=False)
    print(f"{a.preset} [{a.counting}]: {len(t)} rows -> {a.out}")


if __name__ == "__main__":
    main()
