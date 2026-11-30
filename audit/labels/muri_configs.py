"""MURI-IT config language of every MURI-IT row in the three pools -> audit/configs/muri_row_configs.csv.

Sources, in priority order:
  1. W4: streamed from MURI-IT at the pinned revision (4987fc82); each row is looked for in the
     config matching its own GlotLID label first (acl2027/W4/muri_configs_controlled_10842.csv).
     Covers every MURI-IT row of the 10,842 pool and the 834 of them reused in the 24,477 pool.
  2. Build configs: rows injected by build_concentrated_pool (24,477) and build_stagec_pool
     (37,090) were drawn from one known config per target language (round4_decisive.json
     `muri_configs` = build_stagec_pool.MURI_CONFIG: plt from the Malagasy config `mlg`, the
     others from their own code), keeping only rows GlotLID assigned to that language.

    python -m audit.labels.muri_configs        # (re)build the table; fails on a conflict or a gap
"""
from __future__ import annotations

import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/configs/muri_row_configs.csv"
W4 = "audit/results/acl2027/W4/muri_configs_controlled_10842.csv"
POOL_MD = {"10842": "audit/stageb/data/metadata_pilot.parquet",
           "24477": "audit/results/stageb/gemma-3-4b-pt/round4/pools/concentrated_metadata.parquet",
           "37090": "audit/results/stagec/phase1/pools/stagec_metadata.parquet"}


def build() -> pd.DataFrame:
    from audit.stagec.build_stagec_pool import MURI_CONFIG
    r4 = json.load(open(P("audit/configs/round4_decisive.json"), encoding="utf-8"))["muri_configs"]
    assert r4 == MURI_CONFIG, "Round-4 and Stage C injection configs differ"
    w4 = pd.read_csv(P(W4), dtype=str, keep_default_na=False)
    assert (w4.muri_config != "NOT_FOUND").all()
    rows = {i: (c, "streamed at pinned revision 4987fc82 (W4)") for i, c in zip(w4.id, w4.muri_config)}
    gaps, conflicts = [], []
    for pool, path in POOL_MD.items():
        md = pd.read_parquet(P(path))
        for i, lang in md[md.source == "muri"].drop_duplicates("id")[["id", "language"]].itertuples(index=False):
            if i in rows:
                if pool != "10842" and lang in MURI_CONFIG and rows[i][0] != MURI_CONFIG[lang] and \
                        not rows[i][1].startswith("streamed"):
                    conflicts.append((pool, i, lang, rows[i][0]))
                continue
            if lang in MURI_CONFIG:
                rows[i] = (MURI_CONFIG[lang], f"build config ({'round4_decisive.json' if pool == '24477' else 'build_stagec_pool.MURI_CONFIG'})")
            else:
                gaps.append((pool, i, lang))
    if gaps or conflicts:
        raise SystemExit(f"gaps {gaps[:5]} (n={len(gaps)}), conflicts {conflicts[:5]} (n={len(conflicts)})")
    t = pd.DataFrame([dict(id=i, muri_config=c, basis=b) for i, (c, b) in rows.items()]).sort_values("id")
    t.to_csv(P(OUT), index=False)
    return t


if __name__ == "__main__":
    t = build()
    print(f"{len(t)} MURI-IT ids -> {OUT}; by basis: {t.basis.value_counts().to_dict()}")
    print("configs:", t.muri_config.value_counts().head(15).to_dict())
