"""C1 [SERVER, CPU + network]: a 100k correction pool, built like the 37,090 Stage C pool.

  base     reservoir sample of allenai/tulu-3-sft-mixture (seeded), rows in the 7 target languages
           dropped, trimmed to N_total - 7 * n_inject
  inject   n_inject native MURI-IT rows per target language (build_stagec_pool.collect_muri)
  labels   language = PINNED GlotLID v3 (not LanguageIdentifier, which now loads v4);
           resource tier = A5c headline labeling (lang2tax_flagged_to_unidentified)

Default n_inject = 1,100 per language, the same absolute dose as the 37,090 pool (target share
7.7% instead of 20.8%). `--keep_share` scales n_inject to keep the 37,090 pool's 20.8% share
(2,966 per language), if MURI-IT has that many rows after language ID.

    python -m audit.stagec.build_pool_100k --dry_run      # print the size plan only
    python -m audit.stagec.build_pool_100k                # build -> audit/results/stagec/c1_100k/pools/
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os

DECISIVE = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]
OUT_DIR = "audit/results/stagec/c1_100k/pools"
STAGEC_SHARE = 0.2076           # 37,090 pool: 7,700 / 37,090


def plan_sizes(n_total: int = 100_000, n_inject: int = 1100, n_langs: int = 7, drop_rate: float = 0.03,
               keep_share: bool = False) -> dict:
    """Base target and the Tulu sample to draw (oversampled for the dropped target-language rows)."""
    if keep_share:
        n_inject = int(round(STAGEC_SHARE * n_total / n_langs))
    base_target = n_total - n_langs * n_inject
    if base_target <= 0:
        raise ValueError("n_inject too large for n_total")
    return dict(n_total=n_total, n_inject=n_inject, base_target=base_target,
                sample_size=int(math.ceil(base_target / (1 - drop_rate))),
                target_share=round(n_langs * n_inject / n_total, 4))


def assemble(base: list[dict], injected: list[dict], base_target: int) -> list[dict]:
    """Trim base to base_target (keeps sample order: deterministic), append injected rows, set
    pool_row_idx = position, and check the invariants."""
    if len(base) < base_target:
        raise SystemExit(f"base has {len(base)} rows < target {base_target}: raise --drop_rate")
    pool = [dict(r) for r in base[:base_target]] + [dict(r) for r in injected]
    for i, r in enumerate(pool):
        r["pool_row_idx"] = i
    ids = [str(r["id"]) for r in pool]
    dup = [i for i, c in collections.Counter(ids).items() if c > 1]
    if dup:
        raise SystemExit(f"{len(dup)} duplicate ids, e.g. {dup[:3]}")
    return pool


def label_rows(rows: list[dict], lid) -> list[dict]:
    """Language by `lid` (pinned GlotLID v3), tier by A5c; writes resource_bucket and glotlid_conf."""
    import pandas as pd
    from audit.labels.a5c_labels import label_frame
    from audit.metadata.build_metadata import instruction_text
    for r in rows:
        if "glotlid_conf" not in r:                     # MURI-IT rows from collect_muri
            r["language"], r["glotlid_conf"] = lid.predict(instruction_text(r))
    md = pd.DataFrame([{k: r.get(k) for k in ("id", "source", "language", "glotlid_conf", "muri_config")} for r in rows])
    md, _ = label_frame(md)
    for r, t in zip(rows, md.resource_bucket):
        r["resource_bucket"] = t
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_total", type=int, default=100_000)
    ap.add_argument("--n_inject", type=int, default=1100)
    ap.add_argument("--keep_share", action="store_true")
    ap.add_argument("--drop_rate", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    plan = plan_sizes(a.n_total, a.n_inject, drop_rate=a.drop_rate, keep_share=a.keep_share)
    print(json.dumps(plan, indent=1))
    if a.dry_run:
        return
    import pandas as pd
    from audit.labels.a5c_labels import PinnedGlotLID
    from audit.metadata import pool_io
    from audit.metadata.build_metadata import SkillMapper, instruction_text
    from audit.stagec.build_stagec_pool import MURI_CONFIG, collect_muri, mint_muri_id, write_jsonl
    os.makedirs(a.out_dir, exist_ok=True)
    lid, sm = PinnedGlotLID(), SkillMapper("audit/configs/dataset_to_skill.json")
    raw_path = os.path.join(a.out_dir, f"tulu_base_{plan['sample_size']}.jsonl")
    pool_io.materialize_pilot_pool("allenai/tulu-3-sft-mixture", raw_path, plan["sample_size"], a.seed, strategy="reservoir")
    raw = pool_io.read_pool(raw_path)
    src_key = pool_io.detect_source_key(raw[0])
    base, dropped = [], collections.Counter()
    for ex in raw:
        instr = instruction_text(ex)
        iso, prob = lid.predict(instr)
        if iso in DECISIVE:
            dropped[iso] += 1
            continue
        src = ex.get(src_key, "<MISSING>")
        base.append({"messages": ex["messages"], "id": str(ex.get("id") or mint_muri_id(instr, "")), "source": src,
                     "skill_label": sm.map(src), "language": iso, "glotlid_conf": prob, "quality_score": 1.0,
                     "is_clean": True, "is_noised": False})
    base_ids = {r["id"] for r in base}
    injected, checksums = [], {}
    for iso in DECISIVE:
        rows = collect_muri(iso, MURI_CONFIG[iso], plan["n_inject"], base_ids, lid, max_scan=max(60000, 40 * plan["n_inject"]))
        if len(rows) < plan["n_inject"]:
            raise SystemExit(f"{iso}: only {len(rows)} MURI-IT rows (< {plan['n_inject']})")
        for r in rows:
            r["muri_config"] = MURI_CONFIG[iso]           # W5 headline: MURI-IT rows take their config language
        injected += rows
        checksums[iso] = hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest()[:16]
    pool = label_rows(assemble(base, injected, plan["base_target"]), lid)
    write_jsonl(os.path.join(a.out_dir, "pool.jsonl"), pool)
    cols = ["pool_row_idx", "id", "source", "skill_label", "language", "glotlid_conf", "resource_bucket",
            "quality_score", "is_clean", "is_noised"]
    md = pd.DataFrame([{c: r.get(c) for c in cols} for r in pool])
    md.to_parquet(os.path.join(a.out_dir, "metadata.parquet"), index=False)
    manifest = dict(plan, seed=a.seed, base_dropped_target_lang=dict(dropped), pool_size=len(pool),
                    tiers=md.resource_bucket.value_counts().to_dict(), id_checksums=checksums,
                    glotlid="v3 (pinned, audit/configs/glotlid_pin.json)", labels="A5c lang2tax_flagged_to_unidentified")
    json.dump(manifest, open(os.path.join(a.out_dir, "manifest.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in manifest.items() if k != "id_checksums"}, indent=1))


if __name__ == "__main__":
    main()
