"""B1 [SERVER]: single-source pools with A5c labels, then the eight selectors and the audit.

Within one source, every resource tier shares the same data-generation process, so a tier gap
cannot come from mixing sources (the MURI-IT vs Tulu-3 confound in the 10,842 pool).

Per source (default: Tulu-3's Aya and WildChat subsets, both multilingual):
  1. build   reservoir-sample N rows of that source from allenai/tulu-3-sft-mixture (seeded),
             label language with the PINNED GlotLID v3 and resource tier with the A5c headline
             labeling (lang2tax_flagged_to_unidentified); write pool.jsonl + metadata.parquet
             (pool_row_idx == position).                                              [CPU]
  2. stage_a run_stage_a on the pool (random, perplexity x3, IFD, RDS+, SemDeDup, quality). [GPU]
  3. audit   representation ratio per A5c tier and per language, unique ids, 5 budgets.   [CPU]

    python -m audit.experiments.run_b1 --dry_run          # build the pools only, print tier counts
    python -m audit.experiments.run_b1                     # build + stage_a + audit (one GPU)

Results -> audit/results/acl2027/B1/<name>/ (pool_composition.csv, rr_unique.csv, crosswalk_added.csv).
Pools, caches and selections -> audit/results/b1/<name>/.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys

OUT = "audit/results/acl2027/B1"
WORK = "audit/results/b1"
SOURCES = {"aya": "ai2-adapt-dev/tulu_v3.9_aya_100k", "wildchat": "ai2-adapt-dev/tulu_v3.9_wildchat_100k"}
N_DEFAULT = 10842


def reservoir(iterable, n: int, seed: int, keep=lambda ex: True) -> list:
    """Uniform sample of n items among those with keep(item), in one pass (Algorithm R)."""
    rng = random.Random(seed)
    out, seen = [], 0
    for ex in iterable:
        if not keep(ex):
            continue
        seen += 1
        if len(out) < n:
            out.append(ex)
        else:
            j = rng.randrange(seen)
            if j < n:
                out[j] = ex
    return out


def build_pool(examples: list[dict], source: str, lid, skill_mapper=None):
    """Rows + metadata for one single-source pool, A5c-labelled. `lid.predict(text) -> (iso, prob)`."""
    import pandas as pd
    from audit.labels.a5c_labels import label_frame
    from audit.metadata.build_metadata import instruction_text
    rows = []
    for i, ex in enumerate(examples):
        iso, prob = lid.predict(instruction_text(ex))
        rows.append({"messages": ex["messages"], "id": str(ex.get("id") or f"{source}:{i}"), "source": source,
                     "skill_label": skill_mapper.map(source) if skill_mapper else "multilingual",
                     "language": iso, "glotlid_conf": prob, "quality_score": 1.0,
                     "is_clean": True, "is_noised": False, "pool_row_idx": i})
    md = pd.DataFrame([{k: v for k, v in r.items() if k != "messages"} for r in rows])
    md, added = label_frame(md)
    for r, t in zip(rows, md.resource_bucket):
        r["resource_bucket"] = t
    assert md.id.is_unique, "duplicate ids in a single-source pool"
    assert (md.pool_row_idx.to_numpy() == range(len(md))).all()
    return rows, md, added


def stream_source(source: str, n: int, seed: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("allenai/tulu-3-sft-mixture", split="train", streaming=True)
    return reservoir(ds, n, seed, keep=lambda ex: ex.get("source") == source)


def audit(name: str, md_path: str, sel_dir: str):
    import glob
    import pandas as pd
    from audit.metrics.export_paper_tables import rr_table
    from audit.metrics.run_audit import build_tidy, load_selection
    md = pd.read_parquet(md_path)
    sels = [load_selection(f, dict(zip(md.pool_row_idx, md.id))) for f in sorted(glob.glob(f"{sel_dir}/*.json"))]
    t = rr_table(build_tidy(md, sels, ["resource_bucket", "language"], counting="unique"))
    t.to_csv(f"{OUT}/{name}/rr_unique.csv", index=False)
    print(f"[{name}] audit: {len(sels)} selections -> {OUT}/{name}/rr_unique.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), help=f"names from {list(SOURCES)}")
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", nargs="+", default=["build", "stage_a", "audit"])
    ap.add_argument("--dry_run", action="store_true", help="build only")
    a = ap.parse_args()
    steps = ["build"] if a.dry_run else a.steps
    from audit.metadata.build_metadata import SkillMapper
    for name in a.sources:
        src = SOURCES[name]
        wd, od = f"{WORK}/{name}", f"{OUT}/{name}"
        os.makedirs(wd, exist_ok=True)
        os.makedirs(od, exist_ok=True)
        pool_p, md_p, sel_d = f"{wd}/pool.jsonl", f"{wd}/metadata.parquet", f"{wd}/selections"
        if "build" in steps and not os.path.exists(md_p):
            from audit.labels.a5c_labels import PinnedGlotLID
            ex = stream_source(src, a.n, a.seed)
            rows, md, added = build_pool(ex, src, PinnedGlotLID(), SkillMapper("audit/configs/dataset_to_skill.json"))
            with open(pool_p, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            md.to_parquet(md_p, index=False)
            if len(added):
                added.to_csv(f"{od}/crosswalk_added.csv", index=False)
            comp = md.drop_duplicates("id").groupby(["resource_bucket", "language"]).size().rename("n").reset_index()
            comp.to_csv(f"{od}/pool_composition.csv", index=False)
            print(f"[{name}] {len(md)} rows; tiers: {md.resource_bucket.value_counts().to_dict()}; "
                  f"{len(added)} new codes crosswalked on the fly")
        if "stage_a" in steps:
            subprocess.run([sys.executable, "-m", "audit.experiments.run_stage_a", "--pool", pool_p, "--metadata", md_p,
                            "--selections_dir", sel_d, "--work_root", wd], check=True)
        if "audit" in steps:
            audit(name, md_p, sel_d)


if __name__ == "__main__":
    main()
