"""B1-h: human-check sheets for MURI-IT fluency (Amharic vs English/Afrikaans).

The step asked for the samples from the 10,842 audit pool, but that pool holds no MURI-IT Amharic, English or
Afrikaans rows (its 816 MURI-IT rows are aym, ceb, bod, bre, bak, dzo, smo, gla, ...), under the config labels and
under GlotLID alike. So the rows are drawn straight from MURI-IT at the pinned revision, the way the B1 MURI-IT pool
drew them: each config streamed with shuffle(seed=0, buffer_size=2000), empty and duplicate rows skipped, ids minted as
"muri:" + sha256(input + "\\n\\n" + output)[:24]. Amharic: the first 50 rows of `amh`. English or Afrikaans: the first
25 of `eng` and the first 25 of `afr`.

Annotation sheets (blank columns for the rater): id, language, instruction, output,
  instruction_fluent (1 = broken, 2 = understandable with errors, 3 = fluent), output_matches_instruction (yes/no), notes.
A separate key (not for raters, to keep the scores blind) records the MURI-IT dataset/subdataset of each row and, for
rows that are in the B1 MURI-IT pool, their Judge rating, response loss and IFD.

    python -m audit.labels.sample_b1h
Writes audit/results/acl2027/B1-h/: sheet_amharic.csv, sheet_english_afrikaans.csv, key_not_for_raters.csv, README.md
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/results/acl2027/B1-h"
SEED = 0
PLAN = {"sheet_amharic.csv": [("amh", 50)], "sheet_english_afrikaans.csv": [("eng", 25), ("afr", 25)]}
SHEET_COLS = ["id", "language", "instruction", "output", "instruction_fluent", "output_matches_instruction", "notes"]
B1_SCORES = "audit/results/acl2027/B1/muri/scores.csv"


def draw(config: str, n: int, seed: int = SEED, stream=None) -> list[dict]:
    """First n valid rows of a MURI-IT config in B1's seeded shuffle order."""
    from audit.metadata.rebuild_pools import MURI, MURI_REVISION, mint_muri_id
    if stream is None:
        from datasets import load_dataset
        stream = load_dataset(MURI, config, split="train", streaming=True, revision=MURI_REVISION).shuffle(
            seed=seed, buffer_size=2000)
    got, seen = [], set()
    for ex in stream:
        inp, out = (ex.get("input") or "").strip(), (ex.get("output") or "").strip()
        mid = mint_muri_id(inp, out)
        if not inp or not out or mid in seen:
            continue
        seen.add(mid)
        got.append(dict(id=mid, language=config, instruction=inp, output=out,
                        dataset_name=ex.get("dataset_name"), subdataset_name=ex.get("subdataset_name")))
        if len(got) >= n:
            break
    assert len(got) == n, f"{config}: only {len(got)} valid rows"
    return got


def build(out: str = OUT) -> dict:
    os.makedirs(P(out), exist_ok=True)
    b1 = pd.read_csv(P(B1_SCORES)) if os.path.exists(P(B1_SCORES)) else pd.DataFrame(columns=["id"])
    keys, counts = [], {}
    for fname, parts in PLAN.items():
        rows = [r for cfg, n in parts for r in draw(cfg, n)]
        sheet = pd.DataFrame(rows)
        for c in ("instruction_fluent", "output_matches_instruction", "notes"):
            sheet[c] = ""
        sheet[SHEET_COLS].to_csv(P(out, fname), index=False, encoding="utf-8-sig")   # BOM: Excel opens UTF-8 right
        k = sheet[["id", "language", "dataset_name", "subdataset_name"]].assign(sheet=fname)
        keys.append(k.merge(b1[[c for c in ("id", "judge_score", "ppl_nll", "ifd_score") if c in b1]], on="id", how="left")
                    .assign(in_b1_pool=lambda x: x.id.isin(b1.id)))
        counts[fname] = sheet.language.value_counts().to_dict()
    pd.concat(keys, ignore_index=True).to_csv(P(out, "key_not_for_raters.csv"), index=False, encoding="utf-8-sig")
    return counts


if __name__ == "__main__":
    print(build())
