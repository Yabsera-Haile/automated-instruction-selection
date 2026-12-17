"""B1-h: human-check sheets for MURI-IT fluency (Amharic vs Afrikaans).

The 10,842 audit pool holds no MURI-IT Amharic or Afrikaans rows, so the rows come straight from MURI-IT at the pinned
revision, drawn the way the B1 MURI-IT pool drew them: each config streamed with shuffle(seed=0, buffer_size=2000),
empty and duplicate rows skipped, ids minted as "muri:" + sha256(input + "\\n\\n" + output)[:24].

  sheet_amharic.csv    every Amharic row of the B1 MURI-IT pool (30), then the next rows of the seed-0 `amh` stream
                       (stream order, rows not already in the sheet) up to 50.
  sheet_afrikaans.csv  same for `afr` (B1 has 20), MURI-IT's own reverse-instruction data only (dataset_name == "MRI").

B1 rows are found by id: the B1 pool's row labels are rebuilt from its round-robin write order
(audit.metrics.source_x_resource.rebuild_labels); a B1 row missing from the stream window aborts the build.

Sheet columns: id, language, instruction, output_preview (first 1,500 characters of the output), instruction_fluent,
output_matches_instruction, notes, output (full). The key (not for raters, keeps the scores blind) has dataset_name,
subdataset_name, in_b1_pool and the B1 Judge rating, response loss and IFD. UTF-8 with BOM (Excel shows the scripts).

    python -m audit.labels.sample_b1h
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/results/acl2027/B1-h"
SEED = 0
N = 50
PREVIEW = 1500
WINDOW = 5000                     # stream rows searched for the B1 ids (B1 drew <= 90 per config)
SHEETS = {"amh": ("sheet_amharic.csv", None), "afr": ("sheet_afrikaans.csv", "MRI")}
SHEET_COLS = ["id", "language", "instruction", "output_preview", "instruction_fluent", "output_matches_instruction",
              "notes", "output"]
B1_SCORES = "audit/results/acl2027/B1/muri/scores.csv"


def b1_rows() -> pd.DataFrame:
    """B1 MURI-IT pool: id, language (MURI-IT config), Judge / loss / IFD."""
    from audit.metrics.source_x_resource import labels
    s = pd.read_csv(P(B1_SCORES))
    lab, _ = labels("muri")
    return s.merge(lab, on="pool_row_idx")[["id", "language", "judge_score", "ppl_nll", "ifd_score"]]


def stream_rows(config: str, seed: int = SEED, limit: int = WINDOW, stream=None):
    """Valid unique rows of a MURI-IT config in B1's seeded shuffle order (at most `limit`)."""
    from audit.metadata.rebuild_pools import MURI, MURI_REVISION, mint_muri_id
    if stream is None:
        from datasets import load_dataset
        stream = load_dataset(MURI, config, split="train", streaming=True, revision=MURI_REVISION).shuffle(
            seed=seed, buffer_size=2000)
    seen = set()
    for ex in stream:
        inp, out = (ex.get("input") or "").strip(), (ex.get("output") or "").strip()
        mid = mint_muri_id(inp, out)
        if not inp or not out or mid in seen:
            continue
        seen.add(mid)
        yield dict(id=mid, language=config, instruction=inp, output=out,
                   dataset_name=ex.get("dataset_name"), subdataset_name=ex.get("subdataset_name"))
        if len(seen) >= limit:
            return


def sample(config: str, b1_ids: set, dataset_name: str | None, n: int = N, stream=None) -> tuple[list[dict], dict]:
    """B1 rows first (stream order), then the next stream rows, n in total; only `dataset_name` rows if given."""
    keep = lambda r: dataset_name is None or r["dataset_name"] == dataset_name
    rows, found = [], {}
    for r in stream_rows(config, stream=stream):
        rows.append(r)
        if r["id"] in b1_ids:
            found[r["id"]] = r
        if len(found) == len(b1_ids) and sum(keep(x) for x in rows if x["id"] not in b1_ids) >= n:
            break
    missing = b1_ids - set(found)
    assert not missing, f"{config}: {len(missing)} B1 rows not in the first {WINDOW} stream rows"
    b1_part = [r for r in rows if r["id"] in b1_ids and keep(r)]
    rest = [r for r in rows if r["id"] not in b1_ids and keep(r)]
    out = (b1_part + rest)[:n]
    assert len(out) == n, f"{config}: only {len(out)} rows"
    note = dict(b1_rows=len(b1_ids), b1_rows_used=len(b1_part), b1_rows_dropped_not_dataset=len(b1_ids) - len(b1_part),
                filled_from_stream=n - len(b1_part), stream_rows_read=len(rows))
    return out, note


def build(out: str = OUT) -> dict:
    os.makedirs(P(out), exist_ok=True)
    b1 = b1_rows()
    keys, notes = [], {}
    for cfg, (fname, ds) in SHEETS.items():
        rows, notes[cfg] = sample(cfg, set(b1[b1.language == cfg].id), ds)
        sheet = pd.DataFrame(rows)
        sheet["output_preview"] = sheet.output.str[:PREVIEW]
        for c in ("instruction_fluent", "output_matches_instruction", "notes"):
            sheet[c] = ""
        sheet[SHEET_COLS].to_csv(P(out, fname), index=False, encoding="utf-8-sig")
        k = sheet[["id", "language", "dataset_name", "subdataset_name"]].assign(sheet=fname)
        keys.append(k.merge(b1.drop(columns="language"), on="id", how="left").assign(in_b1_pool=lambda x: x.id.isin(b1.id)))
    key = pd.concat(keys, ignore_index=True)
    key[["sheet", "id", "language", "dataset_name", "subdataset_name", "in_b1_pool", "judge_score", "ppl_nll",
         "ifd_score"]].to_csv(P(out, "key_not_for_raters.csv"), index=False, encoding="utf-8-sig")
    old = P(out, "sheet_english_afrikaans.csv")
    if os.path.exists(old):
        os.remove(old)
    return notes


if __name__ == "__main__":
    print(build())
