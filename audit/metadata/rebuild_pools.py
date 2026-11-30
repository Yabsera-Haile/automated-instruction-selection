"""Rebuild the paper's pools from Tulu 3 and MURI-IT, given the shipped id lists.

The release ships, per pool, data/pool_ids/<pool>.csv with one row per pool row:
    pool_row_idx, id, origin (tulu | muri), muri_config_hint, msg_sha
  * Tulu-3 rows: `id` is the row id in allenai/tulu-3-sft-mixture; the row's messages are used
    verbatim.
  * MURI-IT rows: `id` = "muri:" + sha256(input + "\\n\\n" + output)[:24] (inject_muri / build_*_pool),
    messages = [user: input, assistant: output] (both stripped). `muri_config_hint` is the config
    to stream first; ids not found there are searched in every config (slow, rare).
  * msg_sha = sha256 of the messages JSON (sorted keys, UTF-8) -> every rebuilt row is verified.

    python -m audit.metadata.rebuild_pools --pool controlled      # 10,842 audit pool
    python -m audit.metadata.rebuild_pools --pool all              # + language (24,477) and correction (37,090)
    python -m audit.metadata.rebuild_pools --pool correction --noised   # + the gate-ablation variant

Output: data/pools/<pool>.jsonl (pool_row_idx == position) and a verification report. Rows the
upstream datasets no longer serve are reported, never invented.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os

POOLS = {"controlled": "controlled_10842", "language": "language_24477", "correction": "correction_37090"}
ID_DIR = "data/pool_ids"
OUT_DIR = "data/pools"
TULU = "allenai/tulu-3-sft-mixture"
MURI = "akoksal/muri"
# Hugging Face revisions the pools were built from (June-July 2026; both were already the latest
# commit then: Tulu 3 2024-12-02, MURI-IT 2024-09-20). Pinned so later dataset edits cannot change a row.
TULU_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"
MURI_REVISION = "4987fc82a54145caf778efec6a682863591be1f2"


def msg_sha(messages) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def mint_muri_id(inp: str, out: str) -> str:
    return "muri:" + hashlib.sha256((inp + "\n\n" + out).encode("utf-8")).hexdigest()[:24]


def write_id_list(pool_rows: list[dict], path: str, config_of=None) -> int:
    """Id list for a pool (rows in pool order). `config_of(row) -> MURI config hint`."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pool_row_idx", "id", "origin", "muri_config_hint", "msg_sha"])
        for i, r in enumerate(pool_rows):
            muri = str(r["id"]).startswith("muri:")
            w.writerow([i, r["id"], "muri" if muri else "tulu",
                        (config_of(r) if config_of else r.get("language", "")) if muri else "", msg_sha(r["messages"])])
    return len(pool_rows)


def read_id_list(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _hf_tulu():
    from datasets import load_dataset
    return load_dataset(TULU, split="train", streaming=True, revision=TULU_REVISION)


def _hf_muri(config):
    from datasets import load_dataset
    return load_dataset(MURI, config, split="train", streaming=True, revision=MURI_REVISION)


def _muri_configs():
    from datasets import get_dataset_config_names
    return get_dataset_config_names(MURI, revision=MURI_REVISION)


def _retry(fn, tries: int = 4, wait: float = 30.0):
    """Run fn(); retry transient network / server errors (HTTP 5xx, timeouts). A missing config
    (ValueError) is not retried."""
    import time
    for k in range(tries):
        try:
            return fn()
        except ValueError:
            raise
        except Exception as e:                                  # noqa: BLE001 - network stack varies
            if k == tries - 1:
                raise
            print(f"  retry {k + 1}/{tries - 1} after {type(e).__name__}: {str(e)[:120]}")
            time.sleep(wait * (k + 1))


def rebuild(id_rows: list[dict], tulu_iter=None, muri_iter=None, muri_configs=None, full_muri_scan=True,
            found: dict | None = None):
    """Return (rows in pool order, report). Sources are injectable for offline tests. `found` (id ->
    messages) carries rows already rebuilt (e.g. --resume); only the rest are searched."""
    muri_iter = muri_iter or _hf_muri
    need_t = {r["id"] for r in id_rows if r["origin"] == "tulu"}
    need_m = {r["id"] for r in id_rows if r["origin"] == "muri"}
    found = dict(found or {})
    config_of = {}                                              # MURI-IT id -> config it was found in
    if need_t - set(found):                                     # never stream Tulu 3 for nothing
        tulu_iter = tulu_iter if tulu_iter is not None else _hf_tulu()
        for ex in tulu_iter:
            i = str(ex.get("id"))
            if i in need_t and i not in found:
                found[i] = ex["messages"]
                if need_t <= set(found):
                    break
    hints = collections.OrderedDict()
    for r in id_rows:
        if r["origin"] == "muri" and r["id"] not in found:
            hints.setdefault(r["muri_config_hint"], set()).add(r["id"])

    def scan(config, wanted, accept):
        """Stream one config, keep rows in `accept`, stop once every id in `wanted` is found."""
        for ex in muri_iter(config):
            inp, out = (ex.get("input") or "").strip(), (ex.get("output") or "").strip()
            mid = mint_muri_id(inp, out)
            if mid in accept and mid not in found:
                found[mid] = [{"role": "user", "content": inp}, {"role": "assistant", "content": out}]
                config_of[mid] = config
            if wanted <= set(found):
                return

    def safe_scan(cfg, wanted, accept):
        try:
            _retry(lambda: scan(cfg, wanted, accept))
        except Exception as e:                                   # config absent upstream / gave up
            print(f"  MURI config {cfg!r}: {type(e).__name__}: {str(e).splitlines()[0][:100]}")

    # 1) each row's own (hinted) config, accepting only the rows hinted to it: a row that MURI-IT
    #    stores in several configs is attributed to its own config whenever it is there
    for cfg, ids in hints.items():
        safe_scan(cfg, ids, ids)
    left = need_m - set(found)
    if left and full_muri_scan:                                  # 2) every config, hinted ones included:
        for cfg in (muri_configs if muri_configs is not None else _retry(_muri_configs)):   # a hinted scan stops early
            safe_scan(cfg, left, left)
            left = need_m - set(found)
            if not left:
                break
    out, bad, missing = [], [], []
    for r in id_rows:
        m = found.get(r["id"])
        if m is None:
            missing.append(r["id"])
            continue
        if msg_sha(m) != r["msg_sha"]:
            bad.append(r["id"])
        out.append({"pool_row_idx": int(r["pool_row_idx"]), "id": r["id"], "messages": m})
    report = dict(rows_expected=len(id_rows), rows_rebuilt=len(out), missing=len(set(missing)),
                  checksum_mismatch=len(set(bad)), missing_ids=sorted(set(missing))[:50],
                  mismatch_ids=sorted(set(bad))[:50], muri_config_of=config_of)
    return out, report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", choices=list(POOLS) + ["all"], default="controlled")
    ap.add_argument("--noised", action="store_true", help="also write the correction pool's gate-ablation variant")
    ap.add_argument("--no_full_muri_scan", action="store_true")
    ap.add_argument("--id_dir", default=ID_DIR)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--resume", action="store_true", help="keep rows already in <out_dir>/<pool>.jsonl; search only the rest")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for p in (list(POOLS) if a.pool == "all" else [a.pool]):
        ids = read_id_list(os.path.join(a.id_dir, f"{POOLS[p]}.csv"))
        prev, old = {}, os.path.join(a.out_dir, f"{POOLS[p]}.jsonl")
        if a.resume and os.path.exists(old):
            prev = {r["id"]: r["messages"] for r in map(json.loads, open(old, encoding="utf-8")) if r}
            print(f"{p}: resuming with {len(prev)} rows already rebuilt")
        rows, rep = rebuild(ids, full_muri_scan=not a.no_full_muri_scan, found=prev)
        rows.sort(key=lambda r: r["pool_row_idx"])
        path = os.path.join(a.out_dir, f"{POOLS[p]}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rep.update(tulu_revision=TULU_REVISION, muri_revision=MURI_REVISION)
        json.dump(rep, open(os.path.join(a.out_dir, f"{POOLS[p]}_report.json"), "w"), indent=2)
        print(f"{p}: {rep['rows_rebuilt']}/{rep['rows_expected']} rows, missing {rep['missing']}, "
              f"checksum mismatches {rep['checksum_mismatch']} -> {path}")
        if p == "correction" and a.noised:
            import pandas as pd
            from audit.stagec.build_stagec_pool import NOISE_FRAC, make_noised
            md = pd.read_parquet(os.path.join("data", "metadata", f"{POOLS[p]}.parquet")).set_index("pool_row_idx")
            full = [dict(r, **{k: md.at[r["pool_row_idx"], k] for k in ("language", "source")}) for r in rows]
            noised, _ = make_noised(full, NOISE_FRAC, 42)
            with open(os.path.join(a.out_dir, f"{POOLS[p]}_noised.jsonl"), "w", encoding="utf-8") as f:
                for r in noised:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
