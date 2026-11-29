"""Re-select the quality ("Judge") cells with a chosen tie-break (B6).

The only thing that changes from the trained selections is the order of tied rows
(audit.selectors.tie_break). Everything else is the original code path:

  24,477 Round-4 pool   rank_by_score over pool_row_idx (the R4 quality selector = plain top-k
                        of the 1-5 judge score; pool order reproduces the trained R4 selections,
                        A4b), then the R4 materializer's join (first valid row per unique id).
  37,090 Stage C pool   stagec.rarity_aware.rarity_aware_select over the pool with tied rows
                        reordered (tie_break.reorder_rows), with materialize_matrix's settings:
                        quality gate on, N_abs = 500 (language) / n_abs_by_axis.json (skill),
                        protected set by rule (qualifying_groups) restricted to the focus groups.

Judge scores: A2c/derived/scores_N24477.csv and A2b/derived/scores_N37090.csv (the server's
judge scores, verified in A4b to reproduce the trained selections).
"""
from __future__ import annotations

import collections
import json
import os

import pandas as pd

from audit.selectors.tie_break import rank_by_score, reorder_rows

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
DECISIVE = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]
MOVABLE_SKILLS = ["math", "instruction_following", "multilingual"]
R4 = "audit/results/stageb/gemma-3-4b-pt/round4"
R4_POOL, R4_MD = f"{R4}/pools/concentrated_pool.jsonl", f"{R4}/pools/concentrated_metadata.parquet"
R4_SCORES = "audit/results/acl2027/A2c/derived/scores_N24477.csv"
SC_POOL = "audit/results/stagec/phase1/pools/stagec_pool.jsonl"
SC_SCORES = "audit/results/acl2027/A2b/derived/scores_N37090.csv"
SC_SUBSETS = "audit/results/stagec/phase2/matrix/subsets_wave1"          # trained pool-order quality cells


def read_jsonl(path):
    return [json.loads(l) for l in open(P(path), encoding="utf-8") if l.strip()]


# --------------------------------------------------------------------------- 24,477
class R4Pool:
    def __init__(self):
        self.md = pd.read_parquet(P(R4_MD)).sort_values("pool_row_idx").reset_index(drop=True)
        sc = pd.read_csv(P(R4_SCORES)).set_index("pool_row_idx").loc[self.md.pool_row_idx]
        assert (sc.id.astype(str).to_numpy() == self.md.id.astype(str).to_numpy()).all()
        self.scores = dict(zip(self.md.pool_row_idx, sc.judge_score.astype(float)))
        self.idx2id = dict(zip(self.md.pool_row_idx, self.md.id.astype(str)))
        self._rows = None

    def select(self, budget: float, tie_break: str = "pool_order", seed: int = 0) -> list[str]:
        """Selected ids in rank order (the content of an R4 selection JSON's selected_ids)."""
        k = round(budget * len(self.md))
        ranked = rank_by_score(self.scores, tie_break=tie_break, seed=seed, pool_keys=list(self.md.pool_row_idx))
        return [self.idx2id[i] for i in ranked[:k]]

    def subset_rows(self, ids: list[str]) -> list[dict]:
        """materialize_round4's join: unique ids, first VALID pool row per id, rank order."""
        from audit.stageb.materialize_round4 import valid
        if self._rows is None:
            by_id, invalid = {}, set()
            for r in read_jsonl(R4_POOL):
                i = str(r.get("id"))
                if i in by_id or i in invalid:
                    continue
                (by_id.__setitem__(i, r) if valid(r) else invalid.add(i))
            self._rows = by_id
        return [self._rows[i] for i in dict.fromkeys(ids) if i in self._rows]

    def trained_selection(self, budget: float):
        p = P(R4, "selections", f"quality__b{budget:g}__s0.json")
        return [str(i) for i in json.load(open(p))["selected_ids"]] if os.path.exists(p) else None


# --------------------------------------------------------------------------- 37,090
class StageCPool:
    def __init__(self):
        self.pool = read_jsonl(SC_POOL)
        s = pd.read_csv(P(SC_SCORES))
        self.scores = dict(zip(s.id.astype(str), s.judge_score.astype(float)))
        self.id2row = {str(r["id"]): r for r in self.pool}

    def select(self, axis: str, floor: str, budget: float, tie_break: str = "pool_order", seed: int = 0) -> dict:
        """materialize_matrix's quality cell with tied rows reordered. Returns the wrapper's dict
        (selected_ids, total, overflow, ...) plus `protected`."""
        from audit.stagec.rarity_aware import load_nabs, qualifying_groups, rarity_aware_select
        pool = reorder_rows(self.pool, tie_break, seed)
        k = round(budget * len(pool))
        n_abs = load_nabs("skill") if axis == "skill" else 500
        protected = None
        if floor in ("absolute", "hybrid"):
            qual, _ = qualifying_groups(pool, self.scores, True, k, n_abs=n_abs, group_key=axis, quality_gate=True)
            focus = MOVABLE_SKILLS if axis == "skill" else DECISIVE
            protected = [g for g in qual if g in focus]
        r = rarity_aware_select(pool, self.scores, True, k, floor_mode=floor, n_abs=n_abs,
                                group_key=(axis if floor != "none" else "language"), quality_gate=True,
                                protected_groups=protected)
        return dict(r, protected=protected, k=k)

    def subset_rows(self, ids):
        return [self.id2row[i] for i in ids]

    def trained_selection(self, axis, floor, budget):
        p = P(SC_SUBSETS, f"{cell_name_c(axis, floor, budget, 'quality')}__s0.jsonl")
        return [str(json.loads(l)["id"]) for l in open(p, encoding="utf-8")] if os.path.exists(p) else None


def cell_name_c(axis, floor, budget, selector="quality"):
    bp = f"{int(round(budget * 100)):02d}"                     # materialize_matrix.cell_name
    return f"{selector}__none__b{bp}" if floor == "none" else f"{selector}__{axis}__{floor}__b{bp}"


# --------------------------------------------------------------------------- counts
def language_counts(rows: list[dict], key: str = "language") -> dict:
    c = collections.Counter(r.get(key) for r in rows)
    out = {l: int(c.get(l, 0)) for l in DECISIVE}
    out["ALL_TARGET"] = sum(out.values())
    return out


def skill_counts(rows: list[dict]) -> dict:
    c = collections.Counter(r.get("skill_label") for r in rows)
    return {f"skill_{s}": int(c.get(s, 0)) for s in MOVABLE_SKILLS}
