"""A4b: actual (pool-order tie-break) quality selections vs 1,000 seeded random tie orders.

(a) 24,477 language pool, quality @10% / 25%   [needs A2c/derived/scores_N24477.csv - server]
(b) 37,090 correction pool, quality, no floor, @10% / 2%
(c) 37,090, quality, language-axis floors (proportional, absolute) @10% / 2%: do the ids that
    fill each target language's quota change?
(d) 10,842 audit pool: random-tie-break version of every quality RR (tiers, skills, all budgets)

Selections are made with the selectors' own code paths; the only change is the order of tied
rows (audit.selectors.tie_break). Ratios use unique example ids (A1c).

    python -m audit.metrics.tiebreak_counterfactual --n_seeds 1000 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "audit/results/acl2027/A4b"
TARGET = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]     # the 7 decisive languages
POOL37 = "audit/results/stagec/phase1/pools/stagec_pool.jsonl"
SC37 = "audit/results/acl2027/A2b/derived/scores_N37090.csv"
SC10 = "audit/results/acl2027/A2/derived/scores_N10842.csv"
MD10 = "audit/stageb/data/metadata_pilot.parquet"
R4 = "audit/results/stageb/gemma-3-4b-pt/round4"
SC24 = "audit/results/acl2027/A2c/derived/scores_N24477.csv"
P = lambda *a: os.path.join(ROOT, *a)


def summ(vals) -> dict:
    v = np.asarray(vals, float)
    return dict(random_mean=v.mean(), random_p025=np.percentile(v, 2.5), random_p975=np.percentile(v, 97.5))


# --------------------------------------------------------------------------- (b) + (c): 37,090
_POOL = _SCORES = None


def _init37():
    global _POOL, _SCORES
    _POOL = [json.loads(l) for l in open(P(POOL37), encoding="utf-8") if l.strip()]
    s = pd.read_csv(P(SC37))
    _SCORES = dict(zip(s.id.astype(str), s.judge_score.astype(float)))


def _select37(floor: str, budget: float, tie_break: str, seed: int) -> list[str]:
    from audit.selectors.tie_break import reorder_rows
    from audit.stagec.rarity_aware import qualifying_groups, rarity_aware_select
    pool = reorder_rows(_POOL, tie_break, seed)
    k = round(budget * len(pool))
    protected = None
    if floor == "absolute":
        qual, _ = qualifying_groups(pool, _SCORES, True, k, n_abs=500, group_key="language", quality_gate=True)
        protected = [g for g in qual if g in TARGET]
    return rarity_aware_select(pool, _SCORES, True, k, floor_mode=floor, n_abs=500,
                               group_key="language", quality_gate=True,
                               protected_groups=protected)["selected_ids"]


def _run37(args):
    floor, budget, seed = args
    return floor, budget, seed, _select37(floor, budget, "random", seed)


def part_bc(n_seeds: int, workers: int) -> pd.DataFrame:
    _init37()
    lang = {str(r["id"]): r.get("language") for r in _POOL}
    rated5 = {l: 0 for l in TARGET}
    for r in _POOL:
        if r.get("language") in rated5 and _SCORES.get(str(r["id"])) == 5:
            rated5[r["language"]] += 1
    cells = [("none", 0.10), ("none", 0.02), ("proportional", 0.10), ("absolute", 0.10),
             ("proportional", 0.02), ("absolute", 0.02)]
    actual = {c: _select37(c[0], c[1], "pool_order", 0) for c in cells}
    # check the pool-order runs against the selections collected from the server where we have them
    for (f, b), fn in {("none", 0.10): "quality__none__b10__s0", ("none", 0.02): "quality__none__b02__s0"}.items():
        ref = json.load(open(P("audit/results/acl2027/A2/derived/selection_ids", fn + ".ids.json")))["ids"]
        assert actual[(f, b)] == ref, f"pool_order does not reproduce {fn}"
    jobs = [(f, b, s) for f, b in cells for s in range(n_seeds)]
    res = {c: [] for c in cells}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init37) as ex:
        for f, b, s, sel in ex.map(_run37, jobs, chunksize=8):
            res[(f, b)].append(sel)
    rows = []
    for (f, b), sels in res.items():
        part = "b_no_floor" if f == "none" else "c_language_floor"
        act = actual[(f, b)]
        act_by = {l: {i for i in act if lang[i] == l} for l in TARGET}
        for l in TARGET + ["ALL_TARGET"]:
            in_l = (lambda i: lang[i] in TARGET) if l == "ALL_TARGET" else (lambda i, l=l: lang[i] == l)
            a_set = {i for i in act if in_l(i)}
            kept = [sum(1 for i in s if in_l(i)) for s in sels]
            changed = [len(a_set - {i for i in s if in_l(i)}) for s in sels]   # actual ids replaced
            rows.append(dict(part=part, pool="37,090", selector="quality", floor=f, budget=b, language=l,
                             metric="target_rows_kept", actual_pool_order=len(a_set), **summ(kept),
                             n_rated5_in_pool=(sum(rated5.values()) if l == "ALL_TARGET" else rated5[l])))
            rows.append(dict(part=part, pool="37,090", selector="quality", floor=f, budget=b, language=l,
                             metric="selected_ids_changed_vs_actual", actual_pool_order=0, **summ(changed),
                             share_seeds_with_any_change=float(np.mean([c > 0 for c in changed]))))
        whole = [len(set(act) - set(s)) for s in sels]
        rows.append(dict(part=part, pool="37,090", selector="quality", floor=f, budget=b, language="WHOLE_SELECTION",
                         metric="selected_ids_changed_vs_actual", actual_pool_order=0, **summ(whole),
                         share_seeds_with_any_change=float(np.mean([c > 0 for c in whole]))))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- shared: ranked top-k
def _topk_masks(scores: np.ndarray, ks: list[int], n_seeds: int, eligible: np.ndarray | None = None):
    """For seed s, yield (s, {k: boolean mask of selected rows}) with ties ordered by a random
    permutation (same permutation as tie_break.tie_order(range(n), 'random', s))."""
    import random
    n = len(scores)
    elig = np.ones(n, bool) if eligible is None else eligible
    for s in range(n_seeds):
        perm = list(range(n))
        random.Random(s).shuffle(perm)
        pos = np.empty(n, int)
        pos[np.array(perm)] = np.arange(n)            # position of each row in the tie order
        order = np.lexsort((pos, -scores))            # score desc, then tie order
        order = order[elig[order]]
        out = {}
        for k in ks:
            m = np.zeros(n, bool)
            m[order[:k]] = True
            out[k] = m
        yield s, out


# --------------------------------------------------------------------------- (d): 10,842
def part_d(n_seeds: int) -> pd.DataFrame:
    from audit.selectors.tie_break import rank_by_score
    md = pd.read_parquet(P(MD10)).sort_values("pool_row_idx").reset_index(drop=True)
    sc = pd.read_csv(P(SC10)).set_index("pool_row_idx").loc[md.pool_row_idx]
    scores = sc.judge_score.to_numpy(float)
    ids = md.id.to_numpy()
    budgets = [0.01, 0.05, 0.10, 0.25, 0.50]
    ks = [round(b * len(md)) for b in budgets]
    uid = pd.Series(ids).drop_duplicates()
    first = md.loc[uid.index]                          # one row per unique id (copies share labels)
    axes = {"resource_tier": "resource_bucket", "skill": "skill_label"}
    pool_u = {ax: first[col].astype(str).value_counts() for ax, col in axes.items()}
    n_u = len(first)

    def rr_for(mask: np.ndarray) -> dict:
        sel = md[mask].drop_duplicates("id")
        out = {}
        for ax, col in axes.items():
            kc = sel[col].astype(str).value_counts().reindex(pool_u[ax].index, fill_value=0)
            for g in pool_u[ax].index:
                out[(ax, g)] = ((kc[g] / len(sel)) / (pool_u[ax][g] / n_u), int(kc[g]), len(sel))
        return out

    # actual = pool order (verified against released selections)
    sdict = dict(zip(md.pool_row_idx, scores))
    ranked = rank_by_score(sdict)
    actual = {}
    for b, k in zip(budgets, ks):
        m = md.pool_row_idx.isin(set(ranked[:k])).to_numpy()
        ref = json.load(open(P(f"audit/results/pilot_selections/quality__b{b:g}__s0.json")))["selected_ids"]
        assert sorted(map(str, ref)) == sorted(md.set_index("pool_row_idx").loc[ranked[:k], "id"].astype(str)), b
        actual[b] = rr_for(m)
    acc = {b: {} for b in budgets}
    for s, masks in _topk_masks(scores, ks, n_seeds):
        for b, k in zip(budgets, ks):
            for key, v in rr_for(masks[k]).items():
                acc[b].setdefault(key, []).append(v)
    rows = []
    for b in budgets:
        for (ax, g), vals in acc[b].items():
            rr = [v[0] for v in vals]
            kept = [v[1] for v in vals]
            a = actual[b][(ax, g)]
            rows.append(dict(selector="quality", budget=b, axis=ax, group=g, pool_unique=int(pool_u[ax][g]),
                             rr_pool_order=a[0], kept_pool_order=a[1],
                             rr_random_mean=np.mean(rr), rr_random_p025=np.percentile(rr, 2.5),
                             rr_random_p975=np.percentile(rr, 97.5), kept_random_mean=np.mean(kept),
                             kept_random_p025=np.percentile(kept, 2.5), kept_random_p975=np.percentile(kept, 97.5),
                             n_seeds=n_seeds))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- (a): 24,477
def part_a(n_seeds: int) -> pd.DataFrame | None:
    if not os.path.exists(P(SC24)):
        print(f"(a) skipped: {SC24} not present (judge scores for the 24,477 pool are server-only)")
        return None
    md = pd.read_parquet(P(R4, "pools/concentrated_metadata.parquet")).sort_values("pool_row_idx").reset_index(drop=True)
    sc = pd.read_csv(P(SC24)).set_index("pool_row_idx").loc[md.pool_row_idx]
    assert (sc.id.astype(str).to_numpy() == md.id.astype(str).to_numpy()).all()
    scores = sc.judge_score.to_numpy(float)
    budgets = [0.10, 0.25]
    ks = [round(b * len(md)) for b in budgets]
    from audit.selectors.tie_break import rank_by_score
    ranked = rank_by_score(dict(zip(md.pool_row_idx, scores)))
    for b, k in zip(budgets, ks):     # pool order must reproduce the trained Round-4 selections
        ref = json.load(open(P(R4, f"selections/quality__b{b:g}__s0.json")))["selected_ids"]
        assert list(md.set_index("pool_row_idx").loc[ranked[:k], "id"].astype(str)) == list(map(str, ref)), b
    first = md.drop_duplicates("id")
    n_u = len(first)
    tier_u = first.resource_bucket.value_counts()
    is_t = md.language.isin(TARGET).to_numpy()
    rated5 = {l: int(((md.language == l) & (scores == 5)).sum()) for l in TARGET}

    def stats(mask):
        sel = md[mask].drop_duplicates("id")
        d = {l: int((sel.language == l).sum()) for l in TARGET}
        d["ALL_TARGET"] = int(sel.language.isin(TARGET).sum())
        for t in (1, 2):
            d[f"rr_tier{t}"] = (int((sel.resource_bucket == t).sum()) / len(sel)) / (tier_u[t] / n_u)
        return d

    actual = {}
    for b, k in zip(budgets, ks):
        m = np.zeros(len(md), bool)
        m[md.pool_row_idx.isin(ranked[:k]).to_numpy()] = True
        actual[b] = stats(m)
    acc = {b: [] for b in budgets}
    for s, masks in _topk_masks(scores, ks, n_seeds):
        for b, k in zip(budgets, ks):
            acc[b].append(stats(masks[k]))
    rows = []
    for b in budgets:
        for key in TARGET + ["ALL_TARGET", "rr_tier1", "rr_tier2"]:
            vals = [d[key] for d in acc[b]]
            rows.append(dict(part="a_language_pool", pool="24,477", selector="quality", floor="none", budget=b,
                             language=(key if not key.startswith("rr_") else "-"),
                             metric=("target_rows_kept" if not key.startswith("rr_") else key),
                             actual_pool_order=actual[b][key], **summ(vals),
                             n_rated5_in_pool=(sum(rated5.values()) if key == "ALL_TARGET" else rated5.get(key, ""))))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_seeds", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--parts", nargs="*", default=["a", "b", "c", "d"])
    a = ap.parse_args()
    os.makedirs(P(OUT), exist_ok=True)
    frames = []
    if "a" in a.parts:
        fa = part_a(a.n_seeds)
        if fa is not None:
            frames.append(fa)
    if "b" in a.parts or "c" in a.parts:
        frames.append(part_bc(a.n_seeds, a.workers))
    if frames:
        T = pd.concat(frames, ignore_index=True)
        T["n_seeds"] = a.n_seeds
        T.to_csv(P(OUT, "tiebreak_counterfactual.csv"), index=False, float_format="%.6g")
        print(f"tiebreak_counterfactual.csv: {len(T)} rows")
    if "d" in a.parts:
        D = part_d(a.n_seeds)
        D.to_csv(P(OUT, "rr_quality_random_tiebreak_N10842.csv"), index=False, float_format="%.6g")
        print(f"rr_quality_random_tiebreak_N10842.csv: {len(D)} rows")


if __name__ == "__main__":
    main()
