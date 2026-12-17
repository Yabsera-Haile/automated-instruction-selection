"""B10: source x resource 2x2 on the B1 single-source pools' saved scores.

source (MURI-IT, Aya) x resource (low = tiers 1-3, high = tiers 4-5; tier 0 left out), for the Judge rating, the
Qwen2.5-1.5B response loss and IFD (IFD = inf rows, which the selector discards, are dropped). Reports the four cell
means with n, the source gap (MURI-IT − Aya) at high and at low resource, and the interaction
(gap_low − gap_high) with a 95% percentile bootstrap CI (rows resampled within each of the four cells; 5,000
resamples, seed 0). Plus a language-matched table: every language with >= 20 rows in both pools (individual codes
folded to their macrolanguage, e.g. Aya's arb/ars/acm -> ara, so they meet MURI-IT's config codes).

Row labels. On the server they come from audit/results/b1/<pool>/metadata.parquet. Elsewhere they are rebuilt from
B1/<pool>/pool_languages.csv: run_b1 writes each pool tier by tier (0-5) and, inside a tier, round-robin over the
sorted language keys (one row per language per round until 500), so the row order is fixed by the per-language
counts. The rebuild is checked against every row whose label is known from another pool's metadata.

    python -m audit.metrics.source_x_resource
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
B1 = "audit/results/acl2027/B1"
OUT = "audit/results/acl2027/B10"
TIERS = ["0", "1", "2", "3", "4", "5"]
LOW, HIGH = ["1", "2", "3"], ["4", "5"]
SCORES = {"judge": "judge_score", "response_loss": "ppl_nll", "ifd": "ifd_score"}
SOURCE = {"muri": "MURI-IT", "aya": "Aya"}
LANG_COL = {"muri": "muri_config", "aya": "language"}
MACRO = "audit/configs/macrolanguage_map.json"


def round_robin_order(counts: dict) -> list:
    """Language of each row in run_b1.round_robin's output, given how many rows each language contributed."""
    keys = sorted(counts)
    return [k for r in range(max(counts.values(), default=0)) for k in keys if counts[k] > r]


def rebuild_labels(pool: str) -> pd.DataFrame:
    """(pool_row_idx, tier, language) in run_b1's write order, from the per-language row counts."""
    pl = pd.read_csv(P(B1, pool, "pool_languages.csv"), dtype={"resource_bucket": str})
    col = LANG_COL[pool]
    rows = []
    for t in TIERS:
        cnt = dict(zip(pl[pl.resource_bucket == t][col].astype(str), pl[pl.resource_bucket == t].rows))
        rows += [(t, k) for k in round_robin_order(cnt)]
    return pd.DataFrame(rows, columns=["tier", "language"]).rename_axis("pool_row_idx").reset_index()


def labels(pool: str) -> tuple[pd.DataFrame, str]:
    md = P(f"audit/results/b1/{pool}/metadata.parquet")
    if os.path.exists(md):
        d = pd.read_parquet(md)
        return pd.DataFrame(dict(pool_row_idx=d.pool_row_idx, tier=d.resource_bucket.astype(str),
                                 language=d[LANG_COL[pool]].astype(str))), "metadata.parquet"
    return rebuild_labels(pool), "rebuilt from pool_languages.csv"


def check_rebuild(pool: str, lab: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Compare rebuilt labels with labels known elsewhere (MURI-IT: muri_row_configs.csv; Aya: GlotLID v3 labels in
    the other pools' metadata, the same pinned model and text)."""
    d = scores[["pool_row_idx", "id"]].merge(lab, on="pool_row_idx")
    known = {}
    if pool == "muri":
        c = pd.read_csv(P("audit/configs/muri_row_configs.csv"), dtype=str)
        known = dict(zip(c.id, c.muri_config))
    else:
        for f in ["audit/results/stagec/phase1/pools/stagec_metadata.parquet",
                  "audit/results/stageb/gemma-3-4b-pt/round4/pools/concentrated_metadata.parquet",
                  "audit/stageb/data/metadata_pilot.parquet"]:
            if os.path.exists(P(f)):
                m = pd.read_parquet(P(f))
                known.update(dict(zip(m.id.astype(str), m.language.astype(str))))
    x = d[d.id.isin(known)]
    agree = (x.language.to_numpy() == x.id.map(known).to_numpy())
    return dict(rows_checked=int(len(x)), agree=int(agree.sum()),
                mismatches=x[~agree].assign(known=x[~agree].id.map(known)).head(5).to_dict("records"))


def load(pool: str) -> tuple[pd.DataFrame, dict]:
    s = pd.read_csv(P(B1, pool, "scores.csv"))
    lab, src = labels(pool)
    assert len(lab) == len(s), f"{pool}: {len(lab)} labels vs {len(s)} score rows"
    chk = check_rebuild(pool, lab, s) if src.startswith("rebuilt") else {}
    d = s.merge(lab, on="pool_row_idx").assign(source=SOURCE[pool])
    return d, dict(label_source=src, **chk)


def macro_code(codes: pd.Series) -> pd.Series:
    mp = json.load(open(P(MACRO), encoding="utf-8"))["map"]
    return codes.map(lambda c: mp[c]["macro"] if c in mp and mp[c].get("macro") else c)


def cell_stats(x: np.ndarray) -> tuple[float, int]:
    return float(np.mean(x)), int(len(x))


def two_by_two(d: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    d = d.assign(resource=np.where(d.tier.isin(LOW), "low (tiers 1-3)", np.where(d.tier.isin(HIGH), "high (tiers 4-5)", None)))
    d = d[d.resource.notna()]
    rng = np.random.default_rng(seed)
    out = []
    for k, c in SCORES.items():
        cells = {(s, r): g[c].to_numpy(float) for (s, r), g in d.groupby(["source", "resource"])}
        cells = {key: v[np.isfinite(v)] for key, v in cells.items()}
        m = {key: v.mean() for key, v in cells.items()}
        gap = lambda mm, r: mm[("MURI-IT", r)] - mm[("Aya", r)]
        lo, hi = "low (tiers 1-3)", "high (tiers 4-5)"
        inter = gap(m, lo) - gap(m, hi)
        boots = np.empty(n_boot)
        for b in range(n_boot):
            mb = {key: v[rng.integers(0, len(v), len(v))].mean() for key, v in cells.items()}
            boots[b] = gap(mb, lo) - gap(mb, hi)
        ci = np.percentile(boots, [2.5, 97.5])
        for (s, r), v in sorted(cells.items()):
            out.append(dict(section="2x2 cell", score=k, source=s, resource=r, mean=v.mean(), n=len(v)))
        out.append(dict(section="source gap (MURI-IT - Aya)", score=k, resource=hi, mean=gap(m, hi)))
        out.append(dict(section="source gap (MURI-IT - Aya)", score=k, resource=lo, mean=gap(m, lo)))
        out.append(dict(section="interaction (gap_low - gap_high)", score=k, mean=inter, ci_lo=ci[0], ci_hi=ci[1],
                        n_boot=n_boot, seed=seed))
    return pd.DataFrame(out)


def language_matched(d: pd.DataFrame, min_rows: int = 20) -> pd.DataFrame:
    d = d.assign(lang=macro_code(d.language.astype(str)))
    out = []
    for lang, g in d.groupby("lang"):
        mu, ay = g[g.source == "MURI-IT"], g[g.source == "Aya"]
        if len(mu) < min_rows or len(ay) < min_rows:
            continue
        r = dict(section="language-matched", language=lang, n_muri=len(mu), n_aya=len(ay),
                 tiers_muri=" ".join(sorted(mu.tier.unique())), tiers_aya=" ".join(sorted(ay.tier.unique())),
                 aya_codes=" ".join(sorted(ay.language.unique())))
        for k, c in SCORES.items():
            a, b = mu[c].to_numpy(float), ay[c].to_numpy(float)
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            r[f"{k}_muri"], r[f"{k}_aya"], r[f"{k}_gap"] = a.mean(), b.mean(), a.mean() - b.mean()
        out.append(r)
    return pd.DataFrame(out)


def source_x_resource(n_boot: int = 5000, seed: int = 0, out: str = OUT) -> tuple[pd.DataFrame, dict]:
    parts, notes = [], {}
    for pool in ("muri", "aya"):
        d, n = load(pool)
        parts.append(d)
        notes[pool] = n
    d = pd.concat(parts, ignore_index=True)
    res = pd.concat([two_by_two(d, n_boot, seed), language_matched(d)], ignore_index=True)
    os.makedirs(P(out), exist_ok=True)
    res.to_csv(P(out, "source_x_resource.csv"), index=False)
    json.dump(notes, open(P(out, "label_check.json"), "w"), indent=1, default=str)
    return res, notes


if __name__ == "__main__":
    r, n = source_x_resource()
    pd.set_option("display.width", 250)
    print(json.dumps(n, indent=1, default=str))
    print(r.round(3).to_string())
