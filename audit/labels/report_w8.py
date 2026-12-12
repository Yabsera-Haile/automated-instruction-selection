"""W8: is the score-by-tier gradient language or source? Per-example selector scores on the 10,842 audit pool,
regressed on tier and source with length controls.

    score ~ C(tier, ref 5) + C(source, ref other Tulu 3) + log(1 + response chars) + log(1 + instruction chars)

Unique ids; headline label lang2tax_muri_config_flagged; tiers 0-5 only (unidentified and unlisted dropped).
Sources are MURI-IT, Aya, the five largest other Tulu 3 subsets in the analysis rows, and "other Tulu 3".
Scores are the saved per-example scores (A2/derived/scores_N10842.csv):
  judge (Qwen2.5-7B-Instruct rating 1-5), response loss (Qwen2.5-1.5B), IFD, and RDS+ (max over the five tasks).
IFD rows the selector discarded (score = inf: empty or non-finite loss) are dropped from the IFD fits.
OLS uses HC3 standard errors. Partial R^2 of a block = (R^2_full - R^2_without_block) / (1 - R^2_without_block),
with an HC3 Wald test of the block. The judge is also fitted as an ordinal logit (default MLE errors).

Fits: all rows; Aya rows only (tier + lengths); MURI-IT rows only (tier + lengths; MURI-IT has only tiers 1 and 3,
so tier 3 is the reference there); sensitivity on Aya + MURI-IT rows only (tier + source + lengths), because the
non-Aya Tulu 3 rows in tiers 0-3 are mostly misidentified.

    python -m audit.labels.report_w8
Writes audit/results/acl2027/W8/: source_vs_language.csv, tier03_other_sources.csv, evol_codealpaca_tier3.csv,
facts.json, SUMMARY.md.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from audit.labels.relabel import L2T_LOW, L2T_MURI, MATH_CODE_SOURCES
from audit.labels.report_a5b import AYA, POOLS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/results/acl2027/W8"
SCORES = "audit/results/acl2027/A2/derived/scores_N10842.csv"
TIER = f"tier_{L2T_MURI}"
TIERS = ["0", "1", "2", "3", "4", "5"]
EVOL = "ai2-adapt-dev/evol_codealpaca_heval_decontaminated"
SCORE_COLS = {"judge": "judge_score", "response_loss": "ppl_nll", "ifd": "ifd_score", "rdsplus": "rds_max_all_tasks"}
SHORT = {"muri": "MURI-IT", AYA: "Aya"}


def short(src: str) -> str:
    return SHORT.get(src, src.split("/")[-1])


def lengths(path: str) -> pd.DataFrame:
    """Characters in all user turns and in all assistant turns, per pool row."""
    rows = []
    with open(P(path), encoding="utf-8") as f:
        for i, line in enumerate(f):
            m = json.loads(line).get("messages") or []
            ins = sum(len(x.get("content") or "") for x in m if x.get("role") == "user")
            res = sum(len(x.get("content") or "") for x in m if x.get("role") == "assistant")
            rows.append((i, ins, res))
    return pd.DataFrame(rows, columns=["pool_row_idx", "instruction_chars", "response_chars"])


def load() -> pd.DataFrame:
    from audit.labels.report_w5 import labelled
    d = labelled("10842")
    s = pd.read_csv(P(SCORES))
    assert (s.pool_row_idx.to_numpy() == d.pool_row_idx.to_numpy()).all() and \
           (s.id.astype(str).to_numpy() == d.id.astype(str).to_numpy()).all(), "scores not row-aligned with the pool"
    d = d.merge(s.drop(columns="id"), on="pool_row_idx").merge(lengths(POOLS["10842"]["text"]), on="pool_row_idx")
    # duplicated ids carry identical scores and tiers (checked), so keep the first occurrence
    dup = d[d.id.duplicated(keep=False)]
    assert dup.groupby("id")[list(SCORE_COLS.values()) + [TIER]].nunique().max().max() <= 1
    d = d.drop_duplicates("id").reset_index(drop=True)
    d["tier"] = d[TIER].astype(str)
    d["log_res"] = np.log1p(d.response_chars)
    d["log_ins"] = np.log1p(d.instruction_chars)
    return d


def add_source_group(a: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    other = a[~a.source.isin(["muri", AYA])].source.value_counts()
    top5 = list(other.index[:5])
    a = a.copy()
    a["src"] = [SHORT[s] if s in SHORT else (short(s) if s in top5 else "other Tulu 3") for s in a.source]
    return a, [short(s) for s in top5]


def ols_block(df, y, terms, blocks):
    """HC3 OLS. Returns (fit, {block: (delta_r2, partial_r2, wald_p)})."""
    import statsmodels.formula.api as smf
    f = smf.ols(f"{y} ~ " + " + ".join(terms), data=df).fit(cov_type="HC3")
    out = {}
    for name, term in blocks.items():
        red = smf.ols(f"{y} ~ " + " + ".join(t for t in terms if t != term), data=df).fit()
        dr2 = f.rsquared - red.rsquared
        idx = [i for i, c in enumerate(f.params.index) if c.startswith(term.split(",")[0])]
        R = np.zeros((len(idx), len(f.params)))
        R[np.arange(len(idx)), idx] = 1
        p = float(f.wald_test(R, scalar=True, use_f=False).pvalue) if idx else np.nan
        out[name] = (dr2, dr2 / (1 - red.rsquared), p)
    return f, out


def term_rows(f, fit, score, method, n, r2, extra=None):
    ci = f.conf_int()
    rows = []
    for t in f.params.index:
        if t == "Intercept" or "/" in t:            # ordinal thresholds look like "1.0/2.0"
            continue
        if t.startswith("C(tier"):
            kind, lab = "tier", t.split("[T.")[-1].rstrip("]")
        elif t.startswith("C(src"):
            kind, lab = "source", t.split("[T.")[-1].rstrip("]")
        else:
            kind, lab = "length", t
        rows.append(dict(fit=fit, score=score, method=method, term_type=kind, term=lab, coef=f.params[t],
                         se=f.bse[t], ci_lo=ci.loc[t, 0], ci_hi=ci.loc[t, 1], p=f.pvalues[t], n=n, r2=r2, **(extra or {})))
    return rows


def fit_one(df, score, fit, use_src, tier_ref):
    y = SCORE_COLS[score]
    df = df[np.isfinite(df[y].astype(float))].assign(_y=lambda x: x[y].astype(float))   # IFD: inf = discarded row
    terms = [f"C(tier, Treatment('{tier_ref}'))"] + (["C(src, Treatment('other Tulu 3'))"] if use_src else []) + ["log_res", "log_ins"]
    if use_src and df.src.nunique() == 2:                          # sensitivity fit: Aya vs MURI-IT only
        terms[1] = "C(src, Treatment('Aya'))"
    blocks = {"tier": terms[0]} | ({"source": terms[1]} if use_src else {})
    f, bl = ols_block(df, "_y", terms, blocks)
    meta = dict(tier_ref=tier_ref, source_ref=(terms[1].split("'")[1] if use_src else ""), score_sd=df._y.std(ddof=1))
    rows = term_rows(f, fit, score, "ols_hc3", int(f.nobs), f.rsquared, meta)
    for name, (dr2, pr2, p) in bl.items():
        rows.append(dict(fit=fit, score=score, method="ols_hc3", term_type="block_entered_last", term=name,
                         delta_r2=dr2, partial_r2=pr2, p=p, n=int(f.nobs), r2=f.rsquared, **meta))
    return rows


def ordinal(df, fit, src_ref, tier_ref):
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    X = pd.get_dummies(df.tier, prefix="", prefix_sep="").drop(columns=tier_ref)
    X.columns = [f"C(tier)[T.{c}]" for c in X.columns]
    if src_ref:
        S = pd.get_dummies(df.src).drop(columns=src_ref)
        S.columns = [f"C(src)[T.{c}]" for c in S.columns]
        X = X.join(S)
    X = X.join(df[["log_res", "log_ins"]]).astype(float)
    y = pd.Categorical(df.judge_score, ordered=True)
    f = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
    meta = dict(tier_ref=tier_ref, source_ref=src_ref or "", converged=bool(f.mle_retvals.get("converged")))
    return term_rows(f, fit, "judge", "ordinal_logit", int(f.nobs), np.nan, meta)


def main():
    d = load()
    a = d[d.tier.isin(TIERS)].copy()
    excluded = d[~d.tier.isin(TIERS)].tier.value_counts().to_dict()
    a, top5 = add_source_group(a)
    aya, muri = a[a.source == AYA], a[a.source == "muri"]
    am = a[a.source.isin([AYA, "muri"])]
    muri_ref = "5" if "5" in set(muri.tier) else max(muri.tier)
    rows = []
    for sc in SCORE_COLS:
        rows += fit_one(a, sc, "all", True, "5")
        rows += fit_one(aya, sc, "aya_only", False, "5")
        rows += fit_one(muri, sc, "muri_only", False, muri_ref)
        rows += fit_one(am, sc, "aya_muri_sensitivity", True, "5")
    rows += ordinal(a, "all", "other Tulu 3", "5")
    rows += ordinal(am, "aya_muri_sensitivity", "Aya", "5")
    os.makedirs(P(OUT), exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(P(OUT, "source_vs_language.csv"), index=False)

    # tier 0-3 rows that are neither Aya nor MURI-IT
    low = d[d.tier.isin(["0", "1", "2", "3"])]
    oth = low[~low.source.isin([AYA, "muri"])]
    t03 = (oth.groupby(["tier", "source"]).agg(rows=("id", "size"), top_languages=("language", lambda s: ", ".join(
        f"{k} {v}" for k, v in s.value_counts().head(3).items())), median_glotlid_conf=("language_prob", "median"))
           .reset_index().sort_values(["tier", "rows"], ascending=[True, False]))
    tot = low.groupby("tier").size().rename("tier_rows")
    t03 = t03.merge(tot, on="tier").merge(oth.groupby("tier").size().rename("non_aya_muri_rows"), on="tier")
    t03.to_csv(P(OUT, "tier03_other_sources.csv"), index=False)

    # why evol_codealpaca rows sit in tier 3: the flags are scoped to lang2tax tiers 0-2 + unlisted
    ev = d[(d.source == EVOL) & (d.tier == "3")]
    ev[["id", "language", "language_prob", "tier_lang2tax", TIER, "l2t_flag_math_or_code_source",
        "l2t_flag_glotlid_conf_below_0p7", "l2t_flagged_any"]].to_csv(P(OUT, "evol_codealpaca_tier3.csv"), index=False)

    facts = dict(
        n_unique=len(d), n_analysis=len(a), excluded=excluded, sources=["MURI-IT", "Aya"] + top5 + ["other Tulu 3"],
        n_aya=len(aya), n_muri=len(muri), muri_tiers=sorted(muri.tier.unique()), muri_tier_ref=muri_ref,
        tier03_rows=int(len(low)), tier03_non_aya_muri=int(len(oth)),
        tier03_non_aya_muri_by_tier=oth.tier.value_counts().sort_index().to_dict(),
        evol_tier3=dict(n=int(len(ev)), languages=ev.language.value_counts().to_dict(),
                        max_glotlid_conf=float(ev.language_prob.max()) if len(ev) else None,
                        source_in_math_code_list=EVOL in MATH_CODE_SOURCES, flag_scope_tiers=L2T_LOW,
                        any_flagged=bool(ev.l2t_flagged_any.any())),
        length_units="characters, all user turns (instruction) / all assistant turns (response), log(1 + chars)")
    json.dump(facts, open(P(OUT, "facts.json"), "w"), indent=2, default=str)
    print(json.dumps(facts, indent=2, default=str))
    return res, facts


if __name__ == "__main__":
    main()
