"""B9 [SERVER, scoring only, no training]: parallel-content probe. The same content in ~30 languages, scored by the
selectors' own scorers, so any tier difference is a language effect, not a content or source effect.

Probe: FLORES-200 *dev* split (devtest is our evaluation set). 200 non-overlapping pairs of consecutive sentences
from the same article (seeded sample). Each example:
    user:      "Continue the following passage with its next sentence:\n<sentence i>"   (same English frame for all)
    assistant: "<sentence i+1>"
with both sentences in language L. Item = the sentence pair, identical across languages.

Languages (lang2tax tier from the crosswalk, checked at build time): the 7 targets plus others for >= 4 per tier 0-5;
English is scored but left out of every tier comparison (only English matches the frame's language).

Scorers, unchanged (each selector's own generate(), run_b1 settings, each in its own subprocess):
  Judge  Qwen2.5-7B-Instruct, audit/configs/quality_judge_prompt.txt        -> judge_score (1-5)
  PPL    Qwen2.5-1.5B response loss (compute_influence_perplexity)          -> ppl_nll
  IFD    Qwen2.5-1.5B conditioned / unconditioned response loss              -> ifd_score (inf = discarded)

Report: per-language and per-tier means; item-paired contrasts vs tier 5 from a mixed model
score ~ C(tier, ref 5) + (1 | item) (statsmodels MixedLM, REML, 95% Wald CIs); Spearman correlation of each
language's mean judge rating with the base model's (gemma-3-4b-pt, no template) Belebele accuracy where Stage C
measured it; scoring runtime.

    CUDA_VISIBLE_DEVICES=0 python -m audit.experiments.run_b9 --git_commit
    python -m audit.experiments.run_b9 --steps report          # tables from the score caches
Heavy files -> audit/results/b9/; results -> audit/results/acl2027/B9/.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd

WORK = "audit/results/b9"
OUT = "audit/results/acl2027/B9"
FLORES_DS = "Muennighoff/flores200"
SPLIT = "dev"
N_PAIRS = 200
SEED = 0
FRAME = "Continue the following passage with its next sentence:\n"
TARGETS = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]
# iso (crosswalk key) -> FLORES code, grouped by the expected lang2tax tier (verified against the crosswalk)
LANGS = {
    "0": {"awa": "awa_Deva", "run": "run_Latn", "bem": "bem_Latn", "lus": "lus_Latn"},
    "1": {"kir": "kir_Cyrl", "plt": "plt_Latn", "som": "som_Latn", "jav": "jav_Latn", "tel": "tel_Telu"},
    "2": {"hau": "hau_Latn", "mlt": "mlt_Latn", "zul": "zul_Latn", "amh": "amh_Ethi", "swh": "swh_Latn"},
    "3": {"ceb": "ceb_Latn", "ind": "ind_Latn", "ukr": "ukr_Cyrl", "tha": "tha_Thai", "ben": "ben_Beng"},
    "4": {"hin": "hin_Deva", "rus": "rus_Cyrl", "por": "por_Latn", "kor": "kor_Hang", "fin": "fin_Latn"},
    "5": {"spa": "spa_Latn", "arb": "arb_Arab", "cmn": "zho_Hans", "fra": "fra_Latn", "jpn": "jpn_Jpan"},
}
ENGLISH = {"eng": "eng_Latn"}
SCORES = {"judge": "judge_score", "response_loss": "ppl_nll", "ifd": "ifd_score"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def all_langs() -> dict:
    out = {iso: dict(flores=f, expected_tier=t) for t, m in LANGS.items() for iso, f in m.items()}
    out["eng"] = dict(flores="eng_Latn", expected_tier="5")
    return out


# --------------------------------------------------------------------------- build
def choose_pairs(urls: list[str], n: int = N_PAIRS, seed: int = SEED) -> list[tuple[int, int]]:
    """Non-overlapping (j, j+1) pairs inside each article (consecutive rows with the same URL), seeded sample of n,
    returned in corpus order."""
    cand, j = [], 0
    while j < len(urls) - 1:
        if urls[j] and urls[j] == urls[j + 1]:
            cand.append((j, j + 1))
            j += 2
        else:
            j += 1
    assert len(cand) >= n, f"only {len(cand)} same-article pairs available"
    return sorted(random.Random(seed).sample(cand, n))


def load_dev(code: str) -> pd.DataFrame:
    from datasets import load_dataset
    ds = load_dataset(FLORES_DS, code, split=SPLIT, trust_remote_code=True)
    cols = ds.column_names
    assert "sentence" in cols and "URL" in cols, f"{code}: FLORES columns {cols} lack sentence/URL"
    return pd.DataFrame({"id": ds["id"] if "id" in cols else range(len(ds)), "URL": ds["URL"], "sentence": ds["sentence"]})


def build():
    from audit.labels.lang2tax import load_crosswalk
    xw = load_crosswalk()
    langs = all_langs()
    bad = {iso: (xw.get(iso), v["expected_tier"]) for iso, v in langs.items() if str(xw.get(iso)) != v["expected_tier"]}
    assert not bad, f"lang2tax tier differs from the expected tier (iso: (crosswalk, expected)): {bad}"
    ref = load_dev("eng_Latn")
    pairs = choose_pairs(ref.URL.tolist())
    rows, md = [], []
    for iso, v in langs.items():
        d = load_dev(v["flores"])
        assert len(d) == len(ref) and (d.URL.to_numpy() == ref.URL.to_numpy()).all(), f"{iso}: FLORES dev not aligned with English"
        for item, (a, b) in enumerate(pairs):
            i = len(rows)
            ex_id = f"b9:{iso}:{item:03d}"
            rows.append({"messages": [{"role": "user", "content": FRAME + d.sentence[a].strip()},
                                      {"role": "assistant", "content": d.sentence[b].strip()}],
                         "id": ex_id, "pool_row_idx": i})
            md.append(dict(pool_row_idx=i, id=ex_id, language=iso, flores=v["flores"], tier=v["expected_tier"],
                           resource_bucket=int(v["expected_tier"]), item=item, sent_a=int(a), sent_b=int(b),
                           url=ref.URL[a], is_target=iso in TARGETS, in_tier_comparison=iso != "eng",
                           instruction_chars=len(d.sentence[a].strip()), response_chars=len(d.sentence[b].strip())))
    os.makedirs(WORK, exist_ok=True)
    with open(f"{WORK}/pool.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = pd.DataFrame(md)
    md.to_parquet(f"{WORK}/metadata.parquet", index=False)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame([dict(item=k, sent_a=a, sent_b=b, url=ref.URL[a], eng_a=ref.sentence[a], eng_b=ref.sentence[b])
                  for k, (a, b) in enumerate(pairs)]).to_csv(f"{OUT}/probe_items.csv", index=False)
    lt = md.groupby(["tier", "language", "flores", "is_target"]).size().rename("examples").reset_index()
    lt.to_csv(f"{OUT}/probe_languages.csv", index=False)
    log(f"built {len(md)} examples: {md.language.nunique()} languages x {N_PAIRS} items; "
        f"tiers {md.drop_duplicates('language').tier.value_counts().sort_index().to_dict()}")


# --------------------------------------------------------------------------- score (timed, one subprocess per scorer)
def _steps():
    from audit.selectors import run_ifd, run_perplexity, run_quality
    pool, md, sel = f"{WORK}/pool.jsonl", f"{WORK}/metadata.parquet", f"{WORK}/selections_unused"
    os.makedirs(sel, exist_ok=True)
    q = run_quality.QUALITY_REAL_MODEL
    return [
        ("judge", lambda: run_quality.generate(pool, md, sel, f"{WORK}/quality_work", model=q, dev=False), q),
        ("response_loss", lambda: run_perplexity.generate(pool, md, sel, f"{WORK}/ppl_work",
                                                          model=run_perplexity.PPL_REAL_MODEL, dev=False),
         run_perplexity.PPL_REAL_MODEL),
        ("ifd", lambda: run_ifd.generate(pool, md, sel, f"{WORK}/ifd_work", model=run_ifd.PPL_REAL_MODEL, dev=False),
         run_ifd.PPL_REAL_MODEL),
    ]


def _gpu_name():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def score():
    os.environ.pop("USE_TORCH", None)
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/scoring_runtime.csv"
    rt = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {r["scorer"] for r in rt}
    gpu = _gpu_name()
    n = len(pd.read_parquet(f"{WORK}/metadata.parquet"))
    for i, (label, _, model) in enumerate(_steps()):
        if label in done:
            log(f"{label}: finished earlier, skip")
            continue
        t0 = time.time()
        subprocess.run([sys.executable, "-u", "-m", "audit.experiments.run_b9", "--score_step", str(i)], check=True)
        rt.append(dict(scorer=label, model=model, examples=n, seconds=round(time.time() - t0, 1), gpu=gpu))
        log(f"{label}: {rt[-1]['seconds']:.0f} s")
        pd.DataFrame(rt).to_csv(path, index=False)


def score_step(i: int):
    os.environ.pop("USE_TORCH", None)
    _steps()[i][1]()


# --------------------------------------------------------------------------- report
CACHES = [("judge_score", "quality_work/quality_scores.pkl"), ("ppl_nll", "ppl_work/nlls.pkl"),
          ("ifd_score", "ifd_work/ifd_scores.pkl")]
PER_EXAMPLE = f"{OUT}/per_example_scores.csv.gz"


def scores_frame() -> tuple[pd.DataFrame, bool]:
    """(frame, from_caches). Server: metadata + score caches. Elsewhere: the committed per-example scores."""
    from audit.integrity.server_collect import flat_scores, load_pickle_scores
    if not all(os.path.exists(f"{WORK}/{p}") for _, p in CACHES):
        assert os.path.exists(PER_EXAMPLE), f"no score caches in {WORK} and no {PER_EXAMPLE}"
        return pd.read_csv(PER_EXAMPLE, dtype={"tier": str}), False
    md = pd.read_parquet(f"{WORK}/metadata.parquet")
    for col, p in CACHES:
        per = flat_scores(load_pickle_scores(f"{WORK}/{p}"))
        md[col] = md.pool_row_idx.map({int(k): v for k, v in per.items()}).astype(float)
    return md, True


def base_belebele() -> dict:
    """Base gemma-3-4b-pt (no template) Belebele accuracy per language, from Stage C ({} if unavailable)."""
    try:
        from audit.paper.tables import stagec_long
        d = stagec_long()
        b = d[(d.selector == "base") & (d.metric == "belebele")]
        return b.groupby("group").value.mean().to_dict()
    except Exception as e:                                         # noqa: BLE001
        log(f"Belebele unavailable: {e}")
        return {}


def finite(s: pd.Series) -> pd.Series:
    return s[np.isfinite(s)]


def per_language(d: pd.DataFrame, bele: dict) -> pd.DataFrame:
    rows = []
    for (t, l), g in d.groupby(["tier", "language"]):
        r = dict(tier=t, language=l, flores=g.flores.iloc[0], is_target=bool(g.is_target.iloc[0]),
                 in_tier_comparison=bool(g.in_tier_comparison.iloc[0]), n=len(g))
        for k, c in SCORES.items():
            x = finite(g[c])
            r[f"{k}_mean"], r[f"{k}_sd"], r[f"{k}_n"] = x.mean(), x.std(ddof=1), len(x)
        r["judge_parse_failures"] = int(g.judge_score.isna().sum())
        r["judge_share_5"] = (g.judge_score == 5).mean()
        r["ifd_discarded_inf"] = int(np.isinf(g.ifd_score).sum())
        r["ifd_ge_1"] = int((g.ifd_score >= 1).sum())
        r["belebele_base"] = bele.get(l, np.nan)
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["tier", "language"])


def per_tier(lang: pd.DataFrame) -> pd.DataFrame:
    x = lang[lang.in_tier_comparison]
    rows = []
    for t, g in x.groupby("tier"):
        r = dict(tier=t, n_languages=len(g), languages=" ".join(g.language), examples=int(g.n.sum()))
        for k in SCORES:
            r[f"{k}_mean"] = np.average(g[f"{k}_mean"], weights=g[f"{k}_n"])      # = mean over the tier's examples
            r[f"{k}_sd_across_languages"] = g[f"{k}_mean"].std(ddof=1)
        r["judge_share_5"] = g.judge_share_5.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def mixed_contrasts(d: pd.DataFrame) -> pd.DataFrame:
    """score ~ C(tier, ref 5) + (1 | item), English excluded. Contrasts are item-paired (same content)."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return pd.DataFrame([dict(score=k, term="MISSING", note="statsmodels not installed; rerun --steps report locally")
                             for k in SCORES])
    x = d[d.in_tier_comparison]
    rows = []
    for k, c in SCORES.items():
        y = x[np.isfinite(x[c])].assign(y=lambda z: z[c])
        f = smf.mixedlm("y ~ C(tier, Treatment('5'))", y, groups=y["item"]).fit(reml=True)
        ci = f.conf_int()
        for t in f.fe_params.index:
            if t == "Intercept":
                continue
            rows.append(dict(score=k, term=f"tier {t.split('[T.')[-1].rstrip(']')} - tier 5", coef=f.fe_params[t],
                             se=f.bse_fe[t], ci_lo=ci.loc[t, 0], ci_hi=ci.loc[t, 1], p=f.pvalues[t], n=int(f.nobs),
                             n_items=y.item.nunique(), tier5_mean=f.fe_params["Intercept"],
                             item_var=float(f.cov_re.iloc[0, 0]), resid_var=float(f.scale), converged=bool(f.converged)))
    return pd.DataFrame(rows)


def belebele_corr(lang: pd.DataFrame) -> pd.DataFrame:
    from scipy import stats
    rows = []
    for incl_eng in (False, True):
        x = lang[lang.belebele_base.notna() & (lang.in_tier_comparison | incl_eng)]
        for k in SCORES:
            ok = x[f"{k}_mean"].notna()
            n = int(ok.sum())
            rho, p = stats.spearmanr(x[f"{k}_mean"][ok], x.belebele_base[ok]) if n >= 3 else (np.nan, np.nan)
            rows.append(dict(score=k, with_english=incl_eng, n_languages=n, languages=" ".join(x.language[ok]),
                             spearman_rho=rho, p=p))
    return pd.DataFrame(rows)


def report():
    d, from_caches = scores_frame()
    os.makedirs(OUT, exist_ok=True)
    if from_caches:
        d.drop(columns=["url"]).to_csv(PER_EXAMPLE, index=False, compression="gzip")
    lang = per_language(d, base_belebele())
    lang.to_csv(f"{OUT}/per_language.csv", index=False)
    per_tier(lang).to_csv(f"{OUT}/per_tier.csv", index=False)
    mixed_contrasts(d).to_csv(f"{OUT}/mixed_contrasts.csv", index=False)
    belebele_corr(lang).to_csv(f"{OUT}/judge_vs_belebele_spearman.csv", index=False)
    log(f"report -> {OUT}")


def git_commit(msg):
    for c in (["git", "add", "-f", OUT], ["git", "commit", "-m", msg]):
        r = subprocess.run(c, capture_output=True, text=True)
        print(f"$ {' '.join(c)} -> {r.returncode} {(r.stdout + r.stderr).strip()[-200:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["build", "score", "report"], choices=["build", "score", "report"])
    ap.add_argument("--git_commit", action="store_true")
    a = ap.parse_args()
    if "build" in a.steps and not os.path.exists(f"{WORK}/metadata.parquet"):
        build()
    if "score" in a.steps:
        score()
    if "report" in a.steps:
        report()
    if a.git_commit:
        git_commit("B9 results: FLORES-dev parallel-content probe (judge / response loss / IFD by language and tier)")


if __name__ == "__main__":
    if "--score_step" in sys.argv:
        score_step(int(sys.argv[sys.argv.index("--score_step") + 1]))
    else:
        main()
