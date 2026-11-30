"""W1(b): which 150 math rows do the two skill-axis absolute floors keep? (CPU only, no training)

Compares the math rows of perplexity-high|skill|absolute@0.1 (GSM8K restored: 0.268 -> 0.407) with
those of semdedup|skill|absolute@0.1 (GSM8K not restored: 0.297 -> 0.302). Both keep exactly 150
math rows (server materialize reports). The proportional cells' math rows (1,052) and the gated math
pool are included as references.

Rows come from the trained subset files when present (server:
phase2/matrix/subsets_wave1 and subsets_wave2). Without them, perplexity-high is recomputed with
materialize_matrix's own rule from the saved Qwen2.5-1.5B NLLs (A2b/derived/scores_N37090.csv) and
checked against the saved report. SemDeDup cannot be recomputed locally: its 37,090 scores exist only
on the server, so its sets are MISSING until this runs there.

Per set: source-dataset counts, share of GSM8K-style word problems (source proxy), instruction and
response length in words (median, IQR), Qwen2.5-1.5B loss (ppl_nll; median, IQR), judge rating
(mean, distribution), overlap between the two sets, and whether the set differs across seeds.

    python -m audit.metrics.math_floor_mechanism
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/results/acl2027/W1"
POOL = "audit/results/stagec/phase1/pools/stagec_pool.jsonl"
SCORES = "audit/results/acl2027/A2b/derived/scores_N37090.csv"
SUBSETS = {"perplexity-high": "audit/results/stagec/phase2/matrix/subsets_wave1",
           "semdedup": "audit/results/stagec/phase2/matrix/subsets_wave2"}
REPORT_W1 = "audit/results/acl2027/A2/derived/wave1_materialize_report_skill_excerpt.json"
SEEDS = [0, 1, 2]
# Source proxy for problem style (Tulu-3 math sources in the 37,090 pool)
GSM8K_STYLE = {"ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k": "GSM8K-style (OpenMathInstruct-2 GSM8K)",
               "allenai/tulu-3-sft-personas-math-grade": "GSM8K-style (persona grade-school)"}
COMPETITION = {"ai2-adapt-dev/personahub_math_v5_regen_149960": "competition/proof-style (persona MATH)",
               "ai2-adapt-dev/numinamath_tir_math_decontaminated": "competition/proof-style (NuminaMath-TIR)",
               "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k": "competition/proof-style (intermediate algebra)"}


def _text(r, role):
    return " ".join((m.get("content") or "") for m in r.get("messages", []) if m.get("role") == role)


def load_pool() -> tuple[dict, pd.DataFrame]:
    rows = [json.loads(l) for l in open(P(POOL), encoding="utf-8") if l.strip()]
    s = pd.read_csv(P(SCORES))
    sc = dict(zip(s.id.astype(str), zip(s.ppl_nll, s.judge_score)))
    meta = pd.DataFrame([dict(id=str(r["id"]), source=r.get("source"), skill=r.get("skill_label"),
                              instr_words=len(_text(r, "user").split()), resp_words=len(_text(r, "assistant").split()),
                              ppl_nll=sc[str(r["id"])][0], judge=sc[str(r["id"])][1]) for r in rows]).set_index("id")
    meta = meta[~meta.index.duplicated(keep="first")]          # a few ids repeat in the pool
    return {str(r["id"]): r for r in rows}, meta


def recompute(selector: str, floor: str, pool: list) -> list[str]:
    """materialize_matrix's skill-axis cell for a perplexity selector, from the saved NLLs."""
    from audit.stagec.rarity_aware import load_nabs, qualifying_groups, rarity_aware_select
    assert selector == "perplexity-high"
    s = pd.read_csv(P(SCORES))
    scores, hib = dict(zip(s.id.astype(str), s.ppl_nll.astype(float))), True
    k = round(0.10 * len(pool))
    n_abs = load_nabs("skill")
    protected = None
    if floor == "absolute":
        qual, _ = qualifying_groups(pool, scores, hib, k, n_abs=n_abs, group_key="skill", quality_gate=True)
        protected = [g for g in qual if g in ("math", "instruction_following", "multilingual")]
    r = rarity_aware_select(pool, scores, hib, k, floor_mode=floor, n_abs=n_abs, group_key="skill",
                            quality_gate=True, protected_groups=protected)
    return r["selected_ids"], protected


def cell_ids(selector: str, floor: str, seed: int, pool_rows: list) -> tuple[list[str] | None, str]:
    f = P(SUBSETS[selector], f"{selector}__skill__{floor}__b10__s{seed}.jsonl")
    if os.path.exists(f):
        return [str(json.loads(l)["id"]) for l in open(f, encoding="utf-8") if l.strip()], f"subset file s{seed}"
    if selector == "perplexity-high":
        ids, prot = recompute(selector, floor, pool_rows)
        return ids, f"recomputed (deterministic; protected={prot})"
    return None, "MISSING: SemDeDup 37,090 scores/subsets are server-only"


def describe(name: str, ids: list[str] | None, meta: pd.DataFrame, origin: str) -> dict:
    if ids is None:
        return dict(set=name, origin=origin, n=np.nan)
    m = meta.loc[[i for i in ids if i in meta.index]]
    m = m[m.skill == "math"]
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else np.nan
    d = dict(set=name, origin=origin, n=len(m),
             share_gsm8k_style=float(m.source.isin(GSM8K_STYLE).mean()),
             share_competition_style=float(m.source.isin(COMPETITION).mean()))
    for col in ("instr_words", "resp_words", "ppl_nll"):
        d[f"{col}_median"], d[f"{col}_q25"], d[f"{col}_q75"] = q(m[col], 50), q(m[col], 25), q(m[col], 75)
    d["judge_mean"] = float(m.judge.mean())
    for k in range(1, 6):
        d[f"judge_{k}"] = int((m.judge == k).sum())
    for src in list(GSM8K_STYLE) + list(COMPETITION):
        d[f"src::{src.split('/')[-1]}"] = int((m.source == src).sum())
    return d


def main():
    os.chdir(ROOT)
    os.makedirs(P(OUT), exist_ok=True)
    rows_by_id, meta = load_pool()
    pool_rows = list(rows_by_id.values())
    from audit.stagec.rarity_aware import default_quality_gate
    gated_math = [i for i, r in rows_by_id.items() if r.get("skill_label") == "math" and default_quality_gate(r)]
    out, sets, seed_note = [], {}, []
    for sel in ("perplexity-high", "semdedup"):
        for floor in ("absolute", "proportional"):
            hashes = []
            for s in SEEDS:
                ids, origin = cell_ids(sel, floor, s, pool_rows)
                if ids is None:
                    hashes.append(None)
                    continue
                math = sorted(i for i in ids if meta.at[i, "skill"] == "math")
                hashes.append(hashlib.sha256("\n".join(math).encode()).hexdigest()[:12])
                if s == 0:
                    sets[(sel, floor)] = math
                    out.append(describe(f"{sel}|skill|{floor}@0.1", math, meta, origin))
                if origin.startswith("recomputed"):
                    break                        # selection ignores the seed: one recomputation covers all
            seed_note.append(dict(cell=f"{sel}|skill|{floor}@0.1", math_set_hash_by_seed=" / ".join(map(str, hashes)),
                                  identical_across_seeds=(len({h for h in hashes if h}) == 1) if any(hashes) else None,
                                  basis="subset files" if origin.startswith("subset") else origin))
        if (sel, "absolute") not in sets:
            out.append(describe(f"{sel}|skill|absolute@0.1", None, meta, "MISSING: server-only"))
    out.append(describe("math pool after quality gate (reference)", gated_math, meta, "pool"))
    a, b = sets.get(("perplexity-high", "absolute")), sets.get(("semdedup", "absolute"))
    overlap = len(set(a) & set(b)) if a is not None and b is not None else None
    # check the recomputed perplexity-high cell against the server's report
    rep = json.load(open(P(REPORT_W1), encoding="utf-8"))["perplexity-high__skill__absolute__b10"]
    ids, origin = cell_ids("perplexity-high", "absolute", 0, pool_rows)
    got = {k: sum(1 for i in ids if meta.at[i, "skill"] == k) for k in rep["focus_kept"]}
    check = dict(report=rep["focus_kept"], recomputed_or_file=got, matches=got == rep["focus_kept"])
    df = pd.DataFrame(out)
    df.to_csv(P(OUT, "math_floor_sets.csv"), index=False, float_format="%.4g")
    pd.DataFrame(seed_note).to_csv(P(OUT, "math_floor_seed_check.csv"), index=False)
    facts = dict(overlap_abs_sets=overlap if overlap is not None else "MISSING (SemDeDup set server-only)",
                 perplexity_high_check=check)
    json.dump(facts, open(P(OUT, "math_floor_facts.json"), "w"), indent=2)
    pd.set_option("display.width", 250)
    print(df.T.to_string())
    print(pd.DataFrame(seed_note).to_string(index=False))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
