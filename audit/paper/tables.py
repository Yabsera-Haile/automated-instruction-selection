"""Paper tables (A7): one function per table. Each reads the results parquets/CSVs and writes
<name>.csv and <name>.tex (a LaTeX tabular body) to audit/results/acl2027/tables/.

    python -m audit.paper.tables              # every table + the two budget-curve figures
    python -m audit.paper.tables --only floor_recovery skills

Conventions
  * mean ± sample SD (ddof=1) over seeds; n = number of seeds. One seed -> the value alone.
  * A value that is not on disk is written as MISSING (never estimated). Every MISSING cell is
    also listed in MISSING.csv with the reason.
  * Selector names are the paper's: Random, PPL-high, PPL-low, PPL-mid, IFD, SemDeDup, Judge, RDS+.
  * Resource tiers are the A5c headline labels (lang2tax_flagged_to_unidentified):
    0-5, unlisted, unidentified.
  * Stage C MMLU is the language-eval MMLU (100 questions/subject, 5-shot). SemDeDup Wave-2 cells
    were only evaluated with full MMLU (skill pass), which is reported in its own column.

Every later step reruns this module.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
OUT = "audit/results/acl2027/tables"
W5 = "audit/results/acl2027/W5"          # headline-label (lang2tax_muri_config_flagged) inputs
A2F = "audit/results/acl2027/A2/files/audit/results"
R4 = "audit/results/stageb/gemma-3-4b-pt/round4"
PHASE2 = "audit/results/stagec/phase2/results.parquet"
MISSING = "MISSING"
DECISIVE = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]
CONTROL = ["eng", "spa", "cmn", "arb"]
SEL = {"random": "Random", "perplexity-high": "PPL-high", "perplexity-low": "PPL-low", "perplexity-mid": "PPL-mid",
       "ifd": "IFD", "semdedup": "SemDeDup", "quality": "Judge, file order (released)", "quality-rt": "Judge",
       "rdsplus": "RDS+", "base": "Base", "full": "Full data"}
# Paper convention (W6): "Judge" = the quality selector with RANDOM tie-breaking (B6/B6b; tie seed = training seed).
# The released selections broke ties by pool-file order; they are reported only as a "file order (released)" sensitivity.
FIG_ORDER = ["random", "perplexity-high", "perplexity-low", "perplexity-mid", "ifd", "semdedup", "quality-rt", "rdsplus"]
N5 = "‡"                                   # marks a cell averaged over 5 seeds (B6b)
SEL_ORDER = ["random", "perplexity-high", "perplexity-low", "perplexity-mid", "ifd", "semdedup", "quality", "rdsplus"]
TIERS = ["0", "1", "2", "3", "4", "5", "unlisted", "unidentified"]
BUDGETS5 = [0.01, 0.05, 0.1, 0.25, 0.5]
# SemDeDup Wave-2 skill-axis floors: the protected set is read from the server's materialize report
# (saved in A2/derived). Without that file the skills table shows SemDeDup's no-floor cell only.
SEMDEDUP_REPORT = "audit/results/acl2027/A2/derived/semdedup_wave2_materialize_report.json"


WAVE1_REPORT = "audit/results/acl2027/A2/derived/wave1_materialize_report_skill_excerpt.json"


def semdedup_protected() -> list[str] | None:
    p = P(SEMDEDUP_REPORT)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))["semdedup__skill__absolute__b10"]["protected"]


def skill_protected(selector: str) -> list[str] | None:
    """Protected skills of the skill-axis absolute cell, from the server materialize reports."""
    for f in (SEMDEDUP_REPORT, WAVE1_REPORT):
        if os.path.exists(P(f)):
            r = json.load(open(P(f), encoding="utf-8")).get(f"{selector}__skill__absolute__b10")
            if r is not None:
                return r["protected"]
    return None
SKILL_NAME = {"chat": "Chat", "code": "Code", "general": "General", "instruction_following": "Instruction following",
              "math": "Math", "multilingual": "Multilingual", "other": "Other", "safety": "Safety", "science": "Science"}
FLOOR = {"none": "none", "proportional": "proportional", "absolute": "absolute", "hybrid": "hybrid",
         "proportional-nogate": "proportional, no gate"}
DEC = {"heldout_ppl": 2, "chrf_eng_to_xx": 2, "chrf_xx_to_eng": 2, "decisive_ppl": 2}
_missing: list[dict] = []


# --------------------------------------------------------------------------- helpers
def tier_name(g: str) -> str:
    return f"Resource tier {g}" if g not in ("unlisted", "unidentified") else g.capitalize()


def stats(vals) -> tuple[float, float, int]:
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    if len(v) == 0:
        return np.nan, np.nan, 0
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan), len(v)


def fmt(mean, sd, n, dec=3, table="", row="", col="", reason="not on disk") -> str:
    if n == 0 or mean is None or (isinstance(mean, float) and np.isnan(mean)):
        _missing.append(dict(table=table, row=row, column=col, reason=reason))
        return MISSING
    return f"{mean:.{dec}f}" if n < 2 or np.isnan(sd) else f"{mean:.{dec}f} ± {sd:.{dec}f}"


def tex_escape(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    return (s.replace("±", r"$\pm$").replace("→", r"$\rightarrow$").replace("↓", r"$\downarrow$")
            .replace("—", "---"))


def write(name: str, df: pd.DataFrame, tex_cols: list[str] | None = None, long: pd.DataFrame | None = None) -> None:
    """<name>.csv (display table), <name>.tex (tabular body), optional <name>_long.csv (numbers)."""
    os.makedirs(P(OUT), exist_ok=True)
    df.to_csv(P(OUT, f"{name}.csv"), index=False)
    if long is not None:
        long.to_csv(P(OUT, f"{name}_long.csv"), index=False, float_format="%.6g")
    cols = tex_cols or list(df.columns)
    lines = [f"% {name}: " + " & ".join(cols) + "  (generated by audit/paper/tables.py; sample SD)"]
    lines += [" & ".join(tex_escape(v) for v in r) + r" \\" for r in df[cols].itertuples(index=False)]
    open(P(OUT, f"{name}.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"  {name}: {len(df)} rows")


def macros(long: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per-seed macros from per-language rows: dec:/con:<metric> (only when the full language set
    is present) and single-group metrics as is. `long` has keys + seed, group, metric, value."""
    out = []
    lang = long[long.group.isin(DECISIVE + CONTROL)]
    lang = lang.assign(side=np.where(lang.group.isin(DECISIVE), "dec", "con"))
    need = {"dec": len(DECISIVE), "con": len(CONTROL)}
    g = lang.groupby(keys + ["seed", "metric", "side"], dropna=False).value.agg(["mean", "size"]).reset_index()
    g = g[g["size"] == g.side.map(need)]
    g["k"] = g.side + ":" + g.metric
    out.append(g[keys + ["seed", "k", "mean"]].rename(columns={"mean": "value"}))
    other = long[~long.group.isin(DECISIVE + CONTROL)].assign(k=lambda x: x.metric)
    out.append(other[keys + ["seed", "k", "value"]])
    return pd.concat(out, ignore_index=True)


def summarise(per_seed: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = per_seed.groupby(keys + ["k"], dropna=False).agg(
        mean=("value", "mean"), sd=("value", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
        n=("value", "size"), seeds=("seed", lambda x: ",".join(map(str, sorted(set(x)))))).reset_index()
    return g


def mark_n(r: dict, labs: list[str], ns: list[int]) -> int:
    """Append "(n=k)" to cells with fewer seeds than the row's maximum; return the maximum."""
    top = max(ns) if ns else 0
    for lab, n in zip(labs, ns):
        if 0 < n < top:
            r[lab] = f"{r[lab]} (n={n})"
    return top


def cell(summ: pd.DataFrame, where: dict, k: str, table: str, row: str, col: str, reason: str = "not on disk"):
    m = np.ones(len(summ), bool)
    for c, v in where.items():
        m &= np.asarray(np.isclose(summ[c].astype(float), v) if isinstance(v, float) else (summ[c] == v))
    x = summ[m & (summ.k == k).to_numpy()]
    if x.empty:
        return fmt(np.nan, np.nan, 0, table=table, row=row, col=col, reason=reason), 0
    r = x.iloc[0]
    v = fmt(r["mean"], r["sd"], int(r["n"]), DEC.get(k.split(":")[-1], 3), table, row, col)
    return (v + N5 if int(r["n"]) == 5 else v), int(r["n"])


# --------------------------------------------------------------------------- Stage C long table
def semdedup_w2_rows() -> pd.DataFrame:
    """The 9 SemDeDup Wave-2 cell-seeds (server matrix parquets collected in A2)."""
    from audit.experiments.assemble_matrix import parse_matrix
    rows = []
    e = P(A2F, "stagec/phase2/matrix/eval/results.parquet")
    s = P(A2F, "stagec/phase2/matrix/eval_skill/skill_cells_results.parquet")
    if os.path.exists(e):
        d = pd.read_parquet(e)
        d = d[d.condition.str.startswith("semdedup") & (d.metric == "heldout_ppl")]
        for r in d.itertuples():
            rows.append(dict(parse_matrix(r.condition), group=r.group, metric="heldout_ppl", value=r.value))
    if os.path.exists(s):
        d = pd.read_parquet(s)
        d = d[d.cell.str.startswith("semdedup")]
        name = {"gsm8k": ("math", "gsm8k"), "ifeval": ("instruction_following", "ifeval"), "mbpp": ("code", "mbpp"),
                "mmlu": ("mmlu", "mmlu_full")}
        for r in d.itertuples():
            if r.benchmark in name:
                g, m = name[r.benchmark]
                rows.append(dict(parse_matrix(r.cell), group=g, metric=m, value=r.value))
    return pd.DataFrame(rows)


def judge_random_tie_rows() -> pd.DataFrame:
    """Random-tie Judge cells (selector "quality-rt"): B6 seeds 0-2 + B6b seeds 3-4; and the B6b Random seeds 3-4."""
    def key(cell):
        parts = cell.split("__")
        b = int(parts[-1][1:]) / 100
        if parts[0] == "random":
            return dict(selector="random", axis="-", floor="random", budget=b)
        return (dict(selector="quality-rt", axis="-", floor="none", budget=b) if parts[1] == "none"
                else dict(selector="quality-rt", axis=parts[1], floor=parts[2], budget=b))
    parts = []
    b6 = P("audit/results/acl2027/B6/b6_results.csv")
    if os.path.exists(b6):
        d = pd.read_csv(b6)
        parts.append(d[(d.tie_break == "random") & (d.cell.str.count("__") >= 2)])
    b6b = P("audit/results/acl2027/B6b/b6b_results.csv")
    if os.path.exists(b6b):
        parts.append(pd.read_csv(b6b))
    if not parts:
        return pd.DataFrame(columns=["selector", "axis", "floor", "budget", "seed", "group", "metric", "value"])
    d = pd.concat(parts, ignore_index=True)
    meta = pd.DataFrame([key(c) for c in d.cell])
    return pd.concat([meta, d[["seed", "group", "metric", "value"]].reset_index(drop=True)], axis=1)


def stagec_long() -> pd.DataFrame:
    d = pd.read_parquet(P(PHASE2))[["selector", "axis", "floor", "budget", "seed", "group", "metric", "value"]]
    sd = semdedup_w2_rows()
    out = pd.concat([d, sd, judge_random_tie_rows()], ignore_index=True)
    # Full data: language metrics live under the Phase-1 cell (budget recorded as 0.1), skills under 1.0
    out.loc[(out.selector == "full"), "budget"] = 1.0
    out.loc[(out.selector == "full"), "axis"] = "-"
    out = out.drop_duplicates(["selector", "axis", "floor", "budget", "seed", "group", "metric"], keep="first")
    return out


def stagec_summary() -> pd.DataFrame:
    keys = ["selector", "axis", "floor", "budget"]
    return summarise(macros(stagec_long(), keys), keys)


# --------------------------------------------------------------------------- 1. pools
def table_pools():
    t = "pools"
    from audit.labels.relabel import HEADLINE_CURRENT
    pr = pd.read_csv(P(W5 + "/pools_relabeled.csv"), dtype={"tier": str, "pool": str})
    pr = pr[pr.labeling == HEADLINE_CURRENT]
    from audit.labels.report_a5b import POOLS
    names = {"10842": "Audit (10,842)", "24477": "Language (24,477)", "37090": "Correction (37,090)"}
    rows, long = [], []
    for g in TIERS:
        r = {"group": tier_name(g)}
        for p in POOLS:
            x = pr[(pr.pool == p) & (pr.tier == g)]
            v = int(x.unique_examples.iloc[0]) if len(x) else None
            r[names[p]] = f"{v:,}" if v is not None else fmt(np.nan, np.nan, 0, table=t, row=g, col=p)
            long.append(dict(axis="resource_tier", group=g, pool=p, unique_ids=v))
        rows.append(r)
    for p, spec in POOLS.items():
        md = pd.read_parquet(P(spec["md"]))
        u = md.drop_duplicates("id")
        if "skill_label" not in u:
            continue
        for sk, n in u.skill_label.value_counts().items():
            long.append(dict(axis="skill", group=sk, pool=p, unique_ids=int(n)))
        long.append(dict(axis="total", group="rows", pool=p, unique_ids=len(md)))
        long.append(dict(axis="total", group="unique ids", pool=p, unique_ids=len(u)))
        long.append(dict(axis="target", group="7 target languages", pool=p, unique_ids=int(u.language.isin(DECISIVE).sum())))
    L = pd.DataFrame(long)
    for ax, gs in [("skill", sorted(SKILL_NAME)), ("target", ["7 target languages"]), ("total", ["unique ids", "rows"])]:
        for g in gs:
            r = {"group": SKILL_NAME.get(g, g)}
            for p in POOLS:
                x = L[(L.axis == ax) & (L.group == g) & (L.pool == p)]
                r[names[p]] = f"{int(x.unique_ids.iloc[0]):,}" if len(x) else "0"
            rows.append(r)
    write(t, pd.DataFrame(rows), long=L)


# --------------------------------------------------------------------------- 2. audit 5% ratios (+ figures)
def audit_tidy():
    from audit.metrics.quality_ties_audit import load_audit_pool
    from audit.metrics.run_audit import build_tidy, load_selection
    d = load_audit_pool()
    sels = [load_selection(f, dict(zip(d.pool_row_idx, d.id))) for f in sorted(glob.glob(P("audit/results/pilot_selections/*.json")))]
    return build_tidy(d, sels, ["resource_bucket", "skill_label"], counting="unique")


def table_audit_rr5(tidy=None):
    t = "audit_rr5"
    tidy = audit_tidy() if tidy is None else tidy
    x = tidy[np.isclose(tidy.budget, 0.05)]
    ci = pd.read_csv(P(W5 + "/rr_bootstrap_ci.csv"), dtype={"group": str}) \
        if os.path.exists(P(W5 + "/rr_bootstrap_ci.csv")) else None              # headline-label intervals
    rt = P(W5 + "/quality_ties/rr_quality_ties_lang2tax_all_budgets.csv")      # B6 CPU part, headline labels
    rt = pd.read_csv(rt, dtype={"group": str}) if os.path.exists(rt) else None
    rows, long = [], []
    for gc, ax, groups in [("resource_bucket", "resource_tier", TIERS), ("skill_label", "skill", sorted(SKILL_NAME))]:
        for g in groups:
            sub = x[(x.group_col == gc) & (x.group == g)]
            r = {"group": tier_name(g) if ax == "resource_tier" else SKILL_NAME[g],
                 "n unique": int(sub.pool_count.iloc[0]) if len(sub) else MISSING}
            for s in SEL_ORDER:
                if s == "quality":                    # Judge = random ties, filled below; pool order after it
                    continue
                v = sub[sub.selector == s].representation_ratio
                m, sd, n = stats(v)
                r[SEL[s]] = fmt(m, sd, n, 2, t, g, SEL[s])
                lo = hi = np.nan
                if ci is not None:
                    c = ci[(ci.selector == s) & (ci.axis == ax) & (ci.group == g) & np.isclose(ci.budget, 0.05)]
                    if len(c):
                        lo, hi = c.rr_p025.iloc[0], c.rr_p975.iloc[0]
                long.append(dict(axis=ax, group=g, selector=SEL[s], rr_mean=m, rr_sd=sd, n_seeds=n, ci_p025=lo, ci_p975=hi,
                                 ci_method=("hypergeometric" if s == "random" else "bootstrap (A6)") if not np.isnan(lo) else ""))
            if rt is not None:
                c = rt[(rt.axis == ax) & (rt.group == g) & np.isclose(rt.budget, 0.05)]
                vals = [c[f"rr_random_tie_s{s}"].iloc[0] for s in (0, 1, 2)] if len(c) else []
                m, sd, n = stats(vals)
                r["Judge"] = fmt(m, sd, n, 2, t, g, "Judge")
                long.append(dict(axis=ax, group=g, selector="Judge", rr_mean=m, rr_sd=sd, n_seeds=n,
                                 ci_p025=c.rr_1000_p025.iloc[0] if len(c) else np.nan,
                                 ci_p975=c.rr_1000_p975.iloc[0] if len(c) else np.nan, ci_method="1,000 tie orders (B6)"))
            else:
                r["Judge"] = fmt(np.nan, np.nan, 0, table=t, row=g, col="Judge")
            v = sub[sub.selector == "quality"].representation_ratio
            m, sd, n = stats(v)
            r[SEL["quality"]] = fmt(m, sd, n, 2, t, g, SEL["quality"])
            long.append(dict(axis=ax, group=g, selector=SEL["quality"], rr_mean=m, rr_sd=sd, n_seeds=n, ci_p025=np.nan,
                             ci_p975=np.nan, ci_method=""))
            rows.append(r)
    write(t, pd.DataFrame(rows), long=pd.DataFrame(long))


def figures_budget_curves(tidy=None):
    import math
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tidy = audit_tidy() if tidy is None else tidy
    COL = dict(zip(FIG_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
    MK = dict(zip(FIG_ORDER, ["o", "s", "^", "v", "D", "P", "X", "*"]))
    LS = dict(zip(FIG_ORDER, ["-", "--", "-", "--", "-", "--", "-", "--"]))
    INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    agg = tidy.groupby(["selector", "group_col", "group", "budget"]).agg(
        rr=("representation_ratio", "mean"), n=("pool_count", "first")).reset_index()
    agg = agg[agg.selector != "quality"]                      # Judge = random ties (W5/quality_ties, tie seeds 0-2)
    qt = pd.read_csv(P(W5 + "/quality_ties/rr_quality_ties_lang2tax_all_budgets.csv"), dtype={"group": str})
    agg = pd.concat([agg, pd.DataFrame(dict(selector="quality-rt", group_col=qt.axis.map({"resource_tier": "resource_bucket", "skill": "skill_label"}),
                                            group=qt.group, budget=qt.budget, rr=qt.rr_random_tie_mean_s0_2, n=qt.pool_unique))],
                    ignore_index=True)
    for gc, groups, fname, title in [("resource_bucket", TIERS, "fig_budget_curve_resource_tier.png", "Resource tier"),
                                     ("skill_label", sorted(SKILL_NAME), "fig_budget_curve_skill.png", "Skill")]:
        sub = agg[agg.group_col == gc]
        five = np.isin(np.round(sub.budget.astype(float), 4), BUDGETS5)
        data = sub.assign(selector=sub.selector.map(SEL),
                          note=np.where(five, "", "SemDeDup natural threshold (63.9%, not plotted)"))
        sub = sub[five]
        nc =4 if len(groups) == 8 else 3
        nr = math.ceil(len(groups) / nc)
        fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.6 * nr), squeeze=False, sharex=True)
        for i, g in enumerate(groups):
            ax = axes[i // nc][i % nc]
            gg = sub[sub.group == g]
            for s in FIG_ORDER:
                d = gg[gg.selector == s].sort_values("budget")
                if len(d):
                    ax.plot(d.budget * 100, d.rr, color=COL[s], ls=LS[s], marker=MK[s], ms=5, lw=1.6,
                            markeredgecolor="white", markeredgewidth=0.8,
                            label=SEL[s] + (" (mean of 3 seeds)" if s == "random" else " (mean of 3 tie orders)" if s == "quality-rt" else ""))
            ax.axhline(1.0, color=MUTED, lw=1, ls=":")
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 10, 25, 50])
            ax.set_xticklabels(["1", "5", "10", "25", "50"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            n = int(gg.n.iloc[0]) if len(gg) else 0
            ax.set_title(f"{tier_name(g) if gc == 'resource_bucket' else SKILL_NAME[g]} (n={n:,})", fontsize=9, color=INK)
            ax.tick_params(labelsize=8, colors=MUTED, labelbottom=True)
            ax.grid(axis="y", color=GRID, lw=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(GRID)
            if i % nc == 0:
                ax.set_ylabel("representation ratio", fontsize=8, color=MUTED)
            if i // nc == nr - 1:
                ax.set_xlabel("budget (%)", fontsize=8, color=MUTED)
        for j in range(len(groups), nr * nc):
            axes[j // nc][j % nc].axis("off")
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.93))           # no title: the caption goes in the paper
        fig.savefig(P(OUT, fname), dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        data.to_csv(P(OUT, fname.replace(".png", "_data.csv")), index=False)
        print(f"  {fname}")


# --------------------------------------------------------------------------- 3. language downstream (R4)
def r4_per_seed() -> pd.DataFrame:
    """Per-seed decisive macros for the 24,477 Round-4 cells, with the source of each value."""
    rows = []
    r = pd.read_parquet(P(R4, "eval/round4_results.parquet"))
    r = r[r.group.isin(DECISIVE)]
    for (sel, b, s, met), g in r.groupby(["selector", "budget", "seed", "metric"]):
        if met != "heldout_nll" and g.group.nunique() == len(DECISIVE):
            rows.append(dict(selector=sel, budget=b, seed=s, k=met, value=g.value.mean(), source="round4_results.parquet"))
    # s1/s2 of quality / perplexity-high / full: per-language held-out JSONs + seed-batch macros (A2)
    for f in glob.glob(P(A2F, "stageb/gemma-3-4b-pt/round4/eval/metrics/heldout_ppl/*.json")):
        name = os.path.basename(f)[:-5]
        sel, b, s = name.split("__")
        L = json.load(open(f, encoding="utf-8"))["languages"]
        if all(l in L for l in DECISIVE):
            rows.append(dict(selector=sel, budget=float(b[1:]), seed=int(s[1:]), k="heldout_ppl",
                             value=np.mean([L[l]["ppl"] for l in DECISIVE]), source="A2 heldout_ppl json"))
    sc = P(A2F, "stageb/gemma-3-4b-pt/round4/stageb_seed_results.csv")
    if os.path.exists(sc):
        for x in pd.read_csv(sc).itertuples():
            rows.append(dict(selector=x.selector, budget=x.budget, seed=x.seed, k=x.metric, value=x.value,
                             source="A2 stageb_seed_results.csv (macro, 4 dp)"))
    # B6: pool-order quality s0-2 and random-tie quality, per language (collected on the server)
    b6 = P("audit/results/acl2027/B6/b6_results.csv")
    if os.path.exists(b6):
        d = pd.read_csv(b6)
        d = d[d.cell.str.match(r"^quality-rt__b0\.\d+$") & d.group.isin(DECISIVE)]
        for (cell_, tb, s, met), g in d.groupby(["cell", "tie_break", "seed", "metric"]):
            if g.group.nunique() == len(DECISIVE):
                rows.append(dict(selector="quality" if tb == "pool_order" else "quality-rt", budget=float(cell_.split("__b")[1]),
                                 seed=s, k=met, value=g.value.mean(), source="B6 b6_results.csv"))
    d = pd.DataFrame(rows)
    pri = {"round4_results.parquet": 0, "B6 b6_results.csv": 1, "A2 heldout_ppl json": 2,
           "A2 stageb_seed_results.csv (macro, 4 dp)": 3}
    d["_p"] = d.source.map(pri)
    return d.sort_values("_p").drop_duplicates(["selector", "budget", "seed", "k"]).drop(columns="_p")


def table_language_downstream():
    t = "language_downstream"
    ps = r4_per_seed()
    summ = summarise(ps.assign(), ["selector", "budget"])
    cells_ = [("base", 0.0), ("full", 1.0)] + [(s, b) for b in (0.1, 0.25) for s in
                                              ("random", "perplexity-low", "perplexity-high", "quality-rt")] \
        + [("quality", b) for b in (0.1, 0.25)]                # sensitivity: released (file-order ties)
    cols = [("heldout_ppl", "Held-out ppl ↓"), ("chrf_eng_to_xx", "chrF++ eng→xx"), ("chrf_xx_to_eng", "chrF++ xx→eng"),
            ("belebele", "Belebele")]
    rows = []
    for s, b in cells_:
        name = SEL[s]
        r = {"selector": name, "budget": "—" if s in ("base", "full") else f"{b:.0%}"}
        ns = []
        for k, lab in cols:
            r[lab], n = cell(summ, dict(selector=s, budget=b), k, t, f"{name}@{b}", lab,
                             reason="B6 P1 not collected yet" if s == "quality-rt" else "not on disk")
            ns.append(n)
        r["n seeds"] = mark_n(r, [lab for _, lab in cols], ns)
        rows.append(r)
    write(t, pd.DataFrame(rows), long=ps)


# --------------------------------------------------------------------------- 4. skills
def table_skills(summ=None):
    t = "skills"
    summ = stagec_summary() if summ is None else summ
    cols = [("gsm8k", "GSM8K"), ("ifeval", "IFEval"), ("mbpp", "MBPP"), ("mmlu", "MMLU"), ("mmlu_full", "MMLU (full, skill pass)"),
            ("dec:heldout_ppl", "Target-lang ppl ↓"), ("con:heldout_ppl", "Control ppl ↓")]
    spec = [("base", "-", "base", 0.0), ("full", "-", "full", 1.0), ("random", "skill", "proportional", 0.1)]
    for s in ("perplexity-low", "perplexity-high", "quality-rt", "semdedup", "quality"):   # quality = file-order sensitivity
        spec += [(s, "-", "none", 0.1)]
        if s != "semdedup" or semdedup_protected() is not None:
            spec += [(s, "skill", "proportional", 0.1), (s, "skill", "absolute", 0.1)]
    rows = []
    for s, ax, fl, b in spec:
        name = f"{SEL[s]}" + ("" if s in ("base", "full") else f", {FLOOR.get(fl, fl)}")
        if s == "perplexity-low":                     # C2-9 arm C: evaluated on IFEval only
            name += {"proportional": " (IFEval only evaluated)",
                     "absolute": " (protects instruction-following; IFEval only evaluated)"}.get(fl, "")
        elif fl == "absolute" and skill_protected(s.replace("-rt", "")):
            name += " (protects " + " + ".join(x.replace("_", "-") for x in skill_protected(s.replace("-rt", ""))) + ")"
        r = {"cell": name}
        ns = []
        for k, lab in cols:
            reason = ("SemDeDup Wave-2 cells had no language eval (only full MMLU)" if s == "semdedup" and k == "mmlu"
                      else "only SemDeDup cells were evaluated with full MMLU in this table" if k == "mmlu_full" and s != "semdedup"
                      else "not on disk")
            r[lab], n = cell(summ, dict(selector=s, axis=ax, floor=fl, budget=b), k, t, name, lab, reason)
            ns.append(n)
        r["n seeds"] = mark_n(r, [lab for _, lab in cols], ns)
        rows.append(r)
    write(t, pd.DataFrame(rows), long=summ[summ.selector.isin([x[0] for x in spec])])
    # Part B: code (HumanEval, MBPP) and safety (XSTest)
    t2 = "skills_code_safety"
    c = pd.read_parquet(P("audit/results/stagec/partb/eval_code/skill_cells_results.parquet")).rename(columns={"benchmark": "k"})
    s_ = pd.read_parquet(P("audit/results/stagec/partb/eval_safety/xstest_cells_results.parquet")).rename(columns={"subscore": "k"})
    d = pd.concat([c, s_], ignore_index=True)
    d["selector"] = d.cell.str.split("__").str[0]
    ps = d.groupby(["selector", "mode", "k"]).agg(mean=("value", "mean"), sd=("value", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
                                                  n=("value", "size")).reset_index()
    cols2 = [("humaneval", "HumanEval"), ("mbpp", "MBPP"), ("xstest_unsafe_refusal", "XSTest unsafe refusal ↑"),
             ("xstest_safe_over_refusal", "XSTest over-refusal ↓")]
    rows = []
    for (sel, mode), g in ps.groupby(["selector", "mode"], sort=False):
        r = {"selector": SEL.get(sel, sel), "cell": mode.replace("__", ", ")}
        for k, lab in cols2:
            x = g[g.k == k]
            r[lab] = fmt(*(x[["mean", "sd", "n"]].iloc[0]), 3, t2, f"{sel} {mode}", lab) if len(x) else fmt(np.nan, np.nan, 0, table=t2, row=f"{sel} {mode}", col=lab)
        r["n seeds"] = int(g.n.max())
        rows.append(r)
    write(t2, pd.DataFrame(rows), long=ps)


# --------------------------------------------------------------------------- 5. floor recovery (language axis)
def table_floor_recovery(summ=None):
    t = "floor_recovery"
    summ = stagec_summary() if summ is None else summ
    cols = [("dec:heldout_ppl", "Target-lang ppl ↓"), ("con:heldout_ppl", "Control ppl ↓"), ("dec:belebele", "Target Belebele"),
            ("con:belebele", "Control Belebele"), ("dec:chrf_eng_to_xx", "chrF++ eng→xx"), ("dec:chrf_xx_to_eng", "chrF++ xx→eng"),
            ("mmlu", "MMLU"), ("gsm8k", "GSM8K"), ("ifeval", "IFEval")]
    spec = [("base", "-", "base", 0.0, "—"), ("full", "-", "full", 1.0, "—"),
            ("random", "-", "random", 0.1, "10%"), ("random", "-", "random", 0.02, "2%"),
            ("perplexity-high", "-", "none", 0.1, "10%")]
    for b, lab in ((0.1, "10%"), (0.02, "2%")):
        for s in ("perplexity-low", "quality-rt"):
            spec.append((s, "-", "none", b, lab))
            for fl in ("proportional", "absolute") + (("hybrid", "proportional-nogate") if (s, b) == ("perplexity-low", 0.1) else ()):
                spec.append((s, "language", fl, b, lab))
    for b, lab in ((0.1, "10%"), (0.02, "2%")):                 # sensitivity: released file-order Judge cells
        spec += [("quality", "-", "none", b, lab), ("quality", "language", "proportional", b, lab),
                 ("quality", "language", "absolute", b, lab)]
    rows = []
    for s, ax, fl, b, lab in spec:
        name = SEL[s] + ("" if s in ("base", "full", "random") else f", {FLOOR[fl]}")
        r = {"cell": name, "budget": lab}
        ns = []
        for k, cl in cols:
            r[cl], n = cell(summ, dict(selector=s, axis=ax, floor=fl, budget=b), k, t, f"{name}@{lab}", cl)
            ns.append(n)
        r["n seeds"] = mark_n(r, [cl for _, cl in cols], ns)
        rows.append(r)
    write(t, pd.DataFrame(rows), long=summ[summ.axis.isin(["-", "language"])])


# --------------------------------------------------------------------------- 6. gate ablation
def table_gate_ablation(summ=None):
    t = "gate_ablation"
    f = P("audit/results/acl2027/A2/derived/gate_ablation_per_seed.csv")
    summ = stagec_summary() if summ is None else summ
    rows, long = [], []
    if not os.path.exists(f):
        write(t, pd.DataFrame([{"condition": fmt(np.nan, np.nan, 0, table=t, row="all", col="all")}]))
        return
    d = pd.read_csv(f)
    d["gate"] = np.where(d.condition.str.contains("gateon"), "on", "off")
    vals = {}
    for gate, g in d.groupby("gate"):
        r = {"condition": f"Noised pool, PPL-low absolute, quality gate {gate}"}
        vals[gate] = g.decisive_macro.to_numpy()
        r["Target-lang ppl ↓"] = fmt(*stats(g.decisive_macro), 2, t, gate, "macro")
        for l in DECISIVE:
            r[l] = fmt(*stats(g[f"ppl_{l}"]), 2, t, gate, l)
        r["n seeds"] = len(g)
        rows.append(r)
        long += [dict(gate=gate, seed=int(c.rsplit("__s", 1)[1]), decisive_macro=v) for c, v in zip(g.condition, g.decisive_macro)]
    from scipy.stats import ttest_ind
    if {"on", "off"} <= set(vals):
        diff = vals["off"].mean() - vals["on"].mean()
        p = ttest_ind(vals["off"], vals["on"], equal_var=False).pvalue
        rows.append({"condition": "gate off − gate on", "Target-lang ppl ↓": f"{diff:+.2f} (Welch p = {p:.1g})",
                     **{l: "" for l in DECISIVE}, "n seeds": ""})
    ref, n = cell(summ, dict(selector="perplexity-low", axis="language", floor="absolute", budget=0.1), "dec:heldout_ppl", t,
                  "clean", "macro")
    rows.append({"condition": "Clean pool, PPL-low absolute (reference)", "Target-lang ppl ↓": ref, **{l: "" for l in DECISIVE},
                 "n seeds": str(n)})
    df = pd.DataFrame(rows).astype(object).fillna("")
    df["n seeds"] = df["n seeds"].map(lambda v: str(int(v)) if isinstance(v, (int, float)) and v != "" else v)
    write(t, df, long=pd.DataFrame(long))


# --------------------------------------------------------------------------- 7. cross-model
def table_crossmodel():
    t = "crossmodel"
    d = pd.read_parquet(P("audit/results/crossmodel/results.parquet"))
    ps = d.groupby(["base", "selector", "purpose", "floor", "metric"]).agg(
        mean=("value", "mean"), sd=("value", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan), n=("value", "size")).reset_index()
    cols = [("decisive_ppl", "Target-lang ppl ↓"), ("gsm8k", "GSM8K"), ("ifeval", "IFEval")]
    rows = []
    for (base, sel, pur, fl), g in ps.groupby(["base", "selector", "purpose", "floor"], sort=False):
        r = {"model": base, "selector": SEL.get(sel, sel), "protects": pur, "floor": fl}
        for k, lab in cols:
            x = g[g.metric == k]
            if len(x):
                r[lab] = fmt(*(x[["mean", "sd", "n"]].iloc[0]), DEC.get(k, 3), t, f"{base} {sel} {pur} {fl}", lab)
            else:
                r[lab] = "—" if base.startswith("Aya") and k != "decisive_ppl" else fmt(np.nan, np.nan, 0, table=t, row=f"{base} {sel} {pur} {fl}", col=lab)
        r["n seeds"] = int(g.n.max())
        rows.append(r)
    write(t, pd.DataFrame(rows), long=ps)


# --------------------------------------------------------------------------- 8. target-language appendix
def table_target_languages(summ=None):
    t = "target_languages"
    summ = stagec_summary() if summ is None else summ
    tl = pd.read_csv(P("audit/results/acl2027/A5c/target_language_tiers.csv"), dtype=str)
    gate = pd.read_csv(P(R4, "paper_exports/stageb_abovechance_gate.csv"))
    long = stagec_long()
    base = long[(long.selector == "base") & (long.metric == "heldout_ppl")].set_index("group").value
    rows = []
    for x in tl.itertuples():
        g = gate[gate.iso == x.iso639_3]
        r = {"ISO 639-3": x.iso639_3, "language": x.iso_ref_name, "role": x.group,
             "Joshi class (lang2tax)": x.tier_lang2tax, "builder tier (pre-A5c)": x.tier_builder,
             "match": x.match_method.replace("_", " "),
             "base Belebele": f"{g.base_belebele_acc.iloc[0]:.3f} ± {g.stderr.iloc[0]:.3f}" if len(g) else
             fmt(np.nan, np.nan, 0, table=t, row=x.iso639_3, col="base Belebele"),
             "above chance": str(bool(g.above_chance.iloc[0])) if len(g) else MISSING,
             "base held-out ppl": f"{base[x.iso639_3]:.2f}" if x.iso639_3 in base.index else
             fmt(np.nan, np.nan, 0, table=t, row=x.iso639_3, col="base held-out ppl"),
             "rows 10,842": x.rows_10842, "rows 24,477": x.rows_24477, "rows 37,090": x.rows_37090}
        rows.append(r)
    write(t, pd.DataFrame(rows))


# --------------------------------------------------------------------------- Stage C row reconciliation
def phase2_row_reconciliation():
    """Why PHASE2_SUMMARY said 2,419 rows when results.parquet has 2,239: reassemble from the server
    parquets collected in A2 with assemble_matrix's own converters and diff against the local table."""
    from audit.experiments.assemble_matrix import (from_language_parquet, from_skill_parquet, parse_matrix, parse_reuse)
    from audit.integrity.repair import PHASE2_KEY, pre_tag_view
    S = P(A2F, "stagec")
    rows = []
    from_language_parquet(f"{S}/phase2/matrix/eval/results.parquet", parse_matrix, rows)
    from_skill_parquet(f"{S}/phase2/matrix/eval_skill/skill_cells_results.parquet", parse_matrix, rows)
    from_language_parquet(f"{S}/phase1/eval/results.parquet", lambda c: parse_reuse(c, "language", 0.10), rows)
    from_language_parquet(f"{S}/phase2/necessity/armA_langtight/eval/results.parquet", lambda c: parse_reuse(c, "language", 0.02), rows)
    from_skill_parquet(f"{S}/phase2/necessity/armC_if_skill/eval/skill_cells_results.parquet", lambda c: parse_reuse(c, "skill", 0.10), rows)
    new = pd.DataFrame(rows).drop_duplicates(PHASE2_KEY, keep="last")
    loc = pre_tag_view(pd.read_parquet(P(PHASE2)), "b3")
    m = new.merge(loc[PHASE2_KEY + ["value"]], on=PHASE2_KEY, how="outer", indicator=True, suffixes=("_server", "_local"))
    only_server = m[m._merge == "left_only"]
    only_local = m[m._merge == "right_only"]
    both = m[m._merge == "both"]
    changed = both[(both.value_server - both.value_local).abs() > 1e-9]
    sd = only_server[only_server.selector == "semdedup"]
    rest = only_server[only_server.selector != "semdedup"]
    summary = pd.DataFrame([
        dict(item="results.parquet (local = server file, pre-B3)", rows=len(loc)),
        dict(item="+ SemDeDup Wave-2 rows (9 cell-seeds x 16 metrics)", rows=len(sd)),
        dict(item="+ other rows only in the full reassembly (listed in phase2_rows_36.csv)", rows=len(rest)),
        dict(item="= PHASE2_SUMMARY count", rows=len(loc) + len(sd) + len(rest)),
        dict(item="anchor rows (base/full) not reassembled here: anchors.json was not collected", rows=len(only_local)),
        dict(item="shared rows whose value differs (MMLU: skill-pass full MMLU replaced the language-eval MMLU by keep-last)",
             rows=len(changed)),
        dict(item="results.parquet now (after B3: +142 rows)", rows=len(pd.read_parquet(P(PHASE2)))),
    ])
    summary.to_csv(P(OUT, "phase2_row_reconciliation.csv"), index=False)
    rest[PHASE2_KEY + ["value_server"]].rename(columns={"value_server": "value"}).to_csv(P(OUT, "phase2_rows_36.csv"), index=False)
    changed[PHASE2_KEY + ["value_server", "value_local"]].to_csv(P(OUT, "phase2_mmlu_keep_last_overwrites.csv"), index=False)
    seeds = sd.groupby(["selector", "axis", "floor", "budget"]).seed.agg(lambda s: ",".join(map(str, sorted(set(s))))).reset_index()
    seeds.to_csv(P(OUT, "semdedup_w2_cells.csv"), index=False)
    print("  phase2_row_reconciliation: " + "; ".join(f"{r.item.split(' (')[0]} {r.rows}" for r in summary.itertuples()))


TABLES = {"pools": table_pools, "audit_rr5": table_audit_rr5, "language_downstream": table_language_downstream,
          "skills": table_skills, "floor_recovery": table_floor_recovery, "gate_ablation": table_gate_ablation,
          "crossmodel": table_crossmodel, "target_languages": table_target_languages}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, choices=list(TABLES) + ["figures", "reconcile"])
    a = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(P(OUT), exist_ok=True)
    todo = a.only or list(TABLES) + ["figures", "reconcile"]
    tidy = audit_tidy() if {"audit_rr5", "figures"} & set(todo) else None
    summ = stagec_summary() if {"skills", "floor_recovery", "gate_ablation", "target_languages"} & set(todo) else None
    for name in todo:
        if name == "figures":
            figures_budget_curves(tidy)
        elif name == "reconcile":
            phase2_row_reconciliation()
        elif name in ("audit_rr5",):
            TABLES[name](tidy)
        elif name in ("skills", "floor_recovery", "gate_ablation", "target_languages"):
            TABLES[name](summ)
        else:
            TABLES[name]()
    ms = pd.DataFrame(_missing, columns=["table", "row", "column", "reason"])
    ms.to_csv(P(OUT, "MISSING.csv"), index=False)
    print(f"MISSING cells: {len(ms)}" + ("" if ms.empty else "\n" + ms.groupby(["table", "reason"]).size().to_string()))


if __name__ == "__main__":
    main()
