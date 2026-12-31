"""Paper tables (A7): one function per table. Each reads the results parquets/CSVs and writes
<name>.csv and <name>.tex (a LaTeX tabular body) to audit/results/acl2027/tables/.

    python -m audit.paper.tables              # every table + the two budget-curve figures
    python -m audit.paper.tables --only floor_recovery skills
    (W10) if paper/main.tex exists, every numeric table in it is then diffed against these values
    (audit/paper/table_diff.py -> audit/results/acl2027/W10/table_diff.csv); --no_diff skips that.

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
import re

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
CELLS: dict[str, pd.DataFrame] = {}      # table -> every display cell with its full-precision numbers (for W10 diff)


class Num(str):
    """A display string that also carries its full-precision numbers by role (main, sd, p, lo, hi, n)."""
    def __new__(cls, text, **roles):
        o = str.__new__(cls, text)
        o.roles = {k: float(v) for k, v in roles.items() if v is not None and not (isinstance(v, float) and np.isnan(v))}
        o.bold = None
        o.mark = None
        return o


def keep(new: str, old) -> str:
    """Re-wrap a string built from a Num so its numbers survive (e.g. appended "(n=2)" or "‡")."""
    if isinstance(old, Num):
        o = Num(new, **old.roles)
        o.bold, o.mark = old.bold, old.mark
        return o
    return new


def boldify(v, flag: bool):
    v = v if isinstance(v, Num) else Num(str(v))
    v.bold = bool(flag)
    return v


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
    if n < 2 or np.isnan(sd):
        return Num(f"{mean:.{dec}f}", main=mean)
    return Num(f"{mean:.{dec}f} ± {sd:.{dec}f}", main=mean, sd=sd)


def tex_escape(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    return (s.replace("±", r"$\pm$").replace("→", r"$\rightarrow$").replace("↓", r"$\downarrow$")
            .replace("—", "---"))


def write(name: str, df: pd.DataFrame, tex_cols: list[str] | None = None, long: pd.DataFrame | None = None,
          keys: list[str] | None = None, source: str | dict = "") -> None:
    """<name>.csv (display table), <name>.tex (tabular body), optional <name>_long.csv (numbers).
    Every cell is also registered in CELLS[name] (row key = `keys` columns, default the first) with its
    full-precision numbers, the source file(s) and the bold flag, for the W10 paper diff."""
    os.makedirs(P(OUT), exist_ok=True)
    keys = keys or [df.columns[0]]
    reg = []
    for _, r in df.iterrows():
        rk = " | ".join(str(r[k]) for k in keys)
        for c in df.columns:
            if c in keys:
                continue
            v = r[c]
            reg.append(dict(row=rk, col=c, display=str(v), roles=getattr(v, "roles", {}), bold=getattr(v, "bold", None),
                            mark=getattr(v, "mark", None),
                            source=source.get(c, source.get("*", "")) if isinstance(source, dict) else source))
    CELLS[name] = pd.DataFrame(reg)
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
            r[lab] = keep(f"{r[lab]} (n={n})", r[lab])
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
    return (keep(v + N5, v) if int(r["n"]) == 5 else v), int(r["n"])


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
    write(t, pd.DataFrame(rows), long=L, source=W5 + "/pools_relabeled.csv + pool metadata parquets")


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
    write(t, pd.DataFrame(rows), long=pd.DataFrame(long),
          source={"*": "audit/results/pilot_selections/*.json (10,842 pool)", "Judge": W5 + "/quality_ties/rr_quality_ties_lang2tax_all_budgets.csv"})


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
    write(t, pd.DataFrame(rows), long=ps, keys=["selector", "budget"],
          source=R4 + "/eval/round4_results.parquet + A2 + B6/b6_results.csv")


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
    write(t, pd.DataFrame(rows), long=summ[summ.selector.isin([x[0] for x in spec])], source=PHASE2 + " + B6/B6b + A2 (SemDeDup W2)")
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
    write(t2, pd.DataFrame(rows), long=ps, keys=["selector", "cell"],
          source="audit/results/stagec/partb/eval_code + eval_safety parquets")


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
    write(t, pd.DataFrame(rows), long=summ[summ.axis.isin(["-", "language"])], keys=["cell", "budget"],
          source=PHASE2 + " + B6/B6b")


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
    write(t, df, long=pd.DataFrame(long), source="audit/results/acl2027/A2/derived/gate_ablation_per_seed.csv")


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
    write(t, pd.DataFrame(rows), long=ps, keys=["model", "selector", "protects", "floor"],
          source="audit/results/crossmodel/results.parquet")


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
    write(t, pd.DataFrame(rows), source="A5c/target_language_tiers.csv + R4 above-chance gate + Stage C base ppl")


# --------------------------------------------------------------------------- 9. skills on the full GSM8K / IFEval (B4)
B4 = "audit/results/acl2027/B4"


def table_skills_fullset(summ=None):
    """The skill table with GSM8K (all 1,319) and IFEval (all 541) from B4; Judge = random ties.
    MBPP, MMLU and the language ppl columns are the Stage C values (as in `skills`)."""
    t = "skills_fullset"
    summ = stagec_summary() if summ is None else summ
    b4 = pd.read_csv(P(B4, "skills_fullset_per_seed.csv"))
    spec = [("base", "-", "base", 0.0), ("full", "-", "full", 1.0), ("random", "skill", "proportional", 0.1)]
    for s in ("perplexity-high", "perplexity-low", "quality-rt", "semdedup", "quality"):
        spec += [(s, "-", "none", 0.1), (s, "skill", "proportional", 0.1), (s, "skill", "absolute", 0.1)]
    cols_b4 = [("gsm8k_full", "GSM8K"), ("ifeval_full", "IFEval")]
    cols_sc = [("mbpp", "MBPP"), ("mmlu", "MMLU"), ("mmlu_full", "MMLU (full, skill pass)"),
               ("dec:heldout_ppl", "Target-lang ppl ↓"), ("con:heldout_ppl", "Control ppl ↓")]
    rows = []
    for s, ax, fl, b in spec:
        name = SEL[s] + ("" if s in ("base", "full") else f", {FLOOR.get(fl, fl)}")
        r = {"cell": name}
        prot = skill_protected(s.replace("-rt", "")) if fl == "absolute" else None
        if s == "perplexity-low" and fl == "absolute":
            prot = ["instruction_following"]                     # C2-9 arm C
        r["protects"] = " + ".join(x.replace("_", "-") for x in prot) if prot else ""
        ns = []
        g = b4[b4.cell == name]
        for k, lab in cols_b4:
            r[lab] = fmt(*stats(g[k]), 3, t, name, lab, reason="no B4 full-set value")
            ns.append(int(g[k].notna().sum()))
        for k, lab in cols_sc:
            reason = ("only SemDeDup cells were evaluated with full MMLU" if k == "mmlu_full" and s != "semdedup"
                      else "SemDeDup Wave-2 cells had no language eval" if s == "semdedup" and k != "mmlu_full" and k != "mbpp"
                      else "not on disk")
            if (s, fl, k) == ("perplexity-low", "none", "mbpp"):      # B4 (b): Part B adapters, MBPP-200
                v = pd.read_csv(P(B4, "ppl_low_none_skills.csv"))
                v = pd.to_numeric(v[v.seed.astype(str).str.isdigit()].mbpp_200_pass1)
                r[lab], n = fmt(*stats(v), 3, t, name, lab), len(v)
            else:
                r[lab], n = cell(summ, dict(selector=s, axis=ax, floor=fl, budget=b), k, t, name, lab, reason)
            ns.append(n)
        r["n seeds"] = mark_n(r, [lab for _, lab in cols_b4 + cols_sc], ns)
        rows.append(r)
    src = {"GSM8K": B4 + "/skills_fullset_per_seed.csv", "IFEval": B4 + "/skills_fullset_per_seed.csv",
           "MBPP": "Stage C (PPL-low none: " + B4 + "/ppl_low_none_skills.csv)",
           "*": PHASE2 + " + B6/B6b + A2 (SemDeDup W2)"}
    write(t, pd.DataFrame(rows), long=b4, source=src)


# --------------------------------------------------------------------------- 10. allocation rules (B2, B2b)
def _welch(a, b):
    from scipy.stats import ttest_ind
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    return float(ttest_ind(a, b, equal_var=False).pvalue) if len(a) > 1 and len(b) > 1 else np.nan


def _vs(vals, ref, dec, table, row, col, with_p=True):
    """mean ± SD (p = Welch vs ref), carrying full precision."""
    m, sd, n = stats(vals)
    if n == 0:
        return fmt(np.nan, np.nan, 0, table=table, row=row, col=col)
    base = f"{m:.{dec}f}" + ("" if n < 2 else f" ± {sd:.{dec}f}")
    p = _welch(vals, ref) if with_p and ref is not None else np.nan
    txt = base + (f" (p = {p:.2g})" if not np.isnan(p) else "") + (" (n = 1)" if n == 1 else "")
    return Num(txt, main=m, sd=sd if n > 1 else None, p=p if not np.isnan(p) else None)


def random10_per_seed(summ_long=None) -> pd.DataFrame:
    """Random@10% (37,090 pool) per seed: Phase 2 seeds 0-2 + B6b seeds 3-4, as macros."""
    keys = ["selector", "axis", "floor", "budget"]
    m = macros(stagec_long() if summ_long is None else summ_long, keys)
    return m[(m.selector == "random") & (m.floor == "random") & np.isclose(m.budget.astype(float), 0.1)]


def table_allocation():
    t = "allocation"
    b2 = pd.read_csv(P("audit/results/acl2027/B2/b2_per_seed.csv"))
    b2b = pd.read_csv(P("audit/results/acl2027/B2b/b2b_per_seed.csv"))
    b2b = b2b.assign(rule=b2b.rule.replace({"ccs (B2)": "ccs", "ccs (B2b)": "ccs"}))
    d = pd.concat([b2b, b2], ignore_index=True).drop_duplicates(["selector", "rule", "metric", "seed"], keep="first")
    rnd = random10_per_seed()
    kmap = {"target ppl": "dec:heldout_ppl", "target Belebele": "dec:belebele", "GSM8K": "gsm8k", "IFEval": "ifeval",
            "control ppl": "con:heldout_ppl"}
    cols = [("target ppl", "Target ppl ↓", 2), ("target Belebele", "Target Belebele", 3), ("GSM8K", "GSM8K", 3),
            ("IFEval", "IFEval", 3), ("control ppl", "Control ppl ↓", 2)]
    rules = ["none", "proportional", "T-all", "U-all", "T-grouped", "U-grouped", "ccs", "absolute"]
    rname = {"ccs": "CCS", "none": "none", "proportional": "proportional", "absolute": "absolute"}
    rows = []
    for sel in ("Judge", "PPL-low"):
        for ru in rules:
            g = d[(d.selector == sel) & (d.rule == ru)]
            if g.empty:
                continue
            r = {"selector": sel, "rule": rname.get(ru, ru),
                 "source": "B2b" if (sel, ru) == ("PPL-low", "ccs") else "B2" if ru in ("T-all", "U-all", "T-grouped", "U-grouped", "ccs") else "Stage C"}
            ns = []
            for met, lab, dec in cols:
                v = g[g.metric == met].sort_values("seed").value.to_numpy()
                ref = rnd[rnd.k == kmap[met]].value.to_numpy()
                r[lab] = _vs(v, ref, dec, t, f"{sel} {ru}", lab)
                ns.append(len(v))
            r["n seeds"] = max(ns)
            rows.append(r)
    r = {"selector": "Random", "rule": "(reference)", "source": "Phase 2 + B6b"}
    for met, lab, dec in cols:
        v = rnd[rnd.k == kmap[met]].value.to_numpy()
        m, sd, n = stats(v)
        r[lab] = keep(f"{fmt(m, sd, n, dec, t, 'Random', lab)} (n = {n})", fmt(m, sd, n, dec))
    r["n seeds"] = int(rnd[rnd.k == "dec:heldout_ppl"].seed.nunique())
    rows.append(r)
    write(t, pd.DataFrame(rows), long=d, keys=["selector", "rule"],
          source={"*": "audit/results/acl2027/B2/b2_per_seed.csv + B2b/b2b_per_seed.csv; Random: " + PHASE2 + " + B6b"})


# --------------------------------------------------------------------------- 11. source vs language (W8)
SCORE_NAME = {"judge": "Judge", "response_loss": "Response loss", "ifd": "IFD", "rdsplus": "RDS+"}
FIT_NAME = {"all": "", "aya_only": " (Aya only)", "muri_only": " (MURI-IT only)", "aya_muri_sensitivity": " (Aya + MURI-IT)"}


def table_source():
    """W8: OLS (HC3) tier coefficients (vs tier 5; tier 3 within MURI-IT) and entered-last partial R²."""
    t = "source"
    f = "audit/results/acl2027/W8/source_vs_language.csv"
    d = pd.read_csv(P(f), dtype={"term": str, "tier_ref": str})
    d = d[d.method == "ols_hc3"]
    rows = []
    for fit in FIT_NAME:
        for sc in SCORE_NAME:
            g = d[(d.fit == fit) & (d.score == sc)]
            if g.empty:
                continue
            r = {"score": SCORE_NAME[sc] + FIT_NAME[fit], "reference tier": g.tier_ref.iloc[0], "n": int(g.n.iloc[0])}
            for k in ["0", "1", "2", "3", "4"]:
                x = g[(g.term_type == "tier") & (g.term == k)]
                r[f"tier {k}"] = (Num(f"{x.coef.iloc[0]:+.2f} [{x.ci_lo.iloc[0]:.2f}, {x.ci_hi.iloc[0]:.2f}]",
                                      main=x.coef.iloc[0], lo=x.ci_lo.iloc[0], hi=x.ci_hi.iloc[0], p=x.p.iloc[0])
                                  if len(x) else "—")
            for blk in ("tier", "source"):
                x = g[(g.term_type == "block_entered_last") & (g.term == blk)]
                r[f"partial R² {blk}"] = (Num(f"{x.partial_r2.iloc[0]:.3f}", main=x.partial_r2.iloc[0])
                                          if len(x) and pd.notna(x.partial_r2.iloc[0]) else "—")
            r["R²"] = Num(f"{g.r2.iloc[0]:.3f}", main=g.r2.iloc[0])
            rows.append(r)
    write(t, pd.DataFrame(rows), long=d, source=f)


# --------------------------------------------------------------------------- 12. single-source pools (B1)
def table_singlesource():
    """B1: 5% representation ratios by tier in the mixed 10,842 pool (headline) and the two single-source pools.
    Bold = the A6 bootstrap (Random: hypergeometric) 95% interval excludes 1. SemDeDup has no interval."""
    t = "singlesource"
    B1 = "audit/results/acl2027/B1"
    head = pd.read_csv(P(OUT, "audit_rr5_long.csv"), dtype={"group": str})
    head = head[head.axis == "resource_tier"]
    order = [("random", "Random"), ("perplexity-high", "PPL-high"), ("perplexity-low", "PPL-low"),
             ("perplexity-mid", "PPL-mid"), ("ifd", "IFD"), ("semdedup", "SemDeDup"),
             ("Judge (random ties)", "Judge"), ("rdsplus", "RDS+")]
    boot_name = {"Judge (random ties)": "quality (random ties)"}
    pools = {}
    for p in ("muri", "aya"):
        rr = pd.read_csv(P(B1, p, "rr_by_tier_all_budgets.csv"), dtype={"group": str})
        ci = pd.read_csv(P(B1, p, "rr_bootstrap_ci.csv"), dtype={"group": str})
        pools[p] = (rr[np.isclose(rr.budget, 0.05)], ci[np.isclose(ci.budget, 0.05)])
    rows = []
    for key, name in order:
        r = {"selector": name}
        for g in ["0", "1", "2", "3", "4", "5"]:
            h = head[(head.selector == name) & (head.group == g)]
            r[f"Headline {g}"] = (Num(f"{h.rr_mean.iloc[0]:.2f}", main=h.rr_mean.iloc[0]) if len(h)
                                  else fmt(np.nan, np.nan, 0, table=t, row=name, col=f"Headline {g}"))
        for p, lab in (("muri", "MURI-IT only"), ("aya", "Aya only")):
            rr, ci = pools[p]
            for g in ["0", "1", "2", "3", "4", "5"]:
                x = rr[(rr.selector == key) & (rr.group == g)]
                c = ci[(ci.selector == boot_name.get(key, key)) & (ci.group == g)]
                if x.empty:
                    r[f"{lab} {g}"] = fmt(np.nan, np.nan, 0, table=t, row=name, col=f"{lab} {g}")
                    continue
                v = x.representation_ratio.iloc[0]
                if len(c):
                    lo, hi = c.rr_p025.iloc[0], c.rr_p975.iloc[0]
                    r[f"{lab} {g}"] = boldify(Num(f"{v:.2f} [{lo:.2f}, {hi:.2f}]", main=v, lo=lo, hi=hi),
                                              lo > 1 or hi < 1)
                else:
                    r[f"{lab} {g}"] = boldify(Num(f"{v:.2f}", main=v), False)
        rows.append(r)
    write(t, pd.DataFrame(rows), source={"*": f"{B1}/{{muri,aya}}/rr_by_tier_all_budgets.csv + rr_bootstrap_ci.csv",
                                         **{f"Headline {g}": "tables/audit_rr5_long.csv" for g in "012345"}})


# --------------------------------------------------------------------------- 13. FLORES parallel probe (B9)
def table_flores():
    """B9: tier means of each scorer on identical FLORES content (recomputed from per-example scores) and the
    item-paired mixed-model contrasts vs tier 5 (mixed_contrasts.csv)."""
    t = "flores"
    B9 = "audit/results/acl2027/B9"
    e = pd.read_csv(P(B9, "per_example_scores.csv.gz"))
    e = e[e.in_tier_comparison]
    lang = e.groupby(["tier", "language"]).agg(judge=("judge_score", "mean"), loss=("ppl_nll", "mean"),
                                               ifd=("ifd_score", "mean"), five=("judge_score", lambda x: (x == 5).mean()))
    mc = pd.read_csv(P(B9, "mixed_contrasts.csv"))
    rows = []
    for tier in sorted(e.tier.unique()):
        x = e[e.tier == tier]
        langs = lang.loc[tier]
        r = {"tier": str(tier), "languages": " ".join(sorted(x.language.unique())), "examples": len(x)}
        for col, k, sc, dec in (("judge_score", "judge", "judge", 2), ("ppl_nll", "loss", "response_loss", 2),
                                ("ifd_score", "ifd", "ifd", 2)):
            nm = {"judge": "Judge", "loss": "Response loss", "ifd": "IFD"}[k]
            m, sd = x[col].mean(), langs[k].std(ddof=1)
            r[f"{nm} Mean"] = Num(f"{m:.{dec}f} ± {sd:.{dec}f}", main=m, sd=sd)
            c = mc[(mc.score == sc) & (mc.term == f"tier {tier} - tier 5")]
            r[f"{nm} vs. 5"] = (Num(f"{c.coef.iloc[0]:+.2f} [{c.ci_lo.iloc[0]:.2f}, {c.ci_hi.iloc[0]:.2f}]",
                                       main=c.coef.iloc[0], lo=c.ci_lo.iloc[0], hi=c.ci_hi.iloc[0], p=c.p.iloc[0])
                                   if len(c) else "—")
        r["Judge share of 5s"] = Num(f"{(x.judge_score == 5).mean():.3f}", main=(x.judge_score == 5).mean())
        rows.append(r)
    write(t, pd.DataFrame(rows), source={"*": B9 + "/per_example_scores.csv.gz",
                                         **{f"{n} vs. 5": B9 + "/mixed_contrasts.csv" for n in ("Judge", "Response loss", "IFD")}})


# --------------------------------------------------------------------------- 14. Llama-3.1-8B (C2)
C2 = "audit/results/acl2027/C2"
C2_CROSS = "audit/results/crossmodel/llama-3.1-8b/eval/metrics/heldout_ppl"


def table_llama():
    """C2: language pool (24,477) at 10% on Llama-3.1-8B beside Gemma-3-4B, with each selector minus Random
    (Welch p); and the correction pool (37,090) cells against C2's Random@10%."""
    t = "llama"
    ps = pd.read_csv(P(C2, "c2_per_seed.csv"))
    g4 = r4_per_seed()
    cols = [("target_ppl", "heldout_ppl", "Held-out ppl ↓", 2), ("chrf_eng_to_xx", "chrf_eng_to_xx", "chrF++ eng→xx", 2),
            ("belebele", "belebele", "Belebele", 3), ("control_ppl", None, "Control ppl ↓", 2)]
    rows = []
    for model in ("Llama-3.1-8B", "Gemma-3-4B-pt"):
        for sel in ("base", "random", "perplexity-low", "quality-rt"):
            r = {"model": model, "selector": SEL[sel]}
            for kl, kg, lab, dec in cols:
                if model.startswith("Llama"):
                    v = ps[(ps.selector == sel) & ps.pool.isin(["lang", "-"])][kl].dropna().to_numpy()
                    ref = ps[(ps.selector == "random") & (ps.pool == "lang")][kl].dropna().to_numpy()
                else:
                    b = 0.0 if sel == "base" else 0.1
                    v = g4[(g4.selector == sel) & np.isclose(g4.budget, b) & (g4.k == kg)].value.to_numpy() if kg else np.array([])
                    ref = g4[(g4.selector == "random") & np.isclose(g4.budget, 0.1) & (g4.k == kg)].value.to_numpy() if kg else None
                r[lab] = fmt(*stats(v), dec, t, f"{model} {sel}", lab,
                             reason="control ppl not in the Gemma R4 eval" if kg is None else "not on disk")
                if sel in ("perplexity-low", "quality-rt"):
                    if len(v) and ref is not None and len(ref):
                        dlt, p = np.mean(v) - np.mean(ref), _welch(v, ref)
                        r[f"{lab} minus Random"] = Num(f"{dlt:+.{dec}f} (p = {p:.2g})", main=dlt, p=p)
                    else:
                        r[f"{lab} minus Random"] = fmt(np.nan, np.nan, 0, table=t, row=f"{model} {sel}", col=f"{lab} minus Random")
                else:
                    r[f"{lab} minus Random"] = "—"
            r["n seeds"] = int(len(ps[(ps.selector == sel) & ps.pool.isin(["lang", "-"])])) if model.startswith("Llama") \
                else int(g4[(g4.selector == sel) & np.isclose(g4.budget, 0.0 if sel == "base" else 0.1) & (g4.k == "heldout_ppl")].seed.nunique())
            rows.append(r)
    write(t, pd.DataFrame(rows), keys=["model", "selector"],
          source={"*": C2 + "/c2_per_seed.csv (Llama); " + R4 + " + B6 (Gemma)"})
    # correction pool
    t2 = "llama_correction"
    rnd = ps[ps.pool == "corr"]
    rows = []
    r = {"cell": "Random @10% (C2)"}
    for k, lab, dec in (("target_ppl", "Target ppl ↓", 2), ("control_ppl", "Control ppl ↓", 2),
                        ("chrf_eng_to_xx", "chrF++ eng→xx", 2), ("belebele", "Belebele", 3)):
        r[lab] = fmt(*stats(rnd[k]), dec, t2, "Random", lab)
    r["Target ppl minus Random"] = "reference"
    r["n seeds"] = int(rnd.target_ppl.notna().sum())
    rows.append(r)
    for sel, nm in (("perplexity-low", "PPL-low"), ("quality", "Judge, file order (released)")):
        for fl in ("none", "proportional", "absolute"):
            pat = f"{C2_CROSS}/{sel}__none__s*.json" if fl == "none" else f"{C2_CROSS}/{sel}__lang__{fl}__s*.json"
            v, c = [], []
            for f in sorted(glob.glob(P(pat))):
                L = json.load(open(f, encoding="utf-8"))["languages"]
                if all(l in L for l in DECISIVE):
                    v.append(float(np.mean([L[l]["ppl"] for l in DECISIVE])))
                if all(l in L for l in CONTROL):
                    c.append(float(np.mean([L[l]["ppl"] for l in CONTROL])))
            r = {"cell": f"{nm}, {fl}", "Target ppl ↓": fmt(*stats(v), 2, t2, nm, "target"),
                 "Control ppl ↓": fmt(*stats(c), 2, t2, nm, "control"),
                 "chrF++ eng→xx": fmt(np.nan, np.nan, 0, table=t2, row=f"{nm}, {fl}", col="chrF", reason="cross-model cells: chrF not collected"),
                 "Belebele": fmt(np.nan, np.nan, 0, table=t2, row=f"{nm}, {fl}", col="Belebele", reason="cross-model cells: Belebele not collected")}
            if v:
                dlt, p = np.mean(v) - rnd.target_ppl.mean(), _welch(v, rnd.target_ppl)
                r["Target ppl minus Random"] = Num(f"{dlt:+.2f} (p = {p:.2g})", main=dlt, p=p)
            else:
                r["Target ppl minus Random"] = fmt(np.nan, np.nan, 0, table=t2, row=f"{nm}, {fl}", col="minus Random")
            r["n seeds"] = len(v)
            rows.append(r)
    write(t2, pd.DataFrame(rows), source={"*": C2_CROSS + "/*.json", "Target ppl ↓": C2_CROSS + "/*.json; Random: " + C2 + "/c2_per_seed.csv"})


# --------------------------------------------------------------------------- 15. main.tex layouts (W10)
# One function per numeric table of the paper, in the paper's own rows and columns, so that
# audit/paper/table_diff.py can compare every printed number. Written as tables/tab_<label>.csv/.tex.
def _n(v, dec, **kw):
    return Num(f"{v:.{dec}f}", main=v, **kw) if v is not None and pd.notna(v) else MISSING


def _mark(v, flag):
    v = v if isinstance(v, Num) else Num(str(v))
    v.mark = bool(flag)
    return v


def _range(vals) -> str:
    vals = sorted(int(x) for x in vals)
    if not vals:
        return MISSING
    return f"{vals[0]:,}" if vals[0] == vals[-1] else Num(f"[{vals[0]:,}, {vals[-1]:,}]", lo=vals[0], hi=vals[-1])


TIER_ROW = {**{g: f"Tier {g}" for g in "012345"}, "unidentified": "Unidentified", "unlisted": "Unlisted"}


def tab_pools():
    from audit.labels.report_a5b import POOLS
    md = {p: pd.read_parquet(P(s["md"])) for p, s in POOLS.items()}
    pr = pd.read_csv(P(W5 + "/pools_relabeled.csv"), dtype={"tier": str, "pool": str})
    pr = pr[pr.labeling == "lang2tax_muri_config_flagged"]
    muri = {p: int((d.source == "muri").sum()) for p, d in md.items()}
    tgt = {p: int(d.language.isin(DECISIVE).sum()) for p, d in md.items()}
    low = int(pr[(pr.pool == "10842") & pr.tier.isin(["0", "1", "2"])].unique_examples.sum())
    a, l, c = len(md["10842"]), len(md["24477"]), len(md["37090"])
    per = lambda p: tgt[p] // len(DECISIVE)                  # target-language rows per language
    rows = [
        {"Pool": "Audit", "N": f"{a:,}", "Construction": f"{a - muri['10842']:,} Tülu 3 + {muri['10842']:,} MURI-IT", "Target": "--"},
        {"Pool": "Audit (cont.)", "N": "", "Construction": f"({low:,} examples in tiers [0, 2])", "Target": ""},
        {"Pool": "Language", "N": f"{l:,}", "Construction": f"audit pool - {a + tgt['24477'] - l:,} target rows",
         "Target": _n(100 * tgt["24477"] / l, 0)},
        {"Pool": "Language (cont.)", "N": "", "Construction": f"+ 7×{per('24477'):,} MURI-IT", "Target": ""},
        {"Pool": "Correction", "N": f"{c:,}", "Construction": f"{c - muri['37090']:,} Tülu 3", "Target": _n(100 * tgt["37090"] / c, 0)},
        {"Pool": "Correction (cont.)", "N": "", "Construction": f"+ 7×{per('37090'):,} MURI-IT", "Target": ""},
    ]
    write("tab_pools", pd.DataFrame(rows), source="pool metadata parquets (audit/labels/report_a5b.POOLS) + W5/pools_relabeled.csv")


RR_SKILLS = [("math", "Math"), ("multilingual", "Multi."), ("code", "Code"), ("chat", "Chat"), ("safety", "Safety"),
             ("general", "Gen."), ("instruction_following", "IF"), ("science", "Sci."), ("other", "Other")]


def tab_rr(tidy=None):
    tidy = audit_tidy() if tidy is None else tidy
    long = pd.read_csv(P(OUT, "audit_rr5_long.csv"), dtype={"group": str})
    x = tidy[np.isclose(tidy.budget, 0.05)]
    tiers = [(g, g) for g in "012345"] + [("unidentified", "Unid.")]
    col = lambda ax, lab: f"Resource tier (0 = lowest) {lab}" if ax == "resource_tier" else f"Skill {lab}"
    groups = [("resource_tier", g, lab) for g, lab in tiers] + [("skill", g, lab) for g, lab in RR_SKILLS]
    rows = [{"Selector": "Unique examples", **{col(ax, lab): Num(f"{int(x[(x.group == g)].pool_count.iloc[0]):,}",
                                                                 main=int(x[(x.group == g)].pool_count.iloc[0]))
                                               for ax, g, lab in groups}}]
    for s in FIG_ORDER:
        name = SEL[s]
        r = {"Selector": name}
        for ax, g, lab in groups:
            v = long[(long.selector == name) & (long.axis == ax) & (long.group == g)].rr_mean
            r[col(ax, lab)] = boldify(_n(v.iloc[0], 2), round(v.iloc[0], 2) <= 0.10) if len(v) else \
                fmt(np.nan, np.nan, 0, table="tab_rr", row=name, col=lab)
        rows.append(r)
    jb = pd.read_csv(P(W5 + "/judge_by_tier.csv"), dtype={"tier": str})
    jb = jb[jb.labeling == "lang2tax_muri_config_flagged"].set_index("tier")["mean"]
    rows.append({"Selector": "Judge rating", **{col("resource_tier", lab): _n(jb.get(g), 2) for g, lab in tiers},
                 **{col("skill", lab): "" for _, lab in RR_SKILLS}})
    write("tab_rr", pd.DataFrame(rows), source={"*": "tables/audit_rr5_long.csv (pilot_selections; Judge = W5 random ties)",
                                                **{col("resource_tier", lab): "tables/audit_rr5_long.csv; Judge rating: W5/judge_by_tier.csv" for _, lab in tiers}})


def tab_ci():
    c = pd.read_csv(P(W5 + "/rr_bootstrap_ci.csv"), dtype={"group": str})
    c = c[np.isclose(c.budget, 0.05)]
    sels = [("random", "Random"), ("perplexity-high", "PPL-high"), ("perplexity-low", "PPL-low"), ("perplexity-mid", "PPL-mid"),
            ("ifd", "IFD"), ("quality", "Judge (pool order)"), ("quality (random ties)", "Judge"), ("rdsplus", "RDS+")]
    names = {**TIER_ROW, "math": "Math", "multilingual": "Multilingual", "code": "Code", "chat": "Chat", "safety": "Safety",
             "general": "General", "instruction_following": "Instr. following", "science": "Science", "other": "Other"}
    rows = []
    for g in ["0", "1", "2", "3", "4", "5", "unidentified", "unlisted", "math", "multilingual", "code", "chat", "safety",
              "general", "instruction_following", "science", "other"]:
        r = {"Group": names[g]}
        for s, lab in sels:
            x = c[(c.selector == s) & (c.group == g)]
            if x.empty:
                r[lab] = fmt(np.nan, np.nan, 0, table="tab_ci", row=g, col=lab)
                continue
            lo, hi = x.rr_p025.iloc[0], x.rr_p975.iloc[0]
            r[lab] = boldify(Num(f"[{lo:.2f}, {hi:.2f}]", lo=lo, hi=hi), lo > 1 or hi < 1)
        rows.append(r)
    write("tab_ci", pd.DataFrame(rows), source=W5 + "/rr_bootstrap_ci.csv")


def tab_lang():
    summ = summarise(r4_per_seed(), ["selector", "budget"])
    rows = []
    spec = [("base", 0.0, "Base model", "--"), ("full", 1.0, "Full data", "100%")] + \
        [(s, b, SEL[s], f"{b:.0%}") for b in (0.1, 0.25) for s in ("random", "perplexity-low", "quality-rt", "perplexity-high")]
    for s, b, name, bl in spec:
        r = {"Selector": name, "b": bl}
        ns = []
        for k, lab, sd in (("heldout_ppl", "PPL ↓", True), ("chrf_eng_to_xx", "chrF++ ↑", False), ("belebele", "Acc. ↑", False)):
            x = summ[(summ.selector == s) & np.isclose(summ.budget, b) & (summ.k == k)]
            if x.empty:
                r[lab] = fmt(np.nan, np.nan, 0, table="tab_lang", row=name, col=lab)
                continue
            m, d, n = x[["mean", "sd", "n"]].iloc[0]
            r[lab] = Num(f"{m:.3f}" + (f" ± {d:.3f}" if sd and n > 1 else ""), main=m, sd=d if sd and n > 1 else None)
            ns.append(int(n))
        r["n"] = str(max(ns)) if ns else MISSING
        rows.append(r)
    df = pd.DataFrame(rows)[["Selector", "b", "n", "PPL ↓", "chrF++ ↑", "Acc. ↑"]]
    write("tab_lang", df, keys=["Selector", "b"], source=R4 + "/eval/round4_results.parquet + A2 + B6/b6_results.csv")


def tab_skill():
    b4 = pd.read_csv(P(B4, "skills_fullset_per_seed.csv"))
    sd = lambda cell, k: (lambda v: Num(f"{v.mean():.3f} ± {v.std(ddof=1):.3f}", main=v.mean(), sd=v.std(ddof=1))
                          if len(v) > 1 else _n(v.mean(), 3) if len(v) else MISSING)(b4[b4.cell == cell][k].dropna())
    rows = []
    for lab, base in (("Base model", "Base"), ("Full data", "Full data"), ("Random", "Random, proportional")):
        rows.append({"Selector": lab, "GSM8K none": sd(base, "gsm8k_full"), "IFEval none": sd(base, "ifeval_full"),
                     "IFEval prop.": "", "IFEval abs.": ""})
    for s in ("PPL-high", "PPL-low", "Judge", "SemDeDup"):
        rows.append({"Selector": s, "GSM8K none": sd(f"{s}, none", "gsm8k_full"), "IFEval none": sd(f"{s}, none", "ifeval_full"),
                     "IFEval prop.": sd(f"{s}, proportional", "ifeval_full"), "IFEval abs.": sd(f"{s}, absolute", "ifeval_full")})
    write("tab_skill", pd.DataFrame(rows), source=B4 + "/skills_fullset_per_seed.csv")


def tab_recovery(summ=None):
    summ = stagec_summary() if summ is None else summ
    rows = []
    for s, nm in (("perplexity-low", "PPL-low"), ("quality-rt", "Judge")):
        for b, bl in ((0.1, "10%"), (0.02, "2%")):
            r = {"Selector": nm, "b": bl}
            for fl, ax in (("none", "-"), ("proportional", "language"), ("absolute", "language")):
                r[fl], _ = cell(summ, dict(selector=s, axis=ax, floor=fl, budget=b), "dec:heldout_ppl", "tab_recovery", nm, fl)
            rows.append(r)
    write("tab_recovery", pd.DataFrame(rows), keys=["Selector", "b"], source=PHASE2 + " + B6/B6b")


def tab_source():
    f = "audit/results/acl2027/W8/source_vs_language.csv"
    d = pd.read_csv(P(f), dtype={"term": str})
    d = d[d.method == "ols_hc3"]
    rows = []
    for sc, sn in (("judge", "Judge rating"), ("response_loss", "Response loss"), ("ifd", "IFD"), ("rdsplus", "RDS+")):
        for fit, fn in (("all", "All rows"), ("aya_only", "Aya only"), ("muri_only", "MURI-IT only")):
            g = d[(d.fit == fit) & (d.score == sc)]
            r = {"Score": sn, "Fit": fn}
            for k in "01234":
                x = g[(g.term_type == "tier") & (g.term == k)]
                if len(x):
                    v = x.iloc[0]
                    r[f"Tier coefficient (against tier 5) {k}"] = _mark(
                        Num(f"{v.coef:+.2f}", main=v.coef, lo=None, hi=None), v.ci_lo > 0 or v.ci_hi < 0)
                else:
                    r[f"Tier coefficient (against tier 5) {k}"] = "ref." if (fit == "muri_only" and k == "3") else ""
            for blk, lab in (("tier", "Tier"), ("source", "Source")):
                x = g[(g.term_type == "block_entered_last") & (g.term == blk)]
                r[f"Adds to R² {lab}"] = _n(x.partial_r2.iloc[0], 3) if len(x) and pd.notna(x.partial_r2.iloc[0]) else ""
            rows.append(r)
    write("tab_source", pd.DataFrame(rows), keys=["Score", "Fit"], source=f)


def tab_poolcomp():
    from audit.labels.report_a5b import POOLS
    pr = pd.read_csv(P(W5 + "/pools_relabeled.csv"), dtype={"tier": str, "pool": str})
    pr = pr[pr.labeling == "lang2tax_muri_config_flagged"]
    md = {p: pd.read_parquet(P(s["md"])) for p, s in POOLS.items()}
    cols = {"10842": "Audit", "24477": "Language", "37090": "Correction"}
    rows = [{"Group": "Total", **{cols[p]: f"{len(d):,}" for p, d in md.items()}},
            {"Group": "MURI-IT", **{cols[p]: f"{int((d.source == 'muri').sum()):,}" for p, d in md.items()}}]
    for g in ["0", "1", "2", "3", "4", "5", "unlisted", "unidentified"]:
        rows.append({"Group": TIER_ROW[g], **{cols[p]: f"{int(pr[(pr.pool == p) & (pr.tier == g)].rows.iloc[0]):,}" for p in cols}})
    for sk, lab in (("math", "Math"), ("multilingual", "Multilingual"), ("code", "Code"), ("chat", "Chat"), ("safety", "Safety"),
                    ("general", "General"), ("instruction_following", "Instr. following"), ("science", "Science"), ("other", "Other")):
        rows.append({"Group": lab, **{cols[p]: f"{int((d.skill_label.fillna('multilingual') == sk).sum()):,}" for p, d in md.items()}})
    write("tab_poolcomp", pd.DataFrame(rows), source="pool metadata parquets (rows) + W5/pools_relabeled.csv (tier rows)")


def tab_trainrr():
    r = pd.read_csv(P(W5 + "/rr_24477_subsets_relabeled.csv"), dtype={"group": str})
    names = {**{g: f"Tier {g}" for g in "012345"}, "unidentified": "Unid.", "math": "Math", "multilingual": "Multi.",
             "code": "Code", "chat": "Chat", "safety": "Safety", "general": "General", "instruction_following": "IF",
             "science": "Science", "other": "Other"}
    rows = []
    for g, lab in names.items():
        row = {"Group": lab}
        for s, sl in (("random", "Random"), ("perplexity-low", "PPL-low"), ("perplexity-high", "PPL-high"), ("quality", "Judge (pool order)")):
            v = [r[(r.selector == s) & (r.group == g) & np.isclose(r.budget, b)].rr for b in (0.1, 0.25)]
            row[sl] = Num(f"{v[0].iloc[0]:.2f} / {v[1].iloc[0]:.2f}", main=v[0].iloc[0], x1=v[1].iloc[0]) if all(len(x) for x in v) \
                else fmt(np.nan, np.nan, 0, table="tab_trainrr", row=lab, col=sl)
        rows.append(row)
    write("tab_trainrr", pd.DataFrame(rows), source=W5 + "/rr_24477_subsets_relabeled.csv")


def tab_languages():
    tl = pd.read_csv(P("audit/results/acl2027/A5c/target_language_tiers.csv"), dtype=str).set_index("iso639_3")
    gate = pd.read_csv(P(R4, "paper_exports/stageb_abovechance_gate.csv")).set_index("iso")
    r = pd.read_parquet(P(R4, "eval/round4_results.parquet"))
    r = r[r.metric == "heldout_ppl"]
    name = {"ceb": "Cebuano", "hau": "Hausa", "kir": "Kyrgyz", "mlt": "Maltese", "plt": "Malagasy", "som": "Somali", "zul": "Zulu"}
    rows = []
    for l in DECISIVE:
        m = lambda s, b: r[(r.selector == s) & np.isclose(r.budget, b) & (r.group == l)].value.mean()
        rnd, low = m("random", 0.1), m("perplexity-low", 0.1)
        rows.append({"Language": f"{name[l]} ({tl.loc[l, 'tier_lang2tax']})", "Gate": _n(gate.loc[l, "base_belebele_acc"], 3),
                     "Base": _n(m("base", 0.0), 2), "Random": _n(rnd, 2), "PPL-low": _n(low, 2), "Δ": Num(f"{low - rnd:+.2f}", main=low - rnd)})
    write("tab_languages", pd.DataFrame(rows), source=R4 + "/eval/round4_results.parquet + paper_exports/stageb_abovechance_gate.csv")


def tab_allocation(summ=None):
    summ = stagec_summary() if summ is None else summ
    A = "audit/results/acl2027/"
    ps = pd.concat([pd.read_csv(P(A + "B2b/b2b_per_seed.csv")), pd.read_csv(P(A + "B2/b2_per_seed.csv"))], ignore_index=True)
    ps["rule"] = ps.rule.replace({"ccs (B2)": "ccs", "ccs (B2b)": "ccs"})
    ps = ps.drop_duplicates(["selector", "rule", "metric", "seed"])
    res = pd.read_csv(P(A + "B2/b2_results.csv"))
    gsm = res[res.metric == "gsm8k"].assign(rule=lambda x: x.cell.str.split("__").str[2],
                                            selector=lambda x: x.cell.str.split("__").str[0].map({"quality": "Judge", "perplexity-low": "PPL-low"}))
    cnt = pd.concat([pd.read_csv(P(A + "B2/selection_counts.csv")), pd.read_csv(P(A + "B2b/selection_counts.csv"))])
    b6 = pd.read_csv(P(A + "B6/selection_counts.csv"))
    dry = pd.read_csv(P(A + "B2/dry_run_allocation.csv"))
    rules = [("none", "none"), ("proportional", "proportional"), ("T-all", "temperature, all"), ("U-all", "UniMax, all"),
             ("T-grouped", "temperature, grouped"), ("U-grouped", "UniMax, grouped"), ("ccs", "CCS"), ("absolute", "absolute")]
    stagec = {"none": ("-", "none"), "proportional": ("language", "proportional"), "absolute": ("language", "absolute")}
    rows = []
    for sel, key, cs in (("Judge", "quality", "quality-rt"), ("PPL-low", "perplexity-low", "perplexity-low")):
        for ru, lab in rules:
            r = {"Selector": sel, "Rule": lab}
            # target-language examples kept: trained subsets per seed (B2/B2b; B6 for Judge Stage C cells; PPL-low Stage C is deterministic)
            c = cnt[(cnt.selector == key) & (cnt.rule == ru)].ALL_TARGET
            if c.empty and sel == "Judge" and ru in stagec:
                ax, fl = stagec[ru]
                c = b6[(b6.tie_break == "random") & (b6.pool == "37,090") & (b6.axis == "language") & (b6.floor == fl)
                       & np.isclose(b6.budget, 0.1)].ALL_TARGET
            if c.empty:
                c = dry[(dry.selector == key) & (dry.rule == ru)].ALL_TARGET
            r["Target ex."] = _range(c)
            for met, k, lab2, dec in (("target ppl", "dec:heldout_ppl", "Target ppl ↓", 2), ("target Belebele", "dec:belebele", "Target Belebele", 3),
                                      ("GSM8K", "gsm8k", "GSM8K", 3), ("IFEval", "ifeval", "IFEval", 3), ("control ppl", "con:heldout_ppl", "Control ppl ↓", 2)):
                v = ps[(ps.selector == sel) & (ps.rule == ru) & (ps.metric == met)].value
                if v.empty and met == "GSM8K":
                    v = gsm[(gsm.selector == sel) & (gsm.rule == ru)].value
                if v.empty and ru in stagec:
                    ax, fl = stagec[ru]
                    r[lab2], _ = cell(summ, dict(selector=cs, axis=ax, floor=fl, budget=0.1), k, "tab_allocation", f"{sel} {ru}", lab2)
                    continue
                r[lab2] = _n(v.mean(), dec) if len(v) else fmt(np.nan, np.nan, 0, table="tab_allocation", row=f"{sel} {ru}", col=lab2)
            rows.append(r)
    rnd = random10_per_seed()
    from audit.labels.report_a5b import POOLS
    ntarget = int(pd.read_parquet(P(POOLS["37090"]["md"])).language.isin(DECISIVE).sum())
    r = {"Selector": "Random", "Rule": "--", "Target ex.": Num(f"about {round(0.1 * ntarget):,}", main=round(0.1 * ntarget))}
    for k, lab2, dec in (("dec:heldout_ppl", "Target ppl ↓", 2), ("dec:belebele", "Target Belebele", 3), ("gsm8k", "GSM8K", 3),
                         ("ifeval", "IFEval", 3), ("con:heldout_ppl", "Control ppl ↓", 2)):
        r[lab2] = _n(rnd[rnd.k == k].value.mean(), dec)
    rows.append(r)
    write("tab_allocation", pd.DataFrame(rows), keys=["Selector", "Rule"],
          source={"*": "B2/b2_per_seed.csv + B2b/b2b_per_seed.csv (GSM8K: B2/b2_results.csv); none/proportional/absolute: " + PHASE2 + " + B6/B6b",
                  "Target ex.": "B2, B2b, B6 selection_counts.csv; B2/dry_run_allocation.csv (PPL-low Stage C cells); Random: 10% of the pool's target rows"})


# --------------------------------------------------------------------------- FREEZE: the two newest paper tables
C4 = "audit/results/acl2027/C4"
LLAMA_VS_GEMMA = C2 + "/language_pool_gemma_vs_llama.csv"
FAMILIES_SRC = C4 + "/language_pool_models.csv"
FAMILY = {"Gemma-3-4B-pt (paper table)": "Gemma-3", "Gemma-3-4B-pt": "Gemma-3", "Llama-3.1-8B (C2)": "Llama-3.1",
          "Llama-3.1-8B": "Llama-3.1", "Qwen3-8B-Base": "Qwen3"}


def parse_pm(v, table="", row="", col=""):
    """'26.259 ± 0.344' / '33.294' -> Num(main[, sd]) at the printed precision; anything else -> MISSING."""
    m = re.fullmatch(r"\s*([-+]?\d+(?:\.\d+)?)\s*(?:±\s*(\d+(?:\.\d+)?))?\s*", str(v))
    if not m:
        _missing.append(dict(table=table, row=row, column=col, reason=f"source cell is '{v}'"))
        return MISSING
    mean, sd = float(m.group(1)), (float(m.group(2)) if m.group(2) else None)
    return Num(str(v).strip(), main=mean, sd=sd)


def tab_llama():
    """tab:llama from C2/language_pool_gemma_vs_llama.csv: Gemma-3-4B and Llama-3.1-8B on the language pool at 10%.
    Registered twice: tab_llama (both models, row key model | selector) and tab_llama_only (Llama rows, key selector),
    so a Llama-only or a two-model layout in the paper both match without ambiguity."""
    d = pd.read_csv(P(LLAMA_VS_GEMMA), dtype=str)
    cols = [("Held-out ppl ↓", "Target ppl ↓"), ("chrF++ eng→xx", "chrF++ eng→xx"), ("chrF++ xx→eng", "chrF++ xx→eng"),
            ("Belebele", "Belebele"), ("Control ppl ↓", "Control ppl ↓")]
    rows = []
    for _, rr in d.iterrows():
        out = {"Model": FAMILY.get(rr["model"], rr["model"]) + (" 4B" if "Gemma" in rr["model"] else " 8B"),
               "Selector": rr["selector"]}
        for src, lab in cols:
            out[lab] = parse_pm(rr[src], "tab_llama", f"{rr['model']} {rr['selector']}", lab)
        out["n seeds"] = int(rr["n seeds"])
        rows.append(out)
    df = pd.DataFrame(rows)
    write("tab_llama", df, keys=["Model", "Selector"], source=LLAMA_VS_GEMMA)
    write("tab_llama_only", df[df.Model.str.startswith("Llama")].drop(columns="Model"), keys=["Selector"],
          source=LLAMA_VS_GEMMA)


def family_contrasts(src=None) -> pd.DataFrame:
    """Per family, from the held-out-ppl means in C4/language_pool_models.csv (all 7 targets pass on every family):
    Random gain over base = (base - Random) / base; Judge / PPL-low minus Random relative = sel / Random - 1;
    PPL-low minus base in ppl points. Percentages in %."""
    d = pd.read_csv(P(src or FAMILIES_SRC), dtype=str)
    col = "Held-out ppl ↓"
    rows = []
    for model, g in d.groupby("model", sort=False):
        m = {r["selector"]: parse_pm(r[col], "tab_families", f"{model} {r['selector']}", col) for _, r in g.iterrows()}
        get = lambda k: m[k].roles["main"] if k in m and isinstance(m[k], Num) else None
        b, rnd, low, jud = get("Base"), get("Random"), get("PPL-low"), get("Judge")
        fam = FAMILY.get(model, model)
        num = lambda v, dec, lab: (_n(v, dec) if v is not None else
                                   fmt(np.nan, np.nan, 0, table="tab_families", row=fam, col=lab))
        rows.append({"Family": fam,
                     "Random gain over base (%)": num(100 * (b - rnd) / b if b and rnd else None, 1, "Random gain"),
                     "Judge minus Random (%)": num(100 * (jud / rnd - 1) if jud and rnd else None, 1, "Judge minus Random"),
                     "PPL-low minus Random (%)": num(100 * (low / rnd - 1) if low and rnd else None, 1, "PPL-low minus Random"),
                     "PPL-low minus base (ppl)": num(low - b if low is not None and b is not None else None, 2,
                                                     "PPL-low minus base")})
    order = {"Gemma-3": 0, "Llama-3.1": 1, "Qwen3": 2}
    return pd.DataFrame(rows).sort_values("Family", key=lambda s: s.map(order)).reset_index(drop=True)


def tab_families():
    write("tab_families", family_contrasts(), source=FAMILIES_SRC + " (held-out ppl means over the 7 target languages)")


PAPER_TABLES = {"tab:pools": "tab_pools", "tab:rr": "tab_rr", "tab:ci": "tab_ci", "tab:lang": "tab_lang", "tab:skill": "tab_skill",
                "tab:recovery": "tab_recovery", "tab:allocation": "tab_allocation", "tab:source": "tab_source",
                "tab:singlesource": "singlesource", "tab:flores": "flores", "tab:poolcomp": "tab_poolcomp",
                "tab:trainrr": "tab_trainrr", "tab:languages": "tab_languages",
                "tab:llama": ["tab_llama", "tab_llama_only"], "tab:families": "tab_families"}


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
          "crossmodel": table_crossmodel, "target_languages": table_target_languages,
          "skills_fullset": table_skills_fullset, "allocation": table_allocation, "source": table_source,
          "singlesource": table_singlesource, "flores": table_flores, "llama": table_llama,
          "tab_pools": tab_pools, "tab_rr": tab_rr, "tab_ci": tab_ci, "tab_lang": tab_lang, "tab_skill": tab_skill,
          "tab_recovery": tab_recovery, "tab_allocation": tab_allocation, "tab_source": tab_source,
          "tab_poolcomp": tab_poolcomp, "tab_trainrr": tab_trainrr, "tab_languages": tab_languages, "tab_llama": tab_llama,
          "tab_families": tab_families}
SUMM_TABLES = ("skills", "floor_recovery", "gate_ablation", "target_languages", "skills_fullset", "tab_recovery", "tab_allocation")


def run(todo: list[str]) -> None:
    os.chdir(ROOT)
    os.makedirs(P(OUT), exist_ok=True)
    _missing.clear()
    tidy = audit_tidy() if {"audit_rr5", "figures", "tab_rr"} & set(todo) else None
    summ = stagec_summary() if set(SUMM_TABLES) & set(todo) else None
    if "singlesource" in todo and "audit_rr5" not in todo and not os.path.exists(P(OUT, "audit_rr5_long.csv")):
        todo = ["audit_rr5"] + list(todo)
        tidy = audit_tidy()
    for name in todo:
        if name == "figures":
            figures_budget_curves(tidy)
        elif name == "reconcile":
            phase2_row_reconciliation()
        elif name in ("audit_rr5", "tab_rr"):
            TABLES[name](tidy)
        elif name in SUMM_TABLES:
            TABLES[name](summ)
        else:
            TABLES[name]()
    ms = pd.DataFrame(_missing, columns=["table", "row", "column", "reason"])
    ms.to_csv(P(OUT, "MISSING.csv"), index=False)
    print(f"MISSING cells: {len(ms)}" + ("" if ms.empty else "\n" + ms.groupby(["table", "reason"]).size().to_string()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, choices=list(TABLES) + ["figures", "reconcile"])
    ap.add_argument("--tex", default="paper/main.tex", help="W10: diff the paper's tables against the regenerated ones")
    ap.add_argument("--no_diff", action="store_true")
    a = ap.parse_args()
    run(a.only or list(TABLES) + ["figures", "reconcile"])
    if not a.no_diff:
        if os.path.exists(P(a.tex)):
            from audit.paper.table_diff import diff, write_diff
            write_diff(diff(P(a.tex), CELLS))
        else:
            print(f"W10 diff skipped: {a.tex} not found")


if __name__ == "__main__":
    main()
