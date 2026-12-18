"""W10: the main.tex table parser and the paper-vs-regenerated diff (synthetic tables, no result files)."""
import pandas as pd

from audit.paper import table_diff as D
from audit.paper.tables import Num, boldify


def _cells(rows: dict, keys=("row",)) -> pd.DataFrame:
    out = []
    for rk, cols in rows.items():
        for c, v in cols.items():
            out.append(dict(row=rk, col=c, display=str(v), roles=getattr(v, "roles", {}), bold=getattr(v, "bold", None),
                            source="src.csv"))
    return pd.DataFrame(out)


TEX = r"""
\begin{table}\centering
\begin{tabular}{llcc}
\toprule
& & \multicolumn{2}{c}{Target} \\ \cmidrule(lr){3-4}
Selector & Rule & ppl $\downarrow$ & Belebele \\
\midrule
\multirow{2}{*}{Judge} & none & 32.03 $\pm$ 0.09 & 0.451 \\
 & CCS & 29.57 (p = .76) & 0.437 \\
Random & (reference) & 29.45 & \textbf{0.458} \\ % 1.0 & 2.0
\bottomrule
\end{tabular}\label{tab:alloc}
\end{table}
\begin{table}
\begin{tabular}{lcc}
\toprule
 & P-MURI 0 & Partial $R^2$ tier \\
\midrule
\multicolumn{3}{l}{\textit{Llama}} \\
PPL-high & \textbf{1.68} & $<$.001 \\
\bottomrule
\end{tabular}\label{tab:ss}
\end{table}
"""


def test_parse_and_diff(tmp_path, monkeypatch):
    f = tmp_path / "main.tex"
    f.write_text(TEX, encoding="utf-8")
    alloc = _cells({
        "Judge | none": {"Target ppl ↓": Num("32.03 ± 0.09", main=32.0262, sd=0.0901), "Target Belebele": Num("0.451", main=0.4509)},
        "Judge | CCS": {"Target ppl ↓": Num("29.56 (p = 0.76)", main=29.5641, p=0.7612), "Target Belebele": Num("0.437", main=0.4371)},
        "Random | (reference)": {"Target ppl ↓": Num("29.45", main=29.4549), "Target Belebele": Num("0.458", main=0.4581)},
    })
    ss = _cells({"Llama | PPL-high": {"P-MURI 0": boldify(Num("1.68 [1.27, 2.10]", main=1.68, lo=1.27, hi=2.1), True),
                                      "partial R² tier": Num("0.0004", main=0.0004)}})
    monkeypatch.setattr(D, "LABEL_MAP", {"tab:alloc": ["alloc"], "tab:ss": ["ss"]})
    d = D.diff(str(f), {"alloc": alloc, "ss": ss})
    st = {(r.table, r.row, r.column): r.status for r in d.itertuples()}
    assert st[("tab:alloc", "Judge none", "Target ppl ↓")] == "match"               # multirow label carried
    assert st[("tab:alloc", "Judge CCS", "Target ppl ↓")] == "MISMATCH"             # 29.57 vs 29.5641 at 2 dp
    assert st[("tab:alloc", "Random (reference)", "Target Belebele")] == "match"    # bold ignored: no bold rule
    assert st[("tab:ss", "PPL-high", "P-MURI 0")] == "match"                        # section row = row context
    assert st[("tab:ss", "PPL-high", "Partial R² tier")] == "match"                 # "< .001"
    assert not d.row.str.contains("1.0").any()                                      # comments stripped
    mm = d[d.status == "MISMATCH"].iloc[0]
    assert "29.57" in mm.detail and mm.source == "src.csv"


def test_roles_and_rounding():
    r = D.roles("+2.51 (p = .001) [1.32, 1.53] n=3")
    assert r["main"][0] == 2.51 and r["p"][0] == 0.001 and r["lo"][0] == 1.32 and r["n"][0] == 3
    assert D.same(r["p"], 0.00104) and not D.same(r["p"], 0.0016)
    assert D.same((0.008, ".008", "="), 0.00751) and not D.same((0.008, ".008", "="), 0.00749)
    assert D.same((1061.0, "1,061", "="), 1061)
    assert D.clean_cell(r"\textbf{$-$0.52}")[0] == "-0.52" and D.clean_cell(r"\textbf{1}")[1]


def test_continuation_rows_do_not_carry_numbers(tmp_path, monkeypatch):
    tex = r"""\begin{table}\begin{tabular}{lrl}\toprule
Pool & $N$ & Construction \\ \midrule
Audit & 10{,}842 & 10{,}000 rows \\
      &          & \quad (1,279 in tiers 0--2) \\
\bottomrule\end{tabular}\label{tab:p}\end{table}"""
    f = tmp_path / "m.tex"
    f.write_text(tex, encoding="utf-8")
    cells = _cells({"Audit": {"N": Num("10,842", main=10842), "Construction": "10,000 rows"},
                    "Audit (cont.)": {"N": "", "Construction": "(1,279 in tiers [0, 2])"}})
    monkeypatch.setattr(D, "LABEL_MAP", {"tab:p": ["p"]})
    d = D.diff(str(f), {"p": cells})
    assert (d.status == "match").all() and len(d) == 3
    assert set(d.regenerated_row) == {"Audit", "Audit (cont.)"}
