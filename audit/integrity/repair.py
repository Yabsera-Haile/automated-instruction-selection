"""Restore rows of a results parquet from an earlier git revision.

Use this when a later commit overwrote good rows and the good values still exist in git
history. The repair:

1. selects rows in the current file by exact column equality (`where`);
2. takes their values from the same file at `revision`, matched on the key columns;
3. refuses to write unless the selected count matches `expected_n` (if given), the key sets
   agree, and every row outside the selection is bit-identical before and after;
4. optionally cross-checks the restored values against an independent source;
5. returns a diff of the changed rows (key columns + old value + new value).

Run with `--dry-run` first. It is idempotent: if the rows already hold the revision's values,
it reports "already applied" and writes nothing.

    python -m audit.integrity.repair --fix 97f75d9-quality-skill-absolute --dry-run
    python -m audit.integrity.repair --fix 97f75d9-quality-skill-absolute \
        --diff-out audit/results/acl2027/A1/A1b_copybug_diff.csv
"""
from __future__ import annotations

import argparse
import io
import subprocess
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE2_KEY = ["selector", "axis", "floor", "budget", "seed", "kind", "group", "metric"]
DECISIVE = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]


def load_parquet_at_revision(path: str | Path, revision: str, repo_root: Path = REPO_ROOT) -> pd.DataFrame:
    """Read `path` (relative to the repo root) as it was at git `revision`."""
    rel = Path(path).as_posix()
    blob = subprocess.run(["git", "-C", str(repo_root), "show", f"{revision}:{rel}"],
                          check=True, capture_output=True).stdout
    return pd.read_parquet(io.BytesIO(blob))


def _mask(df: pd.DataFrame, where: Mapping[str, object]) -> pd.Series:
    m = pd.Series(True, index=df.index)
    for col, val in where.items():
        m &= df[col].isin(val) if isinstance(val, (list, tuple, set)) else (df[col] == val)
    return m


def _row_fingerprints(df: pd.DataFrame) -> pd.Series:
    """One exact fingerprint per row: floats by bit pattern, everything else by repr."""
    parts = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_float_dtype(s):
            parts.append(pd.Series(s.to_numpy(np.float64).view(np.int64), index=df.index).astype(str))
        else:
            parts.append(s.map(repr))
    out = parts[0]
    for p in parts[1:]:
        out = out + "\x1f" + p
    return out


def restore_rows_from_revision(
    path: str | Path,
    revision: str,
    where: Mapping[str, object],
    *,
    key_cols: list[str] = PHASE2_KEY,
    value_col: str = "value",
    expected_n: int | None = None,
    crosscheck: Callable[[pd.DataFrame], None] | None = None,
    dry_run: bool = False,
    repo_root: Path = REPO_ROOT,
) -> pd.DataFrame:
    """Restore `value_col` for the rows matching `where` from `path` at `revision`.

    Returns the diff of changed rows: key columns, `old`, `new`. Raises before writing if any
    check fails.
    """
    abs_path = repo_root / path
    cur = pd.read_parquet(abs_path)
    ref = load_parquet_at_revision(path, revision, repo_root)

    if list(cur.columns) != list(ref.columns) or cur.dtypes.to_dict() != ref.dtypes.to_dict():
        raise ValueError("schema differs between the current file and the revision")
    for name, df in (("current", cur), ("revision", ref)):
        if df.duplicated(key_cols).any():
            raise ValueError(f"duplicate keys in {name} file; cannot match rows unambiguously")

    m_cur, m_ref = _mask(cur, where), _mask(ref, where)
    n = int(m_cur.sum())
    if expected_n is not None and n != expected_n:
        raise ValueError(f"selection matches {n} rows, expected {expected_n}")
    if n == 0:
        raise ValueError("selection matches no rows")

    sel_cur = cur.loc[m_cur, key_cols].reset_index()
    sel_ref = ref.loc[m_ref, key_cols + [value_col]]
    joined = sel_cur.merge(sel_ref, on=key_cols, how="left", validate="one_to_one", indicator=True)
    if (joined["_merge"] != "both").any() or int(m_ref.sum()) != n:
        raise ValueError("selected keys differ between the current file and the revision")

    new = cur.copy()
    new.loc[joined["index"].to_numpy(), value_col] = joined[value_col].to_numpy()

    # Rows outside the selection must be bit-identical (values, keys and order).
    fp_before, fp_after = _row_fingerprints(cur[~m_cur]), _row_fingerprints(new[~m_cur])
    if not fp_before.equals(fp_after):
        raise AssertionError("a row outside the selection changed")

    changed = cur[value_col].to_numpy(np.float64).view(np.int64) != new[value_col].to_numpy(np.float64).view(np.int64)
    diff = cur.loc[changed, key_cols].copy()
    diff["old"] = cur.loc[changed, value_col]
    diff["new"] = new.loc[changed, value_col]

    if crosscheck is not None:
        crosscheck(new.loc[m_cur])

    if diff.empty:
        print(f"[repair] already applied: {n} selected rows already hold the {revision} values")
        return diff
    if not dry_run:
        new.to_parquet(abs_path, index=False)
        reread = pd.read_parquet(abs_path)
        if not _row_fingerprints(reread).equals(_row_fingerprints(new)):
            raise AssertionError("re-read file differs from what was written")
    print(f"[repair] {'would change' if dry_run else 'changed'} {len(diff)} rows in {Path(path).as_posix()}")
    return diff


def replace_values_from_frame(
    path: str | Path,
    source: pd.DataFrame,
    key_cols: list[str],
    where: Mapping[str, object],
    *,
    value_col: str = "value",
    dry_run: bool = False,
    repo_root: Path = REPO_ROOT,
) -> pd.DataFrame:
    """Set `value_col` of the rows matching `where` to the values in `source` (matched on
    `key_cols`). Every selected row must have exactly one source row; rows outside the
    selection must stay bit-identical. Returns the diff of rows whose value changed."""
    abs_path = repo_root / path
    cur = pd.read_parquet(abs_path)
    m = _mask(cur, where)
    if not m.any():
        raise ValueError("selection matches no rows")
    if source.duplicated(key_cols).any():
        raise ValueError("duplicate keys in source")
    sel = cur.loc[m, key_cols].reset_index()
    j = sel.merge(source[key_cols + [value_col]], on=key_cols, how="left", validate="one_to_one")
    if j[value_col].isna().any():
        raise ValueError(f"{int(j[value_col].isna().sum())} selected rows have no source value:\n"
                         f"{j[j[value_col].isna()][key_cols]}")
    new = cur.copy()
    new.loc[j["index"].to_numpy(), value_col] = j[value_col].to_numpy(dtype=cur[value_col].dtype)
    if not _row_fingerprints(cur[~m]).equals(_row_fingerprints(new[~m])):
        raise AssertionError("a row outside the selection changed")
    changed = cur[value_col].to_numpy(np.float64).view(np.int64) != new[value_col].to_numpy(np.float64).view(np.int64)
    diff = cur.loc[changed, key_cols].copy()
    diff["old"], diff["new"] = cur.loc[changed, value_col], new.loc[changed, value_col]
    if diff.empty:
        print(f"[repair] already applied: {int(m.sum())} selected rows already hold the source values")
        return diff
    if not dry_run:
        new.to_parquet(abs_path, index=False)
        if not _row_fingerprints(pd.read_parquet(abs_path)).equals(_row_fingerprints(new)):
            raise AssertionError("re-read file differs from what was written")
    print(f"[repair] {'would change' if dry_run else 'changed'} {len(diff)} of {int(m.sum())} selected rows in {Path(path).as_posix()}")
    return diff


# --------------------------------------------------------------------------- registered fixes

def _crosscheck_quality_skill_absolute(restored: pd.DataFrame) -> None:
    """Restored rows must equal the independent per-seed eval table exactly."""
    m = pd.read_parquet(REPO_ROOT / "audit/results/stagec/phase2/matrix/eval/results.parquet")
    m = m[m.condition.str.startswith("quality__skill__absolute__b10") & (m.metric == "heldout_ppl")]
    ref = m[["seed", "group", "value"]].rename(columns={"value": "matrix"})
    j = restored[["seed", "group", "value"]].merge(ref, on=["seed", "group"], how="left")
    if j["matrix"].isna().any() or not np.array_equal(j["value"].to_numpy(), j["matrix"].to_numpy()):
        bad = j[j["value"] != j["matrix"]]
        raise AssertionError(f"restored rows disagree with matrix/eval/results.parquet:\n{bad}")
    macro = restored[restored.group.isin(DECISIVE)].groupby("seed").value.mean().round(2).tolist()
    print(f"[repair] cross-check vs matrix/eval OK; decisive macro by seed = {macro}")


FIXES = {
    # 97f75d9 meant to patch quality|language|absolute|b10 but filtered without `axis`, so it
    # overwrote the skill-axis decisive held-out ppl rows with the language-axis values.
    "97f75d9-quality-skill-absolute": dict(
        path="audit/results/stagec/phase2/results.parquet",
        revision="97f75d9^",
        where=dict(selector="quality", axis="skill", floor="absolute", budget=0.1,
                   kind="recovery", metric="heldout_ppl", group=DECISIVE),
        expected_n=21,
        crosscheck=_crosscheck_quality_skill_absolute,
    ),
}


A2_P2 = "audit/results/acl2027/A2/files/audit/results/stagec/phase2"
RESEED_CELL = "perplexity-high__skill__absolute__b10__s1"


def _fix_reseed_s1(dry_run: bool = False) -> pd.DataFrame:
    """Use the reseeded perplexity-high|skill|absolute@0.1 s1 (server matrix parquets, collected
    in A2) in the three local Stage C tables. Only that cell's seed-1 rows are touched."""
    from audit.experiments.assemble_matrix import from_language_parquet, from_skill_parquet, parse_matrix
    srv_eval = pd.read_parquet(REPO_ROOT / A2_P2 / "matrix/eval/results.parquet")
    srv_skill = pd.read_parquet(REPO_ROOT / A2_P2 / "matrix/eval_skill/skill_cells_results.parquet")
    srv_eval = srv_eval[srv_eval.condition == RESEED_CELL]
    # Skill benchmarks only. The reseed's skill pass also ran full MMLU (9,183 q); the cell's other
    # seeds and the consolidated table use the language-eval MMLU (100/subject), so MMLU is not
    # taken from here (that row would otherwise win the consolidation's keep-last de-duplication).
    srv_skill = srv_skill[(srv_skill.cell == RESEED_CELL) & srv_skill.benchmark.isin(["gsm8k", "ifeval", "mbpp"])]
    # consolidated rows, built with assemble_matrix's own converters
    import tempfile, os
    rows = []
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "e.parquet"), os.path.join(td, "s.parquet")
        srv_eval.to_parquet(a, index=False)
        srv_skill.to_parquet(b, index=False)
        from_language_parquet(a, parse_matrix, rows)
        from_skill_parquet(b, parse_matrix, rows)
    consolidated = pd.DataFrame(rows)
    diffs = []
    for path, src, keys, where in [
        ("audit/results/stagec/phase2/results.parquet", consolidated, PHASE2_KEY,
         dict(selector="perplexity-high", axis="skill", floor="absolute", budget=0.1, seed=1)),
        ("audit/results/stagec/phase2/matrix/eval/results.parquet", srv_eval,
         ["condition", "base_selector", "floor", "seed", "axis", "group", "metric"], dict(condition=RESEED_CELL)),
        ("audit/results/stagec/phase2/matrix/eval_skill/skill_cells_results.parquet", srv_skill,
         ["cell", "mode", "seed", "benchmark"], dict(cell=RESEED_CELL)),
    ]:
        d = replace_values_from_frame(path, src, keys, where, dry_run=dry_run)
        d.insert(0, "file", path)
        diffs.append(d)
    return pd.concat(diffs, ignore_index=True)


CUSTOM_FIXES = {"A2-reseed-ppl-high-skill-abs-s1": _fix_reseed_s1}


def apply_fix(name: str, *, dry_run: bool = False) -> pd.DataFrame:
    if name in CUSTOM_FIXES:
        return CUSTOM_FIXES[name](dry_run=dry_run)
    spec = dict(FIXES[name])
    return restore_rows_from_revision(spec.pop("path"), spec.pop("revision"), spec.pop("where"),
                                      dry_run=dry_run, **spec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fix", required=True, choices=sorted(FIXES) + sorted(CUSTOM_FIXES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--diff-out", help="write the changed-row diff to this CSV")
    a = ap.parse_args()
    diff = apply_fix(a.fix, dry_run=a.dry_run)
    if len(diff):
        print(diff.to_string(index=False))
    if a.diff_out and len(diff):
        diff.to_csv(a.diff_out, index=False)
        print(f"[repair] diff -> {a.diff_out}")


if __name__ == "__main__":
    main()
