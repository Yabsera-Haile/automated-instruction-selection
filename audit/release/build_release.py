"""Release + anonymization for the Dec 30 supplementary material.

  1. sync    mirror audit/metrics (and the modules they import) into the release package
             ../rarity-aware-selection; report changed / new / stale files and any import that
             would not resolve inside the release.
  2. zip     build the supplementary zip from the release package + the paper tables
             (audit/results/acl2027/tables -> results/tables/).
  3. scan    grep everything that would go into the zip for identifying strings: emails, user and
             server paths, usernames/hostnames, GitHub account URLs, access tokens, plus the terms
             listed (one per line) in audit/release/identity_terms.local.txt. That file is
             git-ignored so the terms themselves are never committed or shipped.

Dry run by default: nothing is copied or written except the report.

    python -m audit.release.build_release                  # dry run -> dist/release_report/
    python -m audit.release.build_release --apply          # sync + write the zip (after review)
"""
from __future__ import annotations

import argparse
import ast
import csv
import filecmp
import os
import re
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RELEASE = os.path.normpath(os.path.join(ROOT, "..", "rarity-aware-selection"))
TABLES = os.path.join(ROOT, "audit", "results", "acl2027", "tables")
REPORT = os.path.join(ROOT, "dist", "release_report")
LOCAL_TERMS = os.path.join(ROOT, "audit", "release", "identity_terms.local.txt")
SYNC_DIRS = ["audit/metrics"]
SKIP_SYNC = {"test_metrics.py"}
EXCLUDE = re.compile(r"(__pycache__|\.pyc$|\.ipynb_checkpoints|\.DS_Store)")
TEXT_EXT = {".py", ".md", ".json", ".csv", ".tex", ".txt", ".yaml", ".yml", ".cfg", ".toml", ".sh", ".jsonl"}
PATTERNS = {
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "unix_home_path": r"/(?:home|Users)/[A-Za-z0-9._-]+",
    "windows_user_path": r"[A-Za-z]:\\\\?Users\\\\?[A-Za-z0-9._-]+",
    "desktop_path": r"Desktop[/\\]",
    "onedrive_path": r"OneDrive",
    "github_account_url": r"github\.com/[A-Za-z0-9-]+",
    "hf_token": r"hf_[A-Za-z0-9]{30,}",
    "generic_secret": r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*['\"][^'\"]{12,}",
    "shell_prompt_user_host": r"[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:~",
}
DATA_FILES = re.compile(r"(^|/)data/|\.jsonl$")      # third-party text: flags there are reported apart


def local_terms() -> list[str]:
    if not os.path.exists(LOCAL_TERMS):
        return []
    return [t.strip() for t in open(LOCAL_TERMS, encoding="utf-8") if t.strip() and not t.startswith("#")]


# --------------------------------------------------------------------------- 1. sync
def audit_imports(path: str) -> set[str]:
    try:
        tree = ast.parse(open(path, encoding="utf-8").read())
    except SyntaxError:
        return set()
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("audit."):
            mods.add(n.module)
        elif isinstance(n, ast.Import):
            mods |= {a.name for a in n.names if a.name.startswith("audit.")}
    return mods


def module_file(base: str, mod: str) -> str | None:
    p = os.path.join(base, *mod.split("."))
    return p + ".py" if os.path.exists(p + ".py") else (os.path.join(p, "__init__.py") if os.path.isdir(p) else None)


def plan_sync() -> list[dict]:
    rows = []
    for d in SYNC_DIRS:
        for f in sorted(os.listdir(os.path.join(ROOT, d))):
            if not f.endswith(".py") or f in SKIP_SYNC:
                continue
            src, dst = os.path.join(ROOT, d, f), os.path.join(RELEASE, d, f)
            status = "new" if not os.path.exists(dst) else ("identical" if filecmp.cmp(src, dst, shallow=False) else "changed")
            missing = sorted(m for m in audit_imports(src)
                             if module_file(RELEASE, m) is None and module_file(ROOT, m) is not None)
            rows.append(dict(file=f"{d}/{f}", status=status, imports_missing_in_release=" ".join(missing)))
        for f in sorted(os.listdir(os.path.join(RELEASE, d))):
            if f.endswith(".py") and not os.path.exists(os.path.join(ROOT, d, f)):
                rows.append(dict(file=f"{d}/{f}", status="only in release (stale?)", imports_missing_in_release=""))
    return rows


def apply_sync(rows):
    for r in rows:
        if r["status"] in ("new", "changed"):
            shutil.copy2(os.path.join(ROOT, r["file"]), os.path.join(RELEASE, r["file"]))


# --------------------------------------------------------------------------- 2. zip
def zip_members() -> list[tuple[str, str]]:
    out = []
    for base, arc in ((RELEASE, "rarity-aware-selection"), (TABLES, "rarity-aware-selection/results/tables")):
        for dp, _, fs in os.walk(base):
            for f in fs:
                p = os.path.join(dp, f)
                if not EXCLUDE.search(p.replace("\\", "/")):
                    out.append((p, os.path.join(arc, os.path.relpath(p, base)).replace("\\", "/")))
    return out


# --------------------------------------------------------------------------- 3. scan
def scan(members, terms) -> list[dict]:
    pats = {k: re.compile(v) for k, v in PATTERNS.items()}
    pats.update({f"term:{t}": re.compile(r"\b" + re.escape(t) + r"\b") for t in terms})   # case-sensitive, whole word
    flags = []
    for src, arc in members:
        if os.path.splitext(src)[1].lower() not in TEXT_EXT:
            continue
        kind = "data" if DATA_FILES.search(arc) else "code/docs/results"
        with open(src, encoding="utf-8", errors="replace") as fh:
            for ln, line in enumerate(fh, 1):
                for name, p in pats.items():
                    for m in p.finditer(line):
                        flags.append(dict(kind=kind, file=arc, line=ln, pattern=name, match=m.group(0)[:80]))
    return flags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="copy synced files and write the zip")
    ap.add_argument("--zip_name", default="supplementary_what_gets_left_behind.zip")
    a = ap.parse_args()
    os.makedirs(REPORT, exist_ok=True)
    sync = plan_sync()
    if a.apply:
        apply_sync(sync)
    members = zip_members()
    terms = local_terms()
    flags = scan(members, terms)
    for name, rows in (("sync_plan.csv", sync), ("zip_manifest.csv", [dict(src=s, arcname=n, bytes=os.path.getsize(s)) for s, n in members]),
                       ("flags.csv", flags)):
        with open(os.path.join(REPORT, name), "w", newline="", encoding="utf-8") as f:
            keys = list(dict.fromkeys(k for r in rows for k in r)) or ["empty"]
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    if a.apply:
        if [f for f in flags if f["kind"] != "data"]:
            raise SystemExit("identifying strings in code/docs/results: resolve flags.csv before writing the zip")
        zp = os.path.join(ROOT, "dist", a.zip_name)
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for s, n in members:
                z.write(s, n)
        print(f"wrote {zp}")
    import collections
    print(f"{'APPLY' if a.apply else 'DRY RUN'}: release = {RELEASE}")
    print("sync:", dict(collections.Counter(r["status"] for r in sync)))
    for r in sync:
        if r["status"] != "identical":
            print(f"  {r['status']:24s} {r['file']}" + (f"   needs: {r['imports_missing_in_release']}" if r["imports_missing_in_release"] else ""))
    print(f"zip: {len(members)} files, {sum(os.path.getsize(s) for s, _ in members) / 1e6:.1f} MB")
    print(f"scan: {len(flags)} flags ({len(terms)} local terms)")
    c = collections.Counter((f["kind"], f["pattern"]) for f in flags)
    for (kind, p), n in sorted(c.items()):
        print(f"  {kind:18s} {p:28s} {n}")
    print(f"report -> {REPORT}")


if __name__ == "__main__":
    main()
