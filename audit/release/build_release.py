"""Release + anonymization for the Dec 30 supplementary material.

  0. stage   (--stage) ship pool id lists + audit/metadata/rebuild_pools.py instead of pool text;
             bring in audit/labels and the A5c configs; rebuild the metadata with lang2tax tiers;
             splice audit/release/README_resource_tiers.md into the release README.

  1. sync    mirror audit/metrics (and the modules they import) into the release package
             ../rarity-aware-selection; report changed / new / stale files and any import that
             would not resolve inside the release.
  2. zip     build the supplementary zip from the release package + the paper tables
             (audit/results/acl2027/tables -> results/tables/).
  3. scan    grep everything that would go into the zip for identifying strings: emails, user and
             server paths, usernames/hostnames, GitHub account URLs, access tokens, plus the terms
             listed (one per line) in audit/release/identity_terms.local.txt. That file is
             git-ignored so the terms themselves are never committed or shipped.

  --tag T    build from a git tag: code, configs, selections and paper tables come from `git archive T`
             (LF, the tag's bytes); every other input the builder reads must equal the tag in the working
             tree (checked); the 16 release modules whose code had drifted from the repo are replaced.
             Adds the subset id lists and inventory (audit/release/subset_ids.py), replaces the stale
             August results/ exports with the paper tables, writes SHA256SUMS.txt, and backs up the
             previous package to dist/release_backup/ before changing it.

Dry run by default: nothing is copied or written except the report.

    python -m audit.release.build_release                  # dry run -> dist/release_report/
    python -m audit.release.build_release --apply          # sync + write the zip (after review)
    python -m audit.release.build_release --tag acl2027-freeze --stage --apply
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
    "any_code_host_url": r"(?:github\.com|githubusercontent\.com|gitlab\.com|bitbucket\.org)[^\s'\")]*",
    "hf_account_url": r"huggingface\.co/[A-Za-z0-9_.-]+",
    "server_path": r"(?<![A-Za-z0-9_.])/(?:mnt|scratch|data|project|projects|work|storage|nfs|shared|srv|opt)/[A-Za-z0-9._-]+",
    "tilde_path": r"~/[A-Za-z0-9._-]+",
    "windows_drive_path": r"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?![/\\])[A-Za-z0-9._-]+",
    "internal_hostname": r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:edu|ac\.[a-z]{2}|local|lan|internal|intra)\b",
    "ipv4": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "ssh_command": r"\b(?:ssh|scp|rsync)\s+(?:-\S+\s+)*[A-Za-z0-9._-]+@",
    "anonymous_repo_url": r"anonymous\.4open\.science[^\s'\")]*",
}
# Hits reviewed by hand as not identifying: (pattern, file suffix, exact match or None = any). They stay
# in flags.csv (reviewed=yes) but do not block the zip.
REVIEWED = [("tilde_path", "audit/labels/relabel.py", "~/.cache"),   # generic Hugging Face cache path (GlotLID)
            ("tilde_path", ".png", None)]                           # chance bytes in compressed image data


def reviewed(f: dict) -> bool:
    return any(f["pattern"] == p and f["file"].endswith(sfx) and (m is None or f["match"] == m) for p, sfx, m in REVIEWED)


DATA_FILES = re.compile(r"\.jsonl$")     # third-party text (no longer shipped); every other flag blocks the zip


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


# --------------------------------------------------------------------------- 1b. stage (W2b)
POOL_SRC = {"controlled_10842": "audit/stageb/data/pilot_pool.jsonl",
            "language_24477": "audit/results/stageb/gemma-3-4b-pt/round4/pools/concentrated_pool.jsonl",
            "correction_37090": "audit/results/stagec/phase1/pools/stagec_pool.jsonl"}
POOL_KEY = {"controlled_10842": "10842", "language_24477": "24477", "correction_37090": "37090"}
COPY_FILES = ["audit/labels/__init__.py", "audit/labels/lang2tax.py", "audit/labels/relabel.py",
              "audit/labels/a5c_labels.py", "audit/metadata/rebuild_pools.py",
              "audit/configs/iso_to_joshi_crosswalk.csv", "audit/configs/lang2tax_manual.json",
              "audit/configs/glotlid_pin.json", "audit/configs/macrolanguage_map.json",
              "audit/configs/muri_row_configs.csv", "audit/labels/muri_configs.py"]
COPY_DIRS = ["audit/configs/reference"]
DROP_FILES = ["data/controlled_pool.jsonl"]
README_TIERS = os.path.join(ROOT, "audit", "release", "README_resource_tiers.md")


def stage_metadata(name: str):
    """Release metadata for one pool: stored labels + tiers; resource_bucket = the headline
    (lang2tax_muri_config_flagged); the A5c variant is kept as tier_lang2tax_flagged_to_unidentified."""
    from audit.labels.relabel import HEADLINE_CURRENT, L2T_HEADLINE, relabel, relabel_lang2tax, relabel_muri_config
    from audit.labels.report_a5b import load_pool
    k = POOL_KEY[name]
    cache = None if k == "10842" else os.path.join(ROOT, f"audit/results/acl2027/A5c/derived/glotlid_v3_N{k}.parquet")
    conf = "glotlid_conf"
    d = relabel_muri_config(relabel_lang2tax(relabel(load_pool(k, cache=cache), conf_col=conf), conf_col=conf))
    d["resource_bucket_builder"] = d.resource_bucket
    d["resource_bucket"] = d[f"tier_{HEADLINE_CURRENT}"]
    keep = ["pool_row_idx", "id", "source", "skill_label", "language", "muri_config", "resource_bucket",
            "resource_bucket_builder", f"tier_{L2T_HEADLINE}", "tier_lang2tax", "l2t_flagged_any", "glotlid_conf"]
    if k == "10842":
        base = pd_read(os.path.join(RELEASE, "data/controlled_pool_metadata.parquet"))
        assert (base.id.astype(str).to_numpy() == d.id.astype(str).to_numpy()).all()
        extra = [c for c in base.columns if c not in keep]
        return base[extra].assign(**{c: d[c].to_numpy() for c in keep})[["pool_row_idx", "id"] + [c for c in keep[2:]] + extra]
    return d[keep]


def pd_read(p):
    import pandas as pd
    return pd.read_parquet(p)


def stage_release(apply: bool, export: str | None = None) -> list[str]:
    """Ship id lists + the rebuild script instead of pool text; bring in audit/labels + A5c configs;
    rebuild the metadata with lang2tax tiers; splice the resource-tier section into the README."""
    from audit.metadata.rebuild_pools import write_id_list
    from audit.stagec.build_stagec_pool import MURI_CONFIG
    log = []
    for name, src in POOL_SRC.items():
        rows = [json_line(l) for l in open(os.path.join(ROOT, src), encoding="utf-8") if l.strip()]
        hint = (lambda r: MURI_CONFIG.get(r.get("language"), r.get("language", ""))) if name != "controlled_10842" else None
        dst = os.path.join(RELEASE, "data/pool_ids", f"{name}.csv")
        if apply:
            write_id_list(rows, dst, hint)
        log.append(f"ids      data/pool_ids/{name}.csv ({len(rows)} rows)")
        md = stage_metadata(name)
        mdst = os.path.join(RELEASE, "data/controlled_pool_metadata.parquet" if name == "controlled_10842"
                            else f"data/metadata/{name}.parquet")
        if apply:
            os.makedirs(os.path.dirname(mdst), exist_ok=True)
            md.to_parquet(mdst, index=False)
        log.append(f"metadata {os.path.relpath(mdst, RELEASE)}: tiers {md.drop_duplicates('id').resource_bucket.value_counts().to_dict()}")
    src_root = export or ROOT
    for f in COPY_FILES:
        if apply:
            os.makedirs(os.path.dirname(os.path.join(RELEASE, f)), exist_ok=True)
            shutil.copy2(os.path.join(src_root, f), os.path.join(RELEASE, f))
        log.append(f"copy     {f}")
    for d in COPY_DIRS:
        if apply:
            shutil.copytree(os.path.join(src_root, d), os.path.join(RELEASE, d), dirs_exist_ok=True)
        log.append(f"copy     {d}/")
    for f in DROP_FILES:
        p = os.path.join(RELEASE, f)
        if os.path.exists(p):
            src = os.path.join(ROOT, POOL_SRC["controlled_10842"])
            assert filecmp.cmp(p, src, shallow=False), f"{f} differs from {src}; not deleting"
            if apply:
                os.remove(p)
            log.append(f"remove   {f} (identical copy kept in the main repo: {POOL_SRC['controlled_10842']})")
    if apply:
        readme_update()
    log.append("readme   resource-tier section, layout and Stage A commands")
    if export:
        stale = sorted(f for f in os.listdir(os.path.join(RELEASE, "results"))
                       if os.path.isfile(os.path.join(RELEASE, "results", f))) if os.path.isdir(os.path.join(RELEASE, "results")) else []
        for f in stale:
            if apply:
                os.remove(os.path.join(RELEASE, "results", f))
            log.append(f"remove   results/{f} (August export, not in the tag; superseded by results/tables/)")
    return log


def json_line(l):
    import json
    return json.loads(l)


def readme_update():
    p = os.path.join(RELEASE, "README.md")
    s = open(p, encoding="utf-8").read()
    tiers = open(README_TIERS, encoding="utf-8").read().strip() + "\n\n---\n\n"
    reps = [
        ("    export_pilot_jsonl.py    export the labeled controlled pool\n",
         "    export_pilot_jsonl.py    export the labeled controlled pool\n"
         "    rebuild_pools.py         rebuild the three pools from Tulu 3 + MURI-IT (shipped id lists)\n"),
        ("  metrics/                 §3.4, §4  the representation-ratio audit\n",
         "  labels/                  §3.1  resource tiers: Joshi et al. (2020) classes via lang2tax\n"
         "    lang2tax.py              ISO 639-3 -> lang2tax crosswalk builder\n"
         "    relabel.py               tier labelings + the pinned GlotLID v3 loader\n"
         "    a5c_labels.py            labels for new pools (pinned GlotLID v3 + crosswalk)\n"
         "  metrics/                 §3.4, §4  the representation-ratio audit\n"),
        ("    joshi_resource.json      six-tier resource taxonomy\n",
         "    iso_to_joshi_crosswalk.csv ISO 639-3 -> Joshi et al. class (lang2tax), reviewed\n"
         "    lang2tax_manual.json     manual crosswalk entries, each with a note\n"
         "    glotlid_pin.json         the pinned GlotLID v3 (file, revision, sha256)\n"
         "    macrolanguage_map.json   macrolanguage and not-a-language codes\n"
         "    reference/               vendored lang2tax.txt and SIL ISO 639-3 tables (sha256 in its README)\n"
         "    joshi_resource.json      the earlier hand-written tier table (provenance only; not the taxonomy)\n"),
        ("  controlled_pool.jsonl          the controlled pool, N=10,842 (Table 1)\n"
         "  controlled_pool_metadata.parquet per-example group labels (tier + skill), fixed before selection\n",
         "  pool_ids/                      id lists of the three pools (controlled 10,842; language 24,477;\n"
         "                                 correction 37,090) with per-row message checksums; the text is\n"
         "                                 rebuilt from Tulu 3 and MURI-IT by audit/metadata/rebuild_pools.py\n"
         "  controlled_pool_metadata.parquet per-example labels of the controlled pool (resource tier, skill),\n"
         "                                 fixed before selection\n"
         "  metadata/                      the same labels for the language and correction pools\n"),
        ("    --pool data/controlled_pool.jsonl \\\n", "    --pool data/pools/controlled_10842.jsonl \\\n"),
        ("To regenerate the selection JSONs from scratch, run every selector on the controlled pool.",
         "To regenerate the selection JSONs from scratch, first rebuild the pool text\n"
         "(`python -m audit.metadata.rebuild_pools --pool controlled`; every row is checked against its\n"
         "checksum), then run every selector on the controlled pool."),
        ("  metadata/                      the same labels for the language and correction pools\n"
         "  selections/                    cached selection outputs (selector x budget) for the audit\n",
         "  metadata/                      the same labels for the language and correction pools\n"
         "  selections/                    selector outputs on the controlled pool (selector x budget x seed);\n"
         "                                 quality = the judge with pool-order ties (as first released),\n"
         "                                 quality-randtie = the judge with random ties (tie seeds 0-2)\n"
         "  selections_language_24477/     selector outputs on the language pool\n"
         "  subset_ids/<pool>/<sha>.txt    example ids of each trained subset available for release, one per line\n"
         "  subsets.csv                    every trained subset: step, pool, cell, seed, base models, rows, id hash\n"
         "                                 (sha256 of the sorted ids, first 16 hex), shipped file or MISSING\n"),
        ("results/                         reference numbers behind each table/figure\n"
         "  audit_representation_ratio_N10842.csv   full RR table (all selectors x axes x budgets)\n"
         "  fig1_rr_skill_b0.05.csv                 Figure 2 data (skill axis, 5%)\n"
         "  fig2_rr_resource_b0.05.csv              Figure 1 data (resource tier, 5%)\n"
         "  table2_quality_judge_by_tier.csv        Table 2 (mean judge rating by tier)\n"
         "  table3_language_downstream.csv          Table 3 (language-axis downstream)\n"
         "  table5_metric_blindness.csv             Table 5 (three measurements, same comparison)\n"
         "  above_chance_gate.csv                   per-language base accuracy + gate verdict\n"
         "  code_recovery.csv, safety_calibration.csv  Part B (code HumanEval, safety XSTest)\n"
         "  crossmodel_results.parquet              cross-model replication (§6.6)\n",
         "results/tables/                  the numbers behind every table and figure of the paper (.csv, with\n"
         "                                 the LaTeX .tex and long-format _long.csv); README.md maps files to\n"
         "                                 tables, MISSING.csv lists values that could not be recomputed\n"
         "\nSHA256SUMS.txt                   sha256 of every other file in the release\n"),
        ("  them. `data/selections/` contains the resulting selection JSONs for the audit.\n",
         "  them. `data/selections/` and `data/selections_language_24477/` contain the resulting selection\n"
         "  JSONs, and `data/subset_ids/` the ids of the trained subsets (see `data/subsets.csv`; subsets\n"
         "  marked MISSING there are regenerated by the materialize scripts from the rebuilt pools).\n"),
        ("`results/` holds the exact numbers behind every table and figure so the reported values can be\n"
         "checked without rerunning training.\n",
         "`results/tables/` holds the exact numbers behind every table and figure so the reported values can\n"
         "be checked without rerunning training.\n"),
    ]
    # The resource-tier section: drop every copy an earlier stage run wrote, then insert the current one.
    start, end = "## Resource tiers\n", "---\n\n## Reproducing the results\n"
    while start in s:
        i = s.index(start)
        j = s.index("---\n\n", i) + len("---\n\n")
        s = s[:i] + s[j:]
    s = s.replace("## Reproducing the results\n", tiers + "## Reproducing the results\n", 1)
    for a, b in reps:
        if b in s:
            continue                                  # already applied
        assert a in s, f"README anchor not found: {a[:60]!r}"
        s = s.replace(a, b, 1)
    open(p, "w", encoding="utf-8", newline="\n").write(s.replace("\r\n", "\n"))


# --------------------------------------------------------------------------- 2. zip
SUMS = "SHA256SUMS.txt"


def zip_members(tables: str = TABLES) -> list[tuple[str, str]]:
    out = []
    for base, arc in ((RELEASE, "rarity-aware-selection"), (tables, "rarity-aware-selection/results/tables")):
        for dp, _, fs in os.walk(base):
            for f in fs:
                p = os.path.join(dp, f)
                if not EXCLUDE.search(p.replace("\\", "/")):
                    out.append((p, os.path.join(arc, os.path.relpath(p, base)).replace("\\", "/")))
    return out


def write_sums(members) -> None:
    import hashlib
    rows = sorted((n.split("/", 1)[1], hashlib.sha256(open(s, "rb").read()).hexdigest())
                  for s, n in members if not n.endswith("/" + SUMS))
    with open(os.path.join(RELEASE, SUMS), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{h}  {n}\n" for n, h in rows)


def write_zip(members, path) -> None:
    """Deterministic: sorted names, fixed timestamps and permissions."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for s, n in sorted(members, key=lambda m: m[1]):
            zi = zipfile.ZipInfo(n, date_time=(2027, 1, 1, 0, 0, 0))
            zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(zi, open(s, "rb").read())


# --------------------------------------------------------------------------- 0. tag
TAG_EXPORT = os.path.join(ROOT, "dist", "tag_export")
BACKUP = os.path.join(ROOT, "dist", "release_backup")
# everything the builder reads from the working tree (metadata staging, subset ids, selections)
TAG_INPUTS = ["audit/labels", "audit/metadata", "audit/metrics", "audit/configs", "audit/selectors", "audit/stagec",
              "audit/stageb", "audit/experiments", "audit/common.py", "audit/__init__.py", "audit/release",
              *[f"audit/results/acl2027/{d}" for d in ("A2", "A2b", "A5c", "B2", "B2b", "B3", "B6", "B6b", "B8", "C2", "C2b",
                                                       "C4", "tables")],
              "audit/results/pilot_selections", "audit/results/stageb", "audit/results/stagec", "audit/results/crossmodel"]


def git(*a) -> str:
    import subprocess
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, check=True).stdout


def check_clean(tag: str) -> list[str]:
    """Tracked inputs must equal the tag in the working tree (builder tooling itself excepted)."""
    changed = [l for l in git("diff", "--name-only", tag, "--", *TAG_INPUTS).splitlines()
               if not l.startswith("audit/release/") and not l.startswith("audit/tests/")]
    if changed:
        raise SystemExit(f"working tree differs from {tag} in {len(changed)} input files, e.g. {changed[:5]}")
    return [f"clean    tracked inputs equal {tag} ({git('rev-parse', '--short', tag + '^{commit}').strip()})"]


def export_tag(tag: str) -> str:
    import io
    import subprocess
    import tarfile
    if os.path.isdir(TAG_EXPORT):                            # OneDrive can refuse rmdir: empty it instead
        for dp, _, fs in os.walk(TAG_EXPORT):
            for f in fs:
                os.remove(os.path.join(dp, f))
    # autocrlf off: the tag's own (LF) bytes, not the Windows checkout conversion
    data = subprocess.run(["git", "-C", ROOT, "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=tar",
                           tag, "audit"], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(TAG_EXPORT)
    return TAG_EXPORT


def refresh_code(export: str, apply: bool) -> list[dict]:
    """Every file of the release's audit/ package + SYNC_DIRS + the audit.* import closure, from the tag."""
    want = set()
    for dp, _, fs in os.walk(os.path.join(RELEASE, "audit")):
        for f in fs:
            p = os.path.join(dp, f)
            if not EXCLUDE.search(p.replace("\\", "/")):
                want.add(os.path.relpath(p, RELEASE).replace("\\", "/"))
    for d in SYNC_DIRS:
        want |= {f"{d}/{f}" for f in os.listdir(os.path.join(export, d)) if f.endswith(".py") and f not in SKIP_SYNC}
    want |= set(COPY_FILES)
    todo = [f for f in want if f.endswith(".py")]
    while todo:
        f = todo.pop()
        for m in audit_imports(os.path.join(export, f)):
            p = module_file(export, m)
            if p is None:
                continue
            r = os.path.relpath(p, export).replace("\\", "/")
            parts = r.split("/")
            for q in ["/".join(parts[:i]) + "/__init__.py" for i in range(1, len(parts))] + [r]:
                if q not in want and os.path.exists(os.path.join(export, q)):
                    want.add(q)
                    todo.append(q)
    rows = []
    for f in sorted(want):
        src, dst = os.path.join(export, f), os.path.join(RELEASE, f)
        if not os.path.exists(src):
            rows.append(dict(file=f, status="not in tag (kept)"))
            continue
        status = "added from tag" if not os.path.exists(dst) else (
            "identical" if filecmp.cmp(src, dst, shallow=False) else "replaced by tag version")
        if apply and status != "identical":
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
        rows.append(dict(file=f, status=status))
    return rows


# --------------------------------------------------------------------------- 3. scan
def _lines(src: str):
    """Text files line by line; parquet as its schema metadata + every string cell; other binaries as
    their raw bytes (latin-1), so strings embedded in images or archives are seen too."""
    ext = os.path.splitext(src)[1].lower()
    if ext in TEXT_EXT:
        with open(src, encoding="utf-8", errors="replace") as fh:
            yield from enumerate(fh, 1)
    elif ext == ".parquet":
        import pyarrow.parquet as pq
        t = pq.read_table(src)
        meta = t.schema.metadata or {}
        yield 0, " ".join(f"{k.decode('latin-1')}={v.decode('latin-1')}" for k, v in meta.items()) + " " + " ".join(t.column_names)
        for c in t.column_names:
            col = t.column(c).to_pandas()
            if col.dtype == object:
                for i, v in enumerate(col.astype(str).unique()):
                    yield f"{c}[{i}]", v
    else:
        yield 0, open(src, "rb").read().decode("latin-1")


def scan(members, terms) -> list[dict]:
    pats = {k: re.compile(v) for k, v in PATTERNS.items()}
    # whole word, any case (a username or host may appear capitalised or in lower case)
    pats.update({f"term:{i}": re.compile(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", re.I)
                 for i, t in enumerate(terms, 1)})
    flags = []
    for src, arc in members:
        kind = "data" if DATA_FILES.search(arc) else "code/docs/results"
        for ln, line in _lines(src):
            for name, p in pats.items():
                for m in p.finditer(line):
                    flags.append(dict(kind=kind, file=arc, line=ln, pattern=name, match=m.group(0)[:80]))
    for f in flags:
        f["reviewed"] = "yes" if reviewed(f) else "no"
    return flags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="copy synced files and write the zip")
    ap.add_argument("--stage", action="store_true",
                    help="update the release package: id lists + rebuild script instead of pool text, "
                         "audit/labels + A5c configs, A5c metadata, README resource-tier section")
    ap.add_argument("--zip_name", default="supplementary_what_gets_left_behind.zip")
    ap.add_argument("--tag", default=None, help="build from this git tag (see above)")
    a = ap.parse_args()
    os.makedirs(REPORT, exist_ok=True)
    export, tables, inventory = None, TABLES, []
    if a.tag:
        for line in check_clean(a.tag):
            print(line)
        export = export_tag(a.tag)
        tables = os.path.join(export, os.path.relpath(TABLES, ROOT))
        if a.stage and a.apply:
            if os.path.isdir(BACKUP):                        # never overwrite: it holds the pre-rebuild package
                print(f"backup   {BACKUP} exists, kept")
            else:
                shutil.copytree(RELEASE, BACKUP, ignore=shutil.ignore_patterns("__pycache__"))
                print(f"backup   {BACKUP}")
    for line in stage_release(apply=a.stage, export=export):
        print(("STAGED  " if a.stage else "would stage  ") + line)
    if export:
        from audit.release import subset_ids
        sync = refresh_code(export, apply=a.stage)
        log, inventory = subset_ids.write_release(RELEASE, export, apply=a.stage)
        for line in log:
            print(("STAGED  " if a.stage else "would stage  ") + line)
    else:
        sync = plan_sync()
        if a.apply:
            apply_sync(sync)
    members = zip_members(tables)
    if a.apply:
        write_sums(members)
        members = zip_members(tables)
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
        if [f for f in flags if f["kind"] != "data" and f["reviewed"] != "yes"]:
            raise SystemExit("identifying strings in code/docs/results: resolve flags.csv before writing the zip")
        bad = [n for _, n in members if re.search(r"\.jsonl$|safetensors|adapter_|checkpoint|\.bin$|\.pt$", n)]
        if bad:
            raise SystemExit(f"pool text / model weights in the zip: {bad[:5]}")
        zp = os.path.join(ROOT, "dist", a.zip_name)
        write_zip(members, zp)
        print(f"wrote {zp}")
    import collections
    print(f"{'APPLY' if a.apply else 'DRY RUN'}: release = {RELEASE}")
    print("sync:", dict(collections.Counter(r["status"] for r in sync)))
    for r in sync:
        if r["status"] != "identical":
            print(f"  {r['status']:24s} {r['file']}" + (f"   needs: {r['imports_missing_in_release']}" if r.get("imports_missing_in_release") else ""))
    print(f"zip: {len(members)} files, {sum(os.path.getsize(s) for s, _ in members) / 1e6:.1f} MB")
    print(f"scan: {len(flags)} flags ({len(terms)} local terms)")
    c = collections.Counter((f["kind"], f["pattern"]) for f in flags)
    for (kind, p), n in sorted(c.items()):
        print(f"  {kind:18s} {p:28s} {n}")
    print(f"report -> {REPORT}")


if __name__ == "__main__":
    main()
