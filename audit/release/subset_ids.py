"""Release: example-id lists for the subsets behind the paper, and an inventory of every trained subset.

Shipped (ids only, never text):
  data/selections/                    audit pool (10,842): the 51 released selections (quality = Judge^p,
                                      pool-order ties) + quality-randtie = Judge with random ties, tie seeds 0-2, regenerated from the
                                      saved ratings with the tag's rule (pool order reproduces the released
                                      selections exactly; asserted)
  data/selections_language_24477/     language pool: the 51 selector outputs
  data/subset_ids/<pool>/<sha>.txt    one id per line, in training-file order, one file per distinct
                                      trained subset whose ids exist off the server
  data/subsets.csv                    every trained subset: step, pool, cell, seed, models, rows, the id
                                      hash recorded when it was trained, the shipped file, how it was
                                      checked; MISSING where the ids exist only on the (offline) server

ids_sha = sha256("\\n".join(sorted(ids)))[:16], the hash run_b6 / run_c2 / run_c2b / run_b8 recorded.
A subset is matched to a local id list by that hash when one was recorded; otherwise by its training
file (R4 subsets, A2-collected files) and the check column says so.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
LANG, CORR, AUDIT = "language_24477", "correction_37090", "controlled_10842"
R4_SUBSETS = "audit/results/stageb/gemma-3-4b-pt/round4/subsets"
R4_SELECTIONS = "audit/results/stageb/gemma-3-4b-pt/round4/selections"
AUDIT_SELECTIONS = "audit/results/pilot_selections"
C2B_SUBSETS = "audit/results/crossmodel/llama-3.1-8b/c2/c2b/subsets"
A2_IDS = ["audit/results/acl2027/A2/derived/selection_ids", "audit/results/acl2027/A2b/derived/selection_ids"]
ACL = "audit/results/acl2027"


def ids_sha(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()[:16]


def jsonl_ids(path: str) -> list[str]:
    return [str(json.loads(l)["id"]) for l in open(path, encoding="utf-8") if l.strip()]


# --------------------------------------------------------------------------- local id lists
def local_id_lists() -> dict[str, dict]:
    """sha -> {pool, ids, origin} for every trained-subset id list available off the server."""
    out = {}

    def add(pool, ids, origin):
        s = ids_sha(ids)
        out.setdefault(s, dict(pool=pool, ids=ids, origins=[]))["origins"].append(origin)
        return s

    for f in sorted(glob.glob(P(R4_SUBSETS, "*.jsonl"))):
        add(LANG, jsonl_ids(f), f"R4 training file {os.path.basename(f)}")
    for f in sorted(glob.glob(P(C2B_SUBSETS, "*.jsonl"))):
        add(CORR, jsonl_ids(f), f"C2b training file {os.path.basename(f)}")
    for d in A2_IDS:
        for f in sorted(glob.glob(P(d, "*.ids.json"))):
            j = json.load(open(f, encoding="utf-8"))
            how = ("regenerated from saved scores (A2)" if j.get("source", "").startswith("REGENERATED")
                   else "ids of the server training file, collected (A2)")
            add(CORR, [str(i) for i in j["ids"]], f"{how}: {os.path.basename(f)}")
    return out


# --------------------------------------------------------------------------- inventory
def _row(step, pool, cell, seed, models, n=None, sha=None, local_key=None, note=""):
    return dict(step=step, pool=pool, cell=cell, seed=seed, models=models, n_rows_recorded=n,
                ids_sha_recorded=sha, local_key=local_key, note=note)


def _r4_key(name: str) -> str:
    return f"R4 training file {name}"


def inventory_rows() -> list[dict]:
    import pandas as pd
    rows = []
    # Round 4 (language pool, Gemma-3 4B): the training files are local
    for f in sorted(glob.glob(P(R4_SUBSETS, "*.jsonl"))):
        m = re.match(r"(.+)__b([\d.]+)__s(\d+)\.jsonl", os.path.basename(f))
        rows.append(_row("R4", LANG, f"{m[1]}__b{m[2]}", int(m[3]), "gemma-3-4b-pt",
                         local_key=_r4_key(os.path.basename(f))))
    # C2 / C4 (Llama-3.1 8B / Qwen3 8B on the language pool; C2 also the correction-pool Random)
    for step, model in (("C2", "llama-3.1-8b"), ("C4", "qwen3-8b-base")):
        rep = json.load(open(P(ACL, step, "subset_report.json")))
        for k, v in rep.items():
            if not isinstance(v, dict) or "ids_sha" not in v:
                continue
            pool = LANG if k.startswith("lang__") else CORR
            cell, seed = k.rsplit("__s", 1)
            rows.append(_row(step, pool, cell.split("__", 1)[1], int(seed), model, v.get("n_rows"), v["ids_sha"],
                             note=v.get("source", "")))
    # C2b (Llama, correction pool, Judge with random ties)
    rep = json.load(open(P(ACL, "C2b", "subset_report.json")))
    for k, v in rep.items():
        if isinstance(v, dict) and k.startswith("corr__"):
            cell, seed = k.rsplit("__s", 1)
            rows.append(_row("C2b", CORR, cell.split("__", 1)[1], int(seed), "llama-3.1-8b", v.get("n_rows"), v["ids_sha"]))
    # B6 (Gemma; Judge with random ties; the trained seeds are the random-tie rows)
    b6 = pd.read_csv(P(ACL, "B6", "selection_counts.csv"), dtype=str)
    for _, r in b6[b6.tie_break == "random"].iterrows():
        pool = LANG if r.pool == "24,477" else CORR
        rows.append(_row("B6", pool, r.cell, int(r.seed), "gemma-3-4b-pt", int(r.n_rows), r.ids_sha))
    # B2 / B2b / B6b (Gemma, correction pool): counts recorded, no id hash
    for step in ("B2", "B2b", "B6b"):
        d = pd.read_csv(P(ACL, step, "selection_counts.csv"), dtype=str)
        for _, r in d.iterrows():
            cell = re.sub(r"__s\d+$", "", r.cell)
            rows.append(_row(step, CORR, cell, int(r.seed), "gemma-3-4b-pt", int(r.n)))
    # B3 (Gemma, correction pool, Random 2%): run log only
    rt = pd.read_csv(P(ACL, "B3", "run_times.csv"))
    for j in sorted(rt[rt.job.str.startswith("train:")].job.str[6:]):
        cell, seed = j.rsplit("__s", 1)
        rows.append(_row("B3", CORR, cell, int(seed), "gemma-3-4b-pt"))
    # B8 (Gemma, correction pool; one subset trained with three seeds)
    rep = json.load(open(P(ACL, "B8", "subset_report.json")))
    for s in (0, 1, 2):
        v = rep[f"s{s}"]
        rows.append(_row("B8", CORR, "semdedup-mathswap__skill__absolute__b10", s, "gemma-3-4b-pt",
                         v.get("n_rows"), v.get("ids_sha_swapped")))
    # Phase 2 (Gemma, correction pool): the correction matrix
    ph = pd.read_parquet(P("audit/results/stagec/phase2/results.parquet"))
    for _, r in ph[["selector", "axis", "floor", "budget", "seed"]].drop_duplicates().iterrows():
        if r.selector == "base":
            continue
        b = f"b{int(round(r.budget * 100)):02d}"
        cell = f"{r.selector}__{r.floor}__{b}" if r.axis == "-" else f"{r.selector}__{r.axis}__{r.floor}__{b}"
        rows.append(_row("Phase2", CORR, cell, int(r.seed), "gemma-3-4b-pt", local_key=_a2_key(r.selector, r.floor, b, r.seed)))
    # Part B (Gemma, correction pool, code + safety)
    pb = pd.read_csv(P("audit/results/stagec/partb/paper_exports/partb_code_per_selector.csv"))
    for _, r in pb[pb.selector != "base"][["selector", "purpose", "floor", "n"]].drop_duplicates().iterrows():
        for s in range(int(r.n)):
            rows.append(_row("PartB", CORR, f"{r.selector}__{r.purpose}__{r.floor}__b10", s, "gemma-3-4b-pt",
                             local_key=_a2_key(r.selector, r.floor, "b10", s)))
    # Cross-model (Aya-Expanse 8B, Llama-3.1 8B; correction pool; materialize_crossmodel: model-independent)
    cm = pd.read_parquet(P("audit/results/crossmodel/results.parquet"))
    for _, r in cm[["base", "selector", "purpose", "floor", "seed"]].drop_duplicates().iterrows():
        if r.selector == "base":
            continue
        cell = f"{r.selector}__{r.purpose}__{r.floor}__b10"
        rows.append(_row("CrossModel", CORR, cell, int(r.seed), r.base, local_key=_a2_key(r.selector, r.floor, "b10", r.seed),
                         note="materialize_crossmodel: 'none' = the selector's plain top-k, shared across purposes"))
    return rows


def _a2_key(selector, floor, b, seed):
    """A2 holds the floor-free ('none') correction-pool subsets of perplexity-high / perplexity-low /
    quality (pool-order ties), collected from the server training files or regenerated from scores."""
    if floor != "none":
        return None
    name = {("perplexity-low", "b10"): f"perplexity-low__none__s{seed}"}.get((selector, b), f"{selector}__none__{b}__s{seed}")
    return f"A2:{name}.ids.json"


def build_inventory(local: dict) -> tuple[list[dict], dict]:
    """Attach each trained subset to a local id list. Returns (inventory rows, sha -> file name)."""
    by_origin = {}
    for s, v in local.items():
        for o in v["origins"]:
            by_origin[o] = s
            m = re.search(r": (.+\.ids\.json)$", o)
            if m:
                by_origin[f"A2:{m[1]}"] = s
    inv = []
    for r in inventory_rows():
        sha_rec, key = r.pop("ids_sha_recorded"), r.pop("local_key")
        r["ids_sha_recorded"] = sha_rec
        sha, check = None, ""
        if sha_rec and sha_rec in local:
            sha, check = sha_rec, "recorded id hash matches the shipped list"
        elif sha_rec:
            check = "recorded id hash; ids only on the server"
        elif key and key in by_origin:
            sha = by_origin[key]
            check = ("training file" if key.startswith("R4") else
                     [o for o in local[sha]["origins"] if key.split(":", 1)[1] in o][0].split(":")[0])
            if r["step"] == "CrossModel":
                check += "; same rule and scores as the Phase 2 cell (no hash recorded)"
        elif r["cell"] == "full__full__b100":
            r.update(ids_sha=None, n_rows=None, file=f"data/pool_ids/{r['pool']}.csv",
                     check="the whole pool (its id list)", status="SHIPPED")
            inv.append(r)
            continue
        else:
            check = "no id hash recorded; ids only on the server"
        r.update(ids_sha=sha, n_rows=len(local[sha]["ids"]) if sha else None,
                 file=f"data/subset_ids/{local[sha]['pool']}/{sha}.txt" if sha else None,
                 check=check, status="SHIPPED" if sha else "MISSING")
        if sha and r["pool"] != local[sha]["pool"]:
            raise AssertionError(f"pool mismatch for {r}")
        inv.append(r)
    return inv, local


# --------------------------------------------------------------------------- selections
def randtie_selections() -> list[tuple[str, dict]]:
    """Judge with random ties (tie seeds 0-2) from the saved ratings, by the tag's rule; the same call
    asserts that pool order reproduces the 51 released quality selections."""
    import pandas as pd
    from audit.metrics.quality_ties_audit import SC10, load_audit_pool, selections
    out = []
    d = load_audit_pool()
    sc = pd.read_csv(P(SC10)).set_index("pool_row_idx").loc[d.pool_row_idx]
    assert (sc.id.astype(str).to_numpy() == d.id.astype(str).to_numpy()).all()
    sc = sc.judge_score.to_numpy(float)
    for s in selections(d, sc):                          # asserts pool order == the released selections
        if s["selector"] != "quality":
            out.append((f"quality-randtie__b{s['budget']:g}__s{s['seed']}.json",
                        dict(selector="quality-randtie", budget=s["budget"], seed=s["seed"], selected_ids=s["selected_ids"],
                             meta=dict(tie_break="random", tie_seed=s["seed"], scores="judge ratings of the released quality run",
                                       rule="audit.selectors.tie_break.rank_by_score, top round(budget * 10,842)"))))
    return out


def write_release(release: str, export: str, apply: bool) -> tuple[list[str], list[dict]]:
    """`export` = the tag's tree; the released selection JSONs are copied from it byte for byte."""
    import shutil
    log = []
    local = local_id_lists()
    inv, local = build_inventory(local)
    used = {r["ids_sha"] for r in inv if r["ids_sha"]}
    for s in sorted(used):
        v = local[s]
        p = os.path.join(release, "data", "subset_ids", v["pool"], f"{s}.txt")
        if apply:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(v["ids"]) + "\n")
    if apply:
        keys = ["step", "pool", "cell", "seed", "models", "n_rows_recorded", "ids_sha_recorded", "n_rows", "ids_sha",
                "file", "check", "status", "note"]
        with open(os.path.join(release, "data", "subsets.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            w.writeheader()
            w.writerows(inv)
    shipped = sum(r["status"] == "SHIPPED" for r in inv)
    log.append(f"subsets  data/subsets.csv: {len(inv)} trained subsets, {shipped} shipped, {len(inv) - shipped} MISSING; "
               f"{len(used)} distinct id lists in data/subset_ids/")
    for sub, src in (("selections", AUDIT_SELECTIONS), ("selections_language_24477", R4_SELECTIONS)):
        d = os.path.join(release, "data", sub)
        files = sorted(glob.glob(os.path.join(export, src, "*.json")))
        assert len(files) == 51, (src, len(files))
        if apply:
            os.makedirs(d, exist_ok=True)
            for old in glob.glob(os.path.join(d, "*.json")):     # empty it (OneDrive may refuse rmdir)
                os.remove(old)
            for f in files:
                shutil.copyfile(f, os.path.join(d, os.path.basename(f)))
        log.append(f"select   data/{sub}/: {len(files)} selection JSONs from the tag")
    rt = randtie_selections()
    if apply:
        for name, j in rt:
            with open(os.path.join(release, "data", "selections", name), "w", encoding="utf-8", newline="\n") as f:
                json.dump(j, f, ensure_ascii=False)
    log.append(f"select   data/selections/: {len(rt)} Judge random-tie selections (tie seeds 0-2) from the saved ratings")
    return log, inv
