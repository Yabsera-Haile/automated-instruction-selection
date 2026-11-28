"""A2 server collector: find result files that only exist on the GPU server and stage them for git.

Run ON THE SERVER from the repo root. Read-only on everything except the output dir:

    python -m audit.integrity.server_collect                    # -> audit/results/acl2027/A2/
    python -m audit.integrity.server_collect --extra_roots /data/other_clone   # optional

What it does
  1. Indexes every file under the repo root (and any --extra_roots): path, size, mtime.
  2. For each item, matches path patterns against the index.
       * text/tabular files (.json .csv .parquet .log .txt .md .yaml) <= 50 MB  -> copied (FOUND)
       * the same > 50 MB                                                       -> summary (SUMMARIZED)
       * binaries (adapters, .pt, .bin, .safetensors)                           -> metadata only (SUMMARIZED)
       * .jsonl (subsets / lm-eval samples: full text) are never copied
     Copies mirror the server path under A2/files/<server path>.
  3. Writes derived, ids-only / scores-only tables under A2/derived/ (no example text).
  4. Writes A2/manifest.csv: item, server_path, committed_path, size, status, mtime, note.
     status: FOUND / SUMMARIZED / MISSING. Every MISSING row names the patterns searched.

Items (see the A2 request):
  1  Round-4 overnight seed batch: stageb_seed_results.csv, stageb_seed_summary.csv, seed logs,
     per-seed eval outputs, and existence of perplexity-high@0.25 s2 / full s1, s2.
  2  Phase-1 quality-gate ablation (absolute floor, gate on/off, noised 37,090 pool), per seed.
  3  Reseeded perplexity-high__skill__absolute__b10__s1: every output + dates; plus the server's
     Stage C parquets (the summary counted 2,419 rows there).
  4  perplexity-low|-|none@0.1 per-seed decisive held-out ppl on the 37,090 pool.
  5  Llama-3.1-8B training logs; lm-eval HumanEval outputs (n-shot).
  6  Base-model (Gemma-3-4B) HumanEval.
  7  Selection id lists (ids only) for perplexity-low / perplexity-high / quality @10% and 2% on
     the 37,090 pool, plus the 37,090 score caches as id + score columns.
  9  (A4b) per-example judge / perplexity / IFD scores for the 24,477 Round-4 pool (--items 9).
  8  Per-example judge / perplexity / IFD / RDS+ max-similarity scores for the 10,842 pool,
     as pool_row_idx + id + score columns.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fnmatch
import hashlib
import json
import math
import os
import pickle
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

MAX_COPY = 50 * 1024 * 1024
COPYABLE = {".json", ".csv", ".parquet", ".log", ".txt", ".md", ".yaml", ".yml", ".out"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".ipynb_checkpoints", "wandb"}
# Base-model tokenizer files saved next to every adapter: identical across checkpoints, not results.
SKIP_FILE = re.compile(r"^(tokenizer(_config)?\.json|special_tokens_map\.json|added_tokens\.json|"
                       r"chat_template\.(json|jinja)|vocab\.(json|txt)|merges\.txt|tokenizer\.model|"
                       r"preprocessor_config\.json|processor_config\.json)$")
R4 = "audit/results/stageb/gemma-3-4b-pt/round4"
P1 = "audit/results/stagec/phase1"
P2 = "audit/results/stagec/phase2"
RESEED = "perplexity-high__skill__absolute__b10__s1"
DECISIVE = ["ceb", "hau", "kir", "mlt", "plt", "som", "zul"]


def iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class F:
    path: str          # path as shown in the manifest (repo-relative, or absolute for extra roots)
    match: str         # posix path the patterns are matched against
    abspath: str
    size: int
    mtime: float


@dataclass
class Collector:
    root: Path
    out: Path
    index: list[F] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    done: set = field(default_factory=set)
    log_cap: int = MAX_COPY          # per-file copy limit for .log/.txt/.out (default = MAX_COPY)

    # ------------------------------------------------------------------ index
    def build_index(self, extra_roots: list[str]) -> None:
        roots = [(self.root, "")] + [(Path(r).resolve(), "") for r in extra_roots]
        out_abs = self.out.resolve()
        for base, _ in roots:
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS
                               and Path(dirpath, d).resolve() != out_abs]
                for fn in filenames:
                    ap = Path(dirpath, fn)
                    try:
                        st = ap.stat()
                    except OSError:
                        continue
                    rel = ap.relative_to(base).as_posix()
                    shown = rel if base == self.root else ap.as_posix()
                    self.index.append(F(shown, rel, str(ap), st.st_size, st.st_mtime))
        print(f"[index] {len(self.index):,} files under {[str(r) for r, _ in roots]}")

    def find(self, *patterns: str) -> list[F]:
        hits = [f for f in self.index if any(fnmatch.fnmatchcase(f.match, p) for p in patterns)]
        return sorted(hits, key=lambda f: f.path)

    # ------------------------------------------------------------------ output
    def row(self, item, server_path, committed_path, size, status, mtime="", note=""):
        self.rows.append(dict(item=item, server_path=server_path, committed_path=committed_path,
                              size=size, status=status, mtime=mtime, note=note))

    def missing(self, item, patterns, note=""):
        if "matched but" not in note:
            note = (note + " " if note else "") + "no file matched these patterns on the server"
        self.row(item, " | ".join(patterns), "", 0, "MISSING", "", note)

    def collect(self, item: str, files: list[F], note: str = "", force_summary: bool = False) -> list[F]:
        """Copy / summarize each file once (a file can belong to several items)."""
        for f in files:
            dest = self.out / "files" / f.path.lstrip("/")
            ext = Path(f.path).suffix.lower()
            rel_dest = dest.relative_to(self.root).as_posix() if dest.is_relative_to(self.root) else str(dest)
            if ext == ".jsonl" or SKIP_FILE.match(Path(f.path).name):
                continue
            if f.path in self.done:
                self.row(item, f.path, rel_dest, f.size, "FOUND", iso(f.mtime), "already collected (see earlier row)")
                continue
            self.done.add(f.path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            cap = min(self.log_cap, MAX_COPY) if ext in {".log", ".txt", ".out"} else MAX_COPY
            if ext in COPYABLE and f.size <= cap and not force_summary:
                shutil.copy2(f.abspath, dest)
                self.row(item, f.path, rel_dest, f.size, "FOUND", iso(f.mtime), note)
            else:
                sdest = dest.with_name(dest.name + ".summary.json")
                sdest.write_text(json.dumps(self.summarize(f), indent=2), encoding="utf-8")
                why = ("binary: metadata only" if ext not in COPYABLE else
                       "summary only (head/tail + shot/metric lines); logs too large in total" if force_summary
                       else f"over {cap // (1024 * 1024)} MB: summary only (head/tail + shot/metric lines)")
                self.row(item, f.path, sdest.relative_to(self.root).as_posix(), f.size,
                         "SUMMARIZED", iso(f.mtime), why)
        return files

    def summarize(self, f: F) -> dict:
        s = {"server_path": f.path, "size": f.size, "mtime": iso(f.mtime)}
        ext = Path(f.path).suffix.lower()
        try:
            if ext == ".parquet":
                import pandas as pd
                d = pd.read_parquet(f.abspath)
                s.update(rows=len(d), columns=list(map(str, d.columns)),
                         head=d.head(20).astype(str).to_dict("records"))
            elif ext in {".log", ".txt", ".out", ".csv", ".json", ".md"}:
                with open(f.abspath, encoding="utf-8", errors="replace") as fh:
                    lines = fh.readlines()
                s.update(n_lines=len(lines), head=lines[:200], tail=lines[-200:],
                         metric_lines=[l for l in lines if re.search(r"STAGEB_METRICS|num_fewshot|n-shot|learning_rate|lora", l)][:200])
            elif f.size <= 2 * 1024 ** 3:
                h = hashlib.sha256()
                with open(f.abspath, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 22), b""):
                        h.update(chunk)
                s["sha256"] = h.hexdigest()
        except Exception as e:  # summary is best-effort; the manifest row still records the file
            s["summary_error"] = repr(e)
        return s

    def derived(self, item: str, name: str, writer, sources: list[str], note: str = "") -> None:
        dest = self.out / "derived" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        writer(dest)
        self.row(item, " + ".join(sources), dest.relative_to(self.root).as_posix(),
                 dest.stat().st_size, "FOUND", iso(dest.stat().st_mtime), ("derived. " + note).strip())

    def write_manifest(self) -> Path:
        p = self.out / "manifest.csv"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["item", "server_path", "committed_path", "size",
                                               "status", "mtime", "note"])
            w.writeheader()
            w.writerows(self.rows)
        return p


# ---------------------------------------------------------------------- helpers

def lm_eval_index(files: list[F]) -> list[dict]:
    """One row per lm-eval results_*.json: tasks, n-shot, date, limit, model args, headline metrics."""
    out = []
    for f in files:
        if not re.search(r"results_.*\.json$", f.path):
            continue
        try:
            d = json.load(open(f.abspath, encoding="utf-8"))
        except Exception as e:
            out.append(dict(server_path=f.path, error=repr(e)))
            continue
        res = d.get("results", {})
        cfgs = d.get("configs", {})
        nshot = d.get("n-shot", {})
        cfg = d.get("config", {})
        for task, r in res.items():
            metrics = {k: v for k, v in r.items() if isinstance(v, (int, float)) and "stderr" not in k}
            out.append(dict(server_path=f.path, mtime=iso(f.mtime), task=task,
                            n_shot=nshot.get(task, ""),
                            num_fewshot_cfg=(cfgs.get(task, {}) or {}).get("num_fewshot", ""),
                            limit=cfg.get("limit", ""), date=d.get("date", ""),
                            model_args=str(cfg.get("model_args", ""))[:300],
                            metrics=json.dumps(metrics)))
    return out


def write_rows(rows: list[dict]):
    def w(dest: Path):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(dest, "w", newline="", encoding="utf-8") as fh:
            cw = csv.DictWriter(fh, fieldnames=keys or ["empty"])
            cw.writeheader()
            cw.writerows(rows)
    return w


def heldout_macro(path: str) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    L = d.get("languages", {})
    v = [L[l]["ppl"] for l in DECISIVE if L.get(l, {}).get("ppl") is not None]
    return dict(n_decisive=len(v), decisive_macro=(sum(v) / len(v)) if len(v) == len(DECISIVE) else "",
                **{f"ppl_{l}": L.get(l, {}).get("ppl", "") for l in DECISIVE})


def load_pickle_scores(path: str):
    """Return {key: float} for a flat score pickle, or {task_query: {key: float}} for nested."""
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    return obj


def _to_float(v):
    try:
        return float(v)
    except Exception:
        return float(v.item())


def flat_scores(obj) -> dict | None:
    if isinstance(obj, dict) and obj and not isinstance(next(iter(obj.values())), dict):
        return {k: _to_float(v) for k, v in obj.items()}
    return None


def max_over_queries(obj) -> dict | None:
    if isinstance(obj, dict) and obj and isinstance(next(iter(obj.values())), dict):
        best: dict = {}
        for _, inner in obj.items():
            for k, v in inner.items():
                x = _to_float(v)
                if k not in best or x > best[k]:
                    best[k] = x
        return best
    return None


def metadata_with_n_rows(c: Collector, n: int, patterns: tuple[str, ...]) -> F | None:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return None
    cands = []
    for f in c.find(*patterns):
        try:
            md = pq.ParquetFile(f.abspath).metadata
            cols = set(pq.ParquetFile(f.abspath).schema_arrow.names)
            if md.num_rows == n and {"id", "pool_row_idx"} <= cols:
                cands.append(f)
        except Exception:
            continue
    return max(cands, key=lambda f: f.mtime) if cands else None


def scores_table(c: Collector, item: str, n_pool: int, md_patterns: tuple[str, ...],
                 specs: dict[str, tuple[str, ...]], name: str, exclude: tuple[str, ...] = (),
                 jsonl_patterns: tuple[str, ...] = ()) -> None:
    """Find score pickles for a pool of n_pool rows and write pool_row_idx,id,<score cols>."""
    import pandas as pd
    md, src = None, None
    mdf = metadata_with_n_rows(c, n_pool, md_patterns)
    if mdf is not None:
        md, src = pd.read_parquet(mdf.abspath, columns=["pool_row_idx", "id"]), mdf.path
    else:   # no pyarrow, or no matching parquet: map from the pool .jsonl (row i == pool_row_idx i)
        for f in sorted(c.find(*jsonl_patterns), key=lambda f: -f.mtime):
            if any(x in f.path for x in ("/subsets", "/selections", "/work", "/eval")) or f.size > 4 * 1024 ** 3:
                continue
            recs = []
            with open(f.abspath, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    if line.strip():
                        o = json.loads(line)
                        recs.append((int(o.get("pool_row_idx", i)), str(o["id"])))
            if len(recs) == n_pool:
                md, src = pd.DataFrame(recs, columns=["pool_row_idx", "id"]), f.path
                break
    if md is None:
        c.missing(item, list(md_patterns) + list(jsonl_patterns),
                  f"needed a pool table with {n_pool} rows (metadata parquet with id/pool_row_idx, or pool .jsonl) to map score keys to ids;")
        return
    mdf = F(src, src, src, 0, 0.0)
    ids = set(md.id)
    table = md.copy()
    sources = [mdf.path]
    for col, pats in specs.items():
        hits = [f for f in c.find(*pats) if not any(x in f.path for x in exclude)]
        chosen = []
        for f in sorted(hits, key=lambda f: -f.mtime):
            try:
                obj = load_pickle_scores(f.abspath)
            except Exception as e:
                c.row(item, f.path, "", f.size, "SUMMARIZED", iso(f.mtime), f"could not unpickle: {e!r}")
                continue
            per = flat_scores(obj)
            kind = "flat"
            if per is None:
                per = max_over_queries(obj)
                kind = "max over queries"
            if per is None:
                continue
            # Keyed by pool_row_idx (the selectors' cache format) -> map per ROW, so repeated ids
            # keep their rows. Keyed by id strings -> map through id (copies share one score).
            keys = list(per)
            if isinstance(keys[0], str) and set(keys) <= ids:
                vals = md.id.map(per)
            else:
                try:
                    per_idx = {int(k): v for k, v in per.items()}
                except (TypeError, ValueError):
                    per_idx = {}
                vals = md.pool_row_idx.map(per_idx)
            covered = int(vals.notna().sum())
            if covered != n_pool:
                c.row(item, f.path, "", f.size, "SUMMARIZED", iso(f.mtime),
                      f"score file covers {covered} of the {n_pool} pool rows (file has {len(per)} keys); not used")
                continue
            chosen.append((f, vals.to_numpy(), kind))
        if not chosen:
            why = (f"{len(hits)} candidate file(s) matched but none covered all {n_pool} rows (see rows above);"
                   if hits else "")
            c.missing(item, list(pats), f"no score file for '{col}' for this pool. {why}".strip())
            continue
        if col == "rds":   # one column per eval task (file prefix before _cossim/_embedding)
            seen = set()
            for f, mapped, kind in chosen:
                task = re.sub(r"_(cossim|embedding).*$", "", Path(f.path).name)
                if task in seen:
                    continue
                seen.add(task)
                table[f"rds_max_{task}"] = mapped
                sources.append(f.path)
                c.row(item, f.path, "", f.size, "FOUND", iso(f.mtime), f"used for rds_max_{task} ({kind})")
            cols = [k for k in table.columns if k.startswith("rds_max_")]
            if cols:
                table["rds_max_all_tasks"] = table[cols].max(axis=1)
        else:
            f, mapped, kind = chosen[0]
            table[col] = mapped
            sources.append(f.path)
            others = "; other candidates not used: " + ", ".join(x[0].path for x in chosen[1:]) if len(chosen) > 1 else ""
            c.row(item, f.path, "", f.size, "FOUND", iso(f.mtime), f"used for column '{col}' ({kind}; newest match){others}")
    c.derived(item, name, lambda d: table.to_csv(d, index=False), sources,
              "ids + score columns only, no text")


# ---------------------------------------------------------------------- items

def item1(c: Collector):
    it = "1_round4_seed_batch"
    for req in ("stageb_seed_results.csv", "stageb_seed_summary.csv"):
        hits = c.find(f"{R4}/{req}", f"*/{req}", req)
        if hits:
            c.collect(it, hits)
        else:
            c.missing(it, [f"{R4}/{req}", f"*/{req}"])
    c.collect(it, c.find(f"{R4}/seedlog_*.log"), "worker log")
    # per-seed eval outputs + existence of every seed-batch cell (and the three asked about)
    cells = [f"{s}__b{b}__s{sd}" for s, b in [("quality", "0.1"), ("quality", "0.25"),
             ("perplexity-high", "0.1"), ("perplexity-high", "0.25"), ("full", "1.0")] for sd in (0, 1, 2)]
    exist = []
    for cell in cells:
        ckpt = c.find(f"{R4}/checkpoints/{cell}/adapter_config.json")
        ppl = c.find(f"{R4}/eval/metrics/heldout_ppl/{cell}.json")
        lme = c.find(f"{R4}/eval/metrics/lm_eval/{cell}/*results_*.json")
        c.collect(it, ppl + lme)
        row = dict(cell=cell, checkpoint=bool(ckpt), checkpoint_mtime=iso(ckpt[0].mtime) if ckpt else "",
                   heldout_ppl=bool(ppl), flores=any("/flores/" in f.path for f in lme),
                   belebele=any("/belebele/" in f.path for f in lme))
        if ppl:
            row.update(heldout_macro(ppl[0].abspath))
        exist.append(row)
    c.derived(it, "round4_seed_cells_existence.csv", write_rows(exist), [f"{R4}/checkpoints", f"{R4}/eval/metrics"],
              "one row per Round-4 seed-batch cell: checkpoint / eval presence and decisive held-out ppl macro")


def item2(c: Collector):
    it = "2_gate_ablation"
    files = c.find("audit/results/stagec/*gateon*", "audit/results/stagec/*gateoff*",
                   "audit/results/stagec/*noised*/*.parquet", "audit/results/stagec/*noised*/*.csv",
                   "audit/results/stagec/*noised_ablation_report.json")
    c.collect(it, files)
    rows = []
    for gate in ("gateon", "gateoff"):
        for sd in (0, 1, 2):
            cond = f"perplexity-low__absolute-{gate}__s{sd}"
            ppl = c.find(f"audit/results/stagec/*heldout_ppl/{cond}.json")
            if not ppl:
                c.missing(it, [f"audit/results/stagec/*heldout_ppl/{cond}.json"],
                          f"per-seed decisive ppl for {cond};")
                continue
            rows.append(dict(condition=cond, server_path=ppl[0].path, mtime=iso(ppl[0].mtime),
                             **heldout_macro(ppl[0].abspath)))
    if rows:
        c.derived(it, "gate_ablation_per_seed.csv", write_rows(rows), ["*heldout_ppl/perplexity-low__absolute-gate*.json"])


def item3(c: Collector):
    it = "3_reseed_ppl_high_skill_abs_s1"
    files = c.find(f"*{RESEED}*")
    files = [f for f in files if not f.path.endswith(".jsonl")]
    c.collect(it, files, "reseed cell output")
    for need, pats in {
        "heldout ppl": [f"{P2}/*heldout_ppl/{RESEED}.json"],
        "lm-eval belebele/flores/mmlu": [f"{P2}/*lm_eval/{RESEED}/*results_*.json"],
        "skill metrics (gsm8k/ifeval/mbpp)": [f"{P2}/*eval_skill/*{RESEED}*results_*.json", f"{P2}/*eval_skill/metrics/{RESEED}.json"],
    }.items():
        if not c.find(*pats):
            c.missing(it, pats, f"reseeded s1 {need};")
    c.derived(it, "reseed_s1_files_and_dates.csv",
              write_rows([dict(server_path=f.path, size=f.size, mtime=iso(f.mtime)) for f in files]),
              [f"*{RESEED}*"], "every server file whose path contains the cell name, with its mtime")
    lme = [f for f in files if re.search(r"results_.*\.json$", f.path)]
    if lme:
        c.derived(it, "reseed_s1_lm_eval_index.csv", write_rows(lm_eval_index(lme)), [f.path for f in lme][:3] + ["..."])
    # the server's Stage C tables (the summary counted 2,419 rows in results.parquet)
    tabs = c.find(f"{P2}/results.parquet", f"{P2}/matrix/eval/results.parquet",
                  f"{P2}/matrix/eval_skill/skill_cells_results.parquet", f"{P1}/eval/results.parquet",
                  f"{P2}/*.parquet")
    c.collect("3b_server_stagec_parquets", tabs, "server copy of a Stage C results table")


def item4(c: Collector):
    it = "4_ppl_low_none_b10_per_seed"
    pats = ["audit/results/stagec/*perplexity-low__none__s[0-9]*", "audit/results/stagec/*perplexity-low__none__b10__s[0-9]*"]
    files = [f for f in c.find(*pats) if f.path.endswith((".json", ".log", ".csv")) and "/checkpoints/" not in f.path]
    c.collect(it, files)
    rows = []
    for sd in (0, 1, 2):
        p = [f"audit/results/stagec/*heldout_ppl/perplexity-low__none__s{sd}.json",
             f"audit/results/stagec/*heldout_ppl/perplexity-low__none__b10__s{sd}.json"]
        hits = c.find(*p)
        ck = c.find(f"audit/results/stagec/*checkpoints/perplexity-low__none__s{sd}/adapter_config.json",
                    f"audit/results/stagec/*checkpoints/perplexity-low__none__b10__s{sd}/adapter_config.json")
        if not hits:
            c.missing(it, p, f"seed {sd} decisive held-out ppl (trained checkpoint present: {bool(ck)}; "
                             "Phase-1 CONDITIONS marks perplexity-low__none multiseed=False);")
        for h in hits:
            rows.append(dict(seed=sd, server_path=h.path, mtime=iso(h.mtime), checkpoint=bool(ck),
                             **heldout_macro(h.abspath)))
    if rows:
        c.derived(it, "ppl_low_none_b10_decisive_per_seed.csv", write_rows(rows), pats)


def item5(c: Collector):
    it = "5a_llama_training_log"
    files = c.find("audit/results/crossmodel/llama*/*train_log*", "audit/results/crossmodel/llama*/train_logs/*",
                   "audit/results/crossmodel/llama*/checkpoints/*/adapter_config.json",
                   "audit/results/crossmodel/llama*/checkpoints/*/trainer_state.json",
                   "audit/results/crossmodel/*llama*train*.log", "audit/results/crossmodel/*train_log*.json")
    if files:
        c.collect(it, files)
    else:
        c.missing(it, ["audit/results/crossmodel/llama*/train_logs/*", "audit/results/crossmodel/llama*/*train_log*"])
    it = "5b_humaneval_lm_eval"
    he = c.find("audit/results/*humaneval*results_*.json")
    logs = c.find("audit/results/stagec/partb/eval_code/logs/*.log", "audit/results/stagec/phase2/movability/logs/*.log")
    if he:
        c.collect(it, he)
        c.collect(it, logs, "lm-eval run log", force_summary=sum(f.size for f in logs) > 20 * 1024 * 1024)
        c.derived(it, "humaneval_lm_eval_index.csv", write_rows(lm_eval_index(he)), ["audit/results/*humaneval*results_*.json"],
                  "n_shot / num_fewshot per run")
    else:
        c.missing(it, ["audit/results/*humaneval*results_*.json"])


def item6(c: Collector):
    it = "6_base_humaneval_gemma"
    he = [f for f in c.find("audit/results/*humaneval*results_*.json")
          if re.search(r"(^|/)base(/|__|\.)", f.path) or "/base/" in f.path]
    mov = c.find("audit/results/stagec/phase2/movability/*.json", "audit/results/stagec/phase2/movability/*.csv",
                 "audit/results/stagec/phase2/movability/*.parquet", "audit/results/stagec/partb/*movability*")
    if he or mov:
        c.collect(it, he + mov)
        if he:
            c.derived(it, "base_humaneval_index.csv", write_rows(lm_eval_index(he)), [f.path for f in he])
    if not he:
        c.missing(it, ["audit/results/*base*humaneval*results_*.json"], "raw base-model HumanEval run;")


def item7(c: Collector):
    it = "7_selection_ids_37090"
    for sel in ("perplexity-low", "perplexity-high", "quality"):
        for bp in ("10", "02"):
            pats = [f"audit/results/stagec/*{sel}__none__b{bp}__s[0-9].jsonl"]
            if bp == "10" and sel == "perplexity-low":
                pats.append(f"{P1}/subsets/perplexity-low__none__s[0-9].jsonl")
            sels = [f"audit/results/stagec/*selections*/{sel}__b0.{'1' if bp == '10' else '02'}*.json"]
            hits = c.find(*pats)
            for f in hits:
                ids = [str(json.loads(l)["id"]) for l in open(f.abspath, encoding="utf-8") if l.strip()]
                name = Path(f.path).name.replace(".jsonl", ".ids.json")
                c.derived(it, f"selection_ids/{name}",
                          lambda d, ids=ids, f=f: d.write_text(json.dumps({"source": f.path, "mtime": iso(f.mtime),
                                                                           "n": len(ids), "n_unique": len(set(ids)),
                                                                           "ids": ids}), encoding="utf-8"),
                          [f.path], "ids only")
            sj = c.find(*sels)
            c.collect(it, sj, "Stage-A selection JSON (ids)")
            if not hits and not sj:
                c.missing(it, pats + sels, f"{sel}@{int(bp)}% plain top-k selection; regenerable from item 7b scores;")
    scores_table(c, "7b_scores_37090", 37090,
                 (f"{P1}/pools/*metadata*.parquet", "audit/results/stagec/*metadata*.parquet"),
                 {"ppl_nll": (f"{P1}/stage_a_work/ppl_work/nlls.pkl", "audit/results/stagec/*ppl_work/nlls.pkl"),
                  "judge_score": ("audit/results/stagec/*quality_work/quality_scores.pkl",)},
                 "scores_N37090.csv", jsonl_patterns=(f"{P1}/pools/stagec_pool.jsonl",),
                 exclude=("noised",))   # the gate-ablation pool has the same size but corrupted rows


def item8(c: Collector):
    scores_table(c, "8_scores_10842", 10842,
                 ("audit/*metadata*.parquet",),
                 {"judge_score": ("audit/*quality_scores.pkl",),
                  "ppl_nll": ("audit/*nlls.pkl",),
                  "ifd_score": ("audit/*ifd_scores.pkl",),
                  "rds": ("audit/*rds_work/*_cossim.pkl", "audit/*rds_work/*_embedding.pkl")},
                 "scores_N10842.csv",
                 exclude=("/stagec/", "/crossmodel/", "/stageb/gemma-3-4b-pt/round4/", "/results/dev/", "noised"),
                 jsonl_patterns=("audit/*pool*.jsonl",))


def item9(c: Collector):
    """A4b: per-example scores for the 24,477 Round-4 language pool (ids + score columns)."""
    scores_table(c, "9_scores_24477", 24477,
                 (f"{R4}/pools/*metadata*.parquet",),
                 {"judge_score": ("audit/*quality_scores.pkl",),
                  "ppl_nll": ("audit/*nlls.pkl",),
                  "ifd_score": ("audit/*ifd_scores.pkl",)},
                 "scores_N24477.csv",
                 exclude=("/stagec/", "/crossmodel/", "/results/dev/", "noised"),
                 jsonl_patterns=(f"{R4}/pools/concentrated_pool.jsonl",))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="audit/results/acl2027/A2")
    ap.add_argument("--extra_roots", nargs="*", default=[])
    ap.add_argument("--items", nargs="*", default=["1", "2", "3", "4", "5", "6", "7", "8"])
    ap.add_argument("--log_cap_mb", type=float, default=50,
                    help="copy .log/.txt/.out files up to this size; larger ones get a summary "
                         "(head/tail + n-shot / STAGEB_METRICS / hyper-parameter lines)")
    a = ap.parse_args()
    root = Path.cwd().resolve()
    if not (root / "audit" / "__init__.py").exists():
        raise SystemExit("run from the repo root (the directory that contains audit/)")
    out = (root / a.out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)            # output dir only; re-runs start clean
    out.mkdir(parents=True)
    c = Collector(root, out, log_cap=int(a.log_cap_mb * 1024 * 1024))
    c.build_index(a.extra_roots)
    funcs = {"1": item1, "2": item2, "3": item3, "4": item4, "5": item5, "6": item6, "7": item7, "8": item8, "9": item9}
    for k in a.items:
        try:
            funcs[k](c)
        except Exception as e:      # one failing item must not lose the others
            c.row(f"{k}_ERROR", "", "", 0, "MISSING", "", f"collector error: {e!r}")
            print(f"[item {k}] ERROR {e!r}")
    p = c.write_manifest()
    files_out = [f for f in out.rglob("*") if f.is_file()]
    total = sum(f.stat().st_size for f in files_out)
    by_item: dict = {}
    for r in c.rows:
        if r["status"] in ("FOUND", "SUMMARIZED") and r["committed_path"] and "already collected" not in r["note"]:
            q = root / r["committed_path"]
            if q.is_file():
                by_item[r["item"]] = by_item.get(r["item"], 0) + q.stat().st_size
    print("[size] by item: " + ", ".join(f"{k}={v/1e6:.1f}MB" for k, v in sorted(by_item.items(), key=lambda x: -x[1])))
    print("[size] largest files in A2:")
    for f in sorted(files_out, key=lambda f: -f.stat().st_size)[:12]:
        print(f"    {f.stat().st_size/1e6:7.1f} MB  {f.relative_to(out).as_posix()}")
    counts = {s: sum(r["status"] == s for r in c.rows) for s in ("FOUND", "SUMMARIZED", "MISSING")}
    print(f"[done] manifest -> {p.relative_to(root)}  rows={len(c.rows)} {counts}  A2 size={total/1e6:.1f} MB")
    for r in c.rows:
        if r["status"] == "MISSING":
            print(f"  MISSING {r['item']}: {r['note']}  [{r['server_path'][:160]}]")


if __name__ == "__main__":
    main()
