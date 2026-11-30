"""Joshi et al. (2020) resource classes from the authors' own file, lang2tax.txt, mapped to ISO 639-3.

lang2tax.txt (https://microsoft.github.io/linguisticdiversity/assets/lang2tax.txt) is keyed by
lowercase language NAME ("name,class"), not by code. The crosswalk code -> lang2tax name uses the
SIL ISO 639-3 code tables (reference names, name index, macrolanguage table), all vendored in
audit/configs/reference/ with their sha256 in README.md there.

Match order for one ISO 639-3 code (column `match_method`):
  not_a_language   und / zxx (configs/macrolanguage_map.json "not_a_language") -> "unidentified"
  manual           an entry in configs/lang2tax_manual.json (reviewed by hand; note says why)
  exact_name       an ISO name of the code (reference name first, then name-index print and
                   inverted names; parentheticals such as "(macrolanguage)" stripped; case and
                   diacritics folded) equals a lang2tax name
  macrolanguage    no exact name, but the code is an individual language of an ISO macrolanguage
                   whose name matches exactly (e.g. plt -> mlg "malagasy")
  unlisted         none of the above: the code has no lang2tax entry. It is its own group
                   "unlisted", NOT tier 0.
When one code's names hit several lang2tax entries with different classes, the HIGHEST class wins
and `conflict` records the others (e.g. sin: "sinhalese" 1 kept, "sinhala" 0). The same rule applies
to a name lang2tax lists twice. Rationale: the file is sorted by class and the low-class lines are
alias spellings under which little data was indexed.

    python -m audit.labels.lang2tax            # rebuilds audit/configs/iso_to_joshi_crosswalk.csv
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import unicodedata

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = os.path.join(ROOT, "audit/configs/reference")
LANG2TAX = os.path.join(REF, "lang2tax.txt")
ISO_TAB = os.path.join(REF, "iso-639-3.tab")
ISO_NAMES = os.path.join(REF, "iso-639-3_Name_Index.tab")
ISO_MACRO = os.path.join(REF, "iso-639-3-macrolanguages.tab")
ISO_RETIRED = os.path.join(REF, "iso-639-3_Retirements.tab")
MANUAL = os.path.join(ROOT, "audit/configs/lang2tax_manual.json")
MACRO_CFG = os.path.join(ROOT, "audit/configs/macrolanguage_map.json")
JOSHI_BUILDER = os.path.join(ROOT, "audit/configs/joshi_resource.json")
CROSSWALK = os.path.join(ROOT, "audit/configs/iso_to_joshi_crosswalk.csv")
URLS = {
    "lang2tax.txt": "https://microsoft.github.io/linguisticdiversity/assets/lang2tax.txt",
    "iso-639-3.tab": "https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3.tab",
    "iso-639-3_Name_Index.tab": "https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3_Name_Index.tab",
    "iso-639-3-macrolanguages.tab": "https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3-macrolanguages.tab",
    "iso-639-3_Retirements.tab": "https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3_Retirements.tab",
}
UNLISTED, UNIDENTIFIED = "unlisted", "unidentified"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm(name: str, drop_paren: bool = False) -> str:
    """lowercase, diacritics folded, whitespace collapsed; ISO names also lose parentheticals
    ("Swahili (macrolanguage)" -> "swahili"). lang2tax parentheticals are kept: they carry meaning
    ("kurdish (kurmanji)" vs "kurdish (sorani)")."""
    s = name.split("(")[0] if drop_paren else name
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return " ".join(s.lower().split())


def load_lang2tax(path: str = LANG2TAX) -> tuple[dict, dict]:
    """(name -> class, name -> sorted classes for names listed more than once with different classes).
    A repeated name keeps its HIGHEST class (the file is sorted by class; low-class repeats are
    alias lines, e.g. "guaraní" 0 / "guarani" 1)."""
    allv: dict[str, set] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            name, _, cls = line.strip().rpartition(",")
            if name:
                allv.setdefault(norm(name), set()).add(int(cls))
    return {k: max(v) for k, v in allv.items()}, {k: sorted(v) for k, v in allv.items() if len(v) > 1}


def load_iso() -> tuple[pd.DataFrame, dict, dict]:
    """(code table, code -> ordered list of (kind, normalized name), individual -> macrolanguage)."""
    tab = pd.read_csv(ISO_TAB, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    idx = pd.read_csv(ISO_NAMES, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    mac = pd.read_csv(ISO_MACRO, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    names: dict[str, list] = {c: [("ref_name", norm(n, True))] for c, n in zip(tab.Id, tab.Ref_Name)}
    for c, p, inv in zip(idx.Id, idx.Print_Name, idx.Inverted_Name):
        names.setdefault(c, [])
        for kind, n in (("print_name", norm(p, True)), ("inverted_name", norm(inv, True))):
            if (kind, n) not in names[c] and n not in [x for _, x in names[c]]:
                names[c].append((kind, n))
    macro = {i: m for m, i, st in zip(mac.M_Id, mac.I_Id, mac.I_Status) if st == "A"}
    return tab.set_index("Id"), names, macro


def _exact(code, names, l2t):
    hits = [(kind, n, l2t[n]) for kind, n in names.get(code, []) if n in l2t]
    return hits


def crosswalk(codes, manual: dict | None = None) -> pd.DataFrame:
    """One row per ISO 639-3 code: lang2tax name/class, how the match was made, builder tier."""
    l2t, dups = load_lang2tax()
    tab, names, macro = load_iso()
    manual = json.load(open(MANUAL, encoding="utf-8"))["map"] if manual is None else manual
    notlang = set(json.load(open(MACRO_CFG, encoding="utf-8"))["not_a_language"])
    builder = json.load(open(JOSHI_BUILDER, encoding="utf-8"))
    ret = pd.read_csv(ISO_RETIRED, sep="	", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    retired = {c: f"{e} {rem or ('-> ' + to)}".strip() for c, e, rem, to in zip(ret.Id, ret.Effective, ret.Ret_Remedy, ret.Change_To)}
    rows = []
    for c in sorted(set(codes)):
        r = dict(iso639_3=c, iso_ref_name=tab.Ref_Name.get(c, ""), iso_scope=tab.Scope.get(c, ""),
                 iso_macrolanguage=macro.get(c, ""), lang2tax_name="", lang2tax_class="", match_method="",
                 matched_via="", conflict="", note="")
        if c in notlang:
            r.update(lang2tax_class=UNIDENTIFIED, match_method="not_a_language",
                     note="ISO special code (no linguistic content / undetermined)")
        elif c in manual:
            m = manual[c]
            nm = norm(m["lang2tax_name"]) if m.get("lang2tax_name") else ""
            r.update(match_method="manual", note=m["note"], lang2tax_name=nm,
                     lang2tax_class=l2t[nm] if nm else UNLISTED, matched_via="manual")
        else:
            hits = _exact(c, names, l2t)
            via = c
            method = "exact_name"
            if not hits and c in macro:
                hits, via, method = _exact(macro[c], names, l2t), macro[c], "macrolanguage"
            if hits:
                kind, n, cls = max(hits, key=lambda h: h[2])          # highest class among the code's names
                others = sorted({(h[1], h[2]) for h in hits if h[2] != cls})
                r.update(lang2tax_name=n, lang2tax_class=cls, match_method=method,
                         matched_via=f"{via}:{kind}",
                         conflict="; ".join(f"{a}={b}" for a, b in others))
            else:
                r.update(lang2tax_class=UNLISTED, match_method=UNLISTED)
        if r["lang2tax_name"] in dups:
            r["conflict"] = "; ".join(x for x in [r["conflict"], f"lang2tax lists '{r['lang2tax_name']}' "
                                       f"with classes {dups[r['lang2tax_name']]} (highest kept)"] if x)
        if c in retired:
            r["note"] = (r["note"] + "; " if r["note"] else "") + f"ISO code retired: {retired[c]}"
        r["builder_listed"] = c in builder["classes"]
        r["builder_tier"] = builder["classes"].get(c, builder["default"])
        rows.append(r)
    out = pd.DataFrame(rows)
    out["lang2tax_class"] = out.lang2tax_class.astype(str)
    return out


def pool_codes() -> list[str]:
    from audit.labels.report_a5b import POOLS
    s = set()
    for spec in POOLS.values():
        s |= set(pd.read_parquet(os.path.join(ROOT, spec["md"]), columns=["language"]).language)
    cfg = os.path.join(ROOT, "audit/configs/muri_row_configs.csv")       # MURI-IT config languages (W5)
    if os.path.exists(cfg):
        s |= set(pd.read_csv(cfg, dtype=str, keep_default_na=False).muri_config)
    return sorted(s)


def load_crosswalk(path: str = CROSSWALK) -> dict:
    """code -> tier string ("0".."5", "unlisted", "unidentified")."""
    x = pd.read_csv(path, dtype=str, keep_default_na=False)
    return dict(zip(x.iso639_3, x.lang2tax_class))


def main() -> None:
    builder_codes = json.load(open(JOSHI_BUILDER, encoding="utf-8"))["classes"]
    codes = pool_codes()
    x = crosswalk(set(codes) | set(builder_codes))
    x.insert(1, "in_pools", x.iso639_3.isin(codes))
    x.to_csv(CROSSWALK, index=False)
    print(x.match_method.value_counts().to_string())
    print("written", CROSSWALK)


if __name__ == "__main__":
    main()
