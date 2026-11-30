"""Tier relabelling for any pool (metadata with `source`, `language`, `resource_bucket`, and a
GlotLID confidence column).

Flags (computed only for Tulu-3 rows, i.e. source != "muri", in original tiers 0-2):
  flag_math_or_code_source     source is a math or code dataset (MATH_CODE_SOURCES)
  flag_glotlid_conf_below_0p7  GlotLID confidence < 0.7
  flag_code_und_or_zxx         GlotLID code is `und` (undetermined) or `zxx` (no linguistic content)
  flagged_any                  any of the three

Tier labelings (each a column `tier_<name>`, values "0".."5" or "unidentified"):
  original                  the released tiers (codes missing from the Joshi table default to 0)
  macro_only                dialect codes -> macrolanguage tier (configs/macrolanguage_map.json)
  flagged_to_unidentified   HEADLINE. Every flagged row -> "unidentified" (256 in the 10,842 pool);
                            unflagged rows get the macro_only tier
  macro_rescues_flagged     macro_only first; flagged rows that the macro map moves OUT of tiers 0-2
                            keep that tier (225 "unidentified" in the 10,842 pool)
Tiers 0-2 are identical under the last two; they differ only in what happens to the 31 flagged
dialect rows (unidentified vs tier 5 / tier 3).

GlotLID: GlotLID v3 (cis-lmu/glotlid model_v3.bin, sha256 a818b6bd..., = model.bin at revision
85cd6716, the June-2026 snapshot) reproduces the stored 10,842 metadata exactly (labels and
confidences, 10,842/10,842); `glotlid_june()` loads it and checks the hash. Pin:
audit/configs/glotlid_pin.json.

A5c adds lang2tax tiers (`relabel_lang2tax`): the Joshi class from the authors' own lang2tax.txt via
audit/configs/iso_to_joshi_crosswalk.csv (see audit/labels/lang2tax.py), with groups "unlisted"
(no lang2tax entry; NOT tier 0) and "unidentified".
"""
from __future__ import annotations

import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JOSHI = os.path.join(ROOT, "audit/configs/joshi_resource.json")
MACRO = os.path.join(ROOT, "audit/configs/macrolanguage_map.json")
PIN = json.load(open(os.path.join(ROOT, "audit/configs/glotlid_pin.json"), encoding="utf-8"))
GLOTLID_JUNE = PIN["revision"]
CONF_THRESHOLD = 0.7
HEADLINE = "flagged_to_unidentified"
LABELINGS = ["original", "macro_only", "flagged_to_unidentified", "macro_rescues_flagged"]
MATH_CODE_SOURCES = {
    "ai2-adapt-dev/personahub_math_v5_regen_149960", "ai2-adapt-dev/numinamath_tir_math_decontaminated",
    "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k", "allenai/tulu-3-sft-personas-math-grade",
    "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k",
    "ai2-adapt-dev/evol_codealpaca_heval_decontaminated", "ai2-adapt-dev/personahub_code_v2_34999"}
FLAGS = ["flag_math_or_code_source", "flag_glotlid_conf_below_0p7", "flag_code_und_or_zxx"]


def glotlid_june(full_hash: bool = False):
    """fastText model of the pinned GlotLID (v3) used to build the pools' metadata.
    Checks the file's sha256 against glotlid_pin.json: by the HF-cache blob name (an LFS sha256),
    or by hashing the file when `full_hash` (or when the path is not a cache blob)."""
    import fasttext
    path = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--cis-lmu--glotlid/snapshots/{GLOTLID_JUNE}/model.bin"))
    if not path:
        from huggingface_hub import hf_hub_download
        path = [hf_hub_download(PIN["repo"], PIN["file"], revision=GLOTLID_JUNE)]
    real = os.path.realpath(path[0])
    if full_hash or os.path.basename(real) != PIN["sha256"]:
        from audit.labels.lang2tax import sha256
        h = sha256(real)
        assert h == PIN["sha256"], f"GlotLID file {real} sha256 {h} != pinned {PIN['sha256']} ({PIN['version_name']})"
    return fasttext.load_model(path[0])


def glotlid_v4():
    """GlotLID v4 (sensitivity only; it does NOT reproduce the stored metadata)."""
    import fasttext
    from huggingface_hub import hf_hub_download
    v4 = PIN["not_this"]
    return fasttext.load_model(hf_hub_download(PIN["repo"], v4["file"], revision=v4["revision"]))


def glotlid_predict(model, text: str) -> tuple[str, float]:
    """(iso639-3, prob), same text normalization as audit.metadata.langid.LanguageIdentifier."""
    text = " ".join((text or "").split())
    if not text:
        return "und", 0.0
    prob, label = model.f.predict(text, 1, 0.0, "strict")[0]
    return label.replace("__label__", "").partition("_")[0], round(float(prob), 4)


def relabel(md: pd.DataFrame, conf_col: str = "language_prob") -> pd.DataFrame:
    """Return a copy of `md` with the flag columns and one `tier_<labeling>` column per labeling."""
    classes = json.load(open(JOSHI, encoding="utf-8"))["classes"]
    mp = json.load(open(MACRO, encoding="utf-8"))
    mm, notlang = mp["map"], set(mp["not_a_language"])
    d = md.copy()
    d["in_joshi_table"] = d.language.isin(classes)
    d["macro_code"] = d.language.map(lambda c: mm[c]["to"] if c in mm else None)
    d["tier_original"] = d.resource_bucket.astype(int).astype(str)
    d["tier_macro_only"] = [str(classes[m]) if m else o for m, o in zip(d.macro_code, d.tier_original)]
    tulu_low = (d.source != "muri") & d.tier_original.isin(["0", "1", "2"])
    d["flag_math_or_code_source"] = tulu_low & d.source.isin(MATH_CODE_SOURCES)
    d["flag_glotlid_conf_below_0p7"] = tulu_low & (d[conf_col] < CONF_THRESHOLD)
    d["flag_code_und_or_zxx"] = tulu_low & d.language.isin(notlang)
    d["flagged_any"] = d[FLAGS].any(axis=1)
    d["tier_flagged_to_unidentified"] = d.tier_macro_only.where(~d.flagged_any, "unidentified")
    d["tier_macro_rescues_flagged"] = d.tier_macro_only.where(
        ~(d.flagged_any & d.tier_macro_only.isin(["0", "1", "2"])), "unidentified")
    return d


L2T_HEADLINE = "lang2tax_flagged_to_unidentified"
L2T_LOW = ["0", "1", "2", "unlisted"]


def relabel_lang2tax(d: pd.DataFrame, conf_col: str = "language_prob", crosswalk: dict | None = None,
                     language_col: str = "language") -> pd.DataFrame:
    """Add lang2tax tiers to a `relabel()` output (or any frame with source/language/conf).

      tier_lang2tax                      crosswalk class of the language code ("0".."5", "unlisted",
                                         "unidentified" for und/zxx); no flags
      l2t_flag_* / l2t_flagged_any       A5b's three flags, scoped to Tulu-3 rows whose lang2tax tier
                                         is 0-2 or unlisted (unlisted replaces the builder's default 0)
      tier_lang2tax_flagged_to_unidentified   A5c HEADLINE: flagged rows -> "unidentified"
    """
    from audit.labels.lang2tax import load_crosswalk
    xw = crosswalk or load_crosswalk()
    notlang = set(json.load(open(MACRO, encoding="utf-8"))["not_a_language"])
    d = d.copy()
    lang = d[language_col]
    missing = sorted(set(lang) - set(xw))
    assert not missing, f"codes missing from the crosswalk (rebuild it: python -m audit.labels.lang2tax): {missing}"
    d["tier_lang2tax"] = lang.map(xw)
    scope = (d.source != "muri") & d.tier_lang2tax.isin(L2T_LOW)
    d["l2t_flag_math_or_code_source"] = scope & d.source.isin(MATH_CODE_SOURCES)
    d["l2t_flag_glotlid_conf_below_0p7"] = scope & (d[conf_col] < CONF_THRESHOLD)
    d["l2t_flag_code_und_or_zxx"] = (d.source != "muri") & lang.isin(notlang)
    d["l2t_flagged_any"] = d[["l2t_flag_math_or_code_source", "l2t_flag_glotlid_conf_below_0p7",
                              "l2t_flag_code_und_or_zxx"]].any(axis=1)
    d[f"tier_{L2T_HEADLINE}"] = d.tier_lang2tax.where(~d.l2t_flagged_any, "unidentified")
    return d


# --------------------------------------------------------------------------- W5 headline
MURI_CFG = os.path.join(ROOT, "audit/configs/muri_row_configs.csv")
L2T_MURI = "lang2tax_muri_config_flagged"
HEADLINE_CURRENT = L2T_MURI          # the paper's headline labelling (W5); L2T_HEADLINE is the A5c sensitivity variant


def load_muri_configs(path: str = MURI_CFG) -> dict:
    """MURI-IT row id -> MURI-IT config (audit.labels.muri_configs)."""
    x = pd.read_csv(path, dtype=str, keep_default_na=False)
    return dict(zip(x.id, x.muri_config))


def relabel_muri_config(d: pd.DataFrame, configs: dict | None = None, crosswalk: dict | None = None) -> pd.DataFrame:
    """Add `tier_lang2tax_muri_config_flagged` to a relabel_lang2tax() output.
      MURI-IT rows   lang2tax class of their MURI-IT config language (crosswalk incl. macrolanguage rules)
      Tulu 3 rows    unchanged: GlotLID v3 label + the flagged_to_unidentified rule
    A MURI-IT row without a known config is an error (the table must cover every pool)."""
    from audit.labels.lang2tax import load_crosswalk
    cfg = configs if configs is not None else load_muri_configs()
    xw = crosswalk or load_crosswalk()
    d = d.copy()
    muri = (d.source == "muri").to_numpy()
    d["muri_config"] = [cfg.get(str(i), "") if m else "" for i, m in zip(d.id, muri)]
    missing = sorted({str(i) for i, m, c in zip(d.id, muri, d.muri_config) if m and not c})
    assert not missing, f"{len(missing)} MURI-IT rows have no config (rebuild audit/configs/muri_row_configs.csv): {missing[:3]}"
    unknown = sorted(set(d.muri_config[muri]) - set(xw))
    assert not unknown, f"MURI-IT configs missing from the crosswalk: {unknown}"
    d[f"tier_{L2T_MURI}"] = [xw[c] if m else t for m, c, t in zip(muri, d.muri_config, d[f"tier_{L2T_HEADLINE}"])]
    return d


def label_all(md: pd.DataFrame, conf_col: str = "language_prob", configs: dict | None = None) -> pd.DataFrame:
    """relabel -> relabel_lang2tax -> relabel_muri_config; resource_bucket = HEADLINE_CURRENT,
    the builder tier kept as resource_bucket_builder."""
    d = relabel_muri_config(relabel_lang2tax(relabel(md, conf_col=conf_col), conf_col=conf_col), configs)
    d["resource_bucket_builder"] = md.resource_bucket.to_numpy()
    d["resource_bucket"] = d[f"tier_{HEADLINE_CURRENT}"]
    return d
