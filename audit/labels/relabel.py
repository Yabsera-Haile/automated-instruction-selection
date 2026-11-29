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

GlotLID: the June 2026 snapshot (cis-lmu/glotlid @ 85cd6716) reproduces the stored 10,842
metadata exactly (labels and confidences, 10,842/10,842); `glotlid_june()` loads it.
"""
from __future__ import annotations

import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JOSHI = os.path.join(ROOT, "audit/configs/joshi_resource.json")
MACRO = os.path.join(ROOT, "audit/configs/macrolanguage_map.json")
GLOTLID_JUNE = "85cd6716494360367b75f642b5bc78667605d0b4"
CONF_THRESHOLD = 0.7
HEADLINE = "flagged_to_unidentified"
LABELINGS = ["original", "macro_only", "flagged_to_unidentified", "macro_rescues_flagged"]
MATH_CODE_SOURCES = {
    "ai2-adapt-dev/personahub_math_v5_regen_149960", "ai2-adapt-dev/numinamath_tir_math_decontaminated",
    "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k", "allenai/tulu-3-sft-personas-math-grade",
    "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k",
    "ai2-adapt-dev/evol_codealpaca_heval_decontaminated", "ai2-adapt-dev/personahub_code_v2_34999"}
FLAGS = ["flag_math_or_code_source", "flag_glotlid_conf_below_0p7", "flag_code_und_or_zxx"]


def glotlid_june():
    """fastText model of the GlotLID snapshot used to build the pools' metadata."""
    import fasttext
    path = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--cis-lmu--glotlid/snapshots/{GLOTLID_JUNE}/model.bin"))
    if not path:
        from huggingface_hub import hf_hub_download
        path = [hf_hub_download("cis-lmu/glotlid", "model.bin", revision=GLOTLID_JUNE)]
    return fasttext.load_model(path[0])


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
