"""A5c labels for NEW pools (B1 single-source pools, C1 100k pool).

  * Language ID with the PINNED GlotLID v3 (relabel.glotlid_june, sha256-checked). Note that
    audit.metadata.langid.LanguageIdentifier downloads the latest model.bin, which is v4 since
    2026-11-05 and does not reproduce the stored labels; new pools must not use it.
  * Resource tier = the A5c headline labeling (lang2tax_flagged_to_unidentified), via
    relabel.relabel_lang2tax. Codes not yet in the reviewed crosswalk are crosswalked on the fly
    with lang2tax.crosswalk (exact name / macrolanguage / manual / unlisted) and reported, so they
    can be reviewed and added to audit/configs/iso_to_joshi_crosswalk.csv.
"""
from __future__ import annotations

import pandas as pd

from audit.labels.relabel import HEADLINE_CURRENT, glotlid_predict, load_muri_configs, relabel_lang2tax, relabel_muri_config


class PinnedGlotLID:
    """GlotLID v3 with the .predict(text) -> (iso, prob) interface the pool builders expect."""

    def __init__(self, model=None):
        self._model = model

    @property
    def model(self):
        if self._model is None:
            from audit.labels.relabel import glotlid_june
            self._model = glotlid_june()
        return self._model

    def predict(self, text: str) -> tuple[str, float]:
        return glotlid_predict(self.model, text)


def extended_crosswalk(codes) -> tuple[dict, pd.DataFrame]:
    """Reviewed crosswalk plus on-the-fly entries for codes it lacks. Returns (code -> tier, new rows)."""
    from audit.labels.lang2tax import crosswalk, load_crosswalk
    xw = load_crosswalk()
    missing = sorted(set(codes) - set(xw))
    if not missing:
        return xw, pd.DataFrame()
    new = crosswalk(missing)
    xw = dict(xw, **dict(zip(new.iso639_3, new.lang2tax_class)))
    return xw, new


def label_frame(md: pd.DataFrame, conf_col: str = "glotlid_conf") -> tuple[pd.DataFrame, pd.DataFrame]:
    """`md` needs id, source, language (GlotLID v3 code), `conf_col`; MURI-IT rows need their MURI-IT
    config, either in a `muri_config` column or in audit/configs/muri_row_configs.csv. Adds the A5c and
    W5 columns and sets resource_bucket to the headline tier (lang2tax_muri_config_flagged).
    Returns (labelled frame, crosswalk rows added on the fly)."""
    cfg = load_muri_configs()
    if "muri_config" in md:
        cfg.update({str(i): c for i, c in zip(md.id, md.muri_config) if isinstance(c, str) and c})
    codes = set(md.language) | {cfg[str(i)] for i, s in zip(md.id, md.source) if s == "muri" and str(i) in cfg}
    xw, new = extended_crosswalk(codes)
    d = relabel_muri_config(relabel_lang2tax(md, conf_col=conf_col, crosswalk=xw), cfg, xw)
    d["resource_bucket"] = d[f"tier_{HEADLINE_CURRENT}"]
    return d, new
