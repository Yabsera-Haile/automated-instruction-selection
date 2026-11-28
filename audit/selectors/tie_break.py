"""Tie-breaking for score-ranked selectors (the quality judge's 1-5 ratings tie massively).

tie_break = "pool_order" (default): equal scores keep pool row order. This is what every
    released selection used (a stable sort over pool_row_idx), so it reproduces them exactly.
tie_break = "random": equal scores are ordered by a seeded random permutation of the pool,
    so a row's position in the pool file (e.g. MURI-IT appended at the end) cannot decide ties.

Both functions are deterministic given (tie_break, seed).
"""
from __future__ import annotations

import random
from typing import Hashable, Iterable, Sequence

TIE_BREAKS = ("pool_order", "random")


def _check(tie_break: str) -> None:
    if tie_break not in TIE_BREAKS:
        raise ValueError(f"tie_break must be one of {TIE_BREAKS}, got {tie_break!r}")


def tie_order(keys: Sequence[Hashable], tie_break: str = "pool_order", seed: int = 0) -> list:
    """The order in which equal-score items are kept. `keys` must be in pool order."""
    _check(tie_break)
    keys = list(keys)
    if tie_break == "random":
        random.Random(seed).shuffle(keys)
    return keys


def rank_by_score(scores: dict, *, higher_is_better: bool = True, tie_break: str = "pool_order",
                  seed: int = 0, pool_keys: Iterable[Hashable] | None = None) -> list:
    """Keys of `scores` ranked best-first; ties broken per `tie_break`.

    `pool_keys` gives pool order explicitly (default: the dict's own insertion order, which is
    pool order for the selectors' score caches)."""
    base = list(pool_keys) if pool_keys is not None else list(scores.keys())
    order = tie_order(base, tie_break, seed)
    sign = -1.0 if higher_is_better else 1.0
    return sorted(order, key=lambda k: sign * scores[k])      # stable: ties keep `order`


def reorder_rows(rows: Sequence[dict], tie_break: str = "pool_order", seed: int = 0) -> list:
    """Rows in tie order, for wrappers that rank with a stable sort over the row list
    (e.g. stagec.rarity_aware.rarity_aware_select). pool_order returns the list unchanged."""
    return tie_order(rows, tie_break, seed)
