"""Budget-allocation rules for the rarity-aware wrapper (B2), beside proportional and absolute.

Every rule maps group sizes {g: n_g} and a budget k to integer quotas {g: q_g} with
    0 <= q_g <= cap_g (cap_g = n_g by default: selection is without replacement), and
    sum(q) == min(k, sum(caps)).
Fractional quotas are made integer by largest remainder; ties are broken by str(group) so the
result is deterministic.

  proportional  q_g ∝ n_g                                  (pool shape)
  temperature   q_g ∝ n_g ** (1 / T), capped, re-spread    (T = 1 is proportional; T -> inf is uniform;
                                                            XLM-R / mT5 sampling with alpha = 1/T)
  unimax        equal share per group, capped at max_epochs * n_g (<= n_g here), surplus re-spread
                (Chung et al., 2023, UniMax)
  ccs           coverage-centric coreset selection (Zheng et al., 2023): drop the worst `prune_frac`
                by the base score, cut the rest into `n_strata` equal-width score strata, give every
                stratum an equal (water-filled) share, sample uniformly inside each stratum.
"""
from __future__ import annotations

import math
import random
from typing import Hashable, Mapping


def _key(g) -> str:
    return str(g)


def integerize(alloc: Mapping[Hashable, float], caps: Mapping[Hashable, int], total: int) -> dict:
    """Largest-remainder rounding of float quotas, never above caps, summing to `total`."""
    q = {g: min(int(math.floor(v + 1e-9)), caps[g]) for g, v in alloc.items()}
    rem = total - sum(q.values())
    order = sorted(alloc, key=lambda g: (-(alloc[g] - math.floor(alloc[g] + 1e-9)), _key(g)))
    while rem > 0:
        moved = False
        for g in order:
            if rem == 0:
                break
            if q[g] < caps[g]:
                q[g] += 1
                rem -= 1
                moved = True
        if not moved:
            break
    return q


def water_fill(weights: Mapping[Hashable, float], caps: Mapping[Hashable, int], k: int) -> dict:
    """Spread k over groups ∝ weights; a group that would exceed its cap is fixed at the cap and
    the surplus is re-spread over the rest. Returns integer quotas summing to min(k, sum(caps))."""
    caps = {g: max(0, int(caps[g])) for g in weights}
    total = min(int(k), sum(caps.values()))
    alloc = {g: 0.0 for g in weights}
    active = {g for g in weights if caps[g] > 0 and weights[g] > 0}
    remaining = float(total)
    while active and remaining > 1e-9:
        wsum = sum(weights[g] for g in active)
        share = {g: remaining * weights[g] / wsum for g in active}
        over = {g for g in active if alloc[g] + share[g] >= caps[g] - 1e-9}
        if not over:
            for g in active:
                alloc[g] += share[g]
            remaining = 0.0
            break
        for g in over:
            remaining -= caps[g] - alloc[g]
            alloc[g] = float(caps[g])
        active -= over
    return integerize(alloc, caps, total)


def proportional_allocation(sizes: Mapping[Hashable, int], k: int) -> dict:
    return water_fill({g: float(n) for g, n in sizes.items()}, sizes, k)


def temperature_allocation(sizes: Mapping[Hashable, int], k: int, temperature: float,
                           caps: Mapping[Hashable, int] | None = None) -> dict:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    w = {g: (float(n) ** (1.0 / temperature) if n > 0 else 0.0) for g, n in sizes.items()}
    return water_fill(w, caps if caps is not None else sizes, k)


def unimax_allocation(sizes: Mapping[Hashable, int], k: int, max_epochs: float = 1.0) -> dict:
    """UniMax: uniform over groups, each capped at max_epochs * n_g. Selection is without
    replacement, so the cap can never exceed n_g; max_epochs > 1 is clipped to 1."""
    caps = {g: min(n, int(math.floor(min(max_epochs, 1.0) * n))) for g, n in sizes.items()}
    return water_fill({g: 1.0 for g in sizes}, caps, k)


def ccs_allocation(strata_sizes: Mapping[Hashable, int], k: int) -> dict:
    """CCS's per-stratum budget: equal shares, small strata taken whole, surplus re-spread."""
    return water_fill({g: 1.0 for g in strata_sizes}, strata_sizes, k)


def ccs_strata(values: list[float], n_strata: int) -> list[int]:
    """Equal-width bins over [min, max] (CCS); returns a stratum index per value."""
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0] * len(values)
    w = (hi - lo) / n_strata
    return [min(n_strata - 1, int((v - lo) / w)) for v in values]


def ccs_select(items: list, score, higher_is_better: bool, k: int, n_strata: int = 50,
               prune_frac: float = 0.1, seed: int = 0) -> list:
    """CCS over the base selector's score: prune the worst `prune_frac`, stratify, allocate
    equally across strata, sample uniformly within strata. Deterministic given `seed`."""
    good = sorted(items, key=score, reverse=higher_is_better)          # best first
    keep = good[: len(good) - int(round(prune_frac * len(good)))]
    if not keep:
        return []
    strata = ccs_strata([score(x) for x in keep], n_strata)
    by = {}
    for x, s in zip(keep, strata):
        by.setdefault(s, []).append(x)
    quota = ccs_allocation({s: len(v) for s, v in by.items()}, k)
    rng = random.Random(seed)
    out = []
    for s in sorted(by):
        out += rng.sample(by[s], quota[s])
    return out


OTHER = "other"


def group_rows(by_group: dict, groups: str = "all_languages", targets=None) -> dict:
    """Allocation groups for temperature / UniMax.
      all_languages       every group of the axis is its own group (faithful to the papers)
      targets_plus_other  each target is a group; all remaining rows form one "other" group
    Within a group the wrapper still ranks by the base score."""
    if groups == "all_languages":
        return dict(by_group)
    if groups != "targets_plus_other":
        raise ValueError(f"unknown groups option {groups!r}")
    if not targets:
        raise ValueError("targets_plus_other needs `targets`")
    out = {t: list(by_group.get(t, [])) for t in targets}
    out[OTHER] = [r for g, rows in by_group.items() if g not in set(targets) for r in rows]
    return out
