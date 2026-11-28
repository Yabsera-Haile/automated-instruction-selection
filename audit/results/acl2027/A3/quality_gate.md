# V2 — The Stage C quality gate

## The function
`audit/stagec/rarity_aware.py`, lines 39–51, at HEAD `5e023dd`:

```python
def default_quality_gate(row: dict, min_chars: int = 1, max_chars: int = 500_000) -> bool:
    """Group-agnostic validity: a user+assistant pair with non-empty, length-sane content,
    and not flagged noised. Identical criteria for every group."""
    if row.get("is_noised"):
        return False
    m = row.get("messages")
    if not (isinstance(m, list) and m):
        return False
    has_user = any(x.get("role") == "user" and (x.get("content") or "").strip() for x in m)
    has_asst = any(x.get("role") == "assistant" and (x.get("content") or "").strip() for x in m)
    if not (has_user and has_asst):
        return False
    total = sum(len(x.get("content") or "") for x in m)
    return min_chars <= total <= max_chars
```

The wrapper applies it as `gate = (quality_fn or default_quality_gate) if quality_gate else (lambda r: True)`
(`rarity_aware.py` lines 82 and 134). Every Stage C materialization uses the default
(`quality_gate=True`, no `quality_fn`). The function is identical in all three commits that
touched this file (`15a8504` 2026-07-25, `055886c` 2026-07-26, `bf614c1` 2026-07-30), so the
gate-ablation run (2026-07-29) used exactly this code.

## Every check it applies

The row is rejected if any check fails.

| # | Check | Threshold |
|---|---|---|
| 1 | `row["is_noised"]` is falsy | **the corruption label** written by `build_stagec_pool.make_noised` |
| 2 | `messages` is a non-empty list | — |
| 3 | at least one `user` turn with non-whitespace content | — |
| 4 | at least one `assistant` turn with non-whitespace content | — |
| 5 | total characters across all turns | `min_chars = 1` ≤ total ≤ `max_chars = 500,000` |

There is no perplexity, judge-score, language-ID or repetition threshold. Check 1 is the only one
that looks at corruption, and it reads the label rather than the text.

## Did it remove all 2,310 corrupted rows? Yes

Source: `audit/results/acl2027/A2/files/audit/results/stagec/phase1/subsets_noised/noised_ablation_report.json`
(server, collected in A2).

| Condition | Seeds | Selected | Corrupted rows kept | Decisive kept per language |
|---|---|---|---|---|
| perplexity-low absolute, **gate on** | s0, s1, s2 | 3,709 | **0** | 500 |
| perplexity-low absolute, gate off | s0, s1, s2 | 3,709 | **2,310** (all of them) | 500 |

The pool had 2,310 corrupted rows: 330 in each of the 7 decisive languages (30%). Source:
`build_stagec_pool.py` (`NOISE_FRAC = 0.30`) and the per-language counts in the report.

## Caveat for the paper: the gate removes them by label, not by content
- **The final corruption passes every content check.** It replaces the response with
  `DEGENERATE_RESPONSE = ("the " * 200).strip()` (`build_stagec_pool.py` line 119, commit
  `3bfc3c0`, 2026-07-28): 799 characters, non-empty. Run through `default_quality_gate`, a row
  with that response is **rejected with `is_noised=True`** and **accepted with `is_noised=False`**.
  The gate's 0-of-2,310 result is therefore produced entirely by check 1.
- **What the ablation measures:** the cost of admitting known-bad rows (gate off: +3.58 ppl). It
  does **not** show that the gate can *detect* low-perplexity junk. Detection is not tested.
- **Suggested wording:** "a validity filter that excludes rows flagged as corrupted, plus
  format/length checks". To claim detection, the gate needs a content rule (for example a
  repetition or compression-ratio threshold) and a re-run of the ablation.
- **Supplementary, not in git:** a local copy of the *earlier* noised pool
  (`audit/results/stagec/phase1/pools/stagec_pool_noised.jsonl`, 2026-07-26, truncation corruption)
  gives the same result there: 0 of 2,310 pass with the label, 2,310 of 2,310 pass without it.
  The gate also rejects 24 clean rows on format/length grounds.
