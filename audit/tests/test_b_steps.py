"""Unit tests for B1 (single-source pools), B2 (allocation rules) and C1 (100k pool builder).

    python -m pytest audit/tests -q
"""
from __future__ import annotations

import random

import pytest

from audit.stagec import allocation as A

SIZES = {"eng": 5000, "spa": 900, "hau": 120, "kir": 40, "zul": 7, "ceb": 0}


# --------------------------------------------------------------------------- B2: allocation rules
@pytest.mark.parametrize("rule", ["proportional", "temperature", "unimax", "ccs"])
@pytest.mark.parametrize("k", [1, 37, 742, 3709, 6067, 10_000])
def test_rules_sum_to_budget_and_respect_caps(rule, k):
    f = {"proportional": lambda s, k: A.proportional_allocation(s, k),
         "temperature": lambda s, k: A.temperature_allocation(s, k, 3.33),
         "unimax": lambda s, k: A.unimax_allocation(s, k),
         "ccs": lambda s, k: A.ccs_allocation(s, k)}[rule]
    q = f(SIZES, k)
    assert sum(q.values()) == min(k, sum(SIZES.values()))
    assert all(0 <= q[g] <= SIZES[g] for g in SIZES)


def test_temperature_one_equals_proportional():
    rng = random.Random(0)
    for _ in range(200):
        sizes = {f"g{i}": rng.randint(0, 3000) for i in range(rng.randint(1, 12))}
        k = rng.randint(0, sum(sizes.values()))
        assert A.temperature_allocation(sizes, k, 1.0) == A.proportional_allocation(sizes, k)


def test_proportional_is_within_one_of_exact_share():
    q = A.proportional_allocation(SIZES, 742)
    n = sum(SIZES.values())
    assert all(abs(q[g] - 742 * SIZES[g] / n) < 1 for g in SIZES)


def test_temperature_flattens_with_T():
    q1, q5, qinf = (A.temperature_allocation(SIZES, 742, t) for t in (1.0, 5.0, 1e9))
    assert q1["hau"] < q5["hau"] <= qinf["hau"] and q1["eng"] > q5["eng"] >= qinf["eng"]
    assert A.temperature_allocation(SIZES, 742, 1e9) == A.unimax_allocation(SIZES, 742)


def test_unimax_takes_small_groups_whole_and_splits_the_rest_equally():
    q = A.unimax_allocation(SIZES, 742)
    assert q["zul"] == 7 and q["kir"] == 40 and q["hau"] == 120 and q["ceb"] == 0
    assert abs(q["eng"] - q["spa"]) <= 1 and q["eng"] + q["spa"] == 742 - 167


def test_caps_bind_when_budget_exceeds_supply():
    q = A.temperature_allocation({"a": 3, "b": 4}, 100, 2.0)
    assert q == {"a": 3, "b": 4}


def test_ccs_select_prunes_stratifies_and_hits_k():
    items = list(range(1000))
    score = lambda x: float(x)                     # higher is better
    out = A.ccs_select(items, score, True, 100, n_strata=10, prune_frac=0.1, seed=0)
    assert len(out) == 100 and len(set(out)) == 100
    assert min(out) >= 100                          # worst 10% (0..99) pruned
    strata = A.ccs_strata([float(x) for x in out], 10)
    assert A.ccs_select(items, score, True, 100, n_strata=10, prune_frac=0.1, seed=0) == out   # deterministic


def _pool():
    rows, sc = [], {}
    for lang, n in [("eng", 300), ("hau", 40), ("zul", 8)]:
        for j in range(n):
            rid = f"{lang}{j}"
            rows.append({"id": rid, "language": lang, "messages": [{"role": "user", "content": "q"},
                                                                   {"role": "assistant", "content": "a"}]})
            sc[rid] = random.Random(rid).random()
    return rows, sc


@pytest.mark.parametrize("mode,params", [("temperature", {"temperature": 1.0}), ("temperature", {"temperature": 3.33}),
                                         ("unimax", {}), ("ccs", {"n_strata": 5, "prune_frac": 0.1, "seed": 1})])
def test_wrapper_modes_return_exactly_k(mode, params):
    from audit.stagec.rarity_aware import rarity_aware_select
    pool, sc = _pool()
    r = rarity_aware_select(pool, sc, True, 60, floor_mode=mode, group_key="language", alloc_params=params)
    assert r["total"] == 60 and len(set(r["selected_ids"])) == 60
    assert all(v["filled"] <= v["available"] for v in r["allocation"].values())


def test_wrapper_temperature_one_matches_proportional_counts():
    from audit.stagec.rarity_aware import rarity_aware_select
    pool, sc = _pool()
    t1 = rarity_aware_select(pool, sc, True, 60, floor_mode="temperature", group_key="language",
                             alloc_params={"temperature": 1.0})
    pr = rarity_aware_select(pool, sc, True, 60, floor_mode="proportional", group_key="language")
    assert {g: v["filled"] for g, v in t1["allocation"].items()} == {g: v["filled"] for g, v in pr["allocation"].items()}


def test_wrapper_within_group_ranking_is_the_base_score():
    from audit.stagec.rarity_aware import rarity_aware_select
    pool, sc = _pool()
    r = rarity_aware_select(pool, sc, True, 60, floor_mode="unimax", group_key="language")
    for lang in ("eng", "hau", "zul"):
        got = sorted(i for i in r["selected_ids"] if i.startswith(lang))
        best = sorted(sorted((x["id"] for x in pool if x["language"] == lang), key=sc.get, reverse=True)[:len(got)])
        assert got == best


# --------------------------------------------------------------------------- B1: single-source pools
def test_reservoir_filters_and_is_deterministic():
    from audit.experiments.run_b1 import reservoir
    data = [{"source": "a" if i % 3 else "b", "i": i} for i in range(3000)]
    s1 = reservoir(data, 50, 7, keep=lambda ex: ex["source"] == "b")
    assert len(s1) == 50 and all(x["source"] == "b" for x in s1)
    assert s1 == reservoir(data, 50, 7, keep=lambda ex: ex["source"] == "b")


class FakeLID:
    def __init__(self, table):
        self.table = table

    def predict(self, text):
        return self.table.get(text, ("und", 0.0))


def test_build_pool_applies_a5c_labels():
    from audit.experiments.run_b1 import build_pool
    ex = [{"id": f"x{i}", "messages": [{"role": "user", "content": t}, {"role": "assistant", "content": "ok"}]}
          for i, t in enumerate(["eng text", "hausa text", "cebuano text", "?"])]
    lid = FakeLID({"eng text": ("eng", 0.99), "hausa text": ("hau", 0.95), "cebuano text": ("ceb", 0.9)})
    rows, md, _ = build_pool(ex, "ai2-adapt-dev/tulu_v3.9_aya_100k", lid)
    tiers = dict(zip(md.language, md.resource_bucket))
    assert tiers["eng"] == "5" and tiers["hau"] == "2" and tiers["ceb"] == "3"     # lang2tax classes (A5c)
    assert tiers["und"] == "unidentified"
    assert [r["pool_row_idx"] for r in rows] == list(range(4)) and rows[1]["resource_bucket"] == "2"


def test_low_confidence_tulu_row_becomes_unidentified():
    from audit.experiments.run_b1 import build_pool
    ex = [{"id": "y", "messages": [{"role": "user", "content": "t"}, {"role": "assistant", "content": "a"}]}]
    _, md, _ = build_pool(ex, "ai2-adapt-dev/tulu_v3.9_aya_100k", FakeLID({"t": ("hau", 0.4)}))
    assert md.resource_bucket.iloc[0] == "unidentified"                         # A5c flag: conf < 0.7, tier 0-2


# --------------------------------------------------------------------------- C1: 100k pool
def test_plan_sizes():
    from audit.stagec.build_pool_100k import plan_sizes
    p = plan_sizes(100_000, 1100)
    assert p["base_target"] == 100_000 - 7700 and p["sample_size"] >= p["base_target"]
    assert plan_sizes(100_000, 1100, keep_share=True)["n_inject"] == 2966
    with pytest.raises(ValueError):
        plan_sizes(1000, 200)


def test_assemble_invariants():
    from audit.stagec.build_pool_100k import assemble
    base = [{"id": f"b{i}"} for i in range(120)]
    inj = [{"id": f"m{i}", "source": "muri"} for i in range(14)]
    pool = assemble(base, inj, 100)
    assert len(pool) == 114 and [r["pool_row_idx"] for r in pool] == list(range(114))
    assert pool[99]["id"] == "b99" and pool[100]["id"] == "m0"
    with pytest.raises(SystemExit):
        assemble(base, inj, 200)
    with pytest.raises(SystemExit):
        assemble(base + [{"id": "m0"}], inj, 121)


# --------------------------------------------------------------------------- B2: grouped rules (W2)
def _lang_pool():
    rows, sc = [], {}
    for lang, n in [("eng", 400), ("spa", 120), ("fra", 30), ("deu", 9), ("hau", 40), ("zul", 8), ("kir", 25)]:
        for j in range(n):
            rid = f"{lang}{j}"
            rows.append({"id": rid, "language": lang, "messages": [{"role": "user", "content": "q"},
                                                                   {"role": "assistant", "content": "a"}]})
            sc[rid] = random.Random(rid).random()
    return rows, sc


TARGETS = ["hau", "zul", "kir"]


def test_group_rows_targets_plus_other():
    by = {"eng": [1, 2], "hau": [3], "zul": [], "x": [4]}
    g = A.group_rows(by, "targets_plus_other", ["hau", "zul", "kir"])
    assert set(g) == {"hau", "zul", "kir", "other"} and g["other"] == [1, 2, 4] and g["kir"] == []
    assert A.group_rows(by, "all_languages") == by
    with pytest.raises(ValueError):
        A.group_rows(by, "targets_plus_other")


@pytest.mark.parametrize("mode", ["temperature", "unimax"])
@pytest.mark.parametrize("groups", ["all_languages", "targets_plus_other"])
def test_grouped_modes_return_exactly_k(mode, groups):
    from audit.stagec.rarity_aware import rarity_aware_select
    pool, sc = _lang_pool()
    r = rarity_aware_select(pool, sc, True, 90, floor_mode=mode, group_key="language",
                            alloc_params={"alpha": 0.3, "groups": groups, "targets": TARGETS})
    assert r["total"] == 90 and len(set(r["selected_ids"])) == 90
    assert all(v["filled"] <= v["available"] for v in r["allocation"].values())


def test_grouped_temperature_alpha_one_equals_proportional_over_eight_groups():
    """alpha = 1 with targets_plus_other == proportional over (targets + other)."""
    from audit.stagec.rarity_aware import rarity_aware_select
    pool, sc = _lang_pool()
    r = rarity_aware_select(pool, sc, True, 90, floor_mode="temperature", group_key="language",
                            alloc_params={"alpha": 1.0, "groups": "targets_plus_other", "targets": TARGETS})
    sizes = {t: sum(1 for x in pool if x["language"] == t) for t in TARGETS}
    sizes["other"] = len(pool) - sum(sizes.values())
    assert {g: v["filled"] for g, v in r["allocation"].items()} == A.proportional_allocation(sizes, 90)


def test_alpha_and_temperature_are_equivalent():
    from audit.stagec.rarity_aware import rarity_aware_select
    pool, sc = _lang_pool()
    a = rarity_aware_select(pool, sc, True, 90, floor_mode="temperature", group_key="language", alloc_params={"alpha": 0.3})
    t = rarity_aware_select(pool, sc, True, 90, floor_mode="temperature", group_key="language",
                            alloc_params={"temperature": 1 / 0.3})
    assert a["selected_ids"] == t["selected_ids"]


def test_grouped_unimax_gives_targets_equal_share_with_other():
    from audit.stagec.rarity_aware import rarity_aware_select
    pool, sc = _lang_pool()
    r = rarity_aware_select(pool, sc, True, 80, floor_mode="unimax", group_key="language",
                            alloc_params={"groups": "targets_plus_other", "targets": TARGETS})
    f = {g: v["filled"] for g, v in r["allocation"].items()}
    assert f["zul"] == 8 and f["kir"] == 24 and f["hau"] == 24 and f["other"] == 24   # 80 over 4, zul capped at 8


# --------------------------------------------------------------------------- release: rebuild pools from id lists (W2b)
def test_rebuild_pools_round_trip_and_checksums(tmp_path):
    from audit.metadata.rebuild_pools import mint_muri_id, read_id_list, rebuild, write_id_list
    pool = [{"id": "t1", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]},
            {"id": mint_muri_id("sannu", "barka"), "language": "hau",
             "messages": [{"role": "user", "content": "sannu"}, {"role": "assistant", "content": "barka"}]},
            {"id": "t1", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}]
    p = tmp_path / "ids.csv"
    write_id_list(pool, str(p))
    ids = read_id_list(str(p))
    tulu = [{"id": "t0", "messages": []}, {"id": "t1", "messages": pool[0]["messages"]}]
    muri = {"hau": [{"input": " sannu ", "output": "barka"}]}
    out, rep = rebuild(ids, tulu_iter=iter(tulu), muri_iter=lambda c: iter(muri.get(c, [])), muri_configs=[])
    assert rep["missing"] == 0 and rep["checksum_mismatch"] == 0 and [o["messages"] for o in out] == [r["messages"] for r in pool]
    tulu_changed = [{"id": "t1", "messages": [{"role": "user", "content": "HI"}]}]
    _, rep2 = rebuild(ids, tulu_iter=iter(tulu_changed), muri_iter=lambda c: iter([]), muri_configs=[])
    assert rep2["checksum_mismatch"] == 1 and rep2["missing"] == 1          # changed upstream row; MURI row not served


def test_rebuild_finds_rows_living_late_in_another_hinted_config(tmp_path):
    """Regression (W3): a row hinted 'dzo' but stored in config 'bod' after bod's own hinted rows."""
    from audit.metadata.rebuild_pools import mint_muri_id, msg_sha, rebuild
    bod1 = {"input": "a", "output": "b"}
    dzo_in_bod = {"input": "c", "output": "d"}
    mk = lambda ex, hint: dict(pool_row_idx=0, id=mint_muri_id(ex["input"], ex["output"]), origin="muri",
                               muri_config_hint=hint,
                               msg_sha=msg_sha([{"role": "user", "content": ex["input"]},
                                                {"role": "assistant", "content": ex["output"]}]))
    ids = [mk(bod1, "bod"), mk(dzo_in_bod, "dzo")]
    data = {"bod": [bod1, dzo_in_bod], "dzo": []}
    out, rep = rebuild(ids, tulu_iter=iter([]), muri_iter=lambda c: iter(data[c]), muri_configs=["bod", "dzo"])
    assert rep["missing"] == 0 and rep["checksum_mismatch"] == 0
    _, rep2 = rebuild(ids, tulu_iter=iter([]), muri_iter=lambda c: iter([]), muri_configs=[],
                      found={ids[0]["id"]: [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]})
    assert rep2["missing"] == 1                              # resume keeps the found row, searches only the rest


# --------------------------------------------------------------------------- W5 headline labelling
def test_muri_rows_take_their_config_language():
    import pandas as pd
    from audit.labels.relabel import HEADLINE_CURRENT, L2T_HEADLINE, relabel_lang2tax, relabel_muri_config
    md = pd.DataFrame(dict(id=["m1", "m2", "t1"], source=["muri", "muri", "ai2-adapt-dev/tulu_v3.9_aya_100k"],
                           language=["tsn", "ayr", "hau"], language_prob=[0.9, 0.9, 0.5]))
    d = relabel_muri_config(relabel_lang2tax(md), configs={"m1": "smo", "m2": "aym"})
    assert list(d[f"tier_{L2T_HEADLINE}"]) == ["2", "1", "unidentified"]      # A5c: GlotLID label for MURI rows
    assert list(d[f"tier_{HEADLINE_CURRENT}"]) == ["1", "1", "unidentified"]  # Samoan class 1; Tulu row unchanged
    with pytest.raises(AssertionError):
        relabel_muri_config(relabel_lang2tax(md), configs={"m1": "smo"})        # a MURI row without a config fails


def test_round_robin_balances_groups_and_caps():
    from audit.experiments.run_b1 import round_robin
    by = {"a": list(range(100)), "b": list(range(100, 103)), "c": list(range(200, 260))}
    out = round_robin(by, 50, seed=0)
    assert len(out) == 50 and len(set(out)) == 50
    cnt = {g: sum(1 for x in out if x in set(v)) for g, v in by.items()}
    assert cnt["b"] == 3 and abs(cnt["a"] - cnt["c"]) <= 1           # small group taken whole, the rest split evenly
    assert round_robin(by, 50, seed=0) == out                        # deterministic
    assert len(round_robin({"x": [1, 2]}, 5)) == 2                     # fewer than n available


# --------------------------------------------------------------------------- B4
def test_b4_table_rows_cover_skill_table():
    import audit.experiments.run_b4 as B4
    rows = B4.table_rows()
    assert len(rows) == 2 + 16 * 3                                   # base + full + 16 seeded rows x 3 seeds
    assert len({r[1] for r in rows}) == len(rows)                    # unique tags
    judge = [r for r in rows if r[3][0] == "quality-rt"]
    assert all("/b6/checkpoints/quality-rt__" in r[5][0] for r in judge)
    low_none = [r for r in rows if r[3][:3] == ("perplexity-low", "-", "none")]
    assert all(len(r[5]) == 2 and "partb" in r[5][1] for r in low_none)


def test_b4_item_scores_parses_filters(tmp_path):
    import json
    import audit.experiments.run_b4 as B4
    d = tmp_path / "w" / "model"
    d.mkdir(parents=True)
    lines = [dict(doc_id=0, filter="strict-match", exact_match=1.0), dict(doc_id=0, filter="flexible-extract", exact_match=0.0),
             dict(doc_id=1, filter="strict-match", exact_match=0.0), dict(doc_id=1, filter="flexible-extract", exact_match=1.0)]
    (d / "samples_gsm8k_2026.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    assert B4.item_scores(str(tmp_path / "w"), "gsm8k") == {0: 1.0, 1: 0.0}
    (d / "samples_ifeval_2026.jsonl").write_text(json.dumps(dict(doc_id=3, filter="none", prompt_level_strict_acc=True)))
    assert B4.item_scores(str(tmp_path / "w"), "ifeval") == {3: 1.0}


# --------------------------------------------------------------------------- B8
def test_b8_swap_replaces_math_in_place():
    import pytest
    import audit.experiments.run_b8 as B8
    sd = [dict(id="a", skill_label="code"), dict(id="m1", skill_label="math"), dict(id="b", skill_label="multilingual"),
          dict(id="m2", skill_label="math")]
    ph = [dict(id="x", skill_label="instruction_following"), dict(id="p1", skill_label="math"), dict(id="m2", skill_label="math")]
    out = B8.swap(sd, ph)
    assert [r["id"] for r in out] == ["a", "p1", "b", "m2"]
    with pytest.raises(SystemExit):
        B8.swap(sd, ph[:2])                                      # unequal math counts abort
    with pytest.raises(SystemExit):
        B8.swap(sd + [dict(id="p1", skill_label="code")], ph + [dict(id="q", skill_label="math")])  # duplicate ids abort


# --------------------------------------------------------------------------- W8
def test_w8_source_groups_and_block_r2():
    import numpy as np
    import pandas as pd
    from audit.labels.report_a5b import AYA
    from audit.labels.report_w8 import add_source_group, ols_block
    srcs = ["muri"] * 5 + [AYA] * 5 + [f"org/s{i}" for i in range(7) for _ in range(7 - i)]
    a, top5 = add_source_group(pd.DataFrame(dict(source=srcs)))
    assert top5 == [f"s{i}" for i in range(5)]
    assert set(a.src) == {"MURI-IT", "Aya", "other Tulu 3", *top5}
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(dict(tier=rng.choice(["1", "5"], n), x=rng.normal(size=n)))
    df["y"] = (df.tier == "1") * 1.0 + rng.normal(size=n)
    f, bl = ols_block(df, "y", ["C(tier, Treatment('5'))", "x"], {"tier": "C(tier, Treatment('5'))"})
    dr2, pr2, p = bl["tier"]
    assert 0 < dr2 <= pr2 < 1 and p < 1e-6


# --------------------------------------------------------------------------- B9
def test_b9_pairs_and_report_tables():
    import numpy as np
    import pandas as pd
    from audit.experiments import run_b9 as B
    urls = ["a", "a", "a", "b", "c", "c", "c", "c"] * 60
    p = B.choose_pairs(urls, n=50)
    assert len(p) == 50 and p == sorted(p)
    assert all(urls[i] == urls[j] and j == i + 1 for i, j in p)
    assert len({k for ij in p for k in ij}) == 100                  # non-overlapping
    # every tier/language present, tier 0 lower by 0.5 on the same items
    rng = np.random.default_rng(0)
    rows = []
    for t, m in {**B.LANGS, "5": {**B.LANGS["5"], "eng": "eng_Latn"}}.items():
        for l in m:
            for it in range(40):
                base = rng.normal() * 0.5 + it * 0.01
                rows.append(dict(tier=t, language=l, flores=m[l], is_target=l in B.TARGETS, in_tier_comparison=l != "eng",
                                 item=it, judge_score=float(np.clip(round(4 + base - (0.5 if t == "0" else 0)), 1, 5)),
                                 ppl_nll=2 + base + (0.5 if t == "0" else 0), ifd_score=0.8 + 0.01 * base))
    d = pd.DataFrame(rows)
    d.loc[0, "ifd_score"] = np.inf
    lang = B.per_language(d, {"spa": 0.6, "hau": 0.35, "eng": 0.7, "zul": 0.3})
    assert lang.loc[lang.language == "awa", "ifd_discarded_inf"].iloc[0] == 1
    tier = B.per_tier(lang)
    assert set(tier.tier) == set("012345") and tier.loc[tier.tier == "5", "n_languages"].iloc[0] == 5   # English out
    mc = B.mixed_contrasts(d)
    r = mc[(mc.score == "response_loss") & (mc.term == "tier 0 - tier 5")].iloc[0]
    assert r.ci_lo < 0.5 < r.ci_hi and r.n == 29 * 40
    bc = B.belebele_corr(lang)
    assert set(bc[~bc.with_english].n_languages) == {3} and set(bc[bc.with_english].n_languages) == {4}


# --------------------------------------------------------------------------- B10
def test_b10_round_robin_rebuild_matches_builder():
    import collections
    from audit.experiments.run_b1 import round_robin
    from audit.metrics.source_x_resource import round_robin_order
    groups = {"zul": [f"z{i}" for i in range(3)], "ara": [f"a{i}" for i in range(40)], "eng": [f"e{i}" for i in range(7)],
              "kir": [f"k{i}" for i in range(12)]}
    for n in (10, 25, 62, 100):
        rows = round_robin(groups, n)
        lang = [r[0] for r in rows]
        counts = collections.Counter(lang)
        full = {"z": "zul", "a": "ara", "e": "eng", "k": "kir"}
        assert [full[x] for x in lang] == round_robin_order({full[k]: v for k, v in counts.items()})


# --------------------------------------------------------------------------- C1 (10x audit pool) + C2b
def test_c1_recipe_is_10x_of_the_10842_build():
    from audit.experiments import run_c1 as C
    r = C.recipe()
    assert r == dict(n_tulu=100_000, target_per_bucket=5_000, per_config_cap=1_500, muri_n=20_000, max_scan=2_000_000)
    assert C.recipe(1) == C.RECIPE_1X


def test_c1_lid_adapter_matches_inject_muri_interface():
    from audit.experiments.run_c1 import Lid4

    class Fake:
        def predict(self, text):
            return "hau", 0.93
    iso, script, prob, backend = Lid4(Fake()).predict("x")
    assert (iso, prob) == ("hau", 0.93) and backend == "glotlid_v3"


def _tidy(sel, rr_by_group, seeds=(0,), pool=100):
    import pandas as pd
    rows = []
    for s in seeds:
        for g, rr in rr_by_group.items():
            rows.append(dict(selector=sel, budget=0.05, seed=s, counting="unique", group_col="resource_bucket", group=g,
                             pool_count=pool, kept_count=rr * 5, representation_ratio=rr + 0.1 * s))
    return pd.DataFrame(rows)


def test_c1_compare_diff_classes_and_wide():
    import pandas as pd
    from audit.experiments import run_c1 as C
    t10 = pd.concat([_tidy("random", {"0": 1.0, "5": 1.0}, seeds=(0, 1, 2), pool=30), _tidy("ifd", {"0": 0.5, "5": 1.1}, pool=30)])
    t100 = pd.concat([_tidy("random", {"0": 1.0, "5": 1.0}, seeds=(0, 1, 2), pool=300), _tidy("ifd", {"0": 0.9, "5": 1.1}, pool=300),
                      _tidy("rdsplus", {"0": 2.0}, pool=300)])
    c = C.compare(C.aggregate(t10), C.aggregate(t100))
    r = c[(c.selector == "random") & (c.group == "0")].iloc[0]
    assert r.n_seeds_10k == 3 and abs(r.rr_10k - 1.1) < 1e-9 and abs(r.rr_sd_10k - 0.1) < 1e-9   # mean of 1.0/1.1/1.2, ddof=1
    i = c[(c.selector == "ifd") & (c.group == "0")].iloc[0]
    assert abs(i.rr_diff_100k_minus_10k - 0.4) < 1e-9 and i.class_10k == "eroded" and i.class_100k == "neutral" and not i.same_class
    assert bool(i.small_group_10k)                                               # 30 rows < 50
    rd = c[c.selector == "rdsplus"].iloc[0]
    assert pd.isna(rd.rr_10k) and pd.isna(rd.rr_diff_100k_minus_10k)              # only in one pool -> no difference
    w = C.wide(c, "resource_tier")
    row = w[w.group == "0"].iloc[0]
    assert row["IFD"] == "0.50 → 0.90 (+0.40)" and row["RDS+"] == "MISSING → 2.00" and row["Judge"] == "MISSING"
    assert row["n unique 10k"] == 30 and row["n unique 100k"] == 300


def test_c2b_delta_and_format():
    from audit.experiments import run_c2b as B
    d, p = B.delta([30.0, 31.0, 32.0], [27.0, 28.0, 27.5])
    assert abs(d - (31.0 - 27.5)) < 1e-9 and 0 < p < 0.05
    assert B.delta([], [1.0, 2.0]) == (None, None) and B.fd(None, None) == "MISSING"
    assert B.fd(1.234, 0.031) == "+1.23 (p=0.031)"
    assert B.cell_name("proportional", 2) == "corr__quality-rt__proportional__b10__s2"


# --------------------------------------------------------------------------- B4b
def _fake_adapter(d):
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text("{}")


def test_b4b_plan_resolves_and_jobs(tmp_path, monkeypatch):
    import audit.experiments.run_b4b as B
    monkeypatch.chdir(tmp_path)
    for s in (0, 1, 2):
        _fake_adapter(tmp_path / B.B2_CK / f"quality__language__ccs__b10__s{s}")
        _fake_adapter(tmp_path / B.B6_CK / f"quality-rt__language__absolute__b10__s{s}")
    for sel, fl in B.LLAMA_CELLS:
        for s in (0, 1, 2, 3):                                       # every seed on disk is picked up
            _fake_adapter(tmp_path / B.LLAMA_ROOT / "checkpoints" / f"{sel}__ifeval__{fl}__s{s}")
    _fake_adapter(tmp_path / B.LLAMA_ROOT / "old" / "perplexity-low__ifeval__absolute__s0")   # duplicate elsewhere
    ad = B.plan()
    assert len(ad) == 6 + 4 * 4 and all(p["adapter"] for p in ad)
    dup = [p for p in ad if p["tag"] == "llama__perplexity-low__ifeval__absolute__s0"][0]
    assert "/checkpoints/" in dup["adapter"].replace("\\", "/") and dup["n_hits"] == 2
    jobs = B.build_jobs(ad)
    assert len(jobs) == 6 * 2 + 16                                   # Gemma GSM8K + IFEval, Llama IFEval only
    assert not any(k.startswith("gsm8k:llama__") for k in jobs)
    g = jobs["ifeval:quality__language__ccs__s0"]["margs"]
    l = jobs["ifeval:llama__perplexity-high__ifeval__proportional__s1"]["margs"]
    assert "add_bos_token=True" in g and "gemma-3-4b-pt" in g
    assert l.startswith("pretrained=meta-llama/Llama-3.1-8B,") and "add_bos_token" not in l and "eager" not in l
    assert list(jobs)[0].endswith("quality__language__ccs__s0")       # Gemma first (paper VERIFY flags), Llama last


def test_b4b_contrasts(monkeypatch):
    import audit.experiments.run_b4b as B
    rows = []
    for s, (c, a) in enumerate([(0.36, 0.15), (0.38, 0.14), (0.37, 0.16)]):
        rows.append(dict(cell="Judge, CCS", seed=s, gsm8k_full=c, gsm8k_200=c, ifeval_full=0.2, ifeval_200=0.2))
        rows.append(dict(cell="Judge, absolute language floor", seed=s, ifeval_full=a, ifeval_200=a))
    for s, (p, q) in enumerate([(0.30, 0.33), (0.29, 0.34), (0.31, 0.32)]):
        rows.append(dict(cell="Llama PPL-low, proportional IF floor", seed=s, ifeval_full=p, ifeval_200=p))
        rows.append(dict(cell="Llama PPL-low, absolute IF floor", seed=s, ifeval_full=q, ifeval_200=q))
    monkeypatch.setattr(B, "b4_judge_none", lambda: [dict(seed=s, gsm8k_full=0.42, gsm8k_200=0.42 + s / 100,
                                                          ifeval_full=0.35 + s / 100, ifeval_200=0.31) for s in range(3)])
    monkeypatch.setattr(B, "base_ifeval", lambda: {("full", "no template"): 0.198, ("200", "no template"): 0.155})
    c = {(r["contrast"], r["benchmark"], r["items"], r["b"]): r for r in B.contrasts(rows)}
    r = c[("CCS vs Judge none", "IFEval", "full", "Judge, none (B4)")]
    assert abs(r["a_minus_b"] - (0.2 - 0.36)) < 1e-9 and r["p"] < 0.01
    r = c[("absolute language floor vs base", "IFEval", "full", "Gemma base (no template)")]
    assert abs(r["a_minus_b"] - (0.15 - 0.198)) < 1e-9 and r["p"] is not None
    assert c[("absolute language floor vs base", "IFEval", "full", "Gemma base (with template)")]["p"] is None   # base MISSING
    r = c[("Llama PPL-low: absolute vs proportional", "IFEval", "full", "proportional IF floor")]
    assert abs(r["a_minus_b"] - 0.03) < 1e-9
    assert c[("Llama PPL-high: absolute vs proportional", "IFEval", "full", "proportional IF floor")]["a_minus_b"] is None


def test_quality_bucket_means_accepts_label_tiers():
    import pandas as pd
    from audit.selectors.run_quality import print_bucket_means
    md = pd.DataFrame({"pool_row_idx": [0, 1, 2, 3], "resource_bucket": ["1", "unidentified", "5", "unlisted"]})
    print_bucket_means({0: 4.0, 1: 3.0, 2: 5.0, 3: 2.0}, md)          # C1 crashed here: int('unidentified')
    md["resource_bucket"] = [1, 2, 5, 5]
    print_bucket_means({0: 4.0, 1: 3.0, 2: 5.0, 3: 2.0}, md)          # numeric tiers still work


# --------------------------------------------------------------------------- C4
def test_c4_chatml_template_is_prefix_additive_and_qwen3_only():
    import jinja2
    from types import SimpleNamespace
    from audit.common import CHATML_CHAT_TEMPLATE, ensure_chat_template
    t = jinja2.Environment().from_string(CHATML_CHAT_TEMPLATE)
    msgs = [dict(role="user", content="Hi "), dict(role="assistant", content="Hello"), dict(role="user", content="Q2"),
            dict(role="assistant", content="A2")]
    rend = [t.render(messages=msgs[:i], add_generation_prompt=False) for i in range(len(msgs) + 1)]
    assert all(rend[i + 1].startswith(rend[i]) for i in range(len(msgs)))          # per-turn masking needs this
    assert "<think>" not in rend[-1] and rend[2].endswith("<|im_start|>assistant\nHello<|im_end|>\n")
    assert t.render(messages=msgs[:1], add_generation_prompt=True).endswith("<|im_start|>assistant\n")
    q3 = ensure_chat_template(SimpleNamespace(chat_template="{{ shipped }}"), "Qwen/Qwen3-8B-Base")
    assert q3.chat_template == CHATML_CHAT_TEMPLATE                                  # Qwen3: always replaced
    q25 = ensure_chat_template(SimpleNamespace(chat_template="{{ shipped }}"), "Qwen/Qwen2.5-7B")
    assert q25.chat_template == "{{ shipped }}"                                      # others: never overridden


def test_c4_gate_decision_and_jobs():
    import audit.experiments.run_c4 as C4
    def res(accs):
        return {f"belebele_{C4.ISO_TO_FLORES[l]}": {"acc,none": a, "acc_stderr,none": 0.0160} for l, a in accs.items()}
    base = {l: 0.20 for l in C4.CANDIDATES + C4.CONTROL}
    # 0.2764 - 1.645*0.016 = 0.25008 > 0.25 passes; 0.2763 fails
    rows = C4.gate_table(res(dict(base, ceb=0.40, hau=0.2764, kir=0.2763, mlt=0.5, bod=0.6, eng=0.7)))
    d = C4.gate_decision(rows)
    assert d["passing_targets"] == ["ceb", "hau", "mlt"] and not d["proceed"]       # bod passes but is no target
    assert "bod" in d["candidates_passing"] and d["controls_passing"] == ["eng"]
    d = C4.gate_decision(C4.gate_table(res(dict(base, ceb=.4, hau=.4, mlt=.4, zul=.4))))
    assert d["proceed"] and d["n_passing_targets"] == 4
    r = res(dict(base, ceb=.4, hau=.4, mlt=.4, zul=.4, plt=.4))
    r.pop("belebele_som_Latn")
    d = C4.gate_decision(C4.gate_table(r))
    assert not d["proceed"] and d["missing_targets"] == ["som"]                     # a missing target blocks
    cells = [dict(name=f"lang__{s}__b10__s{k}", selector=s, seed=k, subset="x") for s in C4.SELECTORS for k in C4.SEEDS]
    jobs = C4.build_jobs(cells, ["ceb", "mlt"])
    assert len(jobs) == 1 + 9 * 2 and jobs["eval:base"]["deps"] == []
    assert jobs["eval:lang__quality-rt__b10__s2"]["deps"] == ["train:lang__quality-rt__b10__s2"]
    assert all(j["langs"] == ["ceb", "mlt"] for k, j in jobs.items() if k.startswith("eval:"))
    assert "/qwen3-8b-base/c4/checkpoints/" in jobs["train:lang__random__b10__s0"]["out"]


def test_c4_macros_use_passing_languages():
    import audit.experiments.run_c4 as C4
    r = {f"ppl_{l}": float(i) for i, l in enumerate(C4.DECISIVE + C4.CONTROL)}
    r.update(belebele_ceb=0.5, belebele_mlt=0.7, chrf_eng_ceb=20.0, chrf_eng_mlt=30.0)
    m = C4.macros(r, ["ceb", "mlt"])
    assert m["target_ppl"] == (0 + 3) / 2 and m["target_ppl_all7"] == 3.0 and m["control_ppl"] == 8.5
    assert m["belebele"] == 0.6 and m["chrf_eng_to_xx"] == 25.0
    assert C4.macros(r, ["ceb", "hau"])["belebele"] is None                          # hau Belebele missing


def test_c4_flores_cap_jobs_probe_and_capped_source(tmp_path, monkeypatch):
    import json, os
    import audit.experiments.run_c4 as C4
    assert C4.CAP_ARGS == [] and C4.PROBE_DIR.endswith("_nogencap")
    src, dst = tmp_path / "snap", tmp_path / "view"
    os.makedirs(src)
    json.dump({"max_new_tokens": 2048, "eos_token_id": 7, "max_length": 20}, open(src / "generation_config.json", "w"))
    (src / "model.safetensors").write_text("w")
    try:
        C4.make_nocap_base(str(dst), str(src))
        assert json.load(open(dst / "generation_config.json")) == {"eos_token_id": 7, "max_length": 20}
        assert (dst / "model.safetensors").read_text() == "w"
    except OSError:                       # no symlink privilege (Windows): still check the rewrite
        assert C4.strip_gen_cap({"max_new_tokens": 1, "a": 2}) == {"a": 2}
    assert C4.margs(None, "X").startswith("pretrained=X,") and "peft=A" in C4.margs("A", "X")
    assert C4.probe_ok([12, 256, 40]) and not C4.probe_ok([12, 257]) and not C4.probe_ok([])
    cells = [dict(name=f"lang__{s}__b10__s{k}", selector=s, seed=k, subset="x") for s in C4.SELECTORS for k in C4.SEEDS]
    jobs = C4.build_flores_cap_jobs(cells, ["ceb", "hau"])
    assert len(jobs) == 10 and jobs["flores256:base"]["adapter"] is None
    assert all(j["kind"] == "flores_cap" and j["deps"] == [] and j["group"] == "C4-chrF" for j in jobs.values())
    assert jobs["flores256:lang__random__b10__s1"]["adapter"].endswith("/c4/checkpoints/lang__random__b10__s1")
    # chrF comes from flores_cap256 only; the uncapped run is kept as chrf_uncapped_*
    root = tmp_path / "eval"
    def put(sub, v):
        d = root / "metrics" / "lm_eval" / "lang__random__b10__s0" / sub / "m"
        os.makedirs(d, exist_ok=True)
        json.dump({"results": {"flores_eng_ceb": {"chrf,none": v}}}, open(d / "results_x.json", "w"))
    put("flores", 3.0)
    r = C4.collect_cell("lang__random__b10__s0", ["ceb"], root=str(root))
    assert r["chrf_eng_ceb"] is None and r["chrf_uncapped_eng_ceb"] == 3.0 and r["chrf_eng_to_xx"] is None
    put(C4.FLORES_CAPPED, 21.0)
    r = C4.collect_cell("lang__random__b10__s0", ["ceb"], root=str(root))
    assert r["chrf_eng_ceb"] == 21.0 and r["chrf_uncapped_eng_to_xx"] == 3.0


def test_freeze_family_contrasts_and_llama_parse(tmp_path):
    import pandas as pd
    from audit.paper import tables as T
    src = tmp_path / "m.csv"
    pd.DataFrame({"model": ["Qwen3-8B-Base"] * 4 + ["Gemma-3-4B-pt (paper table)"] * 4,
                  "selector": ["Base", "Random", "PPL-low", "Judge"] * 2,
                  "Held-out ppl ↓": ["65.021", "47.325 ± 0.506", "70.176 ± 0.477", "51.794 ± 0.348",
                                     "39.31", "27.94 ± 0.01", "37.31 ± 0.88", "30.46 ± 0.11"]}).to_csv(src, index=False)
    f = T.family_contrasts(str(src)).set_index("Family")
    assert list(f.index) == ["Gemma-3", "Qwen3"]                                   # paper order
    q, g = f.loc["Qwen3"], f.loc["Gemma-3"]
    assert abs(q["Judge vs. Random"].roles["main"] - 100 * (51.794 / 47.325 - 1)) < 1e-9 and str(q["Judge vs. Random"]) == "9.4"
    assert str(q["Random gain over base"]) == "27.2" and str(q["PPL-low vs. Random"]) == "48.3"
    assert str(q["PPL-low vs. base (points)"]) == "5.16" and str(g["PPL-low vs. base (points)"]) == "-2.00"
    assert T.parse_pm("26.259 ± 0.344").roles == {"main": 26.259, "sd": 0.344}
    assert T.parse_pm("not run (C2 scope)") == T.MISSING
    from audit.paper.table_diff import label_map
    assert label_map()["tab:llama"] == ["tab_llama", "tab_llama_only"] and label_map()["tab:families"] == ["tab_families"]


# --------------------------------------------------------------------------- RELEASE: subset ids + anonymity scan
def test_release_subset_inventory_hashes():
    """Every shipped subset whose id hash was recorded at training time matches it; MISSING rows ship no file."""
    import collections
    from audit.release import subset_ids as S
    local = S.local_id_lists()
    inv, _ = S.build_inventory(local)
    for r in inv:
        if r["status"] == "SHIPPED" and r["ids_sha_recorded"]:
            assert r["ids_sha"] == r["ids_sha_recorded"], r
        if r["status"] == "MISSING":
            assert r["file"] is None and r["ids_sha"] is None
        if r["ids_sha"]:
            assert S.ids_sha(local[r["ids_sha"]]["ids"]) == r["ids_sha"] and local[r["ids_sha"]]["pool"] == r["pool"]
    c = collections.Counter(r["step"] for r in inv if r["status"] == "SHIPPED")
    assert c["R4"] == 19 and c["C2b"] == 6 and c["C2"] == 6 and c["C4"] == 6 and c["B6"] == 6
    assert S.ids_sha(["b", "a"]) == S.ids_sha(["a", "b"])


def test_release_scan_catches_probes_and_reviews_only_listed_hits(tmp_path):
    from audit.release.build_release import scan
    p = tmp_path / "f.py"
    p.write_text("x = 'someone@example.org'\ny = '/home/alice/run'\nz = 'Zed-Host'\nw = '~/.cache/hf'\nv = '~/work'\n", encoding="utf-8")
    fl = scan([(str(p), "rel/audit/labels/relabel.py")], ["zed-host"])
    got = {(f["pattern"], f["match"], f["reviewed"]) for f in fl}
    assert ("email", "someone@example.org", "no") in got and ("unix_home_path", "/home/alice", "no") in got
    assert ("term:1", "Zed-Host", "no") in got                                   # local terms match in any case
    assert ("tilde_path", "~/.cache", "yes") in got and ("tilde_path", "~/work", "no") in got
