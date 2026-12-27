import json

import bm25s
import numpy as np

from analyze import pair_values, summarise
from data import make_texts, swap_profiles
from ranking import BM25, MAX_RANK, gold_ranks, group_normalise, tokenize

RNG = np.random.default_rng(0)


def test_ranks_match_really_building_and_sorting_the_mixed_catalogue():
    n, repeats = 60, 8
    draws = RNG.random((n, repeats))
    # Coarse scores force many ties.
    so, si = RNG.integers(0, 25, (2, n)).astype(float)
    for level in (0, 0.25, 0.5, 1):
        for gold in range(0, n, 5):
            for version in (0, 1):
                got = gold_ranks(gold, (so, si)[version][gold], so, si, draws, level)
                for r in range(repeats):
                    improved = draws[:, r] < level
                    improved[gold] = bool(version)
                    order = np.argsort(-np.where(improved, si, so), kind="stable")
                    assert got[r] == min(list(order).index(gold) + 1, MAX_RANK + 1)


def test_bm25_matches_the_bm25s_library():
    original = ["get weather forecast city", "send email message user", "play music track", "city map search"]
    improved = [t + " extra words about weather city" for t in original]
    query = "weather city music"
    ours = BM25(original, improved, [query])
    for level, corpus in ((0, original), (1, improved)):
        ours.set_catalogue(level)
        lib = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
        lib.index([tokenize(t) for t in corpus], show_progress=False)
        np.testing.assert_allclose(ours.scores([0])[level][0], lib.get_scores(tokenize(query)), rtol=1e-5)


def test_metrics_add_up_to_the_standard_ones():
    # One query with two correct tools at ranks 1 and 4, one query with a single miss.
    ranks = np.array([1, 4, MAX_RANK + 1], np.uint8)
    query = np.array([0, 0, 1])
    values = pair_values(ranks, query)
    ndcg = (1 + 1 / np.log2(5)) / (1 + 1 / np.log2(3))
    assert np.isclose(values["recall@5"].sum() / 2, 0.5)
    assert np.isclose(values["recall@1"].sum() / 2, 0.25)
    assert np.isclose(values["ndcg@10"].sum() / 2, ndcg / 2)


def test_summary_signs_and_offset():
    # Left alone falls 0.50 -> 0.40; improved reaches 0.60; half the tools improved.
    base = np.array([[0.50, 0.55], [0.40, 0.60]])
    s = summarise(base, np.array([0, 0.5]))
    assert np.isclose(s["spillover"][1], -0.10)
    assert np.isclose(s["adopter_gain"][1], 0.10)
    assert np.isclose(s["catalogue_gain"][1], 0)
    assert np.isclose(s["offset_share"][1], 1)


def test_group_normalise_removes_a_constant_bonus():
    s = RNG.random((3, 50))
    a, b = group_normalise(s, s * 2 + 5)
    np.testing.assert_allclose(a, b)
    assert not np.isnan(group_normalise(s * 0, s)[0]).any()  # a query that matches nothing


def test_texts_differ_only_in_the_added_field():
    tool = {"name": "a", "description": "caf\u00e9"}
    profile = {"function": "does a thing", "tags": ["x y"]}
    o, e, f = make_texts(json.dumps(tool), json.dumps({**tool, "tool_profile": profile}))
    assert e.startswith(o[:-1]) and f.startswith(o[:-1])
    assert json.loads(e)["tool_profile"] == profile
    words = json.dumps(profile).split()
    assert len(json.loads(f)["tool_profile"].split()) == len(words)


def test_swapped_text_is_own_original_with_the_donor_profile():
    original = ['{"name": "a"}', '{"name": "long"}']
    expanded = ['{"name": "a", "tool_profile": "P"}', '{"name": "long", "tool_profile": "Q"}']
    assert swap_profiles(original, expanded, [1, 0]) == ['{"name": "a", "tool_profile": "Q"}',
                                                         '{"name": "long", "tool_profile": "P"}']
