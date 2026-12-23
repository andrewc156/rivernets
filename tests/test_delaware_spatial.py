"""Check the accelerated outer and inner masks against real model refits."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from delaware.connectivity import closest, river_distances
from delaware.model import Moments, Network, Setting, grid_scores, train_data
from delaware.spatial import (
    ReachStats, ablation_features, inner_grid, partitions, select_settings, smoothers,
)
from delaware.study import Case


@pytest.mark.parametrize("hidden", [[0], [0, 1, 2], [5, 6]])
def test_nested_sweep_matches_explicit_deletion(hidden):
    # A path with a latent junction, a two-station component and an isolate.
    nodes = pd.DataFrame(dict(node=list("abcdefghj"), kind="paper", area_km2=np.arange(1., 10.),
                              slope=np.linspace(0.001, 0.1, 9)))
    edges = pd.DataFrame(dict(up=list("abjcdf"),
                              down=list("bjcdeg"), km=[2., 1., 4., 3., 1., 2.]))
    edges["weight_node"] = edges.up
    network = Network.build(nodes, edges)
    node = np.repeat(np.arange(8), [1, 4, 2, 5, 3, 4, 3, 1])
    rng = np.random.default_rng(2026)
    x = np.column_stack([rng.normal(size=len(node)), node / 1000., node == 1])
    y = x @ [0.7, 1050, 0.03] + rng.normal(size=len(node))
    stats = ReachStats.build(x, y, node)
    lambdas, ridges = (0.0001, 1., 100.), (0.03, 10.)
    matrices = smoothers(network, stats.ids, lambdas)
    keep = ~np.isin(stats.ids, hidden)
    features = {"first": [0], "terrain": [1, 0, 2]}
    fast = dict(inner_grid(stats, keep, matrices, features, ridges))
    direct = Counter()
    for i in stats.ids[keep]:
        train = ~np.isin(node, [*hidden, i])
        valid = node == i
        scale, center, tm = train_data(x[train], y[train], node[train], network)
        vm = Moments.build(scale.transform(x[valid]), y[valid] - center, node[valid], len(nodes))
        direct.update(dict(grid_scores(tm, vm, network, features, lambdas, ridges)))
    assert fast.keys() == direct.keys()
    for key, val in fast.items():
        assert val == pytest.approx(direct[key]/keep.sum(), abs=1e-7, rel=1e-7)


def test_outer_partitions_hold_out_whole_groups():
    ids = np.arange(9)
    hucs = np.array(["A"]*4 + ["B"]*2 + ["C"]*3)
    splits = list(partitions(ids, hucs))
    for split in ("single", "huc8"):
        hidden = np.concatenate([idx for s, _, idx in splits if s == split])
        np.testing.assert_array_equal(sorted(hidden), ids)
    for split, label, idx in splits:
        if split == "huc8":
            assert (hucs[idx] == label).all() and (hucs == label).sum() == len(idx)
        elif split == "three":
            assert len(set(idx)) == 3


def test_poster_removals_preserve_all_other_predictors_and_retune_separately():
    case = Case("poster_oxygen", target="oxygen", sensors=("temperature", "sc"), poster=True)
    features = {"terrain_K4": list(range(13)), "season_K4": list(range(3, 13))}
    variants = ablation_features(case, features)
    assert variants["full"] == features["terrain_K4"]
    assert variants["annual"] == [0, 1, 2, 11, 12]
    for key, drop in [("temperature", 11), ("sc", 12), ("slope", 2), ("log_area", 1), ("elevation_m", 0)]:
        assert variants[key] == [k for k in range(13) if k != drop]
    grid = {Setting("full", "unit", 1., 1.): 5., Setting("full", "area", 1., 10.): 4.,
            Setting("full", "none", 0., 1.): 3., Setting("annual", "unit", 0.1, 10.): 2.,
            Setting("annual", "none", 0., 10.): 1.}
    selected = select_settings(grid, ablate=True)
    assert selected["graph"] == Setting("full", "none", 0., 1.)
    assert selected["full"] == Setting("full", "area", 1., 10.)
    assert selected["annual"] == Setting("annual", "unit", 0.1, 10.)
    assert select_settings(grid)["ridge"] == Setting("annual", "none", 0., 10.)


def test_nearest_training_reach_excludes_held_groups_and_keeps_unlabeled_links():
    nodes = pd.DataFrame(dict(node=list("abcdxefg"), kind=["paper"]*7 + ["tributary"]))
    edges = pd.DataFrame(dict(up=list("axcdge"), down=list("xbbxaf"), km=[1., 2., 4., 3., .1, 6.]))
    distance = river_distances(nodes, edges)
    huc = pd.Series(["A", "A", "B", "A", "C", "C"], index=list("abcdef"))
    linked = closest(distance, huc)
    assert "g" not in distance.index
    assert linked.loc["a", "nearest_single"] == "b"
    assert linked.loc["a", "km_single"] == 3.
    assert linked.loc["a", "nearest_huc8"] == "c"
    assert linked.loc["a", "km_huc8"] == 7.
    assert linked.loc["e", "group"] == "lost"
    assert pd.isna(linked.loc["e", "km_huc8"])
    isolated = closest(distance, huc.drop("f"))
    assert isolated.loc["e", "group"] == "isolated"
    assert pd.isna(isolated.loc["e", "nearest_single"])
