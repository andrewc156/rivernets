import networkx as nx
import numpy as np

from graph_penalty_experiments import (
    confluence_penalties,
    huber_reach_geometry,
    prepare_huber_moments,
    solve_huber,
)


def test_confluence_keeps_mixture_penalty_and_halves_tributary_contrast():
    graph = nx.DiGraph([(1, 3), (2, 3)])
    nx.set_node_attributes(graph, {1: 1.0, 2: 3.0}, "upstream_area_km2")
    pairwise, relaxed = confluence_penalties(graph, graph, [1, 2, 3])
    difference = np.array([4.0, 0.0, 1.0])
    mixture_error = np.array([1.0, 1.0, 0.0])
    assert np.isclose(difference @ relaxed @ difference, 0.5 * difference @ pairwise @ difference)
    assert np.isclose(mixture_error @ relaxed @ mixture_error, mixture_error @ pairwise @ mixture_error)
    assert np.linalg.eigvalsh(relaxed).min() > -1e-10


def test_huber_matches_quadratic_at_small_differences_and_relaxes_large_ones():
    graph = nx.DiGraph([(1, 2)])
    geometry = huber_reach_geometry(graph, [1, 2])
    tm = {"q": 1, "qmean": {1: np.ones(1), 2: np.ones(1)}, "mean_y": {1: 10.0, 2: 0.0},
          "A11": np.array([[2.0]]), "rb": np.array([10.0]), "mean_x": [], "std_x": []}
    moments = prepare_huber_moments(tm, geometry, [1, 2])
    quadratic = solve_huber(tm, moments, 1.0, 1.0, 100.0)
    robust = solve_huber(tm, moments, 1.0, 1.0, 0.25)
    np.testing.assert_allclose(quadratic["beta"] + quadratic["g"], [20 / 3, 10 / 3])
    np.testing.assert_allclose(robust["beta"] + robust["g"], [8.75, 1.25], atol=1e-6)
