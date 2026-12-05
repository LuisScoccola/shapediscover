from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
import torch

from shapediscover import ShapeDiscover, fuzzy_cover_persistence
from shapediscover.fuzzy_cover import fuzzy_cover_to_filtered_complex


@pytest.mark.parametrize("clique_complex", [False, True])
def test_single_cover_element_has_an_essential_component(clique_complex):
    cover = np.ones((2, 1))
    estimator = ShapeDiscover(n_cover=1)
    estimator.cover_ = cover
    estimator.fit_persistence(max_dimension=0, clique_complex=clique_complex)
    np.testing.assert_array_equal(estimator.persistence_diagram_[0], [[0, np.inf]])
    assert fuzzy_cover_persistence(cover, max_dimension=0, clique_complex=clique_complex) == [
        (0, (-1.0, np.inf))
    ]


@pytest.mark.parametrize("log_rescaling", [False, True])
@pytest.mark.parametrize("cover", [np.eye(4) + np.roll(np.eye(4), 1, axis=0), 1 - np.eye(4)])
def test_empty_common_intersection_does_not_kill_a_class(cover, log_rescaling):
    dimension = int(cover.sum(axis=0)[0] - 1)
    options = dict(max_dimension=dimension, log_rescaling=log_rescaling)
    birth = 0.0 if log_rescaling else -1.0
    assert [bar for dim, bar in fuzzy_cover_persistence(cover.T, **options) if dim == dimension] == [(birth, np.inf)]

    filled = np.column_stack((cover, np.full(4, 0.5)))
    death = -np.log(0.5) if log_rescaling else -0.5
    assert [bar for dim, bar in fuzzy_cover_persistence(filled.T, **options) if dim == dimension] == [(birth, death)]


@pytest.mark.parametrize("clique_complex", [False, True])
def test_pairwise_intersections_need_not_share_a_sample(clique_complex):
    estimator = ShapeDiscover()
    estimator.cover_ = np.array([[1, 0, 1, 0], [1, 0, 0, 1], [0, 0, 1, 1]])
    estimator.fit_persistence(clique_complex=clique_complex)
    simplices = {tuple(simplex) for simplex, _ in estimator.simplex_tree_.get_filtration()}
    vertices_and_edges = {(0,), (2,), (3,), (0, 2), (0, 3), (2, 3)}
    assert simplices == (vertices_and_edges | {(0, 2, 3)} if clique_complex else vertices_and_edges)
    assert {tuple(simplex) for dimension in estimator.nerve_.cut(1) for simplex in dimension} == simplices
    np.testing.assert_array_equal(estimator.persistence_diagram_[0], [[0, np.inf]])
    assert estimator.persistence_diagram_[1].tolist() == ([] if clique_complex else [[0, np.inf]])


def test_clique_birth_uses_the_smallest_edge_birth():
    estimator = ShapeDiscover()
    estimator.cover_ = np.array([[1, 0, 0.8, 0], [1, 0, 0, 0.7], [0, 0, 1, 0.6]])
    estimator.fit_persistence(clique_complex=True)

    assert (0, 2, 3) in {tuple(simplex) for simplex in estimator.nerve_.cut(0.6)[2]}
    assert not len(estimator.nerve_.cut(np.nextafter(0.6, 1))[2])
    assert estimator.simplex_tree_.filtration([0, 2, 3]) == pytest.approx(-np.log(0.6))


def test_networkx_export_preserves_edges_and_isolated_vertices():
    pytest.importorskip("networkx")
    cover = np.array([[1, 0], [1, 0], [0, 1]])
    graph = fuzzy_cover_to_filtered_complex(cover).to_networkx_graph(0.5)
    assert set(graph.nodes) == {0, 1, 2}
    assert set(graph.edges) == {(0, 1)}


@pytest.mark.parametrize("clique_complex", [False, True])
@pytest.mark.parametrize("dimension", [True, np.array(1), np.bool_(True), torch.tensor(1), -1])
def test_persistence_accepts_upstream_dimension_inputs(clique_complex, dimension):
    cover = np.eye(4) + np.roll(np.eye(4), 1, axis=0)
    estimator = ShapeDiscover()
    estimator.cover_ = cover
    options = dict(clique_complex=clique_complex)
    expected = fuzzy_cover_persistence(cover, max_dimension=int(dimension), **options)
    assert fuzzy_cover_persistence(cover, max_dimension=dimension, **options) == expected
    estimator.fit_persistence(max_dimension=int(dimension), **options)
    expected = [level.tolist() for level in estimator.persistence_diagram_]
    estimator.fit_persistence(max_dimension=dimension, **options)
    assert [level.tolist() for level in estimator.persistence_diagram_] == expected


@pytest.mark.parametrize("dimension", [Decimal(1), Fraction(1), torch.tensor(1.0)])
def test_standalone_clique_persistence_preserves_expansion_inputs(dimension):
    cover = np.eye(4) + np.roll(np.eye(4), 1, axis=0)
    expected = fuzzy_cover_persistence(cover, max_dimension=1, clique_complex=True)
    assert fuzzy_cover_persistence(cover, max_dimension=dimension, clique_complex=True) == expected


def test_requested_dimension_excludes_unrequested_top_dimensional_bars():
    cover = np.eye(4) + np.roll(np.eye(4), 1, axis=0)
    bars = fuzzy_cover_persistence(cover.T, max_dimension=0)
    assert bars == [(0, (-1.0, np.inf))]
