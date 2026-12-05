import numpy as np
import pytest

from shapediscover import FuzzyCoverPersistence, ShapeDiscover
from shapediscover.fuzzy_cover import fuzzy_cover_to_filtered_complex


@pytest.mark.parametrize("clique_complex", [False, True])
def test_single_cover_element_has_an_essential_component(clique_complex):
    cover = np.ones((1, 2))
    estimator = ShapeDiscover(n_cover=1)
    estimator.cover_ = cover
    estimator.fit_persistence(max_dimension=0, clique_complex=clique_complex, verbose=False)
    np.testing.assert_array_equal(estimator.persistence_diagram_[0], [[0, np.inf]])
    assert FuzzyCoverPersistence(max_dimension=0, clique_complex=clique_complex).fit_transform(cover) == [
        (0, (-1.0, np.inf))
    ]


@pytest.mark.parametrize("log_rescaling", [False, True])
@pytest.mark.parametrize("cover", [np.eye(4) + np.roll(np.eye(4), 1, axis=0), 1 - np.eye(4)])
def test_empty_common_intersection_does_not_kill_a_class(cover, log_rescaling):
    dimension = int(cover.sum(axis=0)[0] - 1)
    persistence = FuzzyCoverPersistence(max_dimension=dimension, log_rescaling=log_rescaling)
    birth = 0.0 if log_rescaling else -1.0
    assert [bar for dim, bar in persistence.fit_transform(cover) if dim == dimension] == [(birth, np.inf)]

    filled = np.column_stack((cover, np.full(4, 0.5)))
    death = -np.log(0.5) if log_rescaling else -0.5
    assert [bar for dim, bar in persistence.fit_transform(filled) if dim == dimension] == [(birth, death)]


def test_networkx_export_preserves_edges_and_isolated_vertices():
    pytest.importorskip("networkx")
    cover = np.array([[1, 0], [1, 0], [0, 1]])
    graph = fuzzy_cover_to_filtered_complex(cover).to_networkx_graph(0.5)
    assert set(graph.nodes) == {0, 1, 2}
    assert set(graph.edges) == {(0, 1)}


def test_requested_dimension_excludes_unrequested_top_dimensional_bars():
    cover = np.eye(4) + np.roll(np.eye(4), 1, axis=0)
    bars = FuzzyCoverPersistence(max_dimension=0).fit_transform(cover)
    assert bars == [(0, (-1.0, np.inf))]
