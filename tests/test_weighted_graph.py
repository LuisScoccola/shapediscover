import numpy as np
import pytest
from scipy.sparse import csr_matrix

from shapediscover import ShapeDiscover
from shapediscover.weighted_graph import WeightedGraph, graph_from_pointcloud


def neighbor_rows(graph):
    neighbors, offsets = graph.efficient_adjacency_list()
    return [neighbors[start:end].tolist() for start, end in offsets]


@pytest.mark.parametrize("algorithm", ["knn", "umap"])
def test_neighbor_rows_match_graph(algorithm):
    graph = graph_from_pointcloud(np.arange(5.0)[:, None], 2, algorithm)
    matrix = graph.adjacency_matrix()
    expected = [matrix[[i], :].nonzero()[1].tolist() for i in range(5)]
    assert neighbor_rows(graph) == expected
    assert np.all(matrix.diagonal() == 0)
    assert all(expected)


def test_direct_graph_lists_neighbors_of_isolated_vertices():
    graph = WeightedGraph(csr_matrix(([2, 2], ([0, 1], [1, 0])), shape=(3, 3)))
    neighbors, _ = graph.efficient_adjacency_list()
    neighbors[0] = 0
    assert neighbor_rows(graph) == [[1], [0], []]


@pytest.mark.parametrize("has_edge", [False, True])
def test_coboundary_keeps_isolated_vertex_columns(has_edge):
    matrix = csr_matrix([[0, 2, 0], [2, 0, 0], [0, 0, 0]]) if has_edge else csr_matrix((3, 3))
    coboundary, weights = WeightedGraph(matrix).coboundary_matrix_and_edge_weights()
    assert coboundary.shape == (int(has_edge), 3)
    np.testing.assert_array_equal(weights, [2] if has_edge else [])


def test_coboundary_preserves_edge_order_weights_and_orientation():
    matrix = csr_matrix(
        (np.array([3, 2, 5, 2, 3, 5], dtype=np.float32),
         [2, 1, 2, 0, 0, 1], [0, 2, 4, 6, 6]),
        shape=(4, 4),
    )
    coboundary, weights = WeightedGraph(matrix).coboundary_matrix_and_edge_weights()
    assert coboundary.shape == (3, 4)
    assert weights.dtype == coboundary.dtype == np.float64
    np.testing.assert_array_equal(weights, [3, 2, 5])
    np.testing.assert_array_equal(coboundary.row, [0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(coboundary.col, [0, 2, 0, 1, 1, 2])
    np.testing.assert_array_equal(coboundary.data, [1, -1, 1, -1, 1, -1])


def test_edgeless_graph_fit_is_finite():
    estimator = ShapeDiscover(n_cover=2, knn=1, graph_algorithm="knn", initialization_algorithm="kmeans", n_max_iter=1)
    estimator.fit(np.arange(5.0)[:, None])
    assert np.isfinite(estimator.cover_).all()
    assert np.isfinite(np.asarray(estimator.main_optimization_losses_[-1])).all()


def test_knn_uses_requested_metric():
    points = np.array([[0, 0], [3, 0], [2, 2]])
    euclidean = graph_from_pointcloud(points, 2, metric="euclidean")
    manhattan = graph_from_pointcloud(points, 2, metric="manhattan")
    assert euclidean.adjacency_matrix()[0, 1] == 0
    assert manhattan.adjacency_matrix()[0, 1] == 1


def test_umap_neighbor_count_cannot_exceed_sample_count():
    with pytest.raises(ValueError):
        graph_from_pointcloud(np.arange(5.0)[:, None], 6, "umap")


def test_knn_tied_points_have_no_self_neighbors():
    graph = graph_from_pointcloud(np.zeros((5, 2)), 3)
    assert all(i not in row for i, row in enumerate(neighbor_rows(graph)))
    assert np.all(graph.adjacency_matrix().diagonal() == 0)


def test_umap_one_neighbor_excludes_self():
    graph = graph_from_pointcloud(np.arange(5.0)[:, None], 1, "umap")
    assert graph.adjacency_matrix().nnz == 0
    assert neighbor_rows(graph) == [[], [], [], [], []]


@pytest.mark.parametrize("algorithm", ["umap", "knn"])
def test_default_neighbor_count_accepts_eight_samples(algorithm):
    points = np.random.default_rng(17).normal(size=(8, 2))
    estimator = ShapeDiscover(n_cover=3, graph_algorithm=algorithm, initialization_algorithm="kmeans", n_max_iter=0)
    estimator.fit(points)
    assert estimator.graph_.n_vertices() == len(points)
    assert np.isfinite(estimator.cover_).all()


def test_neighbor_count_rejects_oversized_fractions():
    points = np.random.default_rng(17).normal(size=(8, 2))
    estimator = ShapeDiscover(n_cover=3, knn=15.5, initialization_algorithm="kmeans", n_max_iter=0)
    with pytest.raises(ValueError, match="knn must be an integer"):
        estimator.fit(points)


@pytest.mark.parametrize("initialization", ("random", "kmeans"))
@pytest.mark.parametrize("graph", ("umap", "knn"))
def test_single_sample_fit(initialization, graph):
    estimator = ShapeDiscover(n_cover=1, initialization_algorithm=initialization, graph_algorithm=graph)
    estimator.fit(np.array([[1.0, 2.0]]))
    np.testing.assert_array_equal(estimator.cover_, [[1.0]])
