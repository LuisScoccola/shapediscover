import numpy as np
import pytest
from scipy.sparse import csr_matrix

from shapediscover import ShapeDiscover


def fit(points, **kwargs):
    options = dict(n_cover=2, knn=2, graph_algorithm="knn", initialization_algorithm="kmeans", n_max_iter=1)
    model = ShapeDiscover(**(options | kwargs))
    model.fit(points, verbose=False, plot_loss_curve=False)
    return model


def test_fit_accepts_lists():
    model = fit(np.arange(8.0)[:, None].tolist())
    assert model.cover_.shape == (2, 8)


@pytest.mark.parametrize("points", [np.ones((8, 1)), np.repeat([[0.0], [1.0]], 4, axis=0)])
def test_kmeans_keeps_requested_cover_size_on_duplicate_points(points):
    with pytest.warns(UserWarning, match="Number of distinct clusters"):
        model = fit(points, n_cover=3)
    assert model.cover_.shape == (3, len(points))
    assert np.isfinite(model.cover_).all()


def test_fit_accepts_csr_with_umap():
    points = csr_matrix(np.random.default_rng(5).normal(size=(24, 3)))
    model = fit(points, n_cover=3, knn=3, graph_algorithm="umap", initialization_algorithm="random")
    assert model.cover_.shape == (3, 24)
    assert np.isfinite(model.cover_).all()


@pytest.mark.parametrize("weights", [[0, 0, 0, 0], [0, 0, 1, 0]])
def test_no_active_loss_has_zero_gradient(weights):
    model = fit(np.arange(8.0)[:, None], loss_weights=weights, n_cover=1)
    assert model.main_optimization_losses_[-1] == [[0, 0]]
    assert np.isfinite(model.cover_).all()


class ArrayLike:
    def __init__(self, data):
        self.data = data
        self.shape = data.shape

    def __array__(self, dtype=None, copy=None):
        return np.array(self.data, dtype=dtype, copy=copy)


class TypedArrayLike(ArrayLike):
    @property
    def dtype(self):
        return self.data.dtype


@pytest.mark.parametrize("graph_algorithm", ["knn", "umap"])
@pytest.mark.parametrize("dtype", ["U", "S"])
@pytest.mark.parametrize("wrap", [np.asarray, ArrayLike, TypedArrayLike])
def test_numeric_strings_match_float_input(graph_algorithm, dtype, wrap):
    points = np.random.default_rng(9).normal(size=(18, 2)).round(4)
    strings = points.astype(dtype)
    expected = fit(points, graph_algorithm=graph_algorithm, knn=5)
    actual = fit(wrap(strings), graph_algorithm=graph_algorithm, knn=5)
    np.testing.assert_array_equal(actual.cover_, expected.cover_)
    np.testing.assert_array_equal(actual.main_optimization_losses_, expected.main_optimization_losses_)

    strings[0, 0] = "not-a-number"
    with pytest.raises(ValueError):
        fit(wrap(strings), graph_algorithm=graph_algorithm, knn=5)
