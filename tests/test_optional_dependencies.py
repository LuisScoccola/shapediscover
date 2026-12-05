import matplotlib.pyplot as plt
import numpy as np
import pytest

from shapediscover import ShapeDiscover, plot_nerve
from shapediscover.filtered_complex import FilteredComplex
from synthetic_data import sphere


def test_fuzzy_clustering_returns_finite_cover():
    pytest.importorskip("skfuzzy")
    points = sphere(100, 2)
    cover = ShapeDiscover(
        n_cover=4, n_max_iter=0, initialization_algorithm="spectral_fuzzy_clustering"
    ).fit(points).cover_

    assert cover.shape == (len(points), 4)
    assert np.isfinite(cover).all()


def test_graph_nn_returns_finite_cover():
    pytest.importorskip("torch_geometric")
    points = sphere(100, 2)
    model = ShapeDiscover(
        n_cover=4, graph_algorithm="knn", model="graph_nn",
        initialization_algorithm="random", n_max_iter=1,
    )
    model.fit(points)

    assert model.cover_.shape == (len(points), 4)
    assert np.isfinite(model.cover_).all()


def test_graph_export_explains_missing_networkx(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "networkx", None)
    with pytest.raises(ImportError, match=r"Install shapediscover\[viz\]"):
        FilteredComplex([], []).to_networkx_graph(threshold=0.5)


def test_static_nerve_plot_returns_figure():
    pytest.importorskip("networkx")
    cover = np.array([[1., 1., 0.], [0., 1., 1.], [1., 0., 1.]])
    figure = plot_nerve(cover.T, threshold=0.5)
    try:
        assert len(figure.axes) == 1
    finally:
        plt.close(figure)
