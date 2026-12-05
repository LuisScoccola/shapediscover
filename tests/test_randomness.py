from contextlib import nullcontext

import numpy as np
import pytest
import torch

from shapediscover import ShapeDiscover
from shapediscover.fuzzy_cover import fuzzy_cover_from_fuzzycmeans


POINTS = np.arange(8.0)[:, None]


def fit_model(seed=0, **kwargs):
    options = dict(n_cover=2, knn=2, graph_algorithm="knn", initialization_algorithm="random", n_max_iter=1)
    model = ShapeDiscover(random_state=seed, **(options | kwargs))
    model.fit(POINTS)
    return model


@pytest.mark.parametrize("model", ["set_function", "pointcloud_nn", "graph_nn"])
def test_fit_preserves_caller_random_streams(model):
    if model == "graph_nn":
        pytest.importorskip("torch_geometric")
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    try:
        np.random.seed(91)
        torch.random.default_generator.manual_seed(82)
        expected = np.random.random(8), torch.rand(8)
        np.random.seed(91)
        torch.random.default_generator.manual_seed(82)
        fit_model(model=model, graph_algorithm="umap")
        np.testing.assert_array_equal(np.random.random(8), expected[0])
        torch.testing.assert_close(torch.rand(8), expected[1], rtol=0, atol=0)
    finally:
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)


@pytest.mark.parametrize("initialization", ["random", "spectral_clustering"])
def test_fit_seed_controls_initialization(initialization, monkeypatch):
    if initialization == "spectral_clustering":
        def fail_eigensolver(*args, **kwargs):
            raise RuntimeError("eigensolver did not converge")

        monkeypatch.setattr("scipy.sparse.linalg.eigsh", fail_eigensolver)
        expectation = pytest.warns(UserWarning, match="Falling back to random initialisation")
    else:
        expectation = nullcontext()
    with expectation:
        first = fit_model(seed=3, initialization_algorithm=initialization, n_max_iter=0)
        second = fit_model(seed=3, initialization_algorithm=initialization, n_max_iter=0)
    np.testing.assert_array_equal(first.cover_, second.cover_)


@pytest.mark.parametrize("steps", [0, 1])
@pytest.mark.parametrize("wrap", [np.array, torch.tensor])
def test_fit_accepts_index_protocol_for_neighbors_cover_size_and_seed(steps, wrap):
    expected = fit_model(seed=3, n_max_iter=steps)
    actual = fit_model(seed=wrap(3), knn=wrap(2), n_cover=wrap(2), n_max_iter=steps)
    np.testing.assert_array_equal(actual.cover_, expected.cover_)


@pytest.mark.parametrize("initializer", [np.array("random"), np.array(["random"])])
def test_fit_accepts_singleton_array_options(initializer):
    actual = fit_model(initialization_algorithm=initializer, graph_algorithm=np.array(["knn"]),
                       model=np.array([["set_function"]]))
    np.testing.assert_array_equal(actual.cover_, fit_model().cover_)


def test_fuzzy_cmeans_seed_is_local():
    pytest.importorskip("skfuzzy")
    state = np.random.get_state()
    try:
        first = fuzzy_cover_from_fuzzycmeans(POINTS, 3, seed=77)
        second = fuzzy_cover_from_fuzzycmeans(POINTS, 3, seed=77)
        actual = np.random.random(8)
        np.random.set_state(state)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(actual, np.random.random(8))
    finally:
        np.random.set_state(state)


def test_spectral_graph_neural_network_fits():
    pytest.importorskip("torch_geometric")
    first = fit_model(seed=4, model="graph_nn", initialization_algorithm="spectral_clustering")
    second = fit_model(seed=4, model="graph_nn", initialization_algorithm="spectral_clustering")
    assert first.cover_.shape == (len(POINTS), 2)
    assert np.isfinite(first.cover_).all()
    np.testing.assert_array_equal(first.cover_, second.cover_)
