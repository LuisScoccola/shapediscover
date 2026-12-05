from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import get_tags
from sklearn.utils.estimator_checks import check_estimator
from sklearn.utils.validation import check_is_fitted

from shapediscover import ShapeDiscover


POINTS = np.random.default_rng(13).normal(size=(24, 3))


def test_check_estimator():
    check_estimator(ShapeDiscover(n_cover=2, knn=3, n_max_iter=1, initialization_algorithm="kmeans"))


def test_default_fit_as_final_pipeline_step(capsys):
    weights = [1, 10, 1, 10]
    original = ShapeDiscover(loss_weights=weights)
    assert original.get_params()["loss_weights"] is weights
    pipeline = make_pipeline(StandardScaler(), clone(original).set_params(random_state=3))
    assert pipeline.fit(POINTS) is pipeline
    fitted = pipeline[-1]
    assert fitted.random_state == 3
    assert fitted.cover_.shape == (len(POINTS), 10)
    assert np.isfinite(fitted.cover_).all()
    assert not hasattr(fitted, "transform") and not hasattr(fitted, "fit_transform")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("graph, model, accepts", [
    ("umap", "set_function", True), ("umap", "graph_nn", True),
    ("umap", "pointcloud_nn", False), ("knn", "set_function", False),
])
def test_sparse_input_tag(graph, model, accepts):
    estimator = ShapeDiscover(graph_algorithm=graph, model=model)
    assert get_tags(estimator).input_tags.sparse is accepts
    if not accepts:
        with pytest.raises(TypeError, match="(?i)sparse"):
            estimator.fit(csr_matrix(POINTS))


def test_small_input_requires_enough_samples_for_clustering():
    estimator = ShapeDiscover(n_cover=3, n_max_iter=0)
    with pytest.raises(ValueError, match="n_cover=3 cannot exceed n_samples=1"):
        estimator.fit(POINTS[:1])
    with pytest.raises(ValueError, match="n_cover=3 cannot exceed n_samples=2"):
        estimator.fit(POINTS[:2])
    estimator.set_params(initialization_algorithm="random").fit(POINTS[:2])
    assert estimator.cover_.shape == (2, 3)


def test_spectral_fuzzy_clustering_allows_more_cover_elements_than_samples():
    pytest.importorskip("skfuzzy")
    points = POINTS[:20]
    estimator = ShapeDiscover(
        n_cover=21, knn=3, graph_algorithm="knn",
        initialization_algorithm="spectral_fuzzy_clustering", n_max_iter=0,
    ).fit(points)

    assert estimator.cover_.shape == (len(points), 21)
    assert np.isfinite(estimator.cover_).all()


def test_persistence_requires_a_fit():
    with pytest.raises(NotFittedError):
        ShapeDiscover().fit_persistence()


def test_refit_replaces_metadata_and_clears_derived_state():
    import pandas as pd

    model = ShapeDiscover(n_cover=2, knn=2, graph_algorithm="knn", initialization_algorithm="kmeans", n_max_iter=1)
    points = pd.DataFrame(POINTS, columns=["x", "y", "z"])
    model.fit(points)
    np.testing.assert_array_equal(model.feature_names_in_, points.columns)
    assert model.n_features_in_ == 3
    assert hasattr(model, "initialization_precover_")
    assert model.fit_persistence() is model
    assert model.simplex_tree_ is not None

    model.set_params(initialization_algorithm="random")
    assert model.fit(POINTS[:, :2]) is model
    assert model.n_features_in_ == 2
    for name in ("feature_names_in_", "initialization_precover_", "nerve_", "simplex_tree_", "persistence_diagram_",
                 "gudhi_persistence_diagram_"):
        assert not hasattr(model, name)


def test_mixed_dataframe_columns_match_array_and_clear_feature_names():
    import pandas as pd

    model = ShapeDiscover(n_cover=3, knn=3, graph_algorithm="knn", initialization_algorithm="random", n_max_iter=1)
    expected = model.fit(POINTS).cover_.copy()
    model.fit(pd.DataFrame(POINTS, columns=["x", "y", "z"]))
    np.testing.assert_array_equal(model.feature_names_in_, ["x", "y", "z"])

    points = pd.DataFrame(POINTS, columns=["x", 1, 2])
    model.fit(points)

    np.testing.assert_array_equal(model.cover_, expected)
    assert model.n_features_in_ == POINTS.shape[1]
    assert not hasattr(model, "feature_names_in_")
    np.testing.assert_array_equal(points.columns, np.array(["x", 1, 2], dtype=object))


def test_failed_refit_keeps_the_previous_fit():
    model = ShapeDiscover(n_cover=3, knn=3, graph_algorithm="knn", initialization_algorithm="kmeans", n_max_iter=0)
    bad_input = np.zeros((2, 4))
    with pytest.raises(ValueError, match="n_cover"):
        model.fit(bad_input)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)

    model.fit(POINTS[:, :2]).fit_persistence()
    cover = model.cover_
    graph = model.graph_
    nerve = model.nerve_
    with pytest.raises(ValueError, match="n_cover"):
        model.fit(bad_input)

    check_is_fitted(model)
    assert model.n_features_in_ == 2
    assert model.cover_ is cover
    assert model.graph_ is graph
    assert model.nerve_ is nerve


@pytest.mark.parametrize("previous_fit", [False, True])
@pytest.mark.parametrize("initialization, target", [
    ("kmeans", "shapediscover.shapediscover._optimize"),
    ("spectral_clustering", "shapediscover.weighted_graph.sp.sparse.linalg.eigsh"),
], ids=["optimization", "spectral-initialization"])
def test_interrupted_fit_restores_estimator_state(monkeypatch, previous_fit, initialization, target):
    model = ShapeDiscover(n_cover=3, knn=3, graph_algorithm="knn", initialization_algorithm=initialization, n_max_iter=0)
    if previous_fit:
        model.fit(POINTS[:12, :2]).fit_persistence()
    state = model.__dict__.copy()
    interrupt = KeyboardInterrupt()

    def interrupt_fit(*args, **kwargs):
        raise interrupt

    monkeypatch.setattr(target, interrupt_fit)
    with pytest.raises(KeyboardInterrupt) as caught:
        model.fit(POINTS[:18])

    assert caught.value is interrupt
    assert model.__dict__.keys() == state.keys()
    assert all(model.__dict__[key] is value for key, value in state.items())
    if previous_fit:
        check_is_fitted(model)
    else:
        with pytest.raises(NotFittedError):
            check_is_fitted(model)


@pytest.mark.parametrize("options", [
    {"n_cover": 0}, {"knn": 1.5}, {"n_max_iter": 1.5}, {"loss_weights": (1, 2)},
    {"loss_weights": (1, 2, 3, np.inf)}, {"loss_weights": (1, 2, 3, Decimal("NaN"))},
    {"loss_weights": (1, 2, 3, 10**1000)}, {"loss_weights": (1, 2, 3, "4")},
    {"loss_weights": (1, 2, 3, 4 + 0j)}, {"graph_algorithm": "other"},
    {"initialization_algorithm": "other"}, {"model": "other"}, {"random_state": "other"},
])
def test_parameter_validation_occurs_at_fit(options):
    estimator = clone(ShapeDiscover(**options))
    with pytest.raises(ValueError):
        estimator.fit(POINTS)


@pytest.mark.parametrize("weights", (
    (Fraction(1, 3), 10, 1, 10),
    (Decimal("0.5"), 10, 1, 10),
    (np.bool_(True), 10, 1, 10),
    (np.longdouble("0.25"), 10, 1, 10),
    (torch.tensor(0.25, requires_grad=True), 10, 1, 10),
    (torch.tensor([0.25]), torch.tensor([[10]]), 1, 10),
    torch.tensor([0.25, 10, 1, 10], requires_grad=True),
))
def test_real_scalar_loss_weights(weights):
    estimator = ShapeDiscover(n_cover=3, knn=3, graph_algorithm="knn", n_max_iter=1, initialization_algorithm="kmeans")
    expected_weights = tuple(float(w.item() if isinstance(w, torch.Tensor) else w) for w in weights)
    expected = estimator.set_params(loss_weights=expected_weights).fit(POINTS).cover_.copy()
    actual = estimator.set_params(loss_weights=weights).fit(POINTS).cover_
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("steps", [False, True, np.array(0), np.array(1), torch.tensor(1), -1])
def test_iterations_handle_index_inputs_and_negative_counts(steps):
    model = ShapeDiscover(n_cover=3, knn=3, graph_algorithm="knn", initialization_algorithm="random")
    expected = model.set_params(n_max_iter=max(0, int(steps))).fit(POINTS).cover_.copy()
    actual = model.set_params(n_max_iter=steps).fit(POINTS).cover_
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("weights", [
    np.array([[1], [10], [1], [10]]), torch.tensor([[1], [10], [1], [10]]), [[1], [10], [1], [10]],
])
def test_column_weights_are_ignored_only_without_optimization(weights):
    model = ShapeDiscover(n_cover=3, knn=3, graph_algorithm="knn", initialization_algorithm="kmeans", n_max_iter=0)
    expected = model.fit(POINTS).cover_.copy()
    actual = model.set_params(loss_weights=weights).fit(POINTS).cover_
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="loss_weights"):
        model.set_params(n_max_iter=1).fit(POINTS)


@pytest.mark.parametrize("weight", (Decimal("1e400"), Decimal("NaN"), float("inf")))
def test_initialization_only_fit_accepts_weights_unused_by_optimization(weight):
    estimator = ShapeDiscover(n_cover=3, knn=3, graph_algorithm="knn", initialization_algorithm="kmeans", n_max_iter=0)
    expected = estimator.fit(POINTS).cover_.copy()

    estimator.set_params(loss_weights=(weight, 10, 1, 10)).fit(POINTS)

    assert np.isfinite(estimator.cover_).all()
    np.testing.assert_array_equal(estimator.cover_, expected)
