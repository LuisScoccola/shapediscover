import numpy as np
import pytest
import torch

from shapediscover import ShapeDiscover
from shapediscover.parametric_fuzzy_cover import PartitionOfUnity
from synthetic_data import sphere


@pytest.mark.parametrize("n_max_iter", [0, 500])
def test_lite_migration_returns_valid_cover(n_max_iter):
    points = sphere(300, 2)
    model = ShapeDiscover(n_cover=8, loss_weights=(1, 0, 0, 10), n_max_iter=n_max_iter).fit(points)
    cover = model.cover_

    assert np.issubdtype(cover.dtype, np.floating)
    assert cover.shape == (len(points), 8)
    assert np.isfinite(cover).all()
    assert (cover >= 0).all()
    np.testing.assert_allclose(cover.max(axis=1), 1)
    if n_max_iter == 0:
        assert not any(model.main_optimization_losses_)
        np.testing.assert_array_equal(cover.argmax(axis=1), model.initialization_precover_.argmax(axis=1))


@pytest.mark.parametrize("model", ["set_function", "pointcloud_nn", "graph_nn"])
def test_only_final_cover_forward_disables_gradients(model):
    if model == "graph_nn":
        pytest.importorskip("torch_geometric")
    points = sphere(40, 2)
    estimator = ShapeDiscover(n_cover=4, graph_algorithm="knn", initialization_algorithm="kmeans",
                              model=model, n_max_iter=2)
    records = []

    def record_forward(module, inputs, output):
        if isinstance(module, PartitionOfUnity):
            records.append((torch.is_grad_enabled(), output.requires_grad))

    with torch.nn.modules.module.register_module_forward_hook(record_forward):
        estimator.fit(points)

    assert records[:-1] and all(record == (True, True) for record in records[:-1])
    assert records[-1] == (False, False)
    assert estimator.cover_.shape == (len(points), 4)
    assert np.isfinite(estimator.cover_).all()


@pytest.mark.parametrize("keyword", ["simplex_p", "inner_layer_widths", "n_eigenfunctions", "learning_rate",
                                      "early_stop", "early_stop_tolerance"])
def test_obsolete_constructor_keywords_fail(keyword):
    with pytest.raises(TypeError, match=keyword):
        ShapeDiscover(**{keyword: None})


@pytest.mark.parametrize("keyword", ["seed", "verbose", "plot_loss_curve", "n_saved_iterations"])
def test_obsolete_fit_keywords_fail(keyword):
    with pytest.raises(TypeError, match=keyword):
        ShapeDiscover().fit([], **{keyword: None})


def test_obsolete_persistence_keyword_fails():
    with pytest.raises(TypeError, match="verbose"):
        ShapeDiscover().fit_persistence(verbose=False)
