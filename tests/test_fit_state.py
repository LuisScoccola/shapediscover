from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from shapediscover import ShapeDiscover


@pytest.mark.parametrize("steps, requested, expected", [
    (1, 2, 1), (5, 3, 3), (5, 3.0, 3), (0, 3, 0),
    (1, Fraction(1, 2), 1), (5, Decimal("1.5"), 2), (5, np.array(2.5), 3),
])
def test_fit_budgets_snapshots(steps, requested, expected):
    model = ShapeDiscover(n_cover=2, knn=2, graph_algorithm="knn", initialization_algorithm="kmeans", n_max_iter=steps, early_stop=False)
    model.fit(np.arange(8.0)[:, None], n_saved_iterations=requested, verbose=False, plot_loss_curve=False)
    assert len(model.historical_outputs_) == expected


def test_refit_clears_derived_persistence():
    model = ShapeDiscover(n_cover=2, knn=2, graph_algorithm="knn", initialization_algorithm="kmeans", n_max_iter=1)
    points = np.arange(8.0)[:, None]
    model.fit(points, verbose=False, plot_loss_curve=False)
    model.fit_persistence(verbose=False)
    assert model.simplex_tree_ is not None
    assert model.fit(points + 1, verbose=False, plot_loss_curve=False) is model
    assert model.simplex_tree_ is model.persistence_diagram_ is model.gudhi_persistence_diagram_ is None
