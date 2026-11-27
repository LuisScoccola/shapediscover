import numpy as np
import pytest

from shapediscover import ShapeDiscover, fuzzy_cover_persistence
from synthetic_data import sphere


@pytest.mark.parametrize(
    ("dimension", "n_points", "target_betti", "min_quotient"),
    [(1, 400, [1, 1], 0.4), (2, 500, [1, 0, 1], 0.2)],
    ids=["circle", "sphere"],
)
def test_recovers_homology(dimension, n_points, target_betti, min_quotient):
    model = ShapeDiscover(n_cover=12, loss_weights=(1, 0, 0, 10), n_max_iter=500)
    cover = model.fit(sphere(n_points, dimension)).cover_
    diagram = fuzzy_cover_persistence(cover, max_dimension=dimension, log_rescaling=True)

    dimensions, intervals = zip(*diagram)
    births, deaths = np.asarray(intervals).T
    scales = np.linspace(births.min(), deaths[np.isfinite(deaths)].max(), 1000)
    alive = (births[:, None] <= scales) & (scales < deaths[:, None])
    betti = np.stack([alive[np.asarray(dimensions) == d].sum(axis=0) for d in range(dimension + 1)])

    assert np.mean(np.all(betti == np.asarray(target_betti)[:, None], axis=0)) > min_quotient
