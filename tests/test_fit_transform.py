import numpy as np
import pytest

from shapediscover import ShapeDiscoverLite
from synthetic_data import sphere


@pytest.mark.parametrize("optimization", [True, False])
def test_fit_transform_returns_valid_cover(optimization):
    points = sphere(300, 2)
    cover = ShapeDiscoverLite(n_cover=8, optimization=optimization).fit_transform(points)

    assert isinstance(cover, np.ndarray)
    assert np.issubdtype(cover.dtype, np.floating)
    assert cover.shape == (8, len(points))
    assert np.isfinite(cover).all()
    assert (cover >= 0).all()
    np.testing.assert_allclose(cover.max(axis=0), 1)


def test_fit_transform_is_deterministic():
    points = sphere(300, 2)
    first = ShapeDiscoverLite(n_cover=8).fit_transform(points)
    second = ShapeDiscoverLite(n_cover=8).fit_transform(points)

    np.testing.assert_array_equal(first, second)
