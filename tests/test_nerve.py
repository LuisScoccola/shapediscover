import itertools
import tracemalloc

import numpy as np
import pytest

from shapediscover.fuzzy_cover import fuzzy_cover_to_filtered_complex


@pytest.mark.parametrize("density", [0.2, 1.0])
def test_nerve_matches_common_membership(density):
    rng = np.random.default_rng(23)
    cover = rng.random((20, 12)) * (rng.random((20, 12)) < density)
    cover[:, [1, 8]] = 0
    tree = fuzzy_cover_to_filtered_complex(cover, max_dimension=3).to_simplex_tree(log_normalization=False)
    expected = {}
    for size in range(1, 5):
        for vertices in itertools.combinations(range(cover.shape[1]), size):
            membership = cover[:, list(vertices)].min(axis=1).max()
            if membership:
                expected[vertices] = -membership
    assert {tuple(simplex): birth for simplex, birth in tree.get_filtration()} == expected


def test_identity_cover_does_not_allocate_all_possible_simplices():
    fuzzy_cover_to_filtered_complex(np.eye(5), max_dimension=3)
    cover = np.eye(50)
    tracemalloc.start()
    try:
        cut = fuzzy_cover_to_filtered_complex(cover, max_dimension=3).cut(0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert [len(simplices) for simplices in cut] == [50, 0, 0, 0]
    assert peak < 4 * 1024**2
