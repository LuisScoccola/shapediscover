import numpy as np
import pytest

from shapediscover.persistence_based_clustering import persistence_based_flattening


@pytest.mark.parametrize("leaves", [[1, 2, 3, 4], [4, 3, 2, 1]])
def test_multiway_saddle_preserves_all_persistent_branches(leaves):
    adjacency = (np.array(leaves + [0] * 4), np.array([[0, 4], [4, 5], [5, 6], [6, 7], [7, 8]]))
    clusters, deaths = persistence_based_flattening(
        adjacency, np.array([0.2, 1.0, 0.9, 0.8, 0.7]), threshold=0.1
    )
    assert sorted(cluster[cluster != 0].tolist() for cluster in clusters) == [[2], [3], [4]]
    assert deaths == pytest.approx([0.2, 0.2, 0.2])
