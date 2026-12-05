import numpy as np

from .fuzzy_cover import fuzzy_cover_to_weighted_edges


def nerve_layout(binary_cover, seed=0):
    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError(
            "Nerve layout requires networkx. Install shapediscover[viz]."
        ) from exc

    n_vertices = binary_cover.shape[1]
    if n_vertices == 0:
        return np.empty((0, 2))

    edges, _ = fuzzy_cover_to_weighted_edges(binary_cover)
    graph = nx.Graph()
    graph.add_nodes_from(range(n_vertices))
    graph.add_edges_from(edges)
    positions = nx.spring_layout(
        graph, pos=nx.spectral_layout(graph), iterations=100, seed=seed
    )
    return np.array([positions[i] for i in range(n_vertices)])
