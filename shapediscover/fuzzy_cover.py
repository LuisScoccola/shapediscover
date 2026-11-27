from operator import index

import torch
import numpy as np
import numba as nb
from sklearn.preprocessing import OneHotEncoder, Normalizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .utils import scipy_sparse_matrix_to_torch_sparse
from .persistence_based_clustering import persistence_based_flattening
from .filtered_complex import FilteredComplex


def _normalize_seed(seed):
    try:
        return index(seed)
    except TypeError:
        return seed


class FuzzyCoverLossFunction:
    def __init__(
        self,
        graph,
        weights=[1.0, 1.0, 1.0, 1.0],
        probabilities=[1.0, 1.0, 1.0, 1.0],
        log=False,
        seed=None,
    ):
        self._rng = np.random.default_rng(_normalize_seed(seed))

        number_of_losses = 4

        assert len(weights) == number_of_losses
        assert len(probabilities) == number_of_losses

        self._loss_weights = torch.tensor(weights, dtype=float, requires_grad=False)
        self._probabilities = probabilities
        self._log = log
        if self._log:
            self._historical_losses = [[] for _ in range(number_of_losses + 1)]

        coboundary_matrix_scipy, edge_weights_numpy = (
            graph.coboundary_matrix_and_edge_weights()
        )
        coboundary_matrix = scipy_sparse_matrix_to_torch_sparse(
            coboundary_matrix_scipy
        ).to(torch.float32)
        edge_weights = torch.tensor(edge_weights_numpy, requires_grad=False).to(
            torch.float32
        )
        total_edge_weight = np.sum(edge_weights_numpy)
        adjacency_list = graph.efficient_adjacency_list()

        def measure_loss(pou):
            n_pou_functions = pou.shape[0]
            n_points = pou.shape[1]
            return torch.sum(torch.pow(torch.sum(pou, axis=1), 2)) / (
                n_pou_functions * n_points**2
            )

        def geometry_loss_function(pou):
            if not total_edge_weight:
                return pou.sum() * 0
            n_pou_functions = pou.shape[0]
            loss = torch.sum(
                torch.pow(
                    torch.norm((pou @ coboundary_matrix.T) * edge_weights, p=1, dim=1),
                    2,
                )
            ) / (total_edge_weight**2 * n_pou_functions)
            return loss

        def topology_loss_function(pou, persistence_threshold=0.1):
            n_pou_functions = pou.shape[0]
            n_points = pou.shape[1]
            loss_conn = torch.tensor(0.0)

            for j in range(n_pou_functions):

                clusters_to_shrink, cluster_deaths = persistence_based_flattening(
                    adjacency_list,
                    pou[j].detach().numpy(),
                    threshold=persistence_threshold,
                )

                this_loss = torch.tensor(0.0)
                for cluster, death in zip(clusters_to_shrink, cluster_deaths):
                    this_loss += torch.sum(torch.pow(pou[j][cluster] - death, 2))

                loss_conn += this_loss / n_points

            return loss_conn / n_pou_functions

        def regularization_loss_function(pou):
            if not total_edge_weight:
                return pou.sum() * 0
            n_pou_functions = pou.shape[0]
            loss = torch.sum(torch.pow(pou @ coboundary_matrix.T, 2) * edge_weights) / (
                total_edge_weight * n_pou_functions
            )
            return loss

        self._initialized_losses = [
            measure_loss,
            geometry_loss_function,
            topology_loss_function,
            regularization_loss_function,
        ]

        self.loss_names = [
            "measure",
            "geometry",
            "topology",
            "regularization",
            "total",
        ]

    def __call__(self, pou, iteration_number=0):

        total_loss = pou.sum() * 0
        for i, (weight, loss_function) in enumerate(
            zip(self._loss_weights, self._initialized_losses)
        ):
            # stochastic part
            if self._loss_weights[i] == 0 or (
                self._probabilities[i] != 1.0
                and self._rng.random() > self._probabilities[i]
            ):
                continue
            weighted_numerical_loss = weight * loss_function(pou)
            total_loss += weighted_numerical_loss
            if self._log:
                self._historical_losses[i].append(
                    [iteration_number, weighted_numerical_loss.detach().numpy()]
                )

        if self._log:
            self._historical_losses[-1].append(
                [iteration_number, total_loss.detach().numpy()]
            )

        return total_loss


def simplex_to_psimplex_numpy(functions, p=2):
    return functions / np.linalg.norm(functions, ord=p, axis=0)


@nb.njit(cache=True)
def _nerve_dimension(functions, active, size):
    if size > len(active):
        return np.empty((0, size), dtype=np.int64), np.empty(0)

    n_points = functions.shape[1]
    points = np.empty((size + 1, n_points), dtype=np.int64)
    memberships = np.empty((size + 1, n_points))
    counts = np.empty(size + 1, dtype=np.int64)
    vertices = np.full(size, -1, dtype=np.int64)
    points[0] = np.arange(n_points)
    memberships[0] = np.inf
    counts[0] = n_points
    simplices = nb.typed.List.empty_list(nb.types.int64[::1])
    births = nb.typed.List.empty_list(nb.types.float64)
    depth = 0
    while depth >= 0:
        vertex = vertices[depth] + 1
        if vertex > len(active) - size + depth:
            depth -= 1
            continue
        vertices[depth] = vertex
        length = 0
        birth = 0.0
        for i in range(counts[depth]):
            point = points[depth, i]
            value = functions[active[vertex], point]
            if value > 0:
                membership = min(memberships[depth, i], value)
                points[depth + 1, length] = point
                memberships[depth + 1, length] = membership
                length += 1
                birth = max(birth, membership)
        if length:
            if depth == size - 1:
                simplices.append(vertices.copy())
                births.append(birth)
            else:
                depth += 1
                vertices[depth] = vertex
                counts[depth] = length

    simplex_array = np.empty((len(births), size), dtype=np.int64)
    birth_array = np.empty(len(births))
    for i in range(len(births)):
        simplex_array[i] = active[simplices[i]]
        birth_array[i] = births[i]
    return simplex_array, birth_array


def fuzzy_cover_to_filtered_complex(functions, max_dimension=1):
    active = np.flatnonzero((functions > 0).any(axis=1))
    simplices = []
    births = []
    for size in range(1, max_dimension + 2):
        dimension_simplices, dimension_births = _nerve_dimension(functions, active, size)
        simplices.append(dimension_simplices)
        births.append(dimension_births)
    return FilteredComplex(simplices, births)


def fuzzy_cover_from_kmeans(pointcloud, n_clusters, seed=None):
    clusterer = KMeans(n_clusters=n_clusters, n_init="auto", random_state=seed)
    labels = clusterer.fit_predict(pointcloud)
    cover = np.zeros((n_clusters, len(labels)))
    cover[labels, np.arange(len(labels))] = 1
    return cover


def fuzzy_cover_from_fuzzycmeans(pointcloud, n_clusters, seed=None):
    try:
        import skfuzzy
    except ImportError as exc:
        raise ImportError(
            "Fuzzy c-means requires scikit-fuzzy. Install shapediscover[extras]."
        ) from exc

    init = np.random.default_rng(seed).random((n_clusters, len(pointcloud)))
    init /= init.sum(axis=0)
    _, fuzzy_clustering, _, _, _, _, _ = skfuzzy.cluster.cmeans(
        pointcloud.T, n_clusters, 2, error=0.005, maxiter=1000, init=init
    )
    return simplex_to_psimplex_numpy(fuzzy_clustering,p=float("inf"))


def standard_intersection(phi1, phi2):
    return np.max(np.minimum(phi1, phi2))


def volume_intersection(phi1, phi2):
    return np.linalg.norm(np.minimum(phi1, phi2), ord=1)


def fuzzy_cover_to_weighted_edges(
    functions,
    weighing_function=volume_intersection,
    min_weight=0,
):
    n_cover_elements = functions.shape[0]

    all_possible_edges = np.array(
        [
            [i, j]
            for i in range(n_cover_elements)
            for j in range(i + 1, n_cover_elements)
        ],
        dtype=int,
    )
    weights = np.array(
        [weighing_function(functions[i], functions[j]) for i, j in all_possible_edges]
    )
    # weighted_edges = [
    #    (i, j, weighing_function(functions[i], functions[j]))
    #    for i in range(n_cover_elements)
    #    for j in range(i + 1, n_cover_elements)
    # ]
    edges = all_possible_edges[weights > min_weight]
    weights = weights[weights > min_weight]

    # print("intersection sizes", weighted_edges)

    return edges, weights


def threshold_fuzzy_cover(functions, threshold, *, sample_major=False):
    transpose_result = sample_major
    if sample_major and np.ndim(threshold):
        transposed = getattr(functions, "T", None)
        if transposed is None:
            threshold = np.atleast_2d(threshold).T
        else:
            functions = transposed
            transpose_result = False
    comparison = type(functions).__lt__
    if comparison in (list.__lt__, tuple.__lt__):
        functions = np.asarray(functions)
    try:
        below_threshold = functions < threshold
    except TypeError:
        if comparison is not object.__lt__:
            raise
        below_threshold = np.asarray(functions) < threshold
    thresholded = np.where(below_threshold, 0, 1)
    if transpose_result:
        thresholded = thresholded.T
    non_zero_indices = np.any(thresholded, axis=1)
    return thresholded[non_zero_indices], non_zero_indices


def fuzzy_cover_with_labels_to_fractions(functions, labels):
    encoder = OneHotEncoder(sparse_output=False)
    encoded_labels = encoder.fit_transform(np.array(labels).reshape(-1, 1))
    return functions @ encoded_labels / np.sum(functions, axis=1)[:, None]
