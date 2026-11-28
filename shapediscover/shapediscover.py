from decimal import Decimal
from numbers import Real
from operator import index

import numpy as np
import torch
from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from .parametric_fuzzy_cover import (
    PointCloudFunction,
    SetFunction,
    GraphFunction,
    PartitionOfUnity,
)
from .fuzzy_cover import (
    FuzzyCoverLossFunction,
    _normalize_seed,
    fuzzy_cover_from_kmeans,
    fuzzy_cover_from_fuzzycmeans,
    fuzzy_cover_to_filtered_complex,
)
from .filtered_complex import FilteredComplex
from .weighted_graph import graph_from_pointcloud


_SIMPLEX_P = 5
_LEARNING_RATE = 0.1
_GRADIENT_TOLERANCE = 1e-4


class ShapeDiscover(BaseEstimator):
    """Learn a fuzzy cover of the fitted samples.

    Set ``n_cover`` to the number of cover elements and ``knn`` to the number
    of neighbors used to build the graph. After ``fit``, ``cover_`` has shape
    ``(n_samples, n_cover)``. Each row has maximum membership 1.
    """

    def __init__(
        self,
        n_cover=10,
        knn=15,
        loss_weights=(1, 10, 1, 10),
        graph_algorithm="umap",
        initialization_algorithm="spectral_clustering",
        model="set_function",
        n_max_iter=250,
        random_state=0,
    ):
        self.n_cover = n_cover
        self.knn = knn
        self.loss_weights = loss_weights
        self.graph_algorithm = graph_algorithm
        self.initialization_algorithm = initialization_algorithm
        self.model = model
        self.n_max_iter = n_max_iter
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = bool(self.graph_algorithm == "umap" and self.model != "pointcloud_nn")
        return tags

    def fit(self, X, y=None):
        """Learn a cover and preserve the previous fit if training fails."""
        previous_state = self.__dict__.copy()
        try:
            return self._fit(X)
        except BaseException:
            self.__dict__.clear()
            self.__dict__.update(previous_state)
            raise

    def _fit(self, X):
        n_cover = _integer_parameter(self.n_cover, "n_cover")
        knn = _integer_parameter(self.knn, "knn")
        n_max_iter = _integer_parameter(self.n_max_iter, "n_max_iter")
        for name, value in (("n_cover", n_cover), ("knn", knn)):
            if value < 1:
                raise ValueError(f"{name} must be an integer >= 1.")
        for name, options in (
            ("graph_algorithm", ("umap", "knn")),
            ("initialization_algorithm", ("random", "kmeans", "spectral_clustering", "spectral_fuzzy_clustering")),
            ("model", ("set_function", "pointcloud_nn", "graph_nn")),
        ):
            value = getattr(self, name)
            if value not in options:
                raise ValueError(f"{name} must be one of {options}.")
        loss_options = {"weights": _validate_loss_weights(self.loss_weights)} if n_max_iter > 0 else {}

        random_state = _normalize_seed(self.random_state)
        rng = np.random.RandomState() if random_state is None else check_random_state(random_state)
        seed = random_state if isinstance(random_state, int) else int(rng.randint(2**32, dtype=np.uint32))
        columns = getattr(X, "columns", None)
        if columns is not None and hasattr(X, "set_axis"):
            column_types = {type(column) for column in columns}
            if str in column_types and len(column_types) > 1:
                X = X.set_axis(range(len(columns)), axis="columns")
        accept_sparse = self.__sklearn_tags__().input_tags.sparse
        if getattr(X, "dtype", None) is None and hasattr(X, "__array__") and not hasattr(X, "dtypes"):
            X = np.asarray(X)
        kind = getattr(getattr(X, "dtype", None), "kind", None)
        dtype = float if kind in ("U", "S") else "numeric"
        X = validate_data(self, X, accept_sparse="csr" if accept_sparse else False, dtype=dtype)
        n_points = X.shape[0]
        if self.initialization_algorithm in ("kmeans", "spectral_clustering") and n_cover > n_points:
            raise ValueError(
                f"n_cover={n_cover} cannot exceed n_samples={n_points} for k-means initialization."
            )
        graph = graph_from_pointcloud(
            X, n_neighbors=min(knn, n_points), algorithm=self.graph_algorithm, random_state=seed
        )
        self.graph_ = graph
        self.__dict__.pop("initialization_precover_", None)
        self.__dict__.pop("initialization_losses_", None)
        if self.model == "graph_nn" or self.initialization_algorithm in (
            "spectral_clustering", "spectral_fuzzy_clustering"
        ):
            laplacian_eigenmaps = graph.laplacian_eigenfunctions(n_cover, random_state=seed)
        clustering = None
        if self.initialization_algorithm == "kmeans":
            clustering = fuzzy_cover_from_kmeans(X, n_clusters=n_cover, seed=seed)
        elif self.initialization_algorithm == "spectral_clustering":
            clustering = fuzzy_cover_from_kmeans(laplacian_eigenmaps, n_clusters=n_cover, seed=seed)
        elif self.initialization_algorithm == "spectral_fuzzy_clustering":
            clustering = fuzzy_cover_from_fuzzycmeans(laplacian_eigenmaps, n_clusters=n_cover, seed=seed)
        if clustering is not None:
            self.initialization_precover_ = clustering

        if self.model == "set_function":
            vector_valued_function = SetFunction(n_points, n_cover, initialization=clustering, seed=seed)
        elif self.model == "pointcloud_nn":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                vector_valued_function = PointCloudFunction(
                    X, n_cover, inner_layer_widths=[n_cover]
                )
        else:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                vector_valued_function = GraphFunction(
                    graph, laplacian_eigenmaps, n_cover,
                    inner_layer_widths=[n_cover] * 2,
                )
        partition_of_unity = PartitionOfUnity(vector_valued_function)
        self.model_ = partition_of_unity

        if clustering is not None and self.model != "set_function":
            self.initialization_losses_ = _fit_initialization(partition_of_unity, clustering, n_max_iter)

        cover_loss = FuzzyCoverLossFunction(graph, log=True, seed=seed, **loss_options)

        def objective(memberships, iteration):
            return cover_loss(simplex_to_psimplex(memberships, p=_SIMPLEX_P), iteration)

        _optimize(partition_of_unity, objective, n_max_iter)
        self.main_optimization_losses_ = cover_loss._historical_losses
        self.loss_names_ = cover_loss.loss_names

        with torch.no_grad():
            precover = simplex_to_psimplex(partition_of_unity(), p=_SIMPLEX_P)
            self.precover_ = precover.numpy()
            self.cover_ = simplex_to_psimplex(precover, p=float("inf")).numpy()
        for attribute in ("nerve_", "simplex_tree_", "persistence_diagram_", "gudhi_persistence_diagram_"):
            self.__dict__.pop(attribute, None)
        return self

    def fit_persistence(self, max_dimension=1, clique_complex=False):
        """Compute and store persistence through ``max_dimension``. Return self.

        Use the nerve by default, or set ``clique_complex=True`` to expand its
        weighted graph. Store the GUDHI pairs in ``gudhi_persistence_diagram_``
        with filtration values ``-log(birth)``.
        """
        check_is_fitted(self, "cover_")
        dimensions = range(max_dimension + 1)
        self.nerve_, self.simplex_tree_, self.gudhi_persistence_diagram_ = _cover_topology(
            self.cover_, max_dimension, log_rescaling=True, clique_complex=clique_complex
        )
        self.persistence_diagram_ = [
            self.simplex_tree_.persistence_intervals_in_dimension(i)
            for i in dimensions
        ]
        return self


def _integer_parameter(value, name):
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer.") from exc


def _validate_loss_weights(weights):
    weights_error = "loss_weights must contain four real numbers convertible to float."
    if isinstance(weights, torch.Tensor):
        weights = weights.tolist()
    if not isinstance(weights, (tuple, list)):
        weights = np.asarray(weights, dtype=object)
        if weights.ndim != 1:
            raise ValueError(weights_error)
    if len(weights) != 4:
        raise ValueError(weights_error)
    weights = [w.item() if isinstance(w, torch.Tensor) and w.numel() == 1 else w for w in weights]
    if not all(isinstance(w, (Real, Decimal, np.bool_)) for w in weights):
        raise ValueError(weights_error)
    try:
        weights = np.asarray([float(w) for w in weights])
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(weights_error) from exc
    if not np.isfinite(weights).all():
        raise ValueError("loss_weights must be finite when optimization runs.")
    return weights


def _fit_initialization(model, clustering, n_max_iter):
    target = torch.tensor(clustering, dtype=torch.float32)
    losses = []

    def objective(memberships, iteration):
        loss = torch.sum((memberships - target) ** 2) / target.numel()
        losses.append([iteration, loss.detach().numpy()])
        return loss

    _optimize(model, objective, n_max_iter)
    return np.array(losses)


def _optimize(model, objective, n_max_iter):
    optimizer = torch.optim.Adam(model.parameters(), lr=_LEARNING_RATE)
    small_steps = 0
    for iteration in range(n_max_iter):
        loss = objective(model(), iteration)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        small_steps = small_steps + 1 if _gradient_norm(model) < _GRADIENT_TOLERANCE else 0
        if small_steps == 5:
            break


def _gradient_norm(model):
    parameter_gradients = [
        parameter.grad.detach().flatten()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    return torch.cat(parameter_gradients).norm()


def simplex_to_psimplex(functions, p=2):
    return functions / torch.norm(functions, p=p, dim=1, keepdim=True)


def fuzzy_cover_persistence(cover, *, max_dimension=1, log_rescaling=False, clique_complex=False):
    """Return GUDHI persistence pairs for a cover of shape ``(n_samples, n_cover)``.

    Use the nerve by default and compute persistence through ``max_dimension``.
    Set ``clique_complex=True`` to expand the weighted graph. Filtration values
    are ``-birth`` by default and ``-log(birth)`` with ``log_rescaling=True``.
    """
    return _cover_topology(cover, max_dimension, log_rescaling, clique_complex)[2]


def _cover_topology(cover, max_dimension, log_rescaling, clique_complex):
    cover = np.asarray(cover)
    if cover.ndim != 2:
        raise ValueError("cover must have shape (n_samples, n_cover).")
    nerve = fuzzy_cover_to_filtered_complex(
        cover, max_dimension=1 if clique_complex else max_dimension + 1
    )
    if clique_complex:
        tree = nerve.to_simplex_tree(log_normalization=False)
        tree.expansion(max_dimension + 1)
        simplices = [[] for _ in range(tree.dimension() + 1)]
        births = [[] for _ in simplices]
        for simplex, filtration in tree.get_filtration():
            dimension = len(simplex) - 1
            simplices[dimension].append(simplex)
            births[dimension].append(-filtration)
        nerve = FilteredComplex([np.asarray(level) for level in simplices], [np.asarray(level) for level in births])
        if log_rescaling:
            tree = nerve.to_simplex_tree(log_normalization=True)
    else:
        tree = nerve.to_simplex_tree(log_normalization=log_rescaling)
    diagram = tree.persistence(persistence_dim_max=tree.dimension() <= max_dimension)
    return nerve, tree, diagram
