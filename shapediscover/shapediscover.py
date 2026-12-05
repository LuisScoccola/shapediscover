from operator import index

import torch
import numpy as np
import time
from sklearn.utils.validation import check_array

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
from .weighted_graph import graph_from_pointcloud
from .shapediscover_plot import plot_losses


class ShapeDiscover:
    def __init__(
        self,
        n_cover=10,
        knn=15,
        loss_weights=[1, 10, 1, 10],
        graph_algorithm="umap",
        # either random, kmeans, spectral_clustering, or spectral_fuzzy_clustering
        initialization_algorithm="spectral_clustering",
        # either set_function, pointcloud_nn, or graph_nn
        model="set_function",
        simplex_p=5,
        inner_layer_widths=None,
        n_eigenfunctions=None,
        learning_rate=1e-1,
        n_max_iter=250,
        early_stop=True,
        early_stop_tolerance=1e-4,
    ):
        if initialization_algorithm not in [
            "random",
            "kmeans",
            "spectral_clustering",
            "spectral_fuzzy_clustering",
        ]:
            raise Exception(
                "Initialization method not recognized", initialization_algorithm
            )
        if model not in ["set_function", "pointcloud_nn", "graph_nn"]:
            raise Exception("Model not recognized", model)

        self._n_cover = n_cover
        self._knn = knn
        self._loss_weights = loss_weights
        self._loss_probabilities = [1, 1, 1, 1]
        self._graph_algorithm = graph_algorithm
        self._initialization_algorithm = initialization_algorithm
        self._model = model
        self._simplex_p = simplex_p

        self._inner_layer_widths = inner_layer_widths
        if not n_eigenfunctions:
            n_eigenfunctions = n_cover
        self._n_eigenfunctions = n_eigenfunctions

        self._optimization_algorithm = "adam"
        self._learning_rate = learning_rate
        self._n_max_iter = n_max_iter
        self._early_stop = early_stop
        self._early_stop_tolerance = early_stop_tolerance

        self.graph_ = None
        self.initialization_precover_ = None
        self.model_ = None
        self.initialization_losses_ = None
        self.historical_outputs_ = None
        self.main_optimization_losses_ = None
        self.loss_names_ = None
        self.precover_ = None
        self.cover_ = None

        self.simplex_tree_ = None
        self.persistence_diagram_ = None
        self.gudhi_persistence_diagram_ = None

    def fit(
        self,
        X,
        y=None,
        # TODO: the following parameters should go to __init__
        n_saved_iterations=0,
        verbose=True,
        plot_loss_curve=True,
        seed=0,
    ):

        accept_sparse = self._graph_algorithm == "umap" and self._model != "pointcloud_nn"
        if getattr(X, "dtype", None) is None and hasattr(X, "__array__") and not hasattr(X, "dtypes"):
            X = np.asarray(X)
        kind = getattr(getattr(X, "dtype", None), "kind", None)
        dtype = float if kind in ("U", "S") else "numeric"
        X = check_array(X, accept_sparse="csr" if accept_sparse else False, dtype=dtype)

        if verbose:
            print("pointcloud shape:", X.shape)

        # 0. Preprocessing: knn graph
        time_start = time.time()
        try:
            knn = index(self._knn)
        except TypeError as exc:
            raise ValueError("knn must be an integer.") from exc
        seed = _normalize_seed(seed)
        graph = graph_from_pointcloud(
            X, n_neighbors=min(knn, X.shape[0]), algorithm=self._graph_algorithm, random_state=seed
        )
        self.graph_ = graph
        time_end = time.time()
        if verbose:
            print("time create graph", time_end - time_start)

        n_points = graph.n_vertices()

        snapshot_budget = min(max(0, n_saved_iterations), max(0, self._n_max_iter))
        n_snapshots = int(snapshot_budget)
        if n_snapshots == snapshot_budget:
            snapshot_iterations = {
                i * self._n_max_iter // n_snapshots for i in range(n_snapshots)
            }
        else:
            snapshot_iterations = range(0, self._n_max_iter, int(self._n_max_iter / snapshot_budget))

        # 1. Compute initialization
        time_start = time.time()
        if self._model == "graph_nn" or self._initialization_algorithm in (
            "spectral_clustering", "spectral_fuzzy_clustering"
        ):
            laplacian_eigenmaps = graph.laplacian_eigenfunctions(
                self._n_eigenfunctions, random_state=seed
            )
        if self._initialization_algorithm != "random":
            if self._initialization_algorithm == "kmeans":
                clustering = fuzzy_cover_from_kmeans(
                    X, n_clusters=self._n_cover, seed=seed
                )
            elif self._initialization_algorithm == "spectral_clustering":
                clustering = fuzzy_cover_from_kmeans(
                    laplacian_eigenmaps, n_clusters=self._n_cover, seed=seed
                )
            elif self._initialization_algorithm == "spectral_fuzzy_clustering":
                clustering = fuzzy_cover_from_fuzzycmeans(
                    laplacian_eigenmaps, n_clusters=self._n_cover, seed=seed
                )

            self.initialization_precover_ = clustering
            time_end = time.time()
            if verbose:
                print("time clustering", time_end - time_start)

        # 2. Construct optimizable partition of unity
        if self._model == "set_function":
            if self._initialization_algorithm == "random":
                vector_valued_function = SetFunction(n_points, self._n_cover, seed=seed)
            else:
                vector_valued_function = SetFunction(
                    n_points, self._n_cover, initialization=clustering
                )
        elif self._model == "pointcloud_nn":
            if not self._inner_layer_widths:
                self._inner_layer_widths = [self._n_cover]
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                vector_valued_function = PointCloudFunction(
                    X, self._n_cover, inner_layer_widths=self._inner_layer_widths
                )
        elif self._model == "graph_nn":
            if not self._inner_layer_widths:
                n_inner_layers = 2
                self._inner_layer_widths = [
                    self._n_cover for _ in range(n_inner_layers)
                ]
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                vector_valued_function = GraphFunction(
                    graph, laplacian_eigenmaps, self._n_cover,
                    inner_layer_widths=self._inner_layer_widths,
                )
        partition_of_unity = PartitionOfUnity(vector_valued_function)
        self.model_ = partition_of_unity

        # 3. Initialize model on initialization
        if self._initialization_algorithm != "random" and self._model != "set_function":
            time_start = time.time()

            if self._optimization_algorithm == "adam":
                optimizer_initialization = torch.optim.Adam(
                    partition_of_unity.parameters(), lr=self._learning_rate
                )
            else:
                optimizer_initialization = torch.optim.SGD(
                    partition_of_unity.parameters(), lr=self._learning_rate
                )

            if self._early_stop:
                early_stopper = GradientEarlyStopper(
                    partition_of_unity, self._early_stop_tolerance
                )

            initialization_losses = []

            initialization_target = torch.tensor(
                clustering,
                dtype=torch.float32,
                requires_grad=False,
            )

            for iteration_number in range(self._n_max_iter):
                loss = torch.sum(
                    (partition_of_unity() - initialization_target) ** 2
                ) / (self._n_cover * n_points)
                initialization_losses.append([iteration_number, loss.detach().numpy()])
                optimizer_initialization.zero_grad()
                loss.backward()
                optimizer_initialization.step()

                if self._early_stop and early_stopper.early_stop():
                    break

            initialization_losses = np.array(initialization_losses)
            self.initialization_losses_ = initialization_losses

            time_end = time.time()
            if verbose:
                print("time initialization", time_end - time_start)
            if plot_loss_curve:
                plot_losses([initialization_losses], ["initialization loss"])

        # 4. Train model to minimize main loss function
        if self._optimization_algorithm == "adam":
            optimizer = torch.optim.Adam(
                partition_of_unity.parameters(), lr=self._learning_rate
            )
        else:
            optimizer = torch.optim.SGD(
                partition_of_unity.parameters(), lr=self._learning_rate
            )

        loss_function = FuzzyCoverLossFunction(
            graph, self._loss_weights, self._loss_probabilities, log=True, seed=seed
        )

        if self._early_stop:
            early_stopper = GradientEarlyStopper(
                partition_of_unity, self._early_stop_tolerance
            )

        historical_outputs = []
        self.historical_outputs_ = historical_outputs

        time_start = time.time()
        for iteration_number in range(self._n_max_iter):
            current_pfuzzy_cover = simplex_to_psimplex(
                partition_of_unity(), p=self._simplex_p
            )
            loss = loss_function(current_pfuzzy_cover, iteration_number)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if iteration_number in snapshot_iterations:
                historical_outputs.append(current_pfuzzy_cover.detach().numpy())

            if self._early_stop and early_stopper.early_stop():
                break
        main_optimization_losses = loss_function._historical_losses
        self.main_optimization_losses_ = main_optimization_losses
        loss_names = loss_function.loss_names
        self.loss_names_ = loss_names
        time_end = time.time()
        if verbose:
            print("time optimization", time_end - time_start)
        if plot_loss_curve:
            plot_losses(main_optimization_losses, loss_names, from_onwards=0)

        last_pfuzzy_cover = simplex_to_psimplex(partition_of_unity(), p=self._simplex_p)
        self.precover_ = last_pfuzzy_cover.detach().numpy()
        output_cover = simplex_to_psimplex(last_pfuzzy_cover, p=float("inf"))
        self.cover_ = output_cover.detach().numpy()
        self.simplex_tree_ = None
        self.persistence_diagram_ = None
        self.gudhi_persistence_diagram_ = None
        return self

    def fit_persistence(self, max_dimension=1, clique_complex=False, verbose=True):
        if self.cover_ is None:
            raise Exception("Must fit the ShapeDiscover object.")

        time_start = time.time()
        if clique_complex:
            simplex_tree = fuzzy_cover_to_filtered_complex(
                self.cover_, max_dimension=1
            ).to_simplex_tree()
            simplex_tree.expansion(max_dimension + 1)
        else:
            simplex_tree = fuzzy_cover_to_filtered_complex(
                self.cover_, max_dimension=max_dimension + 1
            ).to_simplex_tree()
        time_end = time.time()

        self.simplex_tree_ = simplex_tree

        if verbose:
            print("time create simplicial complex", time_end - time_start)

        time_start = time.time()
        self.gudhi_persistence_diagram_ = simplex_tree.persistence(
            persistence_dim_max=simplex_tree.dimension() <= max_dimension
        )
        self.persistence_diagram_ = [
            np.array(simplex_tree.persistence_intervals_in_dimension(i))
            for i in range(max_dimension + 1)
        ]
        time_end = time.time()
        if verbose:
            print("time compute persistence", time_end - time_start)

        # return self.persistence_diagram_


class GradientEarlyStopper:
    # https://stackoverflow.com/a/73704579
    def __init__(self, model, tolerance, patience=5):
        self._patience = patience
        self._tolerance = tolerance
        self._model = model
        self._counter = 0

    def early_stop(self):
        gradient_norm = model_gradient_norm(self._model)

        if gradient_norm < self._tolerance:
            self._counter += 1
            if self._counter >= self._patience:
                return True
        else:
            self._counter = 0
        return False


def model_gradient_norm(model):
    parameter_gradients = [
        parameter.grad.detach().flatten()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    return torch.cat(parameter_gradients).norm()


def simplex_to_psimplex(functions, p=2):
    return functions / torch.norm(functions, p=p, dim=0)


class ShapeDiscoverLite:
    """

    Build a fuzzy cover of a point cloud X using geometric optimization.

    Parameters
    ----------
    n_cover : int, optional
        Number of cover elements to use (default is 10).
    knn : int, optional
        Number of nearest neighbors for knn graph (default is 15).
    regularization : float, optional
        Geometric regularization strength for the loss function (default is 10).
        Usual range is (1,100)
    optimization : bool, optional
        Whether to perform optimization (default is True).
        Should be kept as is unless you know what you are doing.
    n_max_iter : int, optional
        Maximum number of optimization iterations (default is 500).
        Should be kept as is unless you know what you are doing.
    early_stop_tolerance : float, optional
        Tolerance for early stopping during optimization (default is 1e-5).
        Should be kept as is unless you know what you are doing.
    fuzzy_clustering : bool, optional
        Whether to use fuzzy clustering initialization (default is False).
        Should be kept as is unless you know what you are doing.

    Methods
    -------
    fit_transform(X, y=None)
        Fits the model to the data X and returns the fuzzy cover.
    """

    def __init__(
        self,
        n_cover=10,
        knn=15,
        regularization=10,
        optimization=True,
        n_max_iter=500,
        early_stop_tolerance=1e-5,
        fuzzy_clustering=False,
    ):
        n_max_iter = n_max_iter if optimization else 0
        initialization_algorithm = (
            "spectral_clustering"
            if not fuzzy_clustering
            else "spectral_fuzzy_clustering"
        )
        self._discover = ShapeDiscover(
            n_cover=n_cover,
            knn=knn,
            loss_weights=[1, 0, 0, regularization],
            initialization_algorithm=initialization_algorithm,
            n_max_iter=n_max_iter,
            early_stop_tolerance=early_stop_tolerance,
        )

    def fit_transform(self, X, y=None):
        """
        Fits model to the input data and returns the fuzzy cover.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Array of points in Euclidean space of dimension n.
        y : Ignored, optional
            Not used, present for API consistency by convention.

        Returns
        -------
        cover : ndarray
            The output fuzzy cover.
        """
        self._discover.fit(X, verbose=False, plot_loss_curve=False)
        return self._discover.cover_


class FuzzyCoverPersistence:
    def __init__(
        self,
        max_dimension=1,
        log_rescaling=False,
        clique_complex=False,
        verbose=False,
    ):
        self._max_dimension = max_dimension
        self._verbose = verbose
        self._clique_complex = clique_complex
        self._log_rescaling = log_rescaling

    def fit_transform(self, X, y=None):
        if self._clique_complex:
            simplex_tree = fuzzy_cover_to_filtered_complex(
                X, max_dimension=1
            ).to_simplex_tree(log_normalization=self._log_rescaling)
            simplex_tree.expansion(self._max_dimension + 1)
        else:
            simplex_tree = fuzzy_cover_to_filtered_complex(
                X, max_dimension=self._max_dimension + 1
            ).to_simplex_tree(log_normalization=self._log_rescaling)

        gudhi_persistence_diagram = simplex_tree.persistence(
            persistence_dim_max=simplex_tree.dimension() <= self._max_dimension
        )
        # persistence_diagram = [
        #    np.array(simplex_tree.persistence_intervals_in_dimension(i))
        #    for i in range(self._max_dimension + 1)
        # ]

        return gudhi_persistence_diagram
