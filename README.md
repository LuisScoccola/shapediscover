# ShapeDiscover

Learn covers of data with geometric optimization,
for topological inference and visualization.
See [[SLH, ICML25]](#1) for background on _cover learning_ and _topological inference_.


> [!Note]
> Alpha version. User-facing interface is subject to breaking changes.

## Installation

Basic installation:

```sh
pip install .
```

Some examples require extra libraries that can be installed with:

```sh
pip install ".[extras]"
```

### OpenMP on macOS

If a fit crashes because the process loads multiple OpenMP runtimes, run Python with PyTorch's OpenMP runtime. For a PyTorch wheel that bundles the runtime:

```sh
torch_lib=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch").origin).parent / "lib")')
DYLD_LIBRARY_PATH="$torch_lib" python your_script.py
```

Set the library path in the shell that starts Python. macOS can remove this variable when it starts a new shell.

ShapeDiscover does not set Numba's threading layer. Do not use Numba's `workqueue` layer for concurrent fits.

## Examples

Use `ShapeDiscover.fit(X)` to learn memberships for the samples in `X`. The fitted `cover_` has shape `(n_samples, n_cover)`. Each row corresponds to the same row in `X`, and its largest membership is 1. The default `random_state=0` makes repeated fits on the same input reproducible.

ShapeDiscover can be the final step of a scikit-learn Pipeline. It does not transform new samples. See the `examples` directory for notebooks.

### Topological inference

Recover the topology of a two-dimensional sphere with a cover of 25 elements.

```python
import matplotlib.pyplot as plt
import numpy as np

from shapediscover import ShapeDiscover
from shapediscover.shapediscover_plot import plot_persistence_barcode

X = np.random.default_rng(0).normal(size=(2000, 3))
X /= np.linalg.norm(X, axis=1, keepdims=True)
model = ShapeDiscover(n_cover=25, loss_weights=(1, 0, 0, 10), n_max_iter=500)
model.fit(X).fit_persistence(max_dimension=2)
plot_persistence_barcode(model.gudhi_persistence_diagram_)
plt.show()
```

![Persistence barcode for the sphere example](docs/figures/sphere_barcode.png)

### Visualization

Visualize scikit-learn's built-in handwritten digits dataset without downloading data. Install visualization dependencies with `pip install ".[viz]"`.

```python
from sklearn.datasets import load_digits
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from shapediscover import ShapeDiscover, plot_nerve

X, y = load_digits(return_X_y=True)
model = ShapeDiscover(n_cover=10, loss_weights=(1, 0, 0, 40), n_max_iter=500)
pipeline = make_pipeline(StandardScaler(), model).fit(X)
plot_nerve(pipeline[-1].cover_, threshold=0.8, labels=y, interactive=True, plot_name="digits")
```

To compute persistence for a cover stored as an array, use the same row order:

```python
from shapediscover import fuzzy_cover_persistence

pairs = fuzzy_cover_persistence(model.cover_)
```

This function returns GUDHI pairs with filtration values `-birth`. Set `log_rescaling=True` to use `-log(birth)`, as `fit_persistence` does.

### Migrate from the previous API

- Replace `ShapeDiscoverLite(n_cover=k, regularization=r).fit_transform(X)` with `ShapeDiscover(n_cover=k, loss_weights=(1, 0, 0, r), n_max_iter=500).fit(X).cover_`. Early stopping can differ. Set `n_max_iter=0` in place of `optimization=False`. For `fuzzy_clustering=True`, set `initialization_algorithm="spectral_fuzzy_clustering"`.
- Replace `FuzzyCoverPersistence(...).fit_transform(old_cover)` with `fuzzy_cover_persistence(old_cover.T, ...)`, imported from `shapediscover`. It returns GUDHI tuples and defaults to `-birth`. `model.fit_persistence()` uses `-log(birth)` and returns `model`.
- Transpose old cover-element-major matrices once before using them with `fuzzy_cover_persistence`, `plot_nerve`, or `plot_pointcloud_with_function`. Do not transpose new fitted covers.
- Replace `shapediscover_plot` with explicit calls to `plot_nerve`, `plot_pointcloud_with_function`, or `plot_persistence_barcode`. Import `plot_persistence_barcode` from `shapediscover.shapediscover_plot`.
- Pass `random_state` to the constructor instead of `seed` to `fit`. The estimator rejects non-scalar NumPy seed arrays. For a one-element array, pass `random_state=int(seed.item())` or a Python integer. Fit no longer prints, plots, or stores training snapshots.
- Remove the `simplex_p` keyword. The estimator uses `p=5`.
- Remove the `inner_layer_widths` keyword. The point-cloud network uses one hidden layer of width `n_cover`. The graph network uses two.
- Remove the `n_eigenfunctions` keyword. The estimator requests `n_cover` spectral eigenfunctions.
- Remove the `learning_rate` keyword. The estimator uses a fixed Adam learning rate of `0.1`.
- Remove the `early_stop` keyword. The estimator uses its default stopping policy. Use `n_max_iter` to limit the number of iterations.
- Remove the `early_stop_tolerance` keyword. The estimator uses an internal gradient tolerance of `1e-4`.


## Authors

[Luis Scoccola](https://luisscoccola.com/) and [Uzu Lim](https://sites.google.com/view/uzulim/main).

## References

<a id="1">[SLH, ICML25]</a> 
*Cover learning for large-scale topology representation*. Luis Scoccola, Uzu Lim, Heather A. Harrington. International Conference on Machine Learning (ICML 2025)

## License

This software is published under the 3-clause BSD license.
