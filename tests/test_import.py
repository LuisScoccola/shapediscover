from importlib.metadata import version
import os
import subprocess
import sys

import shapediscover


def test_public_api_is_importable():
    assert isinstance(shapediscover.ShapeDiscover, type)
    assert callable(shapediscover.fuzzy_cover_persistence)
    assert not hasattr(shapediscover, "ShapeDiscoverLite")
    assert not hasattr(shapediscover, "FuzzyCoverPersistence")
    assert callable(shapediscover.plot_nerve)
    assert callable(shapediscover.plot_pointcloud_with_function)
    assert not hasattr(shapediscover.shapediscover_plot, "shapediscover_plot")
    assert callable(shapediscover.shapediscover_plot.plot_persistence_barcode)
    assert shapediscover.__version__ == version("shapediscover")


def test_import_does_not_set_numba_threading_layer():
    env = os.environ.copy()
    env.pop("NUMBA_THREADING_LAYER", None)
    subprocess.run(
        [sys.executable, "-c", "import os, shapediscover; assert 'NUMBA_THREADING_LAYER' not in os.environ"],
        env=env,
        check=True,
    )
