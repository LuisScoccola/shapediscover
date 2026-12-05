from importlib.metadata import version
import os
import subprocess
import sys

import shapediscover


def test_public_api_is_importable():
    assert isinstance(shapediscover.ShapeDiscover, type)
    assert isinstance(shapediscover.ShapeDiscoverLite, type)
    assert isinstance(shapediscover.FuzzyCoverPersistence, type)
    assert callable(shapediscover.plot_nerve)
    assert callable(shapediscover.plot_pointcloud_with_function)
    assert callable(shapediscover.shapediscover_plot)
    assert shapediscover.__version__ == version("shapediscover")


def test_import_does_not_set_numba_threading_layer():
    env = os.environ.copy()
    env.pop("NUMBA_THREADING_LAYER", None)
    subprocess.run(
        [sys.executable, "-c", "import os, shapediscover; assert 'NUMBA_THREADING_LAYER' not in os.environ"],
        env=env,
        check=True,
    )
