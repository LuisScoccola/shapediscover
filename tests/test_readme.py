from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

import shapediscover


README = Path(__file__).resolve().parents[1] / "README.md"


def run_example(heading):
    section = README.read_text().split(f"### {heading}\n", 1)[1]
    script = re.search(r"```python\n(.*?)\n```", section, re.DOTALL)[1]
    exec(script, {})


def test_topology_example_runs_on_its_own(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    try:
        run_example("Topological inference")
        assert len(shown) == 1
        assert shown[0].axes
    finally:
        plt.close("all")


def test_visualization_example_runs_with_local_samples(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(42)
    samples = [(image, i % 10) for i, image in enumerate(rng.integers(256, size=(60, 8, 8)))]
    torchvision = ModuleType("torchvision")
    torchvision.datasets = SimpleNamespace(MNIST=lambda **kwargs: samples)
    monkeypatch.setitem(sys.modules, "torchvision", torchvision)
    plots = []
    monkeypatch.setattr(shapediscover, "plot_nerve", lambda cover, **kwargs: plots.append((cover, kwargs)))

    run_example("Visualization")

    [(cover, kwargs)] = plots
    assert cover.shape == (10, len(samples))
    np.testing.assert_array_equal(kwargs["labels"], [label for _, label in samples])
    assert kwargs["interactive"]
