from pathlib import Path
import re

import matplotlib.pyplot as plt
import pytest


README = Path(__file__).resolve().parents[1] / "README.md"


def run_example(heading):
    section = README.read_text().split(f"### {heading}\n", 1)[1]
    section = re.split(r"^#{1,3} ", section, maxsplit=1, flags=re.MULTILINE)[0]
    scripts = re.findall(r"^```python\n(.*?)\n```$", section, flags=re.MULTILINE | re.DOTALL)
    assert scripts, f"No Python examples in {heading}"
    namespace = {}
    for script in scripts:
        exec(script, namespace)
    return namespace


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


def test_visualization_example_writes_html(monkeypatch, tmp_path):
    pytest.importorskip("pyvis")
    pytest.importorskip("glasbey")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("webbrowser.open", lambda _: False)

    namespace = run_example("Visualization")

    assert "vis.Network" in (tmp_path / "digits.html").read_text()
    assert any(dim == 0 and birth == -1 and death == float("inf") for dim, (birth, death) in namespace["pairs"])
