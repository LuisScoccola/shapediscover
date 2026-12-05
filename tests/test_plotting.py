import matplotlib.pyplot as plt
import numpy as np
import pytest

from shapediscover import plot_nerve


OVERLAP = np.array([[1, 0, 0], [1, 1, 1], [0, 1, 1]])


def test_static_plot_layout_includes_single_point_intersections():
    pytest.importorskip("networkx")
    fig = plot_nerve(OVERLAP, 0.5)
    try:
        lengths = [np.linalg.norm(np.diff(line.get_xydata(), axis=0)) for line in fig.axes[0].lines]
        assert len(lengths) == 2
        assert max(lengths) < 2 * min(lengths)
    finally:
        plt.close(fig)


def capture_interactive_networks(monkeypatch):
    network = pytest.importorskip("pyvis.network")
    pytest.importorskip("glasbey")
    networks = []

    def capture(self, *args, **kwargs):
        networks.append(self)

    monkeypatch.setattr(network.Network, "show", capture)
    return networks


def test_interactive_plot_pairs_edges_with_their_widths(monkeypatch):
    networks = capture_interactive_networks(monkeypatch)
    plot_nerve(OVERLAP, 0.5, labels=[0, 1, 1], interactive=True)
    widths = {(edge["from"], edge["to"]): edge["width"] for edge in networks[0].edges}
    assert set(widths) == {(0, 1), (1, 2)}
    assert widths[0, 1] / widths[1, 2] == pytest.approx(np.log(2) / np.log(3))


@pytest.mark.parametrize("cover,dimension,n_vertices", [(np.zeros((2, 3)), 2, 0), (OVERLAP, 0, 3)])
def test_static_plot_handles_empty_and_vertex_only_nerve(cover, dimension, n_vertices):
    pytest.importorskip("networkx")
    fig = plot_nerve(cover, 0.5, max_dimension=dimension)
    try:
        assert len(fig.axes[0].patches) == n_vertices
        assert not fig.axes[0].lines
    finally:
        plt.close(fig)


@pytest.mark.parametrize("cover,dimension,n_vertices,n_edges", [(np.zeros((2, 3)), 2, 0, 0), (np.eye(3), 2, 3, 0), (OVERLAP, 0, 3, 0), (OVERLAP, 2, 3, 2)])
def test_interactive_plot_handles_unlabeled_nerve(monkeypatch, cover, dimension, n_vertices, n_edges):
    networks = capture_interactive_networks(monkeypatch)
    plot_nerve(cover, 0.5, max_dimension=dimension, interactive=True)
    assert len(networks[0].nodes) == n_vertices
    assert len(networks[0].edges) == n_edges
    assert all("image" not in node for node in networks[0].nodes)


def test_interactive_plot_writes_html_in_clean_directory(monkeypatch, tmp_path):
    pytest.importorskip("pyvis")
    pytest.importorskip("glasbey")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("webbrowser.open", lambda _: False)
    plot_nerve(np.ones((2, 3)), 0.5, labels=[0, 1, 1], interactive=True, plot_letters=False)
    html = (tmp_path / "visualizations/pyvis_test.html").read_text()
    assert "vis.Network" in html
    assert '"label": "A"' in html
    plot_nerve(np.ones((2, 3)), 0.5, interactive=True, plot_name="nested/nerve")
    assert "vis.Network" in (tmp_path / "nested/nerve.html").read_text()
