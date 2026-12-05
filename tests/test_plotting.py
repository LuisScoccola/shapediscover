import matplotlib.pyplot as plt
import numpy as np
import pytest

from shapediscover import plot_nerve, plot_pointcloud_with_function
from shapediscover.shapediscover_plot import plot_2d_simplicial_complex


OVERLAP = np.array([[1, 1, 0], [0, 1, 1], [0, 1, 1]])


@pytest.mark.parametrize("positions_type,triangle_type", [(list, list), (tuple, list), (np.array, tuple)])
def test_simplicial_complex_plot_accepts_sequences(positions_type, triangle_type):
    positions = positions_type([(0., 0.), (1., 0.), (1., 1.)])
    edges = [(0, 1), (1, 2), (0, 2)]
    simplices = [[(0,), (1,), (2,)], edges, [triangle_type((0, 1, 2))]]
    figure, axis = plt.subplots()
    try:
        plot_2d_simplicial_complex(simplices, [0.1] * 3, positions, ax=axis)
        assert len(axis.lines) == len(edges)
        assert len(axis.patches) == 4
        actual_edges = {tuple(map(tuple, line.get_xydata())) for line in axis.lines}
        assert actual_edges == {(tuple(positions[i]), tuple(positions[j])) for i, j in edges}
        np.testing.assert_array_equal(axis.patches[0].get_xy(), [*positions, positions[0]])
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    "edge,triangle",
    [pytest.param((0, 1), (0, 1, 2), id="exact"), pytest.param((1, 0), (2, 1, 0), id="reversed")],
)
def test_simplicial_complex_plot_deduplicates_faces(edge, triangle):
    positions = [(0, 0), (1, 0), (0, 1)]
    simplices = [[], [(0, 1), (0, 2), (1, 2), edge], [(0, 1, 2), triangle]]
    figure, axis = plt.subplots()
    try:
        plot_2d_simplicial_complex(simplices, [], positions, plot_vertices=False, ax=axis)
        assert len(axis.lines) == 3
        assert len(axis.patches) == 1
        np.testing.assert_array_equal(axis.patches[0].get_xy(), [*positions, positions[0]])
    finally:
        plt.close(figure)


def test_simplicial_complex_plot_expands_larger_entries_into_faces():
    positions = ((0, 0), (1, 0), (0, 1), (1, 1))
    simplices = [[], [(2, 1, 0), (1, 0)], [(3, 2, 1, 0), (1, 2, 0)]]
    figure, axis = plt.subplots()
    try:
        plot_2d_simplicial_complex(simplices, [], positions, plot_vertices=False, ax=axis)
        assert len(axis.lines) == 3
        assert len(axis.patches) == 4
        edges = {tuple(map(tuple, line.get_xydata())) for line in axis.lines}
        assert edges == {(positions[i], positions[j]) for i, j in [(0, 1), (0, 2), (1, 2)]}
        triangles = {tuple(map(tuple, patch.get_xy()[:-1])) for patch in axis.patches}
        assert triangles == {
            (positions[i], positions[j], positions[k])
            for i, j, k in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
        }
    finally:
        plt.close(figure)


def test_static_plot_layout_includes_single_point_intersections():
    pytest.importorskip("networkx")
    fig = plot_nerve(OVERLAP, 0.5)
    try:
        lengths = [np.linalg.norm(np.diff(line.get_xydata(), axis=0)) for line in fig.axes[0].lines]
        assert len(lengths) == 2
        assert max(lengths) < 2 * min(lengths)
    finally:
        plt.close(fig)


def test_sample_major_pointcloud_colors_and_original_nerve_letters():
    pytest.importorskip("networkx")
    points = np.arange(10).reshape(5, 2)
    cover = np.column_stack(([0.8, 0, 1, 0, 0], np.zeros(5), [0, 1, 1, 0.5, 0]))
    pointcloud = plot_pointcloud_with_function(points, cover, enumerate_plots=True)
    nerve = plot_nerve(cover, 0.5)
    try:
        for axis, membership, title in zip(pointcloud.axes, cover.T, "ABC", strict=True):
            assert axis.get_title() == title
            np.testing.assert_array_equal(axis.collections[0].get_offsets(), points)
            np.testing.assert_array_equal(axis.collections[0].get_array(), membership)
        assert [text.get_text() for text in nerve.axes[0].texts] == ["A", "C"]
    finally:
        plt.close(pointcloud)
        plt.close(nerve)


@pytest.mark.parametrize("cover_type", ["masked", "nullable", "list"])
def test_pointcloud_preserves_membership_visibility(cover_type):
    points = np.arange(8).reshape(4, 2)
    cover = np.array([[0.1, 0.9], [0.9, 0.1], [0.7, 0.3], [0.2, 0.8]])
    mask = np.array([[False, False], [True, False], [False, True], [False, False]])
    if cover_type == "masked":
        memberships = np.ma.array(cover, mask=mask)
    elif cover_type == "nullable":
        pandas = pytest.importorskip("pandas")
        memberships = pandas.DataFrame(np.where(mask, np.nan, cover), dtype="Float64")
    else:
        memberships = cover.tolist()
        mask[:] = False
    figure = plot_pointcloud_with_function(points, memberships)
    try:
        figure.canvas.draw()
        for i, axis in enumerate(figure.axes):
            artist = axis.collections[0]
            np.testing.assert_array_equal(artist.get_facecolors()[:, 3], ~mask[:, i])
            np.testing.assert_array_equal(artist.get_array().compressed(), cover[~mask[:, i], i])
    finally:
        plt.close(figure)


def test_pointcloud_accepts_one_sample_membership_vector():
    figure = plot_pointcloud_with_function(np.array([[0, 0]]), np.array([0.2, 0.8]))
    try:
        for axis, membership in zip(figure.axes, [0.2, 0.8], strict=True):
            np.testing.assert_array_equal(axis.collections[0].get_array(), [membership])
    finally:
        plt.close(figure)


def test_pointcloud_uses_integer_lookup_for_one_sample_series():
    pandas = pytest.importorskip("pandas")
    memberships = pandas.Series([0.1, 0.9], index=[1, 0])
    figure = plot_pointcloud_with_function(np.array([[0, 0]]), memberships, enumerate_plots=True)
    try:
        assert [axis.get_title() for axis in figure.axes] == ["A", "B"]
        for axis, membership in zip(figure.axes, [0.9, 0.1], strict=True):
            np.testing.assert_array_equal(axis.collections[0].get_array(), [membership])
    finally:
        plt.close(figure)


@pytest.mark.parametrize("threshold", [0.5, np.full((4, 1), 0.5)])
@pytest.mark.parametrize("expose_shape", [False, True])
def test_nerve_uses_native_comparison_without_transpose(expose_shape, threshold):
    pytest.importorskip("networkx")

    class OrderedComparison:
        def __init__(self, data):
            self.data = data
            if expose_shape:
                self.shape = data.shape

        def __lt__(self, threshold):
            return self.data > threshold

        def __array__(self, dtype=None, copy=None):
            return np.array(self.data, dtype=dtype, copy=copy)

    cover = np.array([[0.8, 0.85, 0.9], [0.9, 0.9, 0.1], [0.8, 0.9, 0.2], [0.9, 0.9, 0.1]])
    figure = plot_nerve(OrderedComparison(cover), threshold)
    try:
        assert [text.get_text() for text in figure.axes[0].texts] == ["C"]
        assert len(figure.axes[0].patches) == 1
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    "make_threshold", [np.array, tuple, lambda values: np.tile(values, (1, 3))]
)
def test_nerve_threshold_broadcasts_over_samples(make_threshold):
    pytest.importorskip("networkx")
    cover = np.array([[0.9, 0.4, 0.2], [0.3, 0.2, 0.1], [0.1, 0.3, 0.2], [0.6, 0.3, 0.2]])
    threshold = make_threshold([(0.8,), (0.4,), (0.4,), (0.5,)])
    figure = plot_nerve(cover, threshold)
    try:
        assert [text.get_text() for text in figure.axes[0].texts] == ["A"]
    finally:
        plt.close(figure)


def test_nerve_threshold_respects_array_comparison():
    pytest.importorskip("networkx")

    class PercentCover(np.ndarray):
        def __lt__(self, threshold):
            return self.view(np.ndarray) / 100 < threshold

    cover = np.array([[80, 0], [0, 20], [60, 40]]).view(PercentCover)
    figure = plot_nerve(cover, 0.5)
    try:
        assert [text.get_text() for text in figure.axes[0].texts] == ["A"]
    finally:
        plt.close(figure)


def test_cover_plots_accept_numpy_array_protocol():
    pytest.importorskip("networkx")

    class ArrayOnly:
        def __init__(self, data):
            self.data = data
            self.shape = data.shape

        @property
        def T(self):
            return ArrayOnly(self.data.T)

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self.data, dtype=dtype)

    figure = plot_pointcloud_with_function(np.arange(6).reshape(3, 2), ArrayOnly(OVERLAP))
    try:
        for axis, membership in zip(figure.axes, OVERLAP.T, strict=True):
            np.testing.assert_array_equal(axis.collections[0].get_array(), membership)
    finally:
        plt.close(figure)
    figure = plot_nerve(ArrayOnly(OVERLAP), 0.5)
    try:
        assert [text.get_text() for text in figure.axes[0].texts] == list("ABC")
    finally:
        plt.close(figure)


@pytest.mark.parametrize("n_cover", [1, 12])
def test_pointcloud_honors_figsize_without_extra_panels(n_cover):
    points = np.arange(10).reshape(5, 2)
    figure = plot_pointcloud_with_function(points, np.ones((5, n_cover)), figsize=(7, 3))
    try:
        np.testing.assert_array_equal(figure.get_size_inches(), [7, 3])
        assert len(figure.axes) == n_cover
    finally:
        plt.close(figure)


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
    plot_nerve(np.ones((3, 2)), 0.5, labels=[0, 1, 1], interactive=True, plot_letters=False)
    html = (tmp_path / "visualizations/pyvis_test.html").read_text()
    assert "vis.Network" in html
    assert '"label": "A"' in html
    assert html.count('"image": "data:image/svg+xml;base64,') == 3
    cover = np.array([[1, 0, 0], [0, 0, 1]])
    plot_nerve(cover, 0.5, labels=["left", "right"], interactive=True, plot_name="nested/nerve")
    html = (tmp_path / "nested/nerve.html").read_text()
    assert "vis.Network" in html
    assert '"label": "C"' in html
    assert '"label": "B"' not in html
