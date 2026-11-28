from base64 import b64encode
from io import BytesIO
from itertools import combinations
from pathlib import Path

import gudhi
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import LabelEncoder

from .fuzzy_cover import (
    fuzzy_cover_to_filtered_complex,
    fuzzy_cover_to_weighted_edges,
    fuzzy_cover_with_labels_to_fractions,
    threshold_fuzzy_cover,
)
from .nerve_layout import nerve_layout


def ith_letter(i):
    n_letters = 26
    if i <= n_letters - 1:
        return chr(ord("A") + i)
    return chr(ord("a") + i - n_letters)


def plot_losses(historical_losses, losses_names, from_onwards=0, figsize=(10, 2)):
    fig = plt.figure(figsize=figsize)
    for historical_loss, loss_name in zip(historical_losses, losses_names):
        historical_loss = np.array(historical_loss)
        if historical_loss.shape[0] == 0:
            continue
        keep = historical_loss[:, 0] >= from_onwards
        plt.plot(
            historical_loss[keep, 0],
            historical_loss[keep, 1],
            marker="o",
            label=loss_name,
            markersize=0,
        )
    plt.legend()
    return fig


def plot_pointcloud_with_function(
    pointcloud,
    covers,
    point_size=10,
    figsize=(15, 8),
    enumerate_plots=False,
    plot_name=None,
):
    if isinstance(covers, np.matrix) or not hasattr(covers, "shape") or not hasattr(covers, "__getitem__"):
        covers = np.asarray(covers)
    if len(covers.shape) == 1:
        n_cover_elements = covers.shape[0]
        memberships = (covers[i] for i in range(n_cover_elements))
    else:
        n_cover_elements = covers.shape[1]
        if hasattr(covers, "iloc"):
            memberships = (covers.iloc[:, i] for i in range(n_cover_elements))
        elif len(covers.shape) == 2 and hasattr(covers, "T"):
            cover_rows = covers.T
            memberships = (cover_rows[i] for i in range(n_cover_elements))
        else:
            memberships = (covers[:, i] for i in range(n_cover_elements))
    n_columns = min(n_cover_elements, 6)
    n_rows = (n_cover_elements + n_columns - 1) // n_columns
    fig, axes = plt.subplots(n_rows, n_columns, figsize=figsize, squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i < n_cover_elements:
            ax.scatter(
                pointcloud[:, 0], pointcloud[:, 1], c=next(memberships), s=point_size, vmin=0, vmax=1
            )
            if enumerate_plots:
                ax.set_title(ith_letter(i))
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")

    fig.tight_layout()
    if plot_name:
        fig.savefig(f"{plot_name}.png", bbox_inches="tight", dpi=150)
    return fig


def plot_2d_simplicial_complex(simplices, vertex_radii, positions, plot_vertices=True, ax=None):
    if not ax:
        ax = plt.gca()
    if len(simplices) >= 2:
        edges = {tuple(sorted(edge)) for simplex in simplices[1] for edge in combinations(simplex, 2)}
        for i, j in edges:
            (x0, y0), (x1, y1) = positions[i], positions[j]
            ax.add_line(plt.Line2D([x0, x1], [y0, y1], color="black", zorder=1, lw=0.7))
    if len(simplices) >= 3:
        triangles = {
            tuple(sorted(triangle)) for simplex in simplices[2] for triangle in combinations(simplex, 3)
        }
        for i, j, k in triangles:
            (x0, y0), (x1, y1), (x2, y2) = positions[i], positions[j], positions[k]
            ax.add_patch(plt.Polygon(
                [[x0, y0], [x1, y1], [x2, y2]], edgecolor="black", facecolor=plt.cm.Blues(0.6),
                zorder=2, alpha=0.4, lw=0.5,
            ))
    if plot_vertices:
        for pos, radius in zip(positions, vertex_radii):
            ax.add_patch(plt.Circle(
                pos, radius=radius, zorder=3, lw=1, edgecolor="Black", facecolor="blue"
            ))


def plot_nerve(
    cover,
    threshold,
    labels=None,
    max_dimension=2,
    max_vertex_size=1,
    seed=0,
    plot_letters=True,
    dummy_legend=False,
    interactive=False,
    plot_name=None,
):
    """Plot the nerve of a cover of shape ``(n_samples, n_cover)``.

    Return a Matplotlib figure by default. With ``interactive=True``, write
    and open an HTML plot. Optional ``labels`` follow the cover's row order.
    """
    binary_cover, active = threshold_fuzzy_cover(cover, threshold)
    vertex_ids = np.flatnonzero(active)
    if interactive:
        return _plot_interactive_nerve(binary_cover, vertex_ids, labels, max_dimension, dummy_legend, plot_name)
    positions = nerve_layout(binary_cover, seed=seed)
    return _plot_static_nerve(
        binary_cover, vertex_ids, positions, max_dimension, max_vertex_size, plot_letters, plot_name
    )


def _plot_static_nerve(cover, vertex_ids, positions, max_dimension, max_vertex_size, plot_letters, plot_name):
    simplices = fuzzy_cover_to_filtered_complex(cover, max_dimension=max_dimension).cut(0.5)
    radii = np.log1p(cover.sum(axis=0))
    if len(radii):
        radii *= max_vertex_size / radii.max()
    fig, ax = plt.subplots()
    plot_2d_simplicial_complex(simplices, radii, positions, ax=ax)
    if plot_letters:
        for vertex, position in zip(vertex_ids, positions):
            ax.annotate(ith_letter(vertex), position + [0.05, 0])
    if len(vertex_ids):
        xmin, ymin = positions.min(axis=0) - 0.5
        xmax, ymax = positions.max(axis=0) + 0.5
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
    ax.axis("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")
    if plot_name:
        fig.savefig(f"{plot_name}.png", bbox_inches="tight", dpi=150)
    return fig


def _plot_interactive_nerve(cover, vertex_ids, labels, max_dimension, dummy_legend, plot_name):
    try:
        import glasbey
        from pyvis.network import Network
    except ImportError as exc:
        raise ImportError(
            "Interactive nerve plots require pyvis and glasbey. Install shapediscover[viz]."
        ) from exc

    fractions = None
    if labels is not None and len(vertex_ids):
        fractions = fuzzy_cover_with_labels_to_fractions(cover, labels)
        classes = LabelEncoder().fit(labels).classes_
        n_colors = sum(label != -1 for label in classes)
        palette = iter(glasbey.create_palette(palette_size=n_colors) if n_colors else [])
        colors = ["grey" if label == -1 else next(palette) for label in classes]
        if dummy_legend:
            classes = range(len(classes))

    network = Network(height="1200px", width="100%", cdn_resources="in_line")
    network.force_atlas_2based()
    network.show_buttons(filter_=["physics"])
    radii = np.log1p(cover.sum(axis=0))
    largest_radius = radii.max() if len(radii) else 1
    for i, vertex in enumerate(vertex_ids):
        style = {"shape": "dot"} if fractions is None else {
            "shape": "image", "image": _pie_chart(fractions[:, i], colors)
        }
        network.add_node(int(vertex), label=ith_letter(vertex), size=60 * radii[i] / largest_radius,
                         labelHighlightBold=False, **style)

    if max_dimension >= 1:
        edges, weights = fuzzy_cover_to_weighted_edges(cover)
        if len(weights):
            lengths = 0.1 * weights.min() / weights
            widths = 10 * np.log1p(weights) / largest_radius
            for (i, j), length, width in zip(edges, lengths, widths):
                network.add_edge(int(vertex_ids[i]), int(vertex_ids[j]), length=length, width=width,
                                 color="black", smooth=True)

    if fractions is not None:
        network.add_node(-1, x=0, y=0, shape="image", image=_legend(classes, colors), size=60, physics=False)

    path = Path(f"{plot_name}.html" if plot_name else "visualizations/pyvis_test.html")
    path.parent.mkdir(parents=True, exist_ok=True)
    network.show(str(path), notebook=False)


def _pie_chart(fractions, colors):
    fig, ax = plt.subplots()
    ax.pie(fractions, colors=colors)
    ax.add_patch(plt.Circle((0, 0), radius=1, zorder=3, lw=5, edgecolor="Black", fill=False))
    ax.axis("equal")
    return _svg_data_url(fig)


def _legend(classes, colors):
    fig, ax = plt.subplots(figsize=(1, 1))
    for color, label in zip(colors, classes):
        ax.scatter([], [], color=color, label=label)
    ax.legend(loc="center")
    ax.axis("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")
    return _svg_data_url(fig)


def _svg_data_url(fig):
    with BytesIO() as buffer:
        fig.savefig(buffer, format="svg", transparent=True, bbox_inches="tight")
        plt.close(fig)
        return "data:image/svg+xml;base64," + b64encode(buffer.getvalue()).decode("ascii")


def plot_persistence_barcode(persistence_diagram, plot_name=None):
    """Return a Matplotlib barcode figure for GUDHI persistence pairs."""
    fig, ax = plt.subplots(figsize=(8, 2))
    gudhi.plot_persistence_barcode(persistence_diagram, axes=ax)
    ax.set_title("")
    if plot_name:
        fig.savefig(f"{plot_name}.eps", bbox_inches="tight")
    return fig
