"""Shared matterviz building blocks for the project's plots."""

import string
from collections.abc import Mapping, Sequence
from typing import Any

import matterviz as mv
import numpy as np
import pandas as pd
from matterviz.widgets.box_plot import BoxPlotWidget
from matterviz.widgets.grid import WidgetGrid
from numpy.typing import ArrayLike

from dielectrics import Key, crystal_sys_order


# dataframe columns to axis labels, with units where Key.label has none
axis_labels: dict[str, str] = {
    **{key.value: key.label for key in Key},
    Key.bandgap: "E<sub>gap</sub> (eV)",
    Key.bandgap_hse: "E<sub>gap HSE</sub> (eV)",
    Key.bandgap_mp: "E<sub>gap MP</sub> (eV)",
    Key.bandgap_pbe: "E<sub>gap PBE</sub> (eV)",
    Key.bandgap_us: "E<sub>gap us</sub> (eV)",
    Key.bandgap_wren: "E<sub>gap Wren</sub> (eV)",
    Key.e_above_hull_mp: "E<sub>hull dist MP</sub> (eV/atom)",
    Key.e_above_hull_pbe: "E<sub>hull dist PBE</sub> (eV/atom)",
    Key.e_above_hull_wren: "E<sub>hull dist Wren</sub> (eV/atom)",
    Key.e_form_wren: "E<sub>form Wren</sub> (eV/atom)",
    Key.e_per_atom: "Energy (eV/atom)",
    Key.freq: "Frequency (Hz)",
}


def subscript(formula: str) -> str:
    """Chemical formula with subscript digits for plot text that doesn't render HTML."""
    return formula.translate(str.maketrans(string.digits, "₀₁₂₃₄₅₆₇₈₉"))


def points(  # ruff: ignore[too-many-parameters]
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    color: str | None = None,
    size: str | None = None,
    y_error: str | None = None,
    hover: Sequence[str] = (),
    **series: Any,
) -> dict[str, Any]:
    """Scatter plot series of the rows in df that have both x and y.

    Args:
        df (pd.DataFrame): Data to plot.
        x (str): Column of the x values.
        y (str): Column of the y values.
        color (str | None): Column to color points by.
        size (str | None): Column to size points by.
        y_error (str | None): Column of the error bar lengths.
        hover (Sequence[str]): Columns to show in the tooltip.
        **series: More matterviz series options, e.g. label or point_style.

    Returns:
        dict[str, Any]: Entry for the series list of mv.scatter_plot().
    """
    df = df.dropna(subset=[x, y])
    per_point = {"color_values": color, "size_values": size, "y_error": y_error}
    series |= {key: df[col].to_numpy() for key, col in per_point.items() if col}
    if hover:
        series["metadata"] = df[[*hover]].astype(str).fillna("n/a").to_dict("records")
    return {"x": df[x].to_numpy(), "y": df[y].to_numpy(), "markers": "points"} | series


def density(
    xs: ArrayLike, ys: ArrayLike, *, bins: int = 60, radius: float = 4, **series: Any
) -> dict[str, Any]:
    """Scatter plot series of a 2d histogram: one square per non-empty bin, colored by
    the number of (x, y) pairs in it. Unlike mv.binned_scatter_plot(), it can share a
    plot with other series.
    """
    counts, x_edges, y_edges = np.histogram2d(np.asarray(xs), np.asarray(ys), bins=bins)
    x_idx, y_idx = np.nonzero(counts)
    return {
        "x": (x_edges[x_idx] + x_edges[x_idx + 1]) / 2,
        "y": (y_edges[y_idx] + y_edges[y_idx + 1]) / 2,
        "color_values": counts[x_idx, y_idx],
        "markers": "points",
        "point_style": {
            "symbol_type": "Square",
            "radius": radius,
            "stroke_width": 0,
            "fill_opacity": 0.8,
        },
    } | series


def fom_isolines(
    level_colors: Mapping[float, str], x_max: float, *, x_min: float = 0.1
) -> list[dict[str, Any]]:
    """Dashed lines of constant figure of merit = x * y, one scatter plot series each.

    Args:
        level_colors (Mapping[float, str]): Figures of merit to draw and their colors.
        x_max (float): Where the lines end.
        x_min (float): Where the lines start. Must be positive.

    Returns:
        list[dict[str, Any]]: Entries for the series list of mv.scatter_plot().
    """
    xs = np.geomspace(x_min, x_max, 200)
    return [
        {
            "x": xs,
            "y": level / xs,
            "markers": "line",
            "line_style": {"color": color, "width": 1.5, "dash": "6 4"},
            "label": f"Φ = {level}",
            "hoverable": False,
        }
        for level, color in level_colors.items()
    ]


def ellipse(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    color: str,
    text: str,
    *,
    text_xy: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Scatter plot series of a dotted ellipse filling x_range and y_range with text at
    text_xy, by default in its center.
    """
    (x_0, x_1), (y_0, y_1) = x_range, y_range
    x_mid, y_mid = (x_0 + x_1) / 2, (y_0 + y_1) / 2
    text_x, text_y = text_xy or (x_mid, y_mid)
    angles = np.linspace(0, 2 * np.pi, 100)
    text_offset = {"x": -4 * len(text), "y": 5}  # roughly center the text
    xs = x_mid + (x_1 - x_0) / 2 * np.cos(angles)
    ys = y_mid + (y_1 - y_0) / 2 * np.sin(angles)
    return {
        # the last point only carries the text, so it's cut off from the line
        "x": [*xs, text_x],
        "y": [*ys, text_y],
        "line_breaks": [len(xs)],
        "line_style": {"color": color, "width": 2, "dash": "2 3"},
        "point_style": {"radius": 0, "stroke_width": 0, "fill": color},
        "point_label": [{}] * len(xs)
        + [{"text": text, "font_size": "15px", "offset": text_offset}],
        "label": text,
        "hoverable": False,
    }


def arrows(
    starts: tuple[ArrayLike, ArrayLike],
    ends: tuple[ArrayLike, ArrayLike],
    **series: Any,
) -> dict[str, Any]:
    """Scatter plot series of lines connecting each (x, y) in starts and ends."""
    xs, ys = (
        np.column_stack([start, end]).ravel()
        for start, end in zip(starts, ends, strict=True)
    )
    line_style = {"color": "gray", "width": 1}
    return {
        "x": xs,
        "y": ys,
        "line_breaks": list(range(2, len(xs), 2)),
        "markers": "line",
        "line_style": line_style,
        "hoverable": False,
    } | series


def hist_grid(
    df: pd.DataFrame, *, log: bool = False, n_cols: int = 3, **kwargs: Any
) -> WidgetGrid:
    """Grid of histograms, one per numeric column of df.

    Args:
        df (pd.DataFrame): Data to plot. Missing values are ignored.
        log (bool): Whether to use a logarithmic count axis.
        n_cols (int): Number of grid columns.
        **kwargs: Passed to mv.histogram(), e.g. bins.
    """
    hists = {}
    for col in df.select_dtypes("number").dropna(axis=1, how="all"):
        hists[col] = mv.histogram(
            df[col].dropna(),
            x_axis={"label": axis_labels.get(col, col)},
            y_axis={"scale_type": "log" if log else "linear"},
            **kwargs,
        )
    return mv.widget_grid(hists, n_cols=n_cols)


def crystal_sys_violins(
    df: pd.DataFrame, elec_col: str, ionic_col: str, **kwargs: Any
) -> BoxPlotWidget:
    """Distributions of the electronic (left halves) and ionic (right halves) dielectric
    constant by crystal system, from high to low symmetry.

    Tick labels give each system's number and share of materials and the mean of its 30
    highest electronic and ionic dielectric constants. Recreates figure 3 of the Atomate
    Dielectric paper https://rdcu.be/clY2X.
    """
    halves = ((elec_col, "blue", "negative"), (ionic_col, "orange", "positive"))
    series = []
    for crystal_sys in crystal_sys_order:
        df_group = df[df[Key.crystal_sys] == crystal_sys]
        elec_top, ionic_top = (
            df_group[col].nlargest(30).mean() for col in (elec_col, ionic_col)
        )
        category = (
            f"{crystal_sys}\n{len(df_group):,} = {len(df_group) / len(df):.0%}\n"
            f"{elec_top:.0f} | {ionic_top:.0f}"
        )
        for col, color, side in halves:
            half = {"y": df_group[col].dropna(), "label": axis_labels[col]}
            half |= {"color": color, "side": side, "point_side": side}
            series.append(half | {"category": category})
    y_label = "ε<sub>elec</sub> (blue) | ε<sub>ionic</sub> (orange)"
    defaults: dict[str, Any] = {
        "kind": "violin",
        "show_mean": True,
        "y_axis": {"label": y_label},
        "padding": {"b": 60},  # make room for 3 lines of tick labels
    }
    return mv.box_plot(series, **defaults | kwargs)


def viridis_cells(
    values: pd.Series, *, v_min: float | None = None, v_max: float | None = None
) -> list[str]:
    """CSS that colors table cells by value, for use with pandas Styler.apply().

    Args:
        values (pd.Series): Table column.
        v_min (float | None): Value at the dark end. Defaults to the column minimum.
        v_max (float | None): Value at the bright end. Defaults to the column maximum.

    Returns:
        list[str]: One style per cell, empty for missing values.
    """
    v_min = values.min() if v_min is None else v_min
    v_max = values.max() if v_max is None else v_max
    fractions = (values.astype(float) - v_min) / (v_max - v_min)
    # evenly spaced viridis colors
    hex_colors = "440154 482878 3e4989 31688e 26828e 1f9e89 35b779 6ece58 b5de2b fde725"
    stops = np.array([list(bytes.fromhex(color)) for color in hex_colors.split()])
    positions = np.linspace(0, 1, len(stops))
    rgb = np.column_stack(
        [np.interp(fractions, positions, channel) for channel in stops.T]
    )
    return [
        ""
        if np.isnan(fraction)
        else f"background-color: rgb({red:.0f}, {green:.0f}, {blue:.0f}); "
        f"color: {'white' if fraction < 0.6 else 'black'}"
        for fraction, (red, green, blue) in zip(fractions, rgb, strict=True)
    ]
