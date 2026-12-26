"""Interactive Pareto front of band gap vs dielectric constant. Run the cells in a
notebook or VS Code to click on points, view their structure and edit their notes and
selection status. Also writes the standalone page served on GitHub Pages.
"""

# %%
import os
from typing import Any

import ipywidgets
import matterviz as mv
import pandas as pd
from bson import ObjectId
from IPython.display import display

from dielectrics import DATA_DIR, Key, SelectionStatus, today
from dielectrics.db import db
from dielectrics.db.fetch_data import df_diel_from_task_coll
from dielectrics.plots import arrows, density, ellipse, fom_isolines, points, subscript


module_dir = os.path.dirname(__file__)
hover_cols = [
    Key.mat_id,
    Key.formula,
    Key.bandgap_us,
    Key.bandgap_pbe,
    Key.bandgap_mp,
    Key.bandgap_hse,
    Key.diel_total_pbe,
    Key.diel_total_wren,
    Key.diel_total_mp,
    Key.fom_pbe,
    Key.fom_wren,
    Key.e_above_hull_pbe,
    Key.selection_status,
    Key.date,
]


# %% see db/readme.md for details on how candidates in each df were selected
df_all = df_diel_from_task_coll({}).round(3)

df_diel_mp = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-train.json.bz2")
# discard negative and unrealistically large dielectric constants
df_diel_mp = df_diel_mp.query(f"0 < {Key.diel_total_mp} < 2000").round(3)

# qz3 for author last name initials (https://rdcu.be/cCMga)
# unprocessed JSON from https://doi.org/10.6084/m9.figshare.10482707.v2
df_qz3 = pd.read_csv(f"{DATA_DIR}/others/qz3/qz3-diel.csv.bz2").round(3)

df_yim = pd.read_json(f"{DATA_DIR}/others/yim/dielectrics.json.bz2")
df_yim = df_yim.query(f"0 < {Key.diel_total_pbe} < 1000").rename(
    columns={"possible_mp_id": Key.mat_id}
)
df_yim = df_yim.dropna(subset=[Key.mat_id, Key.formula])
for functional in ("pbe", "hse"):
    df_yim[f"fom_{functional}"] = (
        df_yim[f"bandgap_{functional}"] * df_yim[Key.diel_total_pbe]
    )
df_yim = df_yim.nlargest(500, Key.fom_pbe)


# %%
series: list[dict[str, Any]] = []
# rows behind the points of each series, for looking up clicked points
series_rows: dict[int, pd.DataFrame] = {}


def add_points(
    df: pd.DataFrame, x_col: str, y_col: str, label: str, **kwargs: Any
) -> None:
    """Add a scatter series, hidden until clicked in the legend unless visible=True."""
    df = df.dropna(subset=[x_col, y_col])
    # don't show columns with > 90% missing data
    hover = [col for col in hover_cols if col in df and df[col].notna().mean() > 0.1]
    series_rows[len(series)] = df
    options: dict[str, Any] = {"visible": False, "label": label} | kwargs
    series.append(points(df, x_col, y_col, hover=hover, **options))


def add_shifts(
    df: pd.DataFrame,
    group: str,
    start: tuple[str, str, str, str],
    end: tuple[str, str, str, str],
) -> None:
    """Add two scatter series connected by lines, all in one legend group.

    Args:
        df (pd.DataFrame): Materials to plot.
        group (str): Legend group title.
        start (tuple[str, str, str, str]): Name, x, y and figure of merit column of the
            points at which lines start.
        end (tuple[str, str, str, str]): Same for the points at which they end.
    """
    df = df.dropna(subset=[*start[1:3], *end[1:3]])
    starts, ends = ((df[x_col], df[y_col]) for _, x_col, y_col, _ in (start, end))
    legend = {"legend_group": group, "visible": False}
    series.append(arrows(starts, ends, label=f"{len(df):,} shifts", **legend))
    for name, x_col, y_col, fom_col in (start, end):
        label = f"{name} mean FoM = {df[fom_col].mean():.0f}"
        add_points(df, x_col, y_col, label, **legend)


# %% other people's data
mp_cols = (Key.diel_total_mp, Key.bandgap_mp)
mp_label = f"Density of {len(df_diel_mp):,} MP training points"
mp_density = density(*(df_diel_mp[col] for col in mp_cols), bins=200, label=mp_label)
series.append(mp_density | {"visible": False})

known_diels = [
    # formulas taken from fig. 4 in 2nd atomate dielectric paper https://rdcu.be/cBCqt
    *["AlTlF4", "Bi2SO2", "BiCl3", "BiF3", "HfO2", "SiO2", "SnCl2", "Tl2SnCl6"],
    *["Tl2TiF6", "Tl2SnF6", "TlF"],
    # commercial dielectrics https://rdcu.be/cClNr
    *["ZrO2", "Al2O3", "Y2O3", "SrTiO", "BaTiO3"],
]
# mp-557118 seems like a DFPT calc gone wrong (https://matsci.org/t/40913)
df_petousis = (
    df_diel_mp.query("formula in @known_diels & material_id != 'mp-557118'")
    .sort_values(Key.fom_mp)  # only plot highest FoM polymorph for each formula
    .drop_duplicates(Key.formula, keep="last")
)
petousis_label = f"{len(df_petousis):,} Best Petousis 2017 Candidates (MP data)"
petousis_style = {"symbol_type": "Star", "radius": 7, "fill": "teal"}
add_points(df_petousis, *mp_cols, petousis_label, point_style=petousis_style)

df_top_mp = df_diel_mp.drop(df_petousis.index).nlargest(200, Key.fom_mp)
add_points(df_top_mp, *mp_cols, f"Top {len(df_top_mp):,} MP Training Points")

qz3_label = f"{len(df_qz3):,} Qu et al. 2020 Ternary Oxides"
add_points(df_qz3, Key.diel_total_pbe, Key.bandgap_pbe, qz3_label)

add_shifts(
    df_yim,
    "Yim et al. 2015",
    ("GGA", Key.diel_total_pbe, Key.bandgap_pbe, Key.fom_pbe),
    ("HSE", Key.diel_total_pbe, Key.bandgap_hse, "fom_hse"),
)


# %% our data
is_synth = df_all[Key.selection_status] == SelectionStatus.selected_for_synthesis
df_synth, df_unselected = df_all[is_synth], df_all[~is_synth]

add_points(
    df_synth,
    Key.diel_total_pbe,
    Key.bandgap_us,
    f"{len(df_synth):,} Selected for synthesis",
    visible=True,
    point_style={"symbol_type": "Cross", "radius": 8, "fill": "gold"},
    point_label=[
        {"text": subscript(formula), "auto_placement": True}
        for formula in df_synth[Key.formula]
    ],
)

df_stable = df_unselected.query(f"{Key.e_above_hull_pbe} < 0.1")
is_elemsub = df_stable[Key.mat_id].str.contains("->")
df_best_elemsub = df_stable[is_elemsub].nlargest(100, Key.fom_pbe)
for group, df_group in {
    f"Top {len(df_best_elemsub)} elemental substitutions": df_best_elemsub,
    "Best from all series": df_stable.query(f"{Key.fom_pbe} > 200 & nelements == 3"),
    "2022 calcs < 0.1 eV above hull": df_stable.query("completed_at > '2022-01-01'"),
}.items():
    add_shifts(
        df_group,
        group,
        ("Wren", Key.diel_total_wren, Key.bandgap_us, Key.fom_wren),
        ("VASP", Key.diel_total_pbe, Key.bandgap_us, Key.fom_pbe),
    )


# %%
isolines = fom_isolines(dict.fromkeys((100, 300, 500, 700), "gray"), 500, x_min=10)
# regions of desirable material properties for widely used electronic devices
regions = [
    ellipse((230, 430), (1.5, 3.5), "blue", "RAM"),
    ellipse((120, 320), (2.8, 4.8), "green", "CPU"),
    ellipse((70, 250), (4.5, 6.5), "red", "Flash storage"),
]
pareto_plot = mv.scatter_plot(
    [*series, *isolines, *regions],
    x_axis={"label": "Total dielectric constant"},
    y_axis={"label": "Band gap (eV)"},
    x_range=[0, 500],
    y_range=[0, 7],
    title=f"Pareto Front of Dielectric Constant and Band Gap (data as of {today})",
    css="height: 90vh;",
)
# served on GitHub Pages from the v0.1.0 release asset; after regenerating, run
# gh release upload v0.1.0 dielectrics/plots/pareto-plotly.html --clobber
pareto_plot.to_html(f"{module_dir}/pareto-plotly.html")


# %% show structure and notes of the clicked material next to the Pareto plot
heading = ipywidgets.HTML("Click a point to see its structure")
structure_viewer = mv.structure(css="height: 400px;")
notes_input = ipywidgets.Textarea(placeholder="Start writing notes...", rows=8)
status_input = ipywidgets.Dropdown(options=["", *SelectionStatus])
save_button = ipywidgets.Button(description="Save", disabled=True)
save_message = ipywidgets.Label()
clicked_id = ""  # MongoDB ID of the clicked material


def show_clicked(change: dict[str, Any]) -> None:
    """Show structure, notes and selection status of the clicked material."""
    global clicked_id  # ruff: ignore[global-statement]
    point = change["new"]
    if not point or point["series_idx"] not in series_rows:
        return
    row = series_rows[point["series_idx"]].iloc[point["point_idx"]]
    mat_id = row[Key.mat_id]
    heading.value = f"<b>{row[Key.formula]}</b> ({mat_id})".replace("->", "→")
    if mat_id.startswith(("mp-", "mvc-")):
        # handle IDs of materials from elemental substitution
        mp_url = f"https://materialsproject.org/materials/{mat_id.split(':')[0]}"
        heading.value += f" <a href={mp_url!r} target='_blank'>Materials Project</a>"

    # only our own materials can be edited
    is_ours = "_id" in row
    clicked_id = row["_id"] if is_ours else ""
    save_button.disabled = not is_ours
    save_message.value = ""
    doc = df_all.loc[mat_id] if is_ours else pd.Series(dtype=object)
    structure_viewer.structure = doc.get(Key.structure)
    notes, status = doc.get("notes"), doc.get(Key.selection_status)
    notes_input.value = notes if isinstance(notes, str) else ""
    status_input.value = status if isinstance(status, str) else ""


def save_notes(_button: ipywidgets.Button) -> None:
    """Write notes and selection status to the MongoDB task collection."""
    payload = {"notes": notes_input.value}
    if status_input.value:
        payload[Key.selection_status] = status_input.value
    db.tasks.update_one({"_id": ObjectId(clicked_id)}, {"$set": payload})
    df_all.loc[df_all["_id"] == clicked_id, [*payload]] = [*payload.values()]
    save_message.value = "saved"


pareto_plot.observe(show_clicked, names="active_point")
save_button.on_click(save_notes)

controls = ipywidgets.HBox([status_input, save_button, save_message])
side_panel = ipywidgets.VBox([heading, structure_viewer, controls, notes_input])
display(
    ipywidgets.GridBox(
        [pareto_plot, side_panel], layout={"grid_template_columns": "2fr 1fr"}
    )
)
