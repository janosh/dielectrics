# %% exploratory data analysis of Yin et al. dielectric materials
from itertools import combinations
from typing import Any

import matterviz as mv
import numpy as np
import pandas as pd
from IPython.display import display
from mp_api.client import MPRester
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SymmetryUndeterminedError
from pymatgen.symmetry.groups import SpaceGroup
from tqdm import tqdm

from dielectrics import DATA_DIR, Key, crystal_sys_order
from dielectrics.plots import axis_labels, points


# %%
df_yim = pd.read_json(f"{DATA_DIR}/others/yim/dielectrics.json.bz2")
df_yim.index.name = Key.icsd_id

df_yim[Key.structure] = [
    Structure.from_str(struct, fmt="json") if pd.notna(struct) else None
    for struct in df_yim[Key.structure]
]


for row in tqdm(df_yim.itertuples(), total=len(df_yim)):
    try:
        cols = ["spg_symbol", Key.spg]
        if struct := row.structure:
            df_yim.loc[row.Index, cols] = _, spg_num = struct.get_space_group_info()
            crystal_sys = SpaceGroup.from_int_number(spg_num).crystal_system
            df_yim.loc[row.Index, Key.crystal_sys] = crystal_sys
    except SymmetryUndeterminedError:
        continue

df_yim = df_yim.dropna(subset=Key.crystal_sys)


# %%
def series_by_crystal_sys(x_col: str, y_col: str) -> list[dict[str, Any]]:
    """One scatter plot series per crystal system."""
    hover_cols = [Key.formula, Key.icsd_id, Key.spg]
    return [
        points(df_group, x_col, y_col, hover=hover_cols, label=crystal_sys)
        for crystal_sys, df_group in df_yim.reset_index().groupby(Key.crystal_sys)
    ]


log_axis = {"scale_type": "log", "range": [1.5, 1000]}
mv.scatter_plot(
    series_by_crystal_sys(Key.diel_total_pbe, Key.diel_total_mp),
    x_axis={"label": axis_labels[Key.diel_total_pbe], **log_axis},
    y_axis={"label": axis_labels[Key.diel_total_mp], **log_axis},
    parity={"fit_line": False, "metrics": []},
).show()


# %%
labels = {Key.bandgap_hse: "HSE", Key.bandgap_pbe: "GGA", Key.bandgap_mp: "MP"}

r2_mat = df_yim[list(labels)].corr() ** 2

panels = {}
for x_col, y_col in combinations(labels, 2):
    r2 = r2_mat.loc[x_col, y_col]
    title = f"{labels[x_col]} vs {labels[y_col]}: R<sup>2</sup> = {r2:.2f}"
    panels[title] = mv.scatter_plot(
        series_by_crystal_sys(x_col, y_col),
        x_axis={"label": axis_labels[x_col], "range": [0, 9]},
        y_axis={"label": axis_labels[y_col], "range": [0, 9]},
        parity={"fit_line": False, "metrics": []},
    )
display(mv.widget_grid(panels))


# %%
mv.spacegroup_sunburst(
    df_yim[Key.spg],
    label_text="label+percent",
    title="Space group distribution of Yim et al. dielectric materials",
).show()


# %%
df_no_nan = df_yim.dropna(subset=[Key.diel_total_pbe, Key.crystal_sys])
strips = []
for crystal_sys in crystal_sys_order:
    diel_vals = df_no_nan.loc[
        df_no_nan[Key.crystal_sys] == crystal_sys, Key.diel_total_pbe
    ]
    n_points = len(diel_vals)
    label = f"{crystal_sys}\n{n_points:,} ({n_points / len(df_no_nan):.0%})"
    strips.append({"y": diel_vals, "label": label})

mv.box_plot(
    strips,
    points="strip",
    y_axis={"label": axis_labels[Key.diel_total_pbe], "scale_type": "log"},
    title="Dielectric constant by crystal system",
).show()


# %% match each Yim structure to candidate MP materials by structure
with MPRester() as mpr:
    mp_ids = {
        row.Index: mpr.find_structure(row.structure, allow_multiple_results=True)
        for row in tqdm(df_yim.itertuples())
    }

df_yim[mp_ids_col := "likely_mp_ids"] = pd.Series(mp_ids)


# %%
n_mp_ids = df_yim[mp_ids_col].map(len).value_counts().sort_index()
fig = mv.bar_plot(
    [{"x": n_mp_ids.index.astype(str), "y": n_mp_ids}],
    x_axis={"label": "Number of matching MP materials"},
    y_axis={"label": "Number of Yim et al. materials", "scale_type": "log"},
)
fig.show()
fig.to_img(f"{mp_ids_col}_lens.pdf")


# %% where there are several mp_ids, pick the one with lowest energy above convex hull
# since these are ICSD structures and lowest lying polymorph is the one most likely to
# be stable
candidate_ids = sorted({mp_id for ids in df_yim[mp_ids_col] for mp_id in ids})
with MPRester() as mpr:
    hull_docs = mpr.materials.summary.search(
        material_ids=candidate_ids, fields=["material_id", "energy_above_hull"]
    )
e_above_hull_map = {str(doc.material_id): doc.energy_above_hull for doc in hull_docs}

df_yim[Key.e_above_hull_mp] = df_yim[mp_ids_col].map(
    lambda ids: [e_above_hull_map.get(mp_id) for mp_id in ids]
)

df_yim["likely_mp_id"] = df_yim.map(
    lambda row: row[mp_ids_col][np.argmin(row.e_above_hull)], axis=1
)
