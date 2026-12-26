"""Supplemental Material (https://bit.ly/3DHHX9P) from Petousis et al.
https://journals.aps.org/prb/abstract/10.1103/PhysRevB.93.115151.

Title: "Benchmarking density functional perturbation theory to enable high-throughput
screening of materials for dielectric constant and refractive index"
Dated: March 8, 2016

Calculated and experimental (found in literature) values for the dielectric constants
and refractive indices. More specifically, the distinct eigenvalues of the total and
electronic dielectric tensors.

References can be resolved on page 4 of the SI linked above.
"""

# %%
from typing import Any

import matterviz as mv
import numpy as np
import pandas as pd
import scipy.stats
from IPython.display import display
from matbench_discovery.structure.prototype import get_protostructure_label
from mp_api.client import MPRester

from dielectrics import DATA_DIR, PAPER_FIGS, Key
from dielectrics.db.fetch_data import df_diel_from_task_coll
from dielectrics.plots import points, subscript, viridis_cells


# %%
df_exp = pd.read_csv(f"{DATA_DIR}/others/petousis/exp-petousis.csv").set_index(
    Key.mat_id, drop=False
)

df_exp.index.name = Key.mat_id
struct_col = "structure_mp"
# 3 mp-id's appear in both Petousis 2016/17: mp-2964, mp-5238, mp-5342
df_exp[df_exp.index.duplicated(keep=False)].sort_index()
df_exp = df_exp.drop_duplicates(keep="first", subset=Key.mat_id)
df_exp = df_exp.sort_values(Key.diel_total_exp, ascending=False)
assert len(df_exp) == 136


# %%
mp_data = []
for deprecated in (True, False):
    mp_data += MPRester(use_document_model=False).materials.summary.search(
        deprecated=deprecated, material_ids=list(df_exp.index)
    )
    # mp_data += MPRester(use_document_model=False).materials.search(
    #     deprecated=deprecated, task_ids=list(df_exp.index)
    # )

assert len(df_exp) == len(mp_data), f"{len(df_exp)=} != {len(mp_data)=}"


# %%
df_mp = pd.DataFrame(mp_data).set_index(Key.mat_id, drop=False)

df_mp = df_mp.rename(columns={"band_gap": Key.bandgap})
cols = "material_id structure bandgap e_total e_ionic e_electronic n".split()  # ruff: ignore[split-static-string]
df_exp[
    df_mp[cols].add_suffix("_mp").columns.str.replace("^e_", "diel_", regex=True)
] = df_mp[cols]


# %%
df_us = df_diel_from_task_coll(
    {"series": {"$regex": "^Petousis Experimental 201(6|7)$"}}, col_suffix="_us"
)

df_us = df_us[~df_us.index.duplicated()]

df_exp[Key.diel_total_us] = df_us[Key.diel_total_us]


# %%
df_exp[Key.n_sites] = df_exp[struct_col].map(len)
df_exp[Key.formula] = df_exp[struct_col].map(lambda x: x.composition.reduced_formula)
df_exp["n_elems"] = df_exp[struct_col].map(lambda x: len(x.composition))
df_exp[Key.n_sites] = df_exp[struct_col].map(len)
df_exp[Key.spg] = df_exp[struct_col].map(lambda x: x.get_space_group_info())

df_exp[Key.wyckoff] = [
    get_protostructure_label(struct) for struct in df_exp[struct_col]
]


# %%
n_overlap_exp_mp = len(df_exp[~df_exp.index.duplicated()].eps_electronic_mp.dropna())
print(
    f"{n_overlap_exp_mp}/{len(df_exp)} = {n_overlap_exp_mp / len(df_exp):.1%} of "
    "experimental dataset was already in training set. Not a good test for dielectric "
    "model performance!"
)


# %% only needed one
def diel_tensor_to_const(csv: str) -> float:
    """Parse anisotropic dielectric tensors into arrays and take the mean."""
    diel_xyz = np.fromstring(csv, sep=",")
    n_dim = len(diel_xyz)

    if n_dim == 2:
        return (2 * diel_xyz[0] + diel_xyz[1]) / 3
    if n_dim in {1, 3}:
        return diel_xyz.mean()
    raise ValueError(f"unexpected number of components in dielectric tensor: {n_dim}")


# for col in ("total_petousis", "elec_petousis", "total_exp"):
#     df_exp[f"diel_{col}"] = df_exp[f"diel_{col}"].fillna(
#         df_exp[f"eps_{col}"].map(diel_tensor_to_const)
#     )


# %%
elem_counts = mv.count_elements(df_exp[Key.formula], count_mode="occurrence")
mv.periodic_table(elem_counts, color_bar={"title": "Element count"}).show()


# %%
def bound_line(slope: float, color: str) -> dict[str, Any]:
    """Labeled line marking a relative deviation of slope - 1 from parity."""
    return {
        "type": "diagonal",
        "slope": slope,
        "intercept": 0,
        "style": {"color": color, "width": 2, "dash": "2 4", "opacity": 0.5},
        "annotation": {"text": f"{slope - 1:+.0%}", "color": color},
    }


# %%
hover_cols = [Key.mat_id, Key.formula, "n_petousis", "n_exp", "polycrystalline"]
n_points = len(df_exp.dropna(subset=["n_exp", "n_petousis"]))
mv.scatter_plot(
    [points(df_exp, "n_exp", "n_petousis", hover=hover_cols)],
    x_axis={"label": "n<sub>exp</sub>"},
    y_axis={"label": "n<sub>Petousis</sub>"},
    parity={"fit_line": False, "metrics": ["MAE", "R2"]},
    ref_lines=[bound_line(1.25, "red"), bound_line(0.75, "red")],
    title=f"Experimental vs Petousis DFT refractive index ({n_points:,} samples)",
).show()


# %%
xy_cols = (Key.diel_total_exp, "diel_total_petousis")
n_points = len(df_exp.dropna(subset=xy_cols))
has_n_exp = df_exp.n_exp.notna()
unknown_n_style = {"fill": "gray", "radius": 6}
series = [
    points(
        df_exp[has_n_exp],
        *xy_cols,
        color="n_exp",
        hover=hover_cols,
        label="known refractive index",
        point_style={"radius": 6},
    ),
    points(
        df_exp[~has_n_exp],
        *xy_cols,
        hover=hover_cols,
        label="unknown refractive index",
        point_style=unknown_n_style,
    ),
]
mv.scatter_plot(
    series,
    x_axis={"label": "Experimental Permittivity", "scale_type": "log"},
    y_axis={"label": "Petousis Permittivity", "scale_type": "log"},
    x_range=[4, 1000],
    y_range=[4, 1000],
    color_bar={"title": "refractive index n"},
    parity={"fit_line": False, "metrics": []},
    title=f"Experimental vs Petousis Permittivity ({n_points:,} points)",
).show()


# %%
labels = {"petousis": "Petousis", "exp": "Experiment", "mp": "MP", "us": "Us"}
outlier_tresh = 0.5  # 50%
lb, ub = 1 - outlier_tresh, 1 + outlier_tresh  # lower and upper bounds
panels = {}

for src in ("us", "petousis", "mp"):
    x_col, y_col = Key.diel_total_exp, f"diel_total_{src}"
    ratio = df_exp[y_col] / df_exp[x_col]
    outliers = sum((ratio < lb) | (ratio > ub)) / len(df_exp)
    is_far_outlier = (ratio < lb / 2) | (ratio > ub * 2)

    series = []
    for year, color in ((2017, "red"), (2016, "blue")):
        source = f"Petousis {year}"
        df_source = df_exp[df_exp.series == source].dropna(subset=[x_col, y_col])
        # label far outliers with their formula
        point_labels = [
            {"text": subscript(formula), "auto_placement": True} if is_far else {}
            for formula, is_far in zip(
                df_source[Key.formula], is_far_outlier[df_source.index], strict=True
            )
        ]
        source_points = points(
            df_source,
            x_col,
            y_col,
            hover=hover_cols,
            label=source,
            point_label=point_labels,
            point_style={"fill": color, "symbol_type": "Circle"},
        )
        series.append(source_points)

    outlier_metric = {"label": "outliers (%)", "value": 100 * outliers}
    panels[src] = mv.scatter_plot(
        series,
        x_axis={"label": "ε<sub>total exp</sub>", "scale_type": "log"},
        y_axis={"label": f"ε<sub>total {src}</sub>", "scale_type": "log"},
        parity={"fit_line": False, "metrics": ["MAE", "R2", outlier_metric]},
        ref_lines=[bound_line(ub, "purple"), bound_line(lb, "purple")],
        title=f"Experiment vs {labels[src]} ({sum(ratio.notna()):,} points)",
    )

display(mv.widget_grid(panels))
pdf_names = {f"exp-vs-{src}-diel-total": fig for src, fig in panels.items()}
mv.export_widgets(pdf_names, PAPER_FIGS, fmt="pdf")


# %%
color_cols = {
    Key.diel_total_exp: "ε<sub>exp</sub>",
    Key.diel_total_us: "ε<sub>us</sub>",
    "diel_total_petousis": "ε<sub>Petousis</sub>",
    Key.diel_total_mp: "ε<sub>MP</sub>",
    Key.n_sites: "n<sub>sites</sub>",
    "n_elems": "n<sub>elems</sub>",
}
info_cols = {
    Key.mat_id: "Material ID",
    Key.formula: Key.formula,
    # "polycrystalline": "Polycrystalline",
    Key.spg: "Spacegroup",
}
if "spacegroup symbol" not in df_exp:
    spg_dict = zip(
        ["spacegroup symbol", Key.spg],
        zip(*df_exp[Key.spg], strict=True),
        strict=True,
    )
    df_exp = df_exp.assign(**dict(spg_dict))

df_exp[[*info_cols, *color_cols]].round(4).to_csv(
    f"{DATA_DIR}/others/petousis/exp-vs-dfpt-diel-const.csv", index=False
)

vmin, vmax = df_exp[list(color_cols)].min(), df_exp[list(color_cols)].max()

# split dataframe into two tables
# (np.array_split returns plain arrays for DataFrames with numpy 2.5 + pandas 3)
df_exp_numbered = df_exp.reset_index(drop=True)
df_exp_numbered.index += 1  # start index at 1
n_first = -(-len(df_exp_numbered) // 2)  # ceil(n/2) like np.array_split
for sub_df in (df_exp_numbered.iloc[:n_first], df_exp_numbered.iloc[n_first:]):
    styler = (
        sub_df[[*info_cols, *color_cols]]
        .rename(columns=color_cols | info_cols)
        .style.format(precision=1)
    )
    for key, col in color_cols.items():
        styler = styler.apply(
            viridis_cells, subset=[col], v_min=vmin[key], v_max=vmax[key]
        )
    display(styler)


# %% calculate percentiles for our experimental results w.r.t.
# Petousis 2016/17-collected experimental data
us_exp = {
    "CsTaTeO6": {
        Key.diel_total_exp: 9.5,
        Key.bandgap_exp: 1.05,
        Key.bandgap_pbe: 2.09,
    },
    "Bi2Zr2O7": {
        Key.diel_total_exp: 20.5,
        Key.bandgap_exp: 2.27,
        Key.bandgap_pbe: 3.05,
    },
}

df_us_exp = pd.DataFrame(us_exp).T
df_us_exp[Key.fom_exp] = df_us_exp[Key.diel_total_exp] * df_us_exp[Key.bandgap_exp]
df_us_exp[Key.fom_pbe] = df_us_exp[Key.diel_total_exp] * df_us_exp[Key.bandgap_pbe]
df_exp[Key.fom_exp] = df_exp[Key.diel_total_exp] * df_exp[Key.bandgap_mp]

for formula in df_us_exp.index:
    fom_exp, fom_pbe = df_us_exp.loc[formula, [Key.fom_exp, Key.fom_pbe]]
    diel_total_exp = df_us_exp.loc[formula, Key.diel_total_exp]

    percentile_fom_exp = scipy.stats.percentileofscore(df_exp[Key.fom_exp], fom_exp)
    print(f"{formula} {percentile_fom_exp=:.0f}")

    percentile_fom_pbe = scipy.stats.percentileofscore(df_exp[Key.fom_exp], fom_pbe)
    print(f"{formula} {percentile_fom_pbe=:.0f}")

    percentile_diel_total_exp = scipy.stats.percentileofscore(
        df_exp[Key.diel_total_exp], diel_total_exp
    )
    print(f"{formula} {percentile_diel_total_exp=:.0f}")

print(
    f"\nrelative to {len(df_exp):,} Petousis-collected experimental data but using MP "
    "\nbandgaps with exp. permittivities since exp. bandgaps unavailable!"
)
