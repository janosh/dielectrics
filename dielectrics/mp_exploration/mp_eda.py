"""Exploratory data analysis of dielectric materials in Materials Project.
Mostly to confirm our initial hypothesis that there's 1/x relationship between
band gap and refractive index which could yield an interesting optimization/discovery
problem of finding materials that push beyond this Pareto front.

Lee group meeting presentation 7 Jun 2021:
https://docs.google.com/presentation/d/1yDkW4ml_FSdwlWxCpNMz-1oxdkeScDRVZgZQAScsgSs
"""

# %% from https://colab.research.google.com/drive/131MZKKeOhoseoVTJmPuOXVJvDoNes1ge
import os

import matterviz as mv
import numpy as np
import pandas as pd
from IPython.display import display

from dielectrics import DATA_DIR, PAPER_FIGS, Key
from dielectrics.plots import (
    axis_labels,
    crystal_sys_violins,
    density,
    ellipse,
    fom_isolines,
    hist_grid,
    points,
    subscript,
)


os.makedirs(f"{PAPER_FIGS}/eda/", exist_ok=True)


# %%
df_diel_mp = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-train.json.bz2")

df_diel_mp = df_diel_mp.query("0 < diel_total_mp < 2000")
df_diel_mp["spacegroup.number"] = (
    df_diel_mp["wyckoff"].str.split("_").str[2].astype(int)
)

# df_diel_mp[Keys.crystal_sys] = df_diel_mp.pop("spacegroup.crystal_system")


# %% Band gap vs different parts of dielectric constant
x_max, y_max = 400, 8
isolines = fom_isolines({30: "red", 120: "orange", 240: "green"}, x_max)
# regions of interest for different devices
device_regions = [
    ellipse(
        (70, 370), (2, 6.4), "gray", "ideal high-κ dielectrics", text_xy=(310, 5.9)
    ),
    ellipse((75, 225), (5.2, 6.8), "blue", "Flash storage"),
    ellipse((125, 275), (3.2, 5.2), "teal", "CPU"),
    ellipse((205, 355), (1.7, 3.3), "orange", "RAM"),
]

panels = {}
for x_col, diel_part, min_fom in (
    (Key.diel_total_mp, "total", 500),
    (Key.diel_ionic_mp, "ionic", 500),
    (Key.diel_elec_mp, "electronic", 50),
):
    df_part = df_diel_mp.query(f"0 < {x_col} < {x_max}")
    foms = df_part[x_col] * df_part[Key.bandgap_mp]
    # don't overwrite the 'Flash storage'/'CPU'/'RAM' bubbles
    max_fom = 600 if diel_part == "total" else np.inf
    df_high_fom = df_part[foms.between(min_fom, max_fom)]
    high_fom_labels = [
        {"text": subscript(formula), "auto_placement": True}
        for formula in df_high_fom[Key.formula]
    ]
    bandgaps = df_part[Key.bandgap_mp]
    materials = density(df_part[x_col], bandgaps, bins=150, label="MP", radius=2.5)
    high_fom = points(
        df_high_fom,
        x_col,
        Key.bandgap_mp,
        hover=[Key.mat_id, Key.formula],
        label="high Φ",
        point_label=high_fom_labels,
        point_style={"symbol_type": "Circle", "radius": 2, "fill": "black"},
    )
    regions = device_regions if diel_part == "total" else []
    panels[diel_part] = mv.scatter_plot(
        [materials, high_fom, *isolines, *regions],
        x_axis={"label": f"{diel_part} permittivity", "range": [0, x_max]},
        y_axis={"label": axis_labels[Key.bandgap_mp], "range": [0, y_max]},
        color_bar={"title": "Hist density"},
    )

panels.pop("total").show()
display(mv.widget_grid(panels))


# %%
title = f"{len(df_diel_mp):,} MP materials with computed dielectric properties"
df_low_n = df_diel_mp.query("n_mp < 4")
series = [
    # squared refractive index n^2 = electronic dielectric constant epsilon_r
    density(
        df_low_n.n_mp**2, df_low_n[Key.bandgap_mp], bins=80, label="MP", radius=2.5
    ),
    *fom_isolines(dict.fromkeys((4, 9, 16), "red"), 16),
]
mv.scatter_plot(
    series,
    x_axis={"label": "Electronic Dielectric Constant ε<sub>∞</sub>", "range": [0, 16]},
    y_axis={"label": axis_labels[Key.bandgap_mp], "range": [0, 9.5]},
    color_bar={"title": "Density"},
    title=title,
).show()


# %%
df_ionic = df_diel_mp[df_diel_mp[Key.diel_ionic_mp] > 0]
log_diel_ionic = np.log(df_ionic[Key.diel_ionic_mp])
mv.scatter_plot(
    [density(log_diel_ionic, df_ionic[Key.bandgap_mp], bins=80, radius=2.5)],
    x_axis={"label": "log dielectric constant ln(ε<sub>ionic</sub>)"},
    y_axis={"label": axis_labels[Key.bandgap_mp]},
    color_bar={"title": "Density"},
    title=title,
).show()


# %%
cbar_title = "Elemental Prevalence among MP Dielectric Training Materials"
widget = mv.periodic_table(
    mv.count_elements(df_diel_mp[Key.formula]),
    color_scale={"type": "log"},
    color_bar={"title": cbar_title},
)
widget.show()
widget.to_img(f"{PAPER_FIGS}/eda/mp-diel-train-elements-log.pdf")


# %%
title = "Spacegroup distribution among MP Dielectric Training Materials"
widget = mv.spacegroup_bar_plot(df_diel_mp["spacegroup.number"], title=title)
widget.show()
widget.to_img(f"{PAPER_FIGS}/eda/mp-diel-train-spacegroup-hist.pdf")


# %%
df_diel_screen = pd.read_csv(f"{DATA_DIR}/mp-exploration/mp-diel-screen.csv.bz2")


# %%
cbar_title = "Elemental Prevalence among MP Dielectric Screening Materials"
widget = mv.periodic_table(
    mv.count_elements(df_diel_screen[Key.formula]),
    color_scale={"type": "log"},
    color_bar={"title": cbar_title},
)
widget.show()
widget.to_img(f"{PAPER_FIGS}/eda/mp-diel-screen-elements-log.pdf")


# %%
title = "Spacegroup distribution among MP Dielectric Screening Materials"
widget = mv.spacegroup_bar_plot(df_diel_screen["spacegroup_mp"], title=title)
widget.show()
widget.to_img(f"{PAPER_FIGS}/eda/mp-diel-screen-spacegroup-hist.pdf")


# %%
diel_cols = [Key.diel_elec_mp, Key.diel_ionic_mp]
display(hist_grid(df_diel_mp[diel_cols], bins=100, log=True))


# %%
crystal_sys_violins(
    df_diel_mp.query("0 < diel_total_mp < 1000"), *diel_cols, points="strip"
).show()
