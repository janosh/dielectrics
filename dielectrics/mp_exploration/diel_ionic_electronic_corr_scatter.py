# %%
import matterviz as mv
import pandas as pd

from dielectrics import DATA_DIR, PAPER_FIGS, Key
from dielectrics.plots import axis_labels, points


# %%
df_diel_mp = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-train.json.bz2")

df_diel_mp = df_diel_mp.query("0 < diel_total_mp < 2000")


# %% no correlation between electronic and ionic dielectric constants
x_col, y_col = Key.diel_ionic_mp, Key.diel_elec_mp
series = points(
    df_diel_mp.sort_values(by=Key.bandgap_mp),
    x_col,
    y_col,
    color=Key.bandgap_mp,
    hover=[Key.mat_id, Key.formula],
    point_style={"fill_opacity": 0.5},
)
fig = mv.scatter_plot(
    [series],
    x_axis={"label": axis_labels[x_col], "scale_type": "log", "range": [0.1, None]},
    y_axis={"label": axis_labels[y_col], "scale_type": "log"},
    color_bar={"title": axis_labels[Key.bandgap_mp]},
    parity={"fit_line": False, "metrics": ["R2"]},
    title=f"MP dielectric constants ({len(df_diel_mp):,})",
)
fig.show()
fig.to_img(f"{PAPER_FIGS}/diel-ionic-vs-electronic-corr-mp.pdf")
