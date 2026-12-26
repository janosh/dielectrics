# %%
import matterviz as mv
import pandas as pd
from IPython.display import display

from dielectrics import DATA_DIR, Key, data_file
from dielectrics.plots import axis_labels, hist_grid, points


# %%
expt = "enrich-big"

df_diel_train = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-{expt}-train.json.bz2")

df_diel_screen = pd.read_csv(
    f"{DATA_DIR}/mp-exploration/mp-diel-screen.csv.bz2"
).set_index(Key.mat_id)


# %%
df_cgcnn = pd.read_csv(data_file(f"cgcnn/cgcnn-refract-{expt}.csv.gz")).set_index(
    Key.mat_id
)
df_wren = pd.read_csv(data_file(f"wren/enrich/wren-refract-{expt}.csv.gz")).set_index(
    Key.mat_id
)


# %% if there's mismatch between ML preds index and screening set index from updating
# the screening set criteria, filter ML preds
df_wren = df_wren[df_wren.index.isin(df_diel_screen.index.append(df_diel_train.index))]
df_cgcnn = df_cgcnn[
    df_cgcnn.index.isin(df_diel_screen.index.append(df_diel_train.index))
]


# %% --- Select CGCNN Screening Candidates ---
col_map = {"band_gap": Key.bandgap, "nsites": Key.n_sites}
df_materials = pd.concat([df_diel_screen, df_diel_train.rename(columns=col_map)])
df_cgcnn[[*col_map.values()]] = df_materials[[*col_map.values()]]
df_cgcnn["fom_cgcnn"] = df_cgcnn[Key.bandgap] * df_cgcnn.n_pred_n0**2
df_cgcnn.describe()


# %%
display(hist_grid(df_cgcnn, bins=40, log=True))


# %%
top_fom_cutoff = {
    "type": "vertical",
    "x": df_cgcnn.fom_cgcnn.nlargest(100).min(),
    "style": {"color": "red"},
    "annotation": {"text": "top FoM cutoff", "color": "red", "side": "right"},
}
mv.histogram(
    df_cgcnn.fom_cgcnn.dropna(),
    bins=50,
    x_axis={"label": "Φ<sub>CGCNN</sub>"},
    y_axis={"scale_type": "log"},
    ref_lines=[top_fom_cutoff],
).show()


# %%
cgcnn_for_vasp_val = df_cgcnn.nlargest(100, "fom_cgcnn")
cgcnn_for_vasp_val.describe()

cgcnn_for_vasp_val.to_json(
    f"{DATA_DIR}/cgcnn/top-cgcnn-for-vasp-val.json.bz2",
    default_handler=lambda x: x.as_dict(),
)


# %%
series = points(
    cgcnn_for_vasp_val,
    Key.bandgap,
    "n_pred_n0",
    color="fom_cgcnn",
    size=Key.n_sites,
    hover=[Key.formula, Key.n_sites],
)
mv.scatter_plot(
    [series],
    x_axis={"label": axis_labels[Key.bandgap]},
    y_axis={"label": "n<sub>CGCNN</sub>"},
    color_bar={"title": "Φ<sub>CGCNN</sub>"},
).show()
