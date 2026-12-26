# %%
import matterviz as mv
import numpy as np
import pandas as pd
from IPython.display import display

from dielectrics import DATA_DIR, Key, data_file
from dielectrics.plots import axis_labels, points


# %%
expt = "enrich-big"

df_diel_train = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-{expt}-train.json.bz2")
df_diel_train.index.name = Key.mat_id
df_diel_train = df_diel_train.rename(columns={"band_gap": Key.bandgap})


df_diel_test = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-{expt}-test.json.bz2")

df_diel_test = df_diel_test.rename(columns={"band_gap": Key.bandgap})


# %%
model_1 = "cgcnn"
model_2 = "wren"

df_enrich_1 = pd.read_csv(
    data_file(f"cgcnn/{model_1}-refract-{expt}.csv.gz")
).set_index(Key.mat_id)
df_enrich_2 = pd.read_csv(
    data_file(f"wren/enrich/{model_2}-refract-{expt}.csv.gz")
).set_index(Key.mat_id)

for df in [df_enrich_1, df_enrich_2]:
    df.columns = df.columns.str.replace("_n0", "")
    df[Key.bandgap] = df_diel_test[Key.bandgap]
    df[Key.fom] = df[Key.bandgap] * df.n_pred**2


# %%
hists = {}
for col in ("n_pred", Key.fom):
    model_vals = {model_1: df_enrich_1[col], model_2: df_enrich_2[col]}
    hists[f"{model_1.title()} vs {model_2.title()} {col}"] = mv.histogram(
        {model: vals.dropna() for model, vals in model_vals.items()},
        bins=50,
        x_axis={"label": axis_labels.get(col, col)},
    )
display(mv.widget_grid(hists))


# %%
top_100_n = {
    "n": df_enrich_2.n_target.nlargest(100),
    "n_pred": df_enrich_2.n_pred.nlargest(100),
}
mv.histogram(
    top_100_n, bins=100, x_axis={"label": "Refractive index", "scale_type": "log"}
).show()


# %% Number of top 100 predicted n materials that are in actual top 100
df_top_100_diel_n = df_diel_train.nlargest(100, "n")
n_found = sum(df_top_100_diel_n.index.isin(df_enrich_1.nlargest(100, "n_pred").index))
print(
    f"{model_1} has {n_found} matches between predicted and actual top 100 "
    f"FoM materials out of {len(df_enrich_1):,} candidates"
)
# cgcnn has 7 matches between predicted and actual top 100 FoM materials out of 41,635
# candidates


# %%
for df, model_name in [(df_enrich_1, model_1), (df_enrich_2, model_2)]:
    df_top_100_diel_n[f"n_pred_{model_name}"] = df.n_pred

mv.scatter_plot(
    [
        points(df_top_100_diel_n, "n", f"n_pred_{model}", label=model)
        for model in (model_1, model_2)
    ],
    x_axis={"label": "n"},
    y_axis={"label": "n_pred"},
    parity={"fit_line": False, "metrics": []},
).show()


# %%
def plot_ranked(targets: pd.Series, pred_top_100: pd.Index, **y_axis: str) -> None:
    """Bar plot of targets in descending order, split into materials that are and
    aren't in the model's top 100.
    """
    in_top_100 = targets.index.isin(pred_top_100)
    ranks = np.arange(1, len(targets) + 1)
    masks = {"in predicted top 100": in_top_100, "missed": ~in_top_100}
    mv.bar_plot(
        [
            {
                "x": ranks[mask],
                "y": targets[mask],
                "label": label,
                "metadata": [{Key.mat_id: mat_id} for mat_id in targets.index[mask]],
            }
            for label, mask in masks.items()
        ],
        x_axis={"label": "Rank"},
        y_axis=y_axis,
    ).show()


plot_ranked(df_top_100_diel_n.n, df_enrich_1.nlargest(100, "n_pred").index, label="n")


# %% --------------------
# same plots but sorted by figure of merit instead of refractive index
df_enrich_1[Key.bandgap] = df_diel_train[Key.bandgap]
df_enrich_1[Key.fom] = df_enrich_1[Key.bandgap] * df_enrich_1.n_target**2
df_enrich_1["fom_pred"] = df_enrich_1[Key.bandgap] * df_enrich_1.n_pred**2


# %%
mv.scatter_plot(
    [points(df_enrich_1, Key.fom, "fom_pred")],
    x_axis={"label": axis_labels[Key.fom]},
    y_axis={"label": "Φ predicted"},
    parity={"fit_line": False, "metrics": []},
).show()


# %%
top_100_fom_1 = df_enrich_1.nlargest(100, Key.fom).dropna(subset=Key.fom)
sum(top_100_fom_1.index.isin(df_enrich_1.nlargest(100, "fom_pred").index))


# %%
top_100_fom_1["fom_cgcnn"] = df_enrich_1.fom_pred
ranks = np.arange(1, len(top_100_fom_1) + 1)
mv.bar_plot(
    [
        {"x": ranks, "y": top_100_fom_1[Key.fom], "label": "target"},
        {"x": ranks, "y": top_100_fom_1.fom_cgcnn, "label": model_1},
    ],
    mode="grouped",
    x_axis={"label": "Rank"},
    y_axis={"label": axis_labels[Key.fom], "scale_type": "log"},
).show()


# %%
plot_ranked(
    top_100_fom_1[Key.fom],
    df_enrich_1.nlargest(100, "fom_pred").index,
    label=axis_labels[Key.fom],
    scale_type="log",
)
