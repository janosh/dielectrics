# %%
from collections.abc import Sequence
from typing import Any

import matterviz as mv
import numpy as np
import pandas as pd
from matterviz.widgets.scatter_plot import ScatterPlotWidget
from sklearn.metrics import r2_score

from dielectrics import DATA_DIR, PAPER_FIGS, Key, data_file
from dielectrics.db.fetch_data import df_diel_from_task_coll
from dielectrics.plots import arrows, axis_labels, density, fom_isolines, points


expt = "enrich-big"  # one of enrich-small|enrich-big or train/screen
# enrich-small:
# enrich-big:
# train:
# screen:


# %%
df_diel_train = pd.read_json(
    f"{DATA_DIR}/mp-exploration/mp-diel-{expt}-train.json.bz2"
).rename(columns={"band_gap": Key.bandgap_mp})

df_diel_screen = pd.read_json(
    f"{DATA_DIR}/mp-exploration/mp-diel-{expt}-test.json.bz2"
).rename(columns={"band_gap": Key.bandgap_mp})


# %%
df_vasp = df_diel_from_task_coll({})
assert len(df_vasp) == 2552, f"Expected 2552 materials, got {len(df_vasp)}"

# filter out rows with diel_elec > 100 since those seem untrustworthy
# in particular wbm-4-26188 with eps_elec = 515 and mp-865145 with eps_elec = 809
# (see table-fom-pbe-gt-350.pdf)
df_vasp = df_vasp.query(f"{Key.diel_elec_pbe} < 100")
assert len(df_vasp) == 2542, f"Expected 2542 materials, got {len(df_vasp)}"

df_vasp["n_pbe"] = df_vasp[Key.diel_elec_pbe] ** 0.5


# %%
train_top_fom = df_diel_screen.query("n > 0")
n_top = 100
assert len(train_top_fom) == n_top

train_plus_screen_index = df_diel_screen.index.append(df_diel_train.index)


# %%
df_wren = pd.read_csv(
    data_file(f"wren/enrich/wren-diel-{expt}-total.csv.gz"), index_col=Key.mat_id
)
df_wren.columns = df_wren.columns.str.replace("_pred_n0", "_wren")
df_cgcnn = pd.read_csv(
    data_file(f"cgcnn/cgcnn-refract-{expt}.csv.gz"), index_col=Key.mat_id
)

df_ml = df_wren[df_wren.index.isin(train_plus_screen_index)]

df_ml["n_cgcnn"] = df_cgcnn.n_pred_n0
df_ml[Key.bandgap_mp] = df_diel_screen[Key.bandgap_mp]


# %%
df_ml[Key.fom_wren] = df_ml[Key.diel_total_wren] * df_ml[Key.bandgap_mp]
df_ml["fom_cgcnn"] = df_ml.n_cgcnn**2 * df_ml[Key.bandgap_mp]

wren_top_fom = df_ml.nlargest(n_top, Key.fom_wren)
cgcnn_top_fom = df_ml.nlargest(n_top, "fom_cgcnn")

n_wren_matches = train_top_fom.index.isin(wren_top_fom.index).sum()
n_cgcnn_matches = train_top_fom.index.isin(cgcnn_top_fom.index).sum()
# n_cgcnn_matches = "n/a"

print(
    match_msg
    := f"top {n_top} FoM materials predicted by Wren (CGCNN) had {n_wren_matches} "
    f"({n_cgcnn_matches})\nof the top {n_top} FoM training set materials"
)


# %%
def pareto_plot(
    series: Sequence[dict[str, Any]], *, title: str, x_max: float, y_max: float = 9
) -> ScatterPlotWidget:
    """Plot band gap vs dielectric constant together with figure of merit isolines."""
    isolines = fom_isolines(dict.fromkeys((4, 9, 16), "red"), x_max)
    return mv.scatter_plot(
        [*series, *isolines],
        x_axis={"label": "Dielectric Constant ε<sub>r</sub>"},
        y_axis={"label": "PBE Band Gap (eV)"},
        x_range=[0, x_max],
        y_range=[0, y_max],
        color_bar={"title": "Density"},
        title=title,
    )


def candidates(
    df: pd.DataFrame, x_col: str, y_col: str, label: str, color: str, **style: Any
) -> dict[str, Any]:
    """Large colored markers for model-predicted or VASP-computed candidates."""
    style = {"fill": color, "symbol_type": "Circle", "radius": 5} | style
    hover_cols = [Key.mat_id, Key.formula]
    return points(
        df.reset_index(drop=Key.mat_id in df),
        x_col,
        y_col,
        hover=hover_cols,
        label=label,
        point_style=style | {"fill_opacity": 0.8},
    )


wren_top_fom, cgcnn_top_fom = (
    # squared refractive index n^2 = dielectric constant epsilon_r
    df_top.assign(diel_elec_cgcnn=df_top.n_cgcnn**2)
    for df_top in (wren_top_fom, cgcnn_top_fom)
)
wren_top_not_in_train = wren_top_fom[~wren_top_fom.index.isin(train_top_fom.index)]
cgcnn_top_not_in_train = cgcnn_top_fom[~cgcnn_top_fom.index.isin(train_top_fom.index)]

n_missed_wren = len(wren_top_not_in_train)
assert n_missed_wren == len(train_top_fom.index.difference(wren_top_fom.index))
n_missed_cgcnn = len(cgcnn_top_not_in_train)
assert n_missed_cgcnn == len(train_top_fom.index.difference(cgcnn_top_fom.index))

wren_cols = (Key.diel_total_wren, Key.bandgap_mp)
cgcnn_cols = ("diel_elec_cgcnn", Key.bandgap_mp)
new_style = {"stroke": "black", "stroke_width": 1.5}
df_low_n = df_diel_train.query("n < 5")
series = [
    density(df_low_n.n**2, df_low_n[Key.bandgap_mp], bins=80, radius=3, label="train"),
    candidates(
        wren_top_fom,
        *wren_cols,
        f"Wren-predicted top {n_top} FoM materials",
        "orange",
    ),
    candidates(
        cgcnn_top_fom,
        *cgcnn_cols,
        f"CGCNN-predicted top {n_top} FoM materials",
        "green",
    ),
    candidates(
        wren_top_not_in_train,
        *wren_cols,
        f"{n_missed_wren} new candidates from Wren",
        "orange",
        **new_style,
    ),
    candidates(
        cgcnn_top_not_in_train,
        *cgcnn_cols,
        f"{n_missed_cgcnn} new candidates from CGCNN",
        "green",
        **new_style,
    ),
]
pareto_plot(series, title=match_msg, x_max=25).show()


# %%
cbar_title = "Elemental prevalence among Wren-predicted<br>top 100 FoM materials"
elem_counts = mv.count_elements(
    wren_top_fom.reset_index()[Key.formula], count_mode="occurrence"
)
mv.periodic_table(elem_counts, color_bar={"title": cbar_title}).show()

cbar_title = "Elemental prevalence among CGCNN-predicted<br>top 100 FoM materials"
elem_counts = mv.count_elements(
    cgcnn_top_fom.reset_index()[Key.formula], count_mode="occurrence"
)
mv.periodic_table(elem_counts, color_bar={"title": cbar_title}).show()


# %% refractive index n_pbe is computed by diel_tensor_to_const() same way as they do in
# Materials Project
# https://docs.materialsproject.org/methodology/dielectricity/#formalism
# tested on 2021-06-02 to give identical results to atomate's DielectricBuilder across
# 31 diverse materials
df_vasp = df_vasp.query("0 <= n_pbe <= 10")
df_wren_refract = pd.read_csv(
    data_file(f"wren/enrich/wren-refract-{expt}.csv.gz"), index_col=Key.mat_id
)
df_vasp["n_wren"] = df_wren_refract.n_pred_n0
df_vasp["n_cgcnn"] = df_cgcnn.n_pred_n0


# %%
# n^2 is the electronic dielectric constant
df_vasp[Key.fom_pbe] = df_vasp[Key.diel_elec_pbe] * df_vasp[Key.bandgap_us]
for model in ("wren", "cgcnn"):
    df_vasp[f"diel_elec_{model}"] = df_vasp[f"n_{model}"] ** 2
    df_vasp[f"fom_{model}"] = df_vasp[f"diel_elec_{model}"] * df_vasp[Key.bandgap_us]


# %%
df_vasp_wren = df_vasp[df_vasp.series == "Wren top 100 FoM"]
df_vasp_cgcnn_200 = df_vasp[df_vasp.series == "CGCNN top 200 - 100 FoM"]
df_vasp_cgcnn_100 = df_vasp[df_vasp.series == "CGCNN top 100 FoM"]


# %%
def plot_model_parity(
    pbe_col: str, wren_col: str, cgcnn_col: str, quantity: str
) -> ScatterPlotWidget:
    """Parity plot of Wren and CGCNN predictions vs VASP with each model's metrics."""
    series = []
    for model, model_col in {"Wren": wren_col, "CGCNN": cgcnn_col}.items():
        df_model = df_vasp.dropna(subset=[pbe_col, model_col])
        targets, preds = df_model[pbe_col], df_model[model_col]
        r2, mae = r2_score(targets, preds), (targets - preds).abs().mean()
        label = f"{model}: R<sup>2</sup> = {r2:.2f}, MAE = {mae:.2f}"
        color = "orange" if model == "Wren" else "blue"
        series.append(candidates(df_model, pbe_col, model_col, label, color))
    return mv.scatter_plot(
        series,
        x_axis={"label": f"VASP {quantity}"},
        y_axis={"label": f"CGCNN/Wren {quantity}"},
        parity={"fit_line": False, "metrics": []},
        title=f"CGCNN/Wren vs VASP {quantity}",
    )


fig = plot_model_parity("n_pbe", "n_wren", "n_cgcnn", "refractive index")
fig.show()
fig.to_img(f"{PAPER_FIGS}/wren+cgcnn-vs-vasp-top-n-scatter.pdf")


# %%
fom_cols = (Key.fom_pbe, Key.fom_wren, "fom_cgcnn")
fig = plot_model_parity(*fom_cols, "figure of merit")
fig.show()
fig.to_img(f"{PAPER_FIGS}/wren+cgcnn-vs-vasp-top-fom-scatter.pdf")


# %%
df_fom = df_vasp_cgcnn_100.dropna(subset=fom_cols).nlargest(100, Key.fom_pbe)
ranks = np.arange(1, len(df_fom) + 1)
mv.bar_plot(
    [
        {"x": ranks, "y": df_fom[col], "label": label}
        for col, label in zip(fom_cols, ("VASP", "Wren", "CGCNN"), strict=True)
    ],
    mode="grouped",
    x_axis={"label": "Materials ranked by VASP figure of merit"},
    y_axis={"label": axis_labels[Key.fom]},
    title="VASP vs CGCNN vs Wren figure of merit of top 100 CGCNN-predicted materials",
).show()


# %%
pred_by_wren = df_vasp_wren[~df_vasp_wren.index.isin(df_vasp_cgcnn_100.index)]
pred_by_wren_and_cgcnn = df_vasp_wren[df_vasp_wren.index.isin(df_vasp_cgcnn_100.index)]
pred_by_cgcnn = df_vasp_cgcnn_100[~df_vasp_cgcnn_100.index.isin(df_vasp_wren.index)]


df_low_n = df_diel_train.query("n < 6")
vasp_cols = (Key.diel_elec_pbe, Key.bandgap_us)
series = [
    density(df_low_n.n**2, df_low_n[Key.bandgap_mp], bins=80, radius=3, label="train"),
    candidates(
        pred_by_wren,
        *vasp_cols,
        f"{len(pred_by_wren)} VASP computed from top 100 Wren preds",
        "orange",
    ),
    candidates(
        pred_by_wren_and_cgcnn,
        *vasp_cols,
        f"{len(pred_by_wren_and_cgcnn)} VASP computed from top 100 Wren+CGCNN preds",
        "palegreen",
    ),
    candidates(
        pred_by_cgcnn,
        *vasp_cols,
        f"{len(pred_by_cgcnn)} VASP computed from top 100 CGCNN preds",
        "magenta",
    ),
]
fig = pareto_plot(
    series, title="Some CGCNN/Wren preds reach the Pareto front", x_max=36
)
fig.show()
fig.to_img(f"{PAPER_FIGS}/wren+cgcnn-pareto.pdf")


# %% lines connecting ML predictions with VASP results
for model, df_model, ml_col in (
    ("Wren", df_vasp_wren, Key.diel_elec_wren),
    ("CGCNN", df_vasp_cgcnn_100, "diel_elec_cgcnn"),
):
    df_model = df_model.dropna(subset=[ml_col])  # ruff: ignore[redefined-for-or-with-target]
    shifts = []
    for label, color, is_underestimate in (
        ("ML too low", "blue", True),
        ("ML too high", "gray", False),
    ):
        mask = (df_model[ml_col] < df_model[Key.diel_elec_pbe]) == is_underestimate
        ml_vals, pbe_vals = (df_model[mask][col] for col in (ml_col, Key.diel_elec_pbe))
        bandgaps = df_model[mask][Key.bandgap_us]
        line_style = {"color": color, "width": 1.5}
        shifts.append(
            arrows(
                (ml_vals, bandgaps),
                (pbe_vals, bandgaps),
                label=label,
                line_style=line_style,
            )
        )
    series = [
        *shifts,
        candidates(df_model, *vasp_cols, "VASP", "orange"),
        candidates(df_model, ml_col, Key.bandgap_us, model, "magenta"),
    ]
    fig = pareto_plot(series, title=f"{model} to VASP shifts", x_max=36, y_max=6)
    fig.show()
    fig.to_img(f"{PAPER_FIGS}/quiver-{model.lower()}.pdf")


# %%
df_vasp = df_vasp.sort_values(by=Key.bandgap_us)

df_wren_bandgap = pd.read_csv(
    data_file(
        "wren/screen/wren-bandgap-mp+wbm-ensemble-screen-mp-top1k-fom-elemsub.csv.gz"
    ),
    index_col=Key.mat_id,
)

wren_bg_cols = list(df_wren_bandgap.filter(regex=r"bandgap_pred_n\d"))
assert len(wren_bg_cols) == 10
df_wren_bandgap[Key.bandgap_wren] = df_wren_bandgap[wren_bg_cols].mean(axis=1)
bandgap_wren_std_col = "bandgap_wren_std"
df_wren_bandgap[bandgap_wren_std_col] = df_wren_bandgap[wren_bg_cols].std(axis=1)
df_vasp[Key.bandgap_wren] = df_wren_bandgap[Key.bandgap_wren]
df_vasp[bandgap_wren_std_col] = df_wren_bandgap[bandgap_wren_std_col]

mv.histogram(
    df_wren_bandgap[Key.bandgap_wren].dropna(),
    bins=50,
    x_axis={"label": axis_labels[Key.bandgap_wren]},
).show()
