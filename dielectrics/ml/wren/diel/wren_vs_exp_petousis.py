# %%
from itertools import combinations
from typing import Any

import matterviz as mv
import pandas as pd
from IPython.display import display
from matterviz.widgets.scatter_plot import ScatterPlotWidget

from dielectrics import DATA_DIR, PAPER_FIGS, Key
from dielectrics.plots import points


# %%
def path_fn(part: str) -> str:  # ruff: ignore[undocumented-public-function]
    return f"{DATA_DIR}/wren/diel/wren-mp-diel-{part}-trained-on-all-mp.csv"


wren_models = [
    "elec-ensemble",
    "elec-ensemble-robust",
    "ionic-ensemble",
    "ionic-ensemble-robust",
]
dfs = {
    model.replace("-ensemble", "").replace("-", "_"): pd.read_csv(path_fn(model))
    for model in wren_models
}


df_exp = pd.read_csv(f"{DATA_DIR}/others/petousis/exp-petousis.csv")
df_exp = df_exp.drop_duplicates(Key.mat_id).set_index(Key.mat_id)


# %% drop meaningless target columns (only needed once)
# for idx, df in enumerate(dfs.values()):
#     df = df.drop(df.filter(like="_target"), axis=1)
#     df.set_index(Keys.mat_id).round(4).to_csv(path_fn(models[idx]))


# %%
for key, df_diel_model in dfs.items():
    df_model = df_diel_model.drop(
        columns=df_diel_model.filter(like="_target").columns
    ).drop_duplicates(Key.mat_id)
    df_model = df_model.set_index(Key.mat_id)

    df_model[f"diel_{key}_pred"] = df_model.filter(like="_pred_n").mean(axis=1)
    df_exp[f"diel_{key}_wren"] = df_model[f"diel_{key}_pred"]

    if "robust" in key:
        df_exp[f"diel_{key}_wren_std"] = (
            (df_model.filter(like="_ale_n") ** 2).mean(axis=1)
            + df_model.filter(like="_pred_n").var(axis=1)
        ) ** 0.5
    else:
        df_exp[f"diel_{key}_wren_std"] = df_model.filter(like="_pred_n").std(axis=1)

    dfs[key] = df_model


# %%
df_exp[Key.diel_total_wren] = df_exp[Key.diel_elec_wren] + df_exp[Key.diel_ionic_wren]
df_exp["diel_total_robust_wren"] = (
    df_exp.diel_elec_robust_wren + df_exp.diel_ionic_robust_wren
)


# %% add up ionic and electronic uncertainties in quadrature
df_exp["diel_total_wren_std"] = (
    df_exp.diel_elec_wren_std**2 + df_exp.diel_ionic_wren_std**2
) ** 0.5
df_exp["diel_total_robust_wren_std"] = (
    df_exp.diel_elec_robust_wren_std**2 + df_exp.diel_ionic_robust_wren_std**2
) ** 0.5


# %%
def log_parity(
    series: list[dict[str, Any]], x_col: str, y_col: str
) -> ScatterPlotWidget:
    """Log-log parity plot of two total dielectric constants with MAE and R2."""
    return mv.scatter_plot(
        series,
        x_axis={"label": f"ε<sub>tot, {x_col}</sub>", "scale_type": "log"},
        y_axis={"label": f"ε<sub>tot, {y_col}</sub>", "scale_type": "log"},
        parity={"fit_line": False, "metrics": ["MAE", "R2"]},
    )


# %%
is_2017 = df_exp.series.str.contains("2017")
panels = {}
for col_1, col_2 in combinations(["exp", "wren", "mp", "robust_wren"], 2):
    x_col, y_col = f"diel_total_{col_1}", f"diel_total_{col_2}"
    series = [
        points(df_exp[is_2017], x_col, y_col, label="Petousis 2017"),
        points(df_exp[~is_2017], x_col, y_col, label="Petousis 2016"),
    ]
    panels[f"{col_1}-vs-{col_2}"] = log_parity(series, col_1, col_2)

display(mv.widget_grid(panels, n_cols=2))
mv.export_widgets(
    {f"diel-total-{name}": fig for name, fig in panels.items()}, PAPER_FIGS, fmt="pdf"
)


# %%
panels = {}
for wren in ("wren", "robust_wren"):
    y_col = f"diel_total_{wren}"
    series = points(df_exp, Key.diel_total_exp, y_col, y_error=f"{y_col}_std")
    panels[f"exp-vs-{wren}"] = log_parity([series], "exp", wren)

display(mv.widget_grid(panels))
mv.export_widgets(
    {f"diel-total-{name}-std": fig for name, fig in panels.items()},
    PAPER_FIGS,
    fmt="pdf",
)
