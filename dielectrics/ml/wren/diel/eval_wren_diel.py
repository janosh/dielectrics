# %%
import matterviz as mv
import pandas as pd
from IPython.display import display
from matterviz.widgets.grid import WidgetGrid

from dielectrics import DATA_DIR, PAPER_FIGS, Key, data_file
from dielectrics.db.fetch_data import df_diel_from_task_coll


# %%
idx_cols = [Key.mat_id, Key.formula]

df_ionic_rob_ens = pd.read_csv(
    f"{DATA_DIR}/wren/diel/wren-mp-diel-ionic-ensemble-robust.csv"
).set_index(idx_cols)
df_elec_rob_ens = pd.read_csv(
    f"{DATA_DIR}/wren/diel/wren-mp-diel-elec-ensemble-robust.csv"
).set_index(idx_cols)

# filter out obviously wrong highly negative predictions
print(df_elec_rob_ens.diel_elec_target.nsmallest(5))
df_elec_rob_ens = df_elec_rob_ens.query("diel_elec_target > 0")
mv.histogram(
    df_elec_rob_ens.diel_elec_target, bins=100, y_axis={"scale_type": "log"}
).show()

df_ionic_rob_ens["diel_ionic_pred"] = df_ionic_rob_ens.filter(
    like="pred_n", axis=1
).mean(axis=1)
df_elec_rob_ens["diel_elec_pred"] = df_elec_rob_ens.filter(like="pred_n", axis=1).mean(
    axis=1
)

df_ionic_rob_ens["diel_ionic_ale"] = df_ionic_rob_ens.filter(like="ale_", axis=1).mean(
    axis=1
)
df_elec_rob_ens["diel_elec_ale"] = df_elec_rob_ens.filter(like="ale_", axis=1).mean(
    axis=1
)


# %%
def density_parity_grid(
    panels: dict[str, tuple[pd.DataFrame, str, str]],
) -> WidgetGrid:
    """Plot density-colored parity plots (MP vs Wren) in a grid with 2 columns.

    Args:
        panels (dict[str, tuple[pd.DataFrame, str, str]]): Panel titles mapped to
            (dataframe, target column, prediction column).

    Returns:
        WidgetGrid: One parity plot per panel.
    """
    parity_plots = {}
    for title, (df_panel, target_col, pred_col) in panels.items():
        targets, preds = df_panel[[target_col, pred_col]].dropna().to_numpy().T
        parity_plots[title] = mv.density_scatter(
            targets,
            preds,
            x_axis={"label": "Materials Project"},
            y_axis={"label": "Wren"},
        )
    return mv.widget_grid(parity_plots, n_cols=2)


# Wren dielectric models trained on MP
panels = {
    "Single ionic": (df_ionic_rob_ens, "diel_ionic_target", "diel_ionic_pred_n0"),
    "Single electronic": (df_elec_rob_ens, "diel_elec_target", "diel_elec_pred_n0"),
    "Ensemble ionic": (df_ionic_rob_ens, "diel_ionic_target", "diel_ionic_pred"),
    "Ensemble electronic": (df_elec_rob_ens, "diel_elec_target", "diel_elec_pred"),
}
display(density_parity_grid(panels))


# %%
df_wren_seed = pd.read_csv(
    data_file("wren/screen/wren-diel-single-robust-mp+wbm.csv.gz")
).set_index(Key.mat_id)
df_wren_seed.describe()


# %%
residual = df_wren_seed[Key.diel_total_wren] - df_wren_seed.diel_total_wren_indi

mv.histogram(
    residual.dropna(),
    bins=70,
    x_axis={"label": "Direct prediction - (ionic + electronic) prediction"},
    y_axis={"scale_type": "log"},
    title="Predicting the total dielectric constant of MP + WBM directly vs "
    "ionic + electronic individually",
).show()


# %%
df_wren_elemsub = pd.read_csv(
    data_file("wren/screen/wren-elemsub-mp+wbm+hull.csv.gz")
).set_index(Key.mat_id)


# %% write elemental substitution seeds to disk, we'll use these to perform formula
# mutations based on chemical similarity
# df_wren_seed.nlargest(1000, Keys.fom_wren).round(4).to_csv(
#     f"{DATA_DIR}/wren/screen/wren-diel-single-robust-mp+wbm-fom-elemsub-seeds.csv"
# )


# %%
fom_wren_top = df_wren_elemsub.query("e_above_hull_wren < 0.1").fom_wren.nlargest(1000)
top_foms = {
    "top 1k Wren FoM elemsub < 0.1 eV above hull": fom_wren_top,
    "top 1k from MP+WBM": df_wren_seed[Key.fom_wren].nlargest(1000),
}
fig = mv.histogram(top_foms, bins=70, x_axis={"label": "Wren-predicted FoM"})
fig.show()
fig.to_img(f"{PAPER_FIGS}/wren/screen/top-1k-elemsub-vs-mp+wbm.pdf")


# %% EVALUATING WREN ENSEMBLE STARTS HERE
df_elec = pd.read_csv(
    data_file(
        "wren/screen/wren-screen-mp+wbm-diel-elec-ensemble-robust"
        "-trained-on-all-mp.csv.gz"
    )
).set_index(Key.mat_id)
df_ionic = pd.read_csv(
    data_file(
        "wren/screen/wren-screen-mp+wbm-diel-ionic-ensemble-robust"
        "-trained-on-all-mp.csv.gz"
    )
).set_index(Key.mat_id)


# %%
df_wren = df_ionic[[Key.formula, Key.wyckoff, Key.bandgap_pbe]].copy()

for key, df in zip(("elec", "ionic"), (df_elec, df_ionic), strict=True):
    df_wren[f"diel_{key}_wren"] = df.filter(like="_pred_n").mean(axis=1)

    df_wren[f"diel_{key}_wren_std"] = (
        (df.filter(like="_ale_n") ** 2).mean(axis=1)
        + df.filter(like="_pred_n").var(axis=1)
    ) ** 0.5


df_wren["diel_total_wren_std"] = (
    df_wren.diel_elec_wren_std**2 + df_wren.diel_ionic_wren_std**2
) ** 0.5

df_wren[Key.diel_total_wren] = (
    df_wren[Key.diel_elec_wren] + df_wren[Key.diel_ionic_wren]
)

df_wren[Key.fom_wren] = df_wren[Key.diel_total_wren] * df_wren[Key.bandgap_pbe]

df_wren["fom_wren_rank"] = df_wren[Key.fom_wren].rank(ascending=False).astype(int)

df_wren["fom_wren_rank_size"] = len(df_wren)


# %%
df_vasp_ens = df_diel_from_task_coll({"series": "MP+WBM top 1k Wren-diel-ens-pred FoM"})
df_vasp_single = df_diel_from_task_coll({"series": "MP+WBM top 1k Wren-pred FoM"})

wren_cols = ["diel_total_wren_std", Key.diel_total_wren]

df_vasp_ens[wren_cols] = df_wren[wren_cols]
df_vasp_single[Key.diel_total_wren] = df_wren_seed[Key.diel_total_wren]


# %%
df_plot = df_vasp_single.dropna(subset=[Key.diel_total_pbe, Key.diel_total_wren])
mv.density_scatter(df_plot[Key.diel_total_pbe], df_plot[Key.diel_total_wren]).show()


# %%
df_ionic_ens = pd.read_csv(
    f"{DATA_DIR}/wren/diel/wren-mp-diel-ionic-ensemble-excl-petousis.csv"
).set_index(idx_cols)

df_exp = pd.read_csv(f"{DATA_DIR}/others/petousis/exp-petousis.csv").set_index(idx_cols)
df_elec_ens = pd.read_csv(
    f"{DATA_DIR}/wren/diel/wren-mp-diel-elec-ensemble-excl-petousis.csv"
).set_index(idx_cols)

df_elec_ens["diel_elec_target"] = df_exp[Key.diel_elec_mp]
df_ionic_ens["diel_ionic_target"] = df_exp[Key.diel_total_mp] - df_exp[Key.diel_elec_mp]

# filter out obviously wrong highly negative targets (if any)
print(df_elec_ens.diel_elec_target.nsmallest(5))
df_elec_ens = df_elec_ens.query("diel_elec_target > 0")
mv.histogram(
    df_elec_ens.diel_elec_target, bins=100, y_axis={"scale_type": "log"}
).show()

df_ionic_ens["diel_ionic_pred"] = df_ionic_ens.filter(like="pred_n", axis=1).mean(
    axis=1
)
df_elec_ens["diel_elec_pred"] = df_elec_ens.filter(like="pred_n", axis=1).mean(axis=1)


# %% non-robust Wren dielectric models trained on MP excluding chemical systems in the
# Petousis experimental dataset
panels = {
    "Single ionic": (df_ionic_ens, "diel_ionic_target", "diel_ionic_pred_n0"),
    "Single electronic": (df_elec_ens, "diel_elec_target", "diel_elec_pred_n0"),
    "Ensemble ionic": (df_ionic_ens, "diel_ionic_target", "diel_ionic_pred"),
    "Ensemble electronic": (df_elec_ens, "diel_elec_target", "diel_elec_pred"),
}
display(density_parity_grid(panels))
