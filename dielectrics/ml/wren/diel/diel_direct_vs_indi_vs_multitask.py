# %%
import matterviz as mv
import pandas as pd

from dielectrics import DATA_DIR, Key, data_file
from dielectrics.plots import points


# %%
expt = "enrich-big"

df_diel_train = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-{expt}-train.json.bz2")

df_diel_test = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-{expt}-test.json.bz2")


# %%
df_wren = pd.read_csv(
    data_file(f"wren/enrich/wren-diel-{expt}-total.csv.gz"), index_col=Key.mat_id
)

for target, file_part in {"elec": "electronic", "ionic": "ionic"}.items():
    cols = [f"diel_{target}_target", f"diel_{target}_pred_n0"]
    df_wren[cols] = pd.read_csv(
        data_file(f"wren/enrich/wren-diel-{expt}-{file_part}.csv.gz"),
        index_col=Key.mat_id,
    )[cols]

n_top = 100
top_train = df_wren[df_wren.diel_ionic_target > 0]
assert len(top_train) == n_top


# %% Number of top 100 predicted n materials that are in actual top 100
sort_by = "diel_ionic_pred_n0"
found_df = top_train.merge(df_wren.nlargest(100, sort_by))
print(
    f"Wren matches between predicted and actual top {n_top} {sort_by} materials out of "
    f"{len(df_wren):,} candidates:"
)
found_df.head()


# %%
models = ["total", "ionic", "electronic"]
dfs_models = [
    pd.read_csv(
        f"{DATA_DIR}/wren/enrich/wren-diel-test-{mod}.csv",
        index_col=[Key.mat_id, Key.formula],
    )
    for mod in models
]
df_wren = pd.concat(dfs_models, axis=1)
df_wren.columns = df_wren.columns.str.replace("_n0", "")
df_wren = df_wren[df_wren.diel_total_target < 200]


# %%
for mod in ["total", "ionic", "elec"]:
    mv.scatter_plot(
        [points(df_wren, f"diel_{mod}_target", f"diel_{mod}_pred")],
        x_axis={"label": f"diel_{mod}_target"},
        y_axis={"label": f"diel_{mod}_pred"},
        parity={"fit_line": False, "metrics": ["MAE", "R2"]},
    ).show()


# %%
df_multitask = pd.read_csv(
    f"{DATA_DIR}/wren/enrich/wren-diel-test-elec+ionic-multitask.csv",
    index_col=[Key.mat_id, Key.formula],
)
df_multitask["diel_total_pred_mt"] = (
    df_multitask.diel_ionic_pred_n0 + df_multitask.diel_elec_pred_n0
)
df_wren["diel_total_pred_indi"] = df_wren.diel_elec_pred + df_wren.diel_ionic_pred

total_mae_direct = (df_wren.diel_total_target - df_wren.diel_total_pred).abs().mean()
total_mae_indi = (df_wren.diel_total_target - df_wren.diel_total_pred_indi).abs().mean()
total_mae_mt = (
    (df_wren.diel_total_target - df_multitask.diel_total_pred_mt).abs().mean()
)

print(f"{total_mae_direct=:.3f} vs {total_mae_indi=:.3f} vs {total_mae_mt=:.3f}")
# diel_total_mae_direct=5.519 vs diel_total_mae_indi=5.165 vs diel_total_mae_mt=5.378


# %%
labels = {
    "diel_total_pred": "predict total diel directly",
    "diel_total_pred_indi": "elec. + ionic individually",
}
mv.scatter_plot(
    [
        points(df_wren, "diel_total_target", y_col, label=label)
        for y_col, label in labels.items()
    ],
    x_axis={"label": "diel_total_target"},
    y_axis={"label": "Predicted diel_total"},
    parity={"fit_line": False, "metrics": []},
).show()
