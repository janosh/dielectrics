# %%
import matterviz as mv
import numpy as np
import pandas as pd
from IPython.display import display

from dielectrics import Key, data_file


# %%
df_ens = pd.read_csv(
    data_file("wren/bandgap/wren-bandgap-mp+wbm-ensemble.csv.gz")
).set_index([Key.mat_id, Key.formula])

df_ens[Key.bandgap_wren] = df_ens.filter(like="pred_n").mean(axis=1)
df_ens["bandgap_std"] = df_ens.filter(like="pred_n").std(axis=1)


# %%
df_ens_rob = pd.read_csv(
    data_file("wren/bandgap/wren-bandgap-mp+wbm-ensemble-robust.csv.gz")
).set_index([Key.mat_id, Key.formula])

df_ens_rob[Key.bandgap_wren] = df_ens_rob.filter(like="pred_n").mean(axis=1)
df_ens_rob["bandgap_std"] = (
    df_ens_rob.filter(like="pred_n").var(axis=1)
    # average aleatoric uncertainties in quadrature
    + (df_ens_rob.filter(like="ale_n") ** 2).mean(axis=1)
) ** 0.5


# %%
# with uncertainty criterion
df_insul = df_ens[df_ens[Key.bandgap_wren] - df_ens.bandgap_std > 0.5]
# without uncertainty criterion
n_insul = sum(df_ens[Key.bandgap_wren] > 0.5)
n_false_metals = sum(df_insul.bandgap_target < 0.01)

print(
    f"Wren ensemble predicts bandgap >0.5 eV for {len(df_insul):,} of {len(df_ens):,} "
    f"materials ({n_insul:,} without uncertainty) of which {n_false_metals:,} "
    f"({n_false_metals / len(df_insul):.2%}) are really metals."
)
# Wren ensemble predicts bandgap >0.5 eV for 10,339 of 63,921 materials (11,458 without
# uncertainty) of which 43 (0.42%) are really metals.


# %%
# with uncertainty criterion
df_rob_insul = df_ens_rob[df_ens_rob[Key.bandgap_wren] - df_ens_rob.bandgap_std > 0.5]
# without uncertainty criterion
n_rob_insul = sum(df_ens_rob[Key.bandgap_wren] > 0.5)
n_rob_false_metals = sum(df_rob_insul.bandgap_target < 0.01)

print(
    f"Wren robust ensemble predicts bandgap >0.5 eV for {len(df_rob_insul):,} of "
    f"{len(df_ens_rob):,} ({n_rob_insul:,} without uncertainty) materials of which "
    f"{n_rob_false_metals:,} ({n_rob_false_metals / len(df_rob_insul):.2%}) are really "
    "metals."
)


# %%
df_gt0 = pd.read_csv(data_file("wren/bandgap/wren-bandgap>0-mp+wbm.csv.gz")).set_index(
    [Key.mat_id, Key.formula]
)
df_gt0_rob = pd.read_csv(
    data_file("wren/bandgap/wren-bandgap>0-mp+wbm-robust.csv.gz")
).set_index([Key.mat_id, Key.formula])
df_l2 = pd.read_csv(data_file("wren/bandgap/wren-bandgap-mp+wbm-L2.csv.gz")).set_index(
    [Key.mat_id, Key.formula]
)

df_ens_nonmet = df_ens[df_ens.bandgap_target > 0]
df_ens_rob_nonmet = df_ens_rob[df_ens_rob.bandgap_target > 0]


# %%
df_clf = pd.read_csv(
    data_file("wren/bandgap/wren-metal-clf-ens=5-mp+wbm.csv.gz")
).set_index([Key.mat_id, Key.formula])


# %%
def softmax(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute the softmax of an array along an axis."""
    exp = np.exp(arr)
    return exp / exp.sum(axis=axis, keepdims=True)


for ens_idx in range(5):
    df_model_i = df_clf.filter(like=f"_n{ens_idx}")
    model_i_cols = df_model_i.columns.str.replace("pre-", "")

    df_clf[model_i_cols] = softmax(df_model_i.values)

df_clf["is_metal_logits_c0"] = df_clf.filter(like="_logits_c0").mean(axis=1)
df_clf["is_metal_logits_c1"] = df_clf.filter(like="_logits_c1").mean(axis=1)
df_clf["is_metal"] = (
    df_clf[["is_metal_logits_c0", "is_metal_logits_c1"]]
    .idxmax(axis=1)
    .str.contains("_c1")
)


# %%
assert all(df_l2.index == df_clf.index)

n_non_metals_wo_clf = sum(df_l2.bandgap_pred_n0 > 0.5)
n_non_metals_w_clf = sum((~df_clf.is_metal) & (df_l2.bandgap_pred_n0 > 0.5))

print(f"Predicted non-metals w/o classifier: {n_non_metals_wo_clf:,}")
print(f"Predicted non-metals w classifier: {n_non_metals_w_clf:,}")
print(f"Remaining: {n_non_metals_w_clf / n_non_metals_wo_clf:.2%}")
# Predicted non-metals w/o classifier: 11,802
# Predicted non-metals w classifier: 11,221
# decrease: 95.08%


# %%
mv.roc_curve(
    targets=df_clf.is_metal_target, probs_positive=df_clf["is_metal_logits_c1"]
).show()


# %% Wren band gap models trained on MP+WBM (showing only non-metals)
df_l2_nonmet = df_l2[df_l2.bandgap_pred_n0 > 0.5]
is_metal = df_clf.is_metal[df_l2_nonmet.index]

panels = {
    "Single robust, all data": (df_ens_rob_nonmet, "bandgap_pred_n0"),
    "Ensemble robust, all data": (df_ens_rob_nonmet, Key.bandgap_wren),
    "Single non-robust, all data": (df_ens_nonmet, "bandgap_pred_n0"),
    "Ensemble non-robust, all data": (df_ens_nonmet, Key.bandgap_wren),
    "Single non-robust, only non-metals": (df_gt0, "bandgap_pred_n0"),
    "Single robust, only non-metals": (df_gt0_rob, "bandgap_pred_n0"),
    "L2 loss, all data": (df_l2_nonmet, "bandgap_pred_n0"),
    "L2 loss, dropping predicted metals": (df_l2_nonmet[~is_metal], "bandgap_pred_n0"),
    "L2 loss, only predicted metals": (df_l2[df_clf.is_metal], "bandgap_pred_n0"),
    "L2 loss, only predicted metals with predicted gap > 0.5 eV": (
        df_l2_nonmet[is_metal],
        "bandgap_pred_n0",
    ),
}
parity_plots = {
    title: mv.binned_scatter_plot(
        [{"x": df_model.bandgap_target, "y": df_model[pred_col]}],
        x_axis={"label": "PBE band gap (eV)"},
        y_axis={"label": "Wren band gap (eV)"},
        density={"auto_point_mode": False},
        parity={},
    )
    for title, (df_model, pred_col) in panels.items()
}
display(mv.widget_grid(parity_plots, n_cols=2))


# plt.savefig(f"{PAPER_FIGS}/wren-bandgap-non-metal-density-scatter.pdf")
