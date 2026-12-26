# %%
import os

import matterviz as mv
import pandas as pd

from dielectrics import PAPER_FIGS, Key
from dielectrics.db.fetch_data import df_diel_from_task_coll


__author__ = "Janosh Riebesell"
__date__ = "2023-12-07"

os.makedirs(f"{PAPER_FIGS}/ml/", exist_ok=True)

df_vasp = df_diel_from_task_coll({})
assert len(df_vasp) == 2552, f"Expected 2552 materials, got {len(df_vasp)}"

# filter out rows with diel_elec > 100 since those seem untrustworthy
# in particular wbm-4-26188 with eps_elec = 515 and mp-865145 with eps_elec = 809
# (see table-fom-pbe-gt-350.pdf)
df_vasp = df_vasp.query(f"{Key.diel_elec_pbe} < 100")
assert len(df_vasp) == 2542, f"Expected 2542 materials, got {len(df_vasp)}"


# %% Plot rolling MAE of Wren band gap and dielectric models vs DFT
def rolling_mae(x_col: str, other_col: str) -> pd.Series:
    """Rolling mean over 300 materials of |x_col - other_col| as a function of x_col."""
    df_sorted = df_vasp[[x_col, other_col]].dropna().sort_values(by=x_col)
    abs_err = (df_sorted[x_col] - df_sorted[other_col]).abs()
    return abs_err.set_axis(df_sorted[x_col]).rolling(window=300).mean().dropna()


# plot against both Wren and our DFT values
for x_name, bandgap_cols, diel_cols in (
    (
        "Wren",
        (Key.bandgap_wren, Key.bandgap_us),
        (Key.diel_total_wren, Key.diel_total_pbe),
    ),
    (
        "PBE",
        (Key.bandgap_us, Key.bandgap_wren),
        (Key.diel_total_pbe, Key.diel_total_wren),
    ),
):
    bandgap_mae = (df_vasp[Key.bandgap_wren] - df_vasp[Key.bandgap_us]).abs().mean()
    diel_mae = (df_vasp[Key.diel_total_wren] - df_vasp[Key.diel_total_pbe]).abs().mean()
    bandgap_label = (
        f"E<sub>gap</sub>: MAE={bandgap_mae:.1f} eV "
        f"(std={df_vasp[bandgap_cols[0]].std():.3})"
    )
    diel_label = (
        f"ε<sub>total</sub>: MAE={diel_mae:.1f} "
        f"(std={df_vasp[Key.diel_total_pbe].std():.3})"
    )
    bandgap_err, diel_err = rolling_mae(*bandgap_cols), rolling_mae(*diel_cols)

    bandgap_series = {
        "x": bandgap_err.index,
        "y": bandgap_err,
        "label": bandgap_label,
        "markers": "line",
        "line_style": {"color": "blue", "width": 2.5},
    }
    # dielectric constant on top x and right y axis
    diel_series = {
        "x": diel_err.index,
        "y": diel_err,
        "label": diel_label,
        "markers": "line",
        "line_style": {"color": "red", "width": 2.5},
        "x_axis": "x2",
        "y_axis": "y2",
    }
    x_title, x2_title = f"E<sub>gap {x_name}</sub> (eV)", f"ε<sub>total {x_name}</sub>"
    y_title = "Rolling E<sub>gap</sub> absolute error (eV)"
    y2_title = "Rolling ε<sub>total</sub> absolute error"

    fig = mv.scatter_plot(
        [bandgap_series, diel_series],
        x_axis={"label": x_title, "color": "blue", "range": [0, 8.5]},
        y_axis={"label": y_title, "color": "blue"},
        x2_axis={"label": x2_title, "color": "red", "range": [0, 750]},
        y2_axis={"label": y2_title, "color": "red"},
    )
    fig.show()
    img_name = f"rolling-bandgap+diel-error-{x_name.lower()}-as-x.pdf"
    fig.to_img(f"{PAPER_FIGS}/ml/{img_name}", width=500, height=300)


# %% rolling band gap error as a function of Wren and PBE band gap in the same plot
bandgap_errs = {
    "Wren": rolling_mae(Key.bandgap_wren, Key.bandgap_us),
    "PBE": rolling_mae(Key.bandgap_us, Key.bandgap_wren),
}
mv.scatter_plot(
    [
        {"x": err.index, "y": err, "label": label, "markers": "line+points"}
        for label, err in bandgap_errs.items()
    ],
    x_axis={"label": "Band gap (eV)"},
    y_axis={"label": "Rolling absolute error (eV)"},
    marginals="histogram",
).show()
