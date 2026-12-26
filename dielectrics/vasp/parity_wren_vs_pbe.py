# %%
import os

import matterviz as mv
import pandas as pd

from dielectrics import PAPER_FIGS, Key, data_file
from dielectrics.db.fetch_data import df_diel_from_task_coll
from dielectrics.plots import axis_labels, points


__author__ = "Janosh Riebesell"
__date__ = "2023-12-07"

os.makedirs(f"{PAPER_FIGS}/ml/", exist_ok=True)

bandgap_wren_std_col = "bandgap_wren_std"
diel_elec_wren_std_col = "diel_elec_wren_std"
diel_ionic_wren_std_col = "diel_ionic_wren_std"

df_vasp = df_diel_from_task_coll({})
assert len(df_vasp) == 2552, f"Expected 2552 materials, got {len(df_vasp)}"

# filter out rows with diel_elec > 100 since those seem untrustworthy
# in particular wbm-4-26188 with eps_elec = 515 and mp-865145 with eps_elec = 809
# (see table-fom-pbe-gt-350.pdf)
df_vasp = df_vasp.query(f"{Key.diel_elec_pbe} < 100")
assert len(df_vasp) == 2542, f"Expected 2542 materials, got {len(df_vasp)}"


# %%
bandgap_wren_path = "wren-bandgap-mp+wbm-ensemble"
diel_elec_wren_path = "wren-diel-elec-ens-trained-on-all-mp"
diel_ionic_wren_path = "wren-diel-ionic-ens-trained-on-all-mp"


for wren_csv_path, col, std_col in (
    (diel_elec_wren_path, Key.diel_elec_wren, diel_elec_wren_std_col),
    (diel_ionic_wren_path, Key.diel_ionic_wren, diel_ionic_wren_std_col),
    (bandgap_wren_path, Key.bandgap_wren, bandgap_wren_std_col),
):
    df_wren = pd.read_csv(
        data_file(f"wren/screen/{wren_csv_path}-screen-mp-top1k-fom-elemsub.csv.gz")
    ).set_index(Key.mat_id)
    wren_cols = list(df_wren.filter(regex=rf"{str(col).replace('_wren', '')}_pred_n\d"))
    assert len(wren_cols) == 10
    df_vasp[col] = df_wren[wren_cols].mean(axis=1)
    df_vasp[std_col] = df_wren[wren_cols].std(axis=1)


# %% dielectric constant parity plot Wren vs PBE
for pbe_col, wren_col, std_col in (
    # (Key.diel_elec_pbe, Key.diel_elec_wren, diel_elec_wren_std_col),
    # (Key.diel_ionic_pbe, Key.diel_ionic_wren, diel_ionic_wren_std_col),
    (Key.bandgap_us, Key.bandgap_wren, bandgap_wren_std_col),
):
    df_plot = df_vasp.sort_values(by=std_col).dropna(subset=[std_col])
    if pbe_col == Key.diel_elec_pbe:
        df_plot = df_plot.query(f"{wren_col} < 50")

    hover_cols = [Key.mat_id, Key.formula]
    fig = mv.scatter_plot(
        [points(df_plot, pbe_col, wren_col, color=std_col, hover=hover_cols)],
        x_axis={"label": axis_labels[pbe_col].replace("us", "PBE")},
        y_axis={"label": axis_labels[wren_col]},
        color_bar={"title": f"{axis_labels[wren_col]} std"},
        parity={"fit_line": False, "metrics": []},
        marginals="histogram",
    )
    fig.show()
    quantity = str(pbe_col).rsplit("_", 1)[0].replace("_", "-")
    fig.to_img(f"{PAPER_FIGS}/ml/parity-wren-vs-pbe-{quantity}.pdf")
