# %%
import matterviz as mv
import pandas as pd
from IPython.display import display
from pymatgen.core import Composition

from dielectrics import DATA_DIR, Key, data_file
from dielectrics.element_substitution import df_struct_apply_elem_substitution
from dielectrics.plots import axis_labels, hist_grid, points


# %%
df_ene = pd.read_csv(
    data_file("wren/screen/wren-e_form-ens-rhys-screen-mp-top1k-fom-elemsub.csv.gz")
).set_index(Key.mat_id)

df_elec = pd.read_csv(
    data_file(
        "wren/screen/wren-diel-elec-ens-trained-on-all-mp-screen-mp-top1k-fom-elemsub.csv.gz"
    )
).set_index(Key.mat_id)

df_ionic = pd.read_csv(
    data_file(
        "wren/screen/wren-diel-ionic-ens-trained-on-all-mp-screen-mp-top1k-fom-elemsub.csv.gz"
    )
).set_index(Key.mat_id)

df_bandgap = pd.read_csv(
    data_file(
        "wren/screen/wren-bandgap-mp+wbm-ensemble-screen-mp-top1k-fom-elemsub.csv.gz"
    )
).set_index(Key.mat_id)


for df in [df_ene, df_elec, df_ionic, df_bandgap]:
    # Replace NaN values in formula/composition columns stemming from incorrectly
    # parsed chemical formula for sodium nitride with string 'NaN'.
    df[Key.formula] = df[Key.formula].fillna("NaN")


# %%
dfs = (df_elec, df_ionic, df_bandgap)
cols = (Key.diel_elec_wren, Key.diel_ionic_wren, Key.bandgap_wren)

id_cols = [Key.formula, Key.wyckoff, Key.e_form_wren, "e_form_wren_std"]
ene_cols = [Key.e_above_hull_wren, "e_above_hull_wren_std_adj"]
df_wren = df_ene[id_cols + ene_cols].copy()

for col, df in zip(cols, dfs, strict=True):
    df_wren[col] = df.filter(like="pred_n").mean(axis=1)
    df_wren[f"{col}_std"] = (
        df.filter(like="pred_n").var(axis=1)
        # average aleatoric uncertainties in quadrature
        + (df.filter(like="ale_n") ** 2).mean(axis=1).fillna(0)
    ) ** 0.5


# %%
df_wren[Key.diel_total_wren] = (
    df_wren[Key.diel_elec_wren] + df_wren[Key.diel_ionic_wren]
)

df_wren[Key.fom_wren] = (df_wren[Key.diel_total_wren] * df_wren[Key.bandgap_wren]).clip(
    0
)

df_wren["fom_wren_rank"] = df_wren[Key.fom_wren].rank(ascending=False).astype(int)


# df_wren.round(4).to_csv(
#     data_file("wren/screen/wren-ens-screen-mp-top1k-fom-elemsub.csv.gz")
# )

# new col intentionally not saved to CSV
df_wren["fom_wren_rank_size"] = len(df_wren)


# %% calculate and analyze fom_wren_std
df_wren["n_elems"] = df_wren[Key.formula].map(Composition).map(len)
df_wren.n_elems.value_counts()


df_wren["diel_total_wren_std"] = (
    df_wren.diel_elec_wren_std**2 + df_wren.diel_ionic_wren_std**2
) ** 0.5

# to get FoM uncertainty, sum relative uncertainties in band gap and diel total in
# quadrature, then multiply by abs(FoM)
df_wren["fom_wren_std"] = (
    (df_wren[Key.diel_total_wren] * df_wren.bandgap_wren_std) ** 2
    + (df_wren[Key.bandgap_wren] * df_wren.diel_total_wren_std) ** 2
) ** 0.5

fom_std_spearmen = df_wren[["fom_wren_std", Key.fom_wren]].corr(method="spearman")
print(f"FoM Wren with std correlation: {fom_std_spearmen}")

df_high_fom = df_wren.query("fom_wren > 100 and diel_total_wren < 2000").sample(5000)
for x_col in (Key.diel_total_wren, Key.bandgap_wren):
    mv.scatter_plot(
        [points(df_high_fom, x_col, Key.fom_wren, y_error="fom_wren_std")],
        x_axis={"label": axis_labels[x_col]},
        y_axis={"label": axis_labels[Key.fom_wren]},
    ).show()

df_fom = df_wren[[Key.fom_wren]].copy()
df_fom["fom_wren - 0.5 * fom_wren_std"] = df_wren.fom_wren - 0.5 * df_wren.fom_wren_std
display(hist_grid(df_fom, bins=100, log=True))

# pick as uncertainty adjusted figure of merit FoM_std_adj = FoM - c * FoM_std
df_wren[Key.fom_wren_std_adj] = df_wren[Key.fom_wren] - 0.5 * df_wren.fom_wren_std

df_wren["fom_wren_std_adj_rank"] = (
    df_wren[Key.fom_wren_std_adj].rank(ascending=False).astype(int)
)


# %%
df_all_mp_formulas = pd.read_csv(
    data_file("mp-exploration/all-mp-formulas.csv.gz")
).set_index(Key.mat_id)


# %% makes little difference whether comparing formula strings or Composition objects
df_clean = df_wren.copy()

is_mp_formula = df_clean[Key.formula].isin(df_all_mp_formulas[Key.formula])

print(
    "removing compositions with existing MP dielectric properties: "
    # stands to reason MP already took the lowest lying polymorph so no point checking
    # any other material with same composition
    f"{len(df_clean):,} -> {sum(~is_mp_formula):,}"
)
df_clean = df_clean[~is_mp_formula]

n_elem_2to4 = (df_clean.n_elems > 1) & (df_clean.n_elems < 5)
print(f"removing n_elems = 1 or > 4: {len(df_clean):,} -> {sum(n_elem_2to4):,}")
# drop unary and higher-than quaternary compounds, former won't be novel, latter hard
# to make
df_clean = df_clean[n_elem_2to4]

small_bandgap = df_clean[Key.bandgap_wren] < 0.5
print(f"removing small bandgap: {len(df_clean):,} -> {sum(~small_bandgap):,}")
# drop unary and higher-than quaternary compounds, former won't be novel, latter hard
# to make
df_clean = df_clean[~small_bandgap]


# %%
hists = {}
for col in (
    Key.e_form_wren,
    Key.bandgap_wren,
    Key.fom_wren,
    Key.diel_ionic_wren,
    Key.diel_total_wren,
    Key.diel_elec_wren,
):
    # mark top 1k threshold as that's about how many candidates we can run DFT on
    top_1k_line = {
        "type": "vertical",
        "x": df_clean[col].nlargest(1000).min(),
        "style": {"color": "darkorange", "width": 2, "dash": "6 4"},
        "annotation": {"text": "top 1k", "color": "darkorange", "side": "right"},
    }
    log_counts = col not in {Key.e_form_wren, Key.bandgap_wren}
    hists[col] = mv.histogram(
        df_clean[col].dropna(),
        bins=100,
        x_axis={"label": axis_labels[col]},
        y_axis={"scale_type": "log" if log_counts else "linear"},
        ref_lines=[top_1k_line],
    )
display(mv.widget_grid(hists))


# %%
cbar_title = "Elemental distribution of new workflows"
elem_counts = mv.count_elements(df_clean[Key.formula])
mv.periodic_table(elem_counts, color_bar={"title": cbar_title}).show()

cbar_title = "Elemental distribution of top 1k Wren-predicted FoMs"
df_top = df_clean.nlargest(1000, Key.fom_wren_std_adj)
elem_counts = mv.count_elements(df_top[Key.formula])
mv.periodic_table(elem_counts, color_bar={"title": cbar_title}).show()
# no change in elemental prevalence from selecting the top 1k Wren-predicted FoMs


# %%
df_mp_diel = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-train.json.bz2")


# %%
keep_top = 4_000
top_fom: pd.DataFrame = df_clean.nlargest(keep_top, Key.fom_wren_std_adj)

top_fom = top_fom.reset_index()
top_fom.index = top_fom[Key.mat_id].str.split(":").str[0]
top_fom[Key.structure] = df_mp_diel[Key.structure]
top_fom = top_fom.rename(columns={Key.structure: "orig_structure"})
df_struct_apply_elem_substitution(top_fom, strict=False, verbose=True)

print(f"{len(top_fom)} of {keep_top} completed element substitution")


# %%
top_fom.to_json(
    f"{DATA_DIR}/wren/screen/2022-01-30-wren-ens-screen-mp-top1k-fom-elemsub.json.gz",
    default_handler=lambda x: x.as_dict(),
)


# %% Wren predicts higher dielectric constants that it was trained on so this should not
# stop us from pushing the dielectric Pareto front
hists = {}
for part in ("elec", "ionic", "total"):
    diel_vals = {
        "Wren": df_wren.query("0 < diel_total_wren < 800")[f"diel_{part}_wren"],
        "MP": df_mp_diel.query("0 < diel_total_mp < 800")[f"diel_{part}_mp"],
    }
    hists[part] = mv.histogram(
        diel_vals,
        bins=100,
        normalize="density",
        x_axis={"label": f"ε<sub>{part}</sub>"},
        y_axis={"scale_type": "log"},
    )
display(mv.widget_grid(hists))
