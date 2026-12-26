"""Exploratory data analysis of this work's high-throughput DFPT data."""

# %% from https://colab.research.google.com/drive/131MZKKeOhoseoVTJmPuOXVJvDoNes1ge
import os

import matterviz as mv
import pandas as pd
from pymatgen.core import Composition

from dielectrics import DATA_DIR, PAPER_FIGS, Key
from dielectrics.db.fetch_data import df_diel_from_task_coll
from dielectrics.plots import crystal_sys_violins, viridis_cells


os.makedirs(f"{PAPER_FIGS}/ptable/", exist_ok=True)


# %%
df_us = df_diel_from_task_coll({})
assert len(df_us) == 2552, f"Expected 2532 materials, got {len(df_us)}"
df_us = df_us.rename(columns={"spacegroup.crystal_system": Key.crystal_sys})


# filter out rows with diel_elec > 100 since those seem untrustworthy
# in particular wbm-4-26188 with eps_elec = 515 and mp-865145 with eps_elec = 809
# (see table-fom-pbe-gt-350.pdf)
df_us = df_us.query(f"{Key.diel_elec_pbe} < 100")
assert len(df_us) == 2542, f"Expected 2522 materials, got {len(df_us)}"

# load MP data
df_mp = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-train.json.bz2")


# %% get DFPT counts by structure origin (MP, WBM, element substitution)
n_dfpt_total = len(df_us)
print(f"{n_dfpt_total=:,}")

n_dfpt_elem_sub = df_us.index.str.contains("->").sum()
print(f"{n_dfpt_elem_sub=:,}")

n_dfpt_mp = (
    df_us.index.str.startswith(("mp-", "mvc-")) & ~df_us.index.str.contains("->")
).sum()
print(f"{n_dfpt_mp=:,}")

n_dfpt_wbm = (
    df_us.index.str.startswith("wbm-") & ~df_us.index.str.contains("->")
).sum()
print(f"{n_dfpt_wbm=:,}")

assert n_dfpt_total == n_dfpt_elem_sub + n_dfpt_mp + n_dfpt_wbm, (
    f"Expected {n_dfpt_total} total DFPT materials, got "
    f"{n_dfpt_elem_sub + n_dfpt_mp + n_dfpt_wbm}."
)


# %% recreate figure 3 from Atomate Dielectric paper https://rdcu.be/clY2X with MP
# dielectric data
violin_cols = (Key.diel_elec_pbe, Key.diel_ionic_pbe)
crystal_sys_violins(
    df_us.query("0 < diel_total_pbe < 1000"), *violin_cols, points="strip"
).show()


# %% same plot without outliers
fig = crystal_sys_violins(df_us, *violin_cols, y_range=[0, 80], points="none")
fig.show()
# fig.to_img(f"{PAPER_FIGS}/our-diel-elec-vs-ionic-violin.pdf", width=900, height=400)


# %%
df_us.attrs.update({"name": "us", "label": "This Work"})
df_mp.attrs.update({"name": "mp", "label": "MP Data"})

for df in (df_us, df_mp):
    elem_counts = mv.count_elements(df[Key.formula], count_mode="occurrence")
    widget = mv.periodic_table(
        elem_counts.drop(["O", "F"]),
        color_bar={"title": f"Element Occurrence (total={len(df):,})"},
    )
    widget.show()
    pdf_path = f"{PAPER_FIGS}/ptable/ptable-elem-counts-{df.attrs['name']}.pdf"
    # widget.to_img(pdf_path)


# %%
us_elem_counts = mv.count_elements(df_us[Key.formula])
mp_elem_counts = mv.count_elements(df_mp[Key.formula])
# normalize by number of materials
us_elem_counts /= len(df_us)
mp_elem_counts /= len(df_mp)
cbar_title = "Element Occurrence Ratio (us / MP)"
widget = mv.periodic_table(
    us_elem_counts / mp_elem_counts, color_bar={"title": cbar_title}
)
widget.show()
# widget.to_img(f"{PAPER_FIGS}/ptable/ptable-elem-ratio-us-vs-mp.pdf")


# %% project FoM onto periodic table
frac_comp_col = "fractional composition"
df_us[frac_comp_col] = [Composition(comp).as_dict() for comp in df_us[Key.formula]]

df_frac_comp = pd.DataFrame(df_us[frac_comp_col].tolist())
# ignore compositions amounts, count only element occurrence
df_frac_comp = df_frac_comp.where(df_frac_comp.isna(), 1)

for col, title in (
    (Key.fom_pbe, "Φ<sub>M</sub> (eV)"),
    (Key.diel_ionic_pbe, "ε<sub>ionic</sub>"),
    (Key.diel_elec_pbe, "ε<sub>elec</sub>"),
    (Key.bandgap_pbe, "E<sub>gap</sub> (eV)"),
):
    df_per_elem = df_frac_comp * df_us[col].to_numpy()[:, None]
    srs_per_elem = df_per_elem.mean(axis=0)

    widget = mv.periodic_table(
        srs_per_elem.dropna(), color_bar={"title": f"Element-projected {title}"}
    )
    widget.show()
    pdf_path = f"{PAPER_FIGS}/ptable/ptable-per-elem-{str(col).replace('_', '-')}.pdf"
    # widget.to_img(pdf_path)


# %% export LaTeX table of all data points with FoM > fom_tresh for SI
col_name_map = {
    Key.mat_id: "Material ID",
    Key.formula: "Formula",
    "spacegroup.number": "Spacegroup",
}
fom_tresh = 350
tex_col_names = {
    Key.diel_elec_pbe: "ε<sub>elec</sub>",
    Key.diel_ionic_pbe: "ε<sub>ionic</sub>",
    Key.diel_total_pbe: "ε<sub>total</sub>",
    Key.bandgap_pbe: "E<sub>gap</sub> (eV)",
    Key.fom_pbe: "Φ<sub>M</sub> (eV)",
    "nsites": "n<sub>sites</sub>",
    "nelements": "n<sub>elems</sub>",
}
keep_cols = [*col_name_map, *tex_col_names]
df_high_fom = df_us[df_us[Key.fom_pbe] > fom_tresh][keep_cols]
df_high_fom[Key.bandgap_pbe] = df_us[Key.bandgap_pbe].fillna(df_us[Key.bandgap_us])

df_high_fom = df_high_fom.sort_values(Key.fom_pbe, ascending=False).reset_index(
    drop=True
)
df_high_fom.index += 1  # start index at 1, must come after reset_index

print(f"Number of materials with FoM > {fom_tresh} eV: {len(df_high_fom)}")

# Export to LaTeX table (unused, hence commented out)
latex_table = df_high_fom.rename(columns=tex_col_names | col_name_map).to_latex(
    index=False, escape=False, float_format="%.2f"
)
# with open(f"{PAPER_FIGS}/table-fom-pbe-gt-{fom_tresh}.tex", "w") as file:
#     file.write(latex_table)


# %% export same table as pandas Styler with background gradient highlighting
# high values of FoM, bandgap and dielectric constant
float_cols = {
    Key.diel_elec_pbe: "ε<sub>elec</sub>",
    Key.bandgap_pbe: "E<sub>gap</sub> (eV)",
}
int_cols = {
    Key.diel_ionic_pbe: "ε<sub>ionic</sub>",
    Key.diel_total_pbe: "ε<sub>total</sub>",
    Key.fom_pbe: "Φ<sub>M</sub> (eV)",
    "nsites": "n<sub>sites</sub>",
    "nelements": "n<sub>elems</sub>",
}
styler = (
    df_high_fom.rename(columns=float_cols | int_cols | col_name_map)
    .style.apply(viridis_cells, subset=[*(float_cols | int_cols).values()])
    .format(
        # render some cols without decimal places
        dict.fromkeys(int_cols.values(), "{:,.0f}"),
        precision=2,  # render floats with 2 decimals
        na_rep="",  # render NaNs as empty string
    )
)

styler.to_html(f"{PAPER_FIGS}/table-fom-pbe-gt-{fom_tresh}.html")
df_high_fom.to_csv(f"{DATA_DIR}/our-data-with-fom-pbe-gt-{fom_tresh}.csv", index=False)
styler.set_caption(f"Table of materials with 𝚽<sub>M</sub> > {fom_tresh} eV")


# %% inspect non-oxides
styler.data.query("~Formula.str.contains('O')")


# %%
cbar_title = (
    "High-Φ<sub>M</sub> element occurrence (excl. oxygen for better colorscale)"
)
elem_counts = mv.count_elements(df_high_fom[Key.formula]).drop("O")
mv.periodic_table(elem_counts, color_bar={"title": cbar_title}).show()
