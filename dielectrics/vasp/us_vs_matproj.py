# %%
import matterviz as mv
import pandas as pd
from IPython.display import display
from mp_api.client import MPRester

from dielectrics import Key, today
from dielectrics.db.fetch_data import df_diel_from_task_coll
from dielectrics.plots import points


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
material_ids = [
    mat_id for mat_id in df_vasp.index.tolist() if mat_id.startswith(("mp-", "mvc-"))
]

with MPRester(use_document_model=False) as mpr:
    mp_docs = mpr.materials.dielectric.search(
        material_ids=material_ids,
    )

df_mp = pd.DataFrame(mp_docs).rename(columns={"formula_pretty": Key.formula})

df_mp = df_mp.set_index(Key.mat_id)


# %%
df_vasp["n_mp"] = df_mp.n

# number of identical material IDs in MP and our df
n_overlap = len(df_vasp.index.intersection(df_mp.index))
print(
    f"{today}: {n_overlap:,} / {len(df_vasp):,} = {n_overlap / len(df_vasp):.1%} of "
    "our materials have MP data"
)
# 2022-06-02: 236 / 2,532 = 9.3% of our materials have MP data
# 2024-04-19: 241 / 2,532 = 9.5% of our materials have MP data
# 2024-07-14: 238 / 2,542 = 9.4% of our materials have MP data


# %%
# about 5 % of materials (ex.: YN, MnN, SeSn) deviate strongly from MP results
# perhaps due to being magnetic
series = points(
    df_vasp,
    "n_mp",
    "n_pbe",
    color="nelements",
    size="nsites",
    hover=[Key.mat_id, Key.formula, "nelements", "nsites"],
)
n_axis = {"scale_type": "log", "range": [0.5, 200]}
title = (
    f"{n_overlap:,} / {len(df_vasp):,} = {n_overlap / len(df_vasp):.0%} of our "
    "materials have MP dielectric data"
)
mv.scatter_plot(
    [series],
    x_axis={"label": "MP refractive index", **n_axis},
    y_axis={"label": "Our refractive index", **n_axis},
    color_bar={"title": "Element count"},
    parity={"fit_line": False, "metrics": []},
    title={"text": title, "subtitle": "Markers sized by number of crystal sites"},
).show()


# %%
df_vasp_mp_wbm = df_diel_from_task_coll(
    {"series": "MP+WBM top 1k Wren-pred FoM EDIFF:1e-7 ENCUT:700"}
)


# %%
mp_docs = MPRester().query(
    {Key.mat_id: {"$in": list(df_vasp_mp_wbm.index)}, "has": "diel"},
    [Key.mat_id, "pretty_formula", "diel"],
)

df_mp = pd.DataFrame(mp_docs)

df_diel = pd.json_normalize(df_mp.diel)
df_mp[df_diel.add_suffix("_mp").columns.str.replace("poly_", "diel_")] = df_diel

df_mp = df_mp.set_index(Key.mat_id, drop=False)

df_mp[Key.diel_elec_wren] = df_mp[Key.diel_total_mp] - df_mp.diel_electronic_mp


# %%
diel_cols = [Key.diel_elec_pbe, Key.diel_total_pbe, Key.diel_ionic_pbe]
df_mp[diel_cols] = df_vasp_mp_wbm[diel_cols]


# %% IDs recomputed with tighter MP convergence EDIFF = 1e-7 eV, ENCUT = 700 eV
# mp-1113016, mp-1209295, mp-1214502, mp-1214569, mp-1218560, mp-12385, mp-1539667

panels = {}
mp_id_labels = [{"text": mp_id, "auto_placement": True} for mp_id in df_mp[Key.mat_id]]
for title, mp_col, our_col, symbol in (
    ("Electronic", "diel_electronic_mp", Key.diel_elec_pbe, "ε<sub>∞</sub>"),
    ("Total", Key.diel_total_mp, Key.diel_total_pbe, "ε<sub>total</sub>"),
):
    panels[f"{title} dielectric constant"] = mv.scatter_plot(
        [points(df_mp, mp_col, our_col, point_label=mp_id_labels)],
        x_axis={"label": f"MP {symbol}"},
        y_axis={"label": f"our {symbol}"},
        parity={"fit_line": False, "metrics": []},
    )
display(mv.widget_grid(panels))
