# %%
import matterviz as mv
import pandas as pd
from IPython.display import display
from matbench_discovery.data import DataFiles
from matbench_discovery.data import df_wbm as df_summary
from mp_api.client import MPRester

from dielectrics import DATA_DIR, Key, data_file
from dielectrics.plots import axis_labels, density, hist_grid, points


# %%
df_elec = pd.read_csv(
    data_file(
        "wren/screen/wren-screen-mp+wbm-diel-elec-ensemble-robust-trained-on-all-mp.csv.gz"
    )
).set_index(Key.mat_id)
df_ionic = pd.read_csv(
    data_file(
        "wren/screen/wren-screen-mp+wbm-diel-ionic-ensemble-robust-trained-on-all-mp.csv.gz"
    )
).set_index(Key.mat_id)


# %%
df_wren = df_ionic[[Key.formula, Key.wyckoff, Key.bandgap_pbe]].copy()

df_wren[Key.diel_elec_wren] = df_elec.filter(like="_pred_n").mean(axis=1)
df_wren[Key.diel_ionic_wren] = df_ionic.filter(like="_pred_n").mean(axis=1)
df_wren[Key.diel_total_wren] = (
    df_wren[Key.diel_elec_wren] + df_wren[Key.diel_ionic_wren]
)

df_wren[Key.fom_wren] = df_wren[Key.diel_total_wren] * df_wren[Key.bandgap_pbe]

df_wren["fom_wren_rank"] = df_wren[Key.fom_wren].rank(ascending=False).astype(int)

df_wren["fom_wren_rank_size"] = len(df_wren)


# %%
print(f"{len(df_wren)=:,}")
display(hist_grid(df_wren, bins=50, log=True))


# %%
n_from_mp, n_from_wbm = (sum(df_wren.index.str.startswith(s)) for s in ("mp-", "wbm-"))

assert n_from_mp + n_from_wbm == len(df_wren)

print(f"{n_from_mp=:,}\t{n_from_wbm=:,}\ttotal = {len(df_wren):,} non-metals")

df_top_1k = df_wren.nlargest(1000, Key.fom_wren)
df_top_1k.describe().round(2)

#       bandgap_pbe   diel_elec_wren    diel_ionic_wren     diel_total_wren     fom_wren
# mean      2.96            24.11           100.85          124.96              266.17
# std       1.53            107.21          124.62          175.82              227.96
# min       0.09            1.20            1.83            11.89               145.89
# 50%       2.90            5.06            66.69           75.71               197.72
# max       17.90           1350.34         1734.77         2621.68             3628.10


# %%
df_mp_diel = pd.read_json(f"{DATA_DIR}/mp-exploration/mp-diel-train.json.bz2")

# discard negative and unrealistically large dielectric constants
df_mp_diel = df_mp_diel.query("0 < diel_total_mp < 2000").round(3)


# %%
top_1k_style = {"symbol_type": "Circle", "fill": "red", "radius": 3}
series = [
    density(df_mp_diel[Key.diel_total_mp], df_mp_diel[Key.bandgap_mp], label="MP"),
    points(
        df_top_1k,
        Key.diel_total_wren,
        Key.bandgap_pbe,
        label="Top 1k Wren",
        point_style=top_1k_style,
    ),
]
mv.scatter_plot(
    series,
    x_axis={"label": "ε<sub>total</sub>", "range": [0, 1500]},
    y_axis={"label": axis_labels[Key.bandgap_pbe]},
    color_bar={"title": "Density"},
    title=f"{len(df_mp_diel):,} MP materials with computed dielectric properties",
).show()


# %%
with MPRester() as mpr:
    mp_docs = mpr.materials.summary.search(
        material_ids=list(df_top_1k.index),
        fields=[
            "material_id",
            "structure",
            "energy_per_atom",
            "nsites",
            "formation_energy_per_atom",
            "energy_above_hull",
        ],
    )

df_mp = pd.DataFrame(
    [
        {
            Key.mat_id: str(doc.material_id),
            Key.structure: doc.structure,
            "energy": doc.energy_per_atom * doc.nsites,  # total DFT energy of the cell
            "e_form": doc.formation_energy_per_atom,
            "e_hull": doc.energy_above_hull,
        }
        for doc in mp_docs
    ]
).set_index(Key.mat_id)


# %%
df_wbm = pd.read_json(DataFiles.wbm_computed_structure_entries.path)
df_wbm = df_wbm.set_index(Key.mat_id)
df_wbm[list(df_summary)] = df_summary
df_wbm = df_wbm.query(f"{Key.bandgap_pbe} > 0")  # discard metals

df_top_1k[Key.structure] = df_wbm.computed_structure_entry.map(
    lambda cse: cse.structure
).append(df_mp[Key.structure])
cols = ["energy", "e_form", "e_hull"]
df_top_1k[cols] = pd.concat([df_wbm, df_mp])[cols]

nans_per_col = df_top_1k.isna().sum()
assert not any(nans_per_col), f"some columns have missing data:\n{nans_per_col}"


# %%
df_top_1k.to_json(
    f"{DATA_DIR}/wren/screen/top-diel-wren-ens-robust-for-vasp-val.json.gz",
    default_handler=lambda x: x.as_dict(),
)

# df_top_1k = pd.read_json(
#     f"{DATA_DIR}/wren/screen/top-diel-wren-ens-robust-for-vasp-val.json.gz"
# )


# %% ------------------------------------------------------
# Wren predictions from non-robust ionic and electronic ensembles with std adjusted FoM
# FoM = (diel_total_wren - diel_total_wren_std) * bandgap_pbe
df_elec = pd.read_csv(
    data_file(
        "wren/screen/wren-mp+wbm-for-screen-diel-elec-ensemble-trained-on-all-mp.csv.gz"
    )
).set_index(Key.mat_id)
df_ionic = pd.read_csv(
    data_file(
        "wren/screen/wren-mp+wbm-for-screen-diel-ionic-ensemble-trained-on-all-mp.csv.gz"
    )
).set_index(Key.mat_id)

df_mp_wbm_screen = pd.read_json(f"{DATA_DIR}/wbm/mp+wbm-for-screen.json.gz").set_index(
    Key.mat_id
)


# %%
df_wren = df_ionic[[Key.formula, Key.wyckoff]].copy()

df_wren[Key.diel_elec_wren] = df_elec.filter(like="_pred_n").mean(axis=1)
df_wren["diel_elec_wren_std"] = df_elec.filter(like="_pred_n").std(axis=1)

df_wren[Key.diel_ionic_wren] = df_ionic.filter(like="_pred_n").mean(axis=1)
df_wren["diel_ionic_wren_std"] = df_ionic.filter(like="_pred_n").std(axis=1)

df_wren[Key.diel_total_wren] = (
    df_wren[Key.diel_elec_wren] + df_wren[Key.diel_ionic_wren]
)
df_wren["diel_total_wren_std"] = (
    df_wren.diel_elec_wren_std**2 + df_wren.diel_ionic_wren_std**2
) ** 0.5


df_wren[list(df_mp_wbm_screen)] = df_mp_wbm_screen
df_wren = df_wren.rename(columns={Key.bandgap: Key.bandgap_pbe})

df_wren[Key.fom_wren] = df_wren[Key.diel_total_wren] * df_wren[Key.bandgap_pbe]
df_wren[Key.fom_wren_std_adj] = (
    df_wren[Key.diel_total_wren] - df_wren.diel_total_wren_std
) * df_wren[Key.bandgap_pbe]

df_wren["fom_wren_rank"] = df_wren[Key.fom_wren].rank(ascending=False).astype(int)
df_wren["fom_wren_std_adj_rank"] = (
    df_wren[Key.fom_wren_std_adj].rank(ascending=False).astype(int)
)

df_wren["fom_wren_rank_size"] = len(df_wren)


# %%
print(f"{len(df_wren):,} samples")
display(hist_grid(df_wren.filter(like="diel"), bins=50, log=True))


# %%
cbar_title = "Elemental distribution of top 1k Wren-predicted FoMs"
elem_counts = mv.count_elements(df_wren.nlargest(1000, Key.fom_wren)[Key.formula])
mv.periodic_table(elem_counts, color_bar={"title": cbar_title}).show()

cbar_title = "Elemental distribution of random 1k samples"
elem_counts = mv.count_elements(df_wren.sample(1000)[Key.formula])
mv.periodic_table(elem_counts, color_bar={"title": cbar_title}).show()


# %%
df_wren[Key.structure].update(
    df_wren.pop("computed_structure_entry").dropna().map(lambda x: x.structure)
)

df_wren.isna().sum()


# %%
df_top_1k = df_wren.nlargest(1000, Key.fom_wren_std_adj)
df_top_1k.describe().round(2)


# %%
df_top_1k.to_json(
    f"{DATA_DIR}/wren/screen/top-diel-wren-ens-std-adj-for-vasp-val.json.gz",
    default_handler=lambda x: x.as_dict(),
)

# df_top_1k = pd.read_json(
#     f"{DATA_DIR}/wren/screen/top-diel-wren-ens-std-adj-for-vasp-val.json.gz"
# )
