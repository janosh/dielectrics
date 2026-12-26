# %%
import matterviz as mv
import pandas as pd
from pymatgen.util.string import htmlify

from dielectrics import DATA_DIR, PAPER_FIGS, Key, SelectionStatus, today
from dielectrics.db.fetch_data import df_diel_from_task_coll
from dielectrics.plots import axis_labels, points


__author__ = "Janosh Riebesell"
__date__ = "2022-03-02"


# %% qz3 for author last name initials (https://rdcu.be/cCMga)
# unprocessed JSON from https://doi.org/10.6084/m9.figshare.10482707.v2
df_qz3 = pd.read_csv(f"{DATA_DIR}/others/qz3/qz3-diel.csv.bz2")
df_qz3[Key.fom_pbe] = df_qz3[Key.bandgap_pbe] * df_qz3[Key.diel_total_pbe]


# %%
# Petousis 2017: https://nature.com/articles/sdata2016134
df_petousis = pd.read_csv(f"{DATA_DIR}/others/petousis/exp-petousis.csv").set_index(
    Key.mat_id, drop=False
)

df_petousis[Key.fom_pbe] = (
    df_petousis[Key.bandgap_mp] * df_petousis["diel_total_petousis"]
)


# %%
df_us = df_diel_from_task_coll({})
assert len(df_us) == 2552, f"Expected 2552 materials, got {len(df_us)}"

# filter out rows with diel_elec > 100 since those seem untrustworthy
# in particular wbm-4-26188 with eps_elec = 515 and mp-865145 with eps_elec = 809
# (see table-fom-pbe-gt-350.pdf)
df_us = df_us.query(f"{Key.diel_elec_pbe} < 100")
assert len(df_us) == 2542, f"Expected 2542 materials, got {len(df_us)}"

assert all(df_us[Key.diel_total_pbe] > 0), "negative dielectric, this shouldn't happen"


# %%
fom_levels = (30, 60, 120, 240)
for level in fom_levels:
    n_hits = sum(df_us[Key.fom_pbe] > level)
    print(f"our materials with FoM > {level}: {n_hits:,} ({n_hits / len(df_us):.1%})")


# %%
fom_tresh = max(fom_levels)
fom_count_us = sum(df_us[Key.fom_pbe] > fom_tresh)
print(f"on {today}:\nhit rate of materials with FoM > {fom_tresh}:")
non_metal_tresh = 0.1

for name, df in [
    ("Petousis et al.", df_petousis),
    ("Qu et al.", df_qz3),
    ("us", df_us),
    # 0.1 eV is the same threshold applied in Petousis 2016
    # (https://nature.com/articles/sdata2016134, fig. 2) and QZ3 2020
    # https://rdcu.be/cCMga for materials to be included in their results
    (
        f"us for band gap > {non_metal_tresh} eV",
        df_us.query(f"bandgap_us > {non_metal_tresh}"),
    ),
]:
    high_fom_count = sum(df[Key.fom_pbe] > fom_tresh)
    hit_rate = high_fom_count / len(df)
    print(f" - {name}: {high_fom_count:,} / {len(df):,} = {hit_rate:.1%}")

# on 2022-06-01:
# hit rate of materials with FoM > 240:
# - Petousis et al.: 7 / 139 = 5.0%
# - Qu et al.: 15 / 441 = 3.4%
# - us: 146 / 2,532 = 5.8%
# - us for  band gap > 0.1 eV: 146 / 1,911 = 7.5%


# %%
series = [
    points(df, x_col, y_col, label=label, point_style=style | {"fill_opacity": 0.7})
    for df, x_col, y_col, label, style in (
        (
            df_us,
            Key.diel_total_pbe,
            Key.bandgap_us,
            f"{len(df_us):,} this work",
            {"fill": "#1f77b4", "symbol_type": "Circle"},
        ),
        (
            df_qz3,
            Key.diel_total_pbe,
            Key.bandgap_pbe,
            f"{len(df_qz3):,} Qu et al. 2020",
            {"fill": "#ff7f0e", "symbol_type": "Diamond"},
        ),
        (
            df_petousis,
            "diel_total_petousis",
            Key.bandgap_mp,
            f"{len(df_petousis):,} Petousis et al. 2017",
            {"fill": "#2ca02c", "symbol_type": "Square"},
        ),
    )
]

# highlight experimentally synthesized materials
df_synth = df_us.query(
    f"{Key.selection_status} == '{SelectionStatus.selected_for_synthesis}'"
)
for formula, symbol in zip(df_synth[Key.formula], ("Cross", "Times"), strict=True):
    synth_style = {"fill": "#d62728", "stroke": "#d62728", "stroke_width": 3}
    synth_style |= {"symbol_type": symbol, "radius": 7}
    df_formula = df_synth[df_synth[Key.formula] == formula]
    synth_series = points(
        df_formula,
        Key.diel_total_pbe,
        Key.bandgap_us,
        label=htmlify(formula),
        point_style=synth_style,
    )
    series.append(synth_series)

x_max, y_max = 1000, 14
# lines of constant figure of merit are straight on log axes
isolines = [
    {
        "type": "segment",
        "p1": [level / y_max, y_max],
        "p2": [x_max, level / x_max],
        "style": {"color": "gray", "dash": "6 4", "width": 1.5},
        "annotation": {"text": f"Φ = {level}", "position": "end", "side": "left"},
    }
    for level in fom_levels
]
fig = mv.scatter_plot(
    series,
    x_axis={"label": axis_labels[Key.diel_total_pbe], "scale_type": "log"},
    y_axis={"label": axis_labels[Key.bandgap_pbe], "scale_type": "log"},
    x_range=[1, x_max],
    y_range=[0.008, y_max],
    ref_lines=isolines,
    marginals="rug",
)
fig.show()
img_path = f"{PAPER_FIGS}/pareto-us-vs-petousis-vs-qu-plotly.pdf"
fig.to_img(img_path, width=550, height=350)
