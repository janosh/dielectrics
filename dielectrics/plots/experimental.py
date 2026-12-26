# %%
import os

import matterviz as mv
import numpy as np
import pandas as pd
from pymatgen.core import Structure
from pymatgen.transformations.advanced_transformations import (
    OrderDisorderedStructureTransformation,
    SQSTransformation,
)
from pymatgen.util.string import htmlify

from dielectrics import DATA_DIR, PAPER_FIGS, Key
from dielectrics.plots import arrows, axis_labels, subscript


os.makedirs(PAPER_FIGS, exist_ok=True)
os.makedirs(f"{PAPER_FIGS}/experimental/", exist_ok=True)

# ensure mcsqs and str2cif are in the path
os.environ["PATH"] += f":{(module_dir := os.path.dirname(__file__))}/atat_bin:"

materials = {
    "Bi2Zr2O7-Fm3m": "mp-756175",
    "CsTaTeO6-Fd3m": "mp-1225854:W->Te",
}
# color of each formula in all plots
formula_colors = {"Bi2Zr2O7": "blue", "CsTaTeO6": "red"}


# %% Impedance plot
bzo_impedance_csv = f"{DATA_DIR}/experiment/Bi2Zr2O7-impedance.csv"
df_impedance = pd.read_csv(bzo_impedance_csv).set_index(Key.freq)

series = [
    {"x": df_impedance.index, "y": df_impedance[col], "markers": "line", "label": col}
    for col in df_impedance
]
mv.scatter_plot(
    series,
    x_axis={"label": axis_labels[Key.freq]},
    y_axis={"label": "Impedance", "scale_type": "log"},
).show()


# %% Tauc Plot
df_tauc = pd.read_csv(
    f"{DATA_DIR}/experiment/both-tauc-bandgaps.csv", header=[0, 1], index_col=0
)
df_tauc = df_tauc.xs(Key.fr_min_e, axis=1, level=1)

y_max = 4.5
series, slope_lines = [], []
# slopes and intercepts received from Wesley Surta on 2023-12-01
for formula, slope, intercept in (
    ("Bi2Zr2O7", 2.96491, -6.72905),
    ("CsTaTeO6", 2.50844, -2.65018),
):
    e_gap = -intercept / slope
    label = f"{htmlify(formula)}: E<sub>gap</sub> = {e_gap:.2f} eV"
    line = {"x": df_tauc.index, "y": df_tauc[formula], "markers": "line"}
    line_style = {"color": formula_colors[formula]}
    series.append(line | {"label": label, "line_style": line_style})
    slope_lines.append(
        {
            "type": "segment",
            "p1": [e_gap, 0],
            "p2": [(y_max - intercept) / slope, y_max],
            "annotation": {
                "text": f"{e_gap:.2f} eV",
                "position": "start",
                "side": "right",
                "offset": {"y": -12},
            },
        }
    )

fig_tauc = mv.scatter_plot(
    series,
    x_axis={"label": "Energy (eV)"},
    y_axis={"label": "(F(R)·E)<sup>1/2</sup>", "range": [0, y_max]},
    ref_lines=slope_lines,
)
fig_tauc.show()
fig_tauc.to_img(
    f"{PAPER_FIGS}/experimental/exp-tauc-bandgaps.pdf", width=380, height=250
)


# %% Diffuse Reflectance Plot
df_refl = pd.read_csv(f"{DATA_DIR}/experiment/both-diffuse-reflectance.csv", header=[1])
wave_len_col = "Wavelength (nm)"
df_refl = df_refl.set_index(wave_len_col).drop(columns=f"{wave_len_col}.1")
df_refl.columns = list(formula_colors)

series = [
    {
        "x": df_refl.index,
        "y": df_refl[formula],
        "markers": "line",
        "label": htmlify(formula),
        "line_style": {"color": color},
    }
    for formula, color in formula_colors.items()
]
fig_refl = mv.scatter_plot(
    series, x_axis={"label": wave_len_col}, y_axis={"label": "Reflectance (%)"}
)
fig_refl.show()
fig_refl.to_img(
    f"{PAPER_FIGS}/experimental/exp-diffuse-reflectance.pdf", width=380, height=250
)


# %% DE-data Plot
# similar data as in https://doi.org/10.1021/acs.inorgchem.8b02258 fig. 5d and 6e except
# only at room temperature since the material is unstable at higher temperatures
# Also, the permittivity e' values in fig 6e dont make any sense for that publications
for formula, color in formula_colors.items():
    csv_path = f"{DATA_DIR}/experiment/{formula}-diel-vs-freq.csv"
    df_diel = pd.read_csv(csv_path).set_index(Key.freq)

    df_permittivity = df_diel.filter(like="Permittivity")
    permittivity = [
        {
            "x": df_diel.index,
            "y": df_permittivity[col],
            "markers": "line",
            "label": col,
            "line_style": {"color": line_color, "width": 2},
        }
        for col, line_color in zip(
            df_permittivity, (color, f"dark{color}"), strict=True
        )
    ]
    # add loss tangent column on secondary y-axis
    loss_col = "Dielectric Loss tan(δ)"
    loss_style = {"color": "darkorange", "width": 2, "dash": "2 3"}
    loss = {"x": df_diel.index, "y": df_diel[loss_col], "markers": "line"}
    loss |= {"y_axis": "y2", "label": loss_col, "line_style": loss_style}
    loss_max = 1.05 * df_diel[loss_col].max()

    fig_diel = mv.scatter_plot(
        [*permittivity, loss],
        x_axis={"label": axis_labels[Key.freq], "scale_type": "log"},
        y_axis={"label": "Dielectric Constant ε<sub>rel</sub>"},
        y2_axis={"label": loss_col, "color": "darkorange", "range": [0, loss_max]},
        title=subscript(formula),
    )
    fig_diel.show()
    img_name = f"exp-{formula}-diel-real-imag-loss-vs-freq"
    fig_diel.to_img(f"{PAPER_FIGS}/experimental/{img_name}.pdf", width=380, height=220)

    # save inset for CsTaTeO6 plot at 1MHz
    if formula == "CsTaTeO6":
        y_max = 1.4 * df_permittivity.loc[1e6].max()
        x_ticks = {0.8e6: "800k", 1e6: "1M", 1.2e6: "1.2M"}
        x_range = [10**5.88, 10**6.1]
        inset = mv.scatter_plot(
            permittivity,
            x_axis={"scale_type": "log", "range": x_range, "ticks": x_ticks},
            y_axis={"range": [0, y_max]},
            show_legend=False,
        )
        inset.show()
        inset.to_img(f"{PAPER_FIGS}/experimental/{img_name}-inset.png")


# %% Rietveld XRD fits for Zr2Bi2O7 Fm3m (227) and CsTaTeO6 Fd3m
for material in materials:
    x_col = "Q (Å⁻¹)"
    header_cols = [x_col, "Observed", "Fit", "Difference"]

    df_rietveld = pd.read_csv(
        f"{DATA_DIR}/experiment/{material}-rietveld-plot.txt",
        sep=r"\s+",
        header=None,
        names=header_cols,
    )
    rietveld_ticks = pd.read_csv(
        f"{DATA_DIR}/experiment/{material}-rietveld-ticks.txt",
        sep=r"\s+",
        header=None,
        names=header_cols,
    )

    line_colors = {"Observed": "blue", "Fit": "red", "Difference": "teal"}
    series = [
        {
            "x": df_rietveld[x_col],
            "y": df_rietveld[col],
            "markers": "line",
            "label": col,
            "line_style": {"color": color, "width": 1},
        }
        for col, color in line_colors.items()
    ]
    # hkl reflections of the main phase and, for CsTaTeO6, the Ta2O5 impurity
    reflections = [(htmlify(material), rietveld_ticks, -400, "black")]
    if material == "CsTaTeO6-Fd3m":
        df_ta2o5 = pd.read_csv(
            f"{DATA_DIR}/experiment/CsTaTeO6-Ta2O5-xrd-ticks.txt",
            sep=r"\s+",
            header=None,
            names=header_cols,
        )
        reflections.append((htmlify("Ta2O5"), df_ta2o5, -800, "orange"))
        peak = {"p1": [1.4, 1600], "p2": [1.6, 500], "style": {"color": "orange"}}
        peak_label = {"text": subscript("Ta2O5"), "color": "orange"}
    else:
        # label missing (111) peak
        # TODO get precise location for would-be (111) peak if Bi2Zr2O7 were pyrochlore
        peak = {"p1": [1.2, 2000], "p2": [1.2, 800]}
        peak_label = {"text": "no (111) peak"}
    peak_label |= {"position": "start", "side": "right"}

    tick_height = 250
    for label, df_ticks, y_pos, color in reflections:
        ticks = arrows(
            (df_ticks[x_col], np.full(len(df_ticks), y_pos - tick_height / 2)),
            (df_ticks[x_col], np.full(len(df_ticks), y_pos + tick_height / 2)),
            label=label,
            line_style={"color": color, "width": 1.5},
        )
        series.append(ticks)

    fig_xrd = mv.scatter_plot(
        series,
        x_axis={"label": x_col},
        y_axis={"label": "Intensity (a.u.)", "ticks": []},
        ref_lines=[{"type": "segment", "annotation": peak_label, **peak}],
    )
    fig_xrd.show()
    fig_xrd.to_img(
        f"{PAPER_FIGS}/experimental/exp-rietveld-{material}.pdf", width=360, height=240
    )


# %% compare experimental and DFT XRD for Bi2Zr2O7
exp_zbo = Structure.from_file(f"{DATA_DIR}/experiment/Bi2Zr2O7-Fm3m.cif")
pbe_zbo = Structure.from_file(f"{DATA_DIR}/experiment/mp-756175-Zr2Bi2O7-dft-pbe.cif")

zbo_structs = {
    f"Exp {exp_zbo.formula} ({exp_zbo.get_space_group_info()[1]})": exp_zbo,
    f"PBE {pbe_zbo.formula} ({pbe_zbo.get_space_group_info()[1]})": pbe_zbo,
}
widget = mv.xrd(structures=zbo_structs)
widget.show()
widget.to_img(f"{PAPER_FIGS}/experimental/xrd-Bi2Zr2O7-exp-vs-dft.pdf")


# %% compare experimental and DFT XRD for CsTaTeO6
exp_cto = Structure.from_file(f"{DATA_DIR}/experiment/CsTaTeO6-Fd3m.cif")
pbe_cto = Structure.from_file(
    f"{DATA_DIR}/experiment/mp-1225854-W->Te-CsTaTeO6-dft-pbe.cif"
)

cto_structs = {
    f"Exp {exp_cto.formula} ({exp_cto.get_space_group_info()[1]})": exp_cto,
    f"PBE {pbe_cto.formula} ({pbe_cto.get_space_group_info()[1]})": pbe_cto,
}
widget = mv.xrd(structures=cto_structs)
widget.show()
widget.to_img(f"{PAPER_FIGS}/experimental/xrd-CsTaTeO6-exp-vs-dft.pdf")


# %%
for material in materials:
    exp_struct = Structure.from_file(f"{DATA_DIR}/experiment/{material}.cif")
    print(f"--- {material} ---\n\n{exp_struct.get_space_group_info()=}")
    sqs_struct: Structure = SQSTransformation(scaling=[1, 1, 2]).apply_transformation(
        exp_struct
    )
    sqs_struct.to(f"{DATA_DIR}/experiment/{material}-sqs.cif")
    print(f"{sqs_struct.get_space_group_info()=}")

    # CsTaTeO6-Fd3m ran for one hour with sqs_method='mcsqs' on an M3 MacBook Pro
    # without finishing. tried scaling 2, 4, 6 and (2, 1, 1), (1, 2, 1), (1, 1, 2)
    # only the Ta/Te (0, 0, 0) in CsTaTeO6 is disordered so unclear why it takes so long
    n_sqs_sites = {"Bi2Zr2O7-Fm3m": 48, "CsTaTeO6-Fd3m": None}
    if len(sqs_struct) != n_sqs_sites[material]:
        raise ValueError(
            f"Unexpected number of sites in SQS structure "
            f"{len(sqs_struct)=} != {material=}"
        )
    exp_struct.add_oxidation_state_by_guess()
    ordered_struct = OrderDisorderedStructureTransformation().apply_transformation(
        exp_struct
    )
    assert isinstance(ordered_struct, Structure)
    ordered_struct.get_space_group_info()
