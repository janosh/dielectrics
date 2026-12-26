"""Analyze DFPT calcs for dynamic instability based on negative dynamical matrix
eigenvalues corresponding to imaginary phonon modes.
"""

# %%
from collections.abc import Sequence

import matterviz as mv
import numpy as np
import pandas as pd
from scipy.constants import milli, tera, value

from dielectrics import PAPER_FIGS, Key
from dielectrics.db.fetch_data import df_diel_from_task_coll


__author__ = "Janosh Riebesell"
__date__ = "2024-04-04"

# following Qu et al. https://www.nature.com/articles/s41597-020-0418-6 allow
# imaginary frequencies up to 1 meV = 0.2417 THz before considering a material unstable
meV_to_THz = value("electron volt-hertz relationship") / tera * milli  # ruff: ignore[mixed-case-variable-in-global-scope]
imaginary_tol = -1 * meV_to_THz


def ph_freqs_from_dyn_mat_evs(dyn_mat_evs: Sequence[float]) -> np.ndarray:
    """Dynamical matrix eigenvalue to phonon frequency conversion.

    Copied from https://github.com/hackingmaterials/amset/blob/92b67a30/amset/tools/phonon_frequency.py#L48
    Thanks to Alex Ganose!
    """
    if dyn_mat_evs:
        phonon_frequencies = -1 * np.sqrt(np.abs(dyn_mat_evs)) * np.sign(dyn_mat_evs)
    else:
        phonon_frequencies = np.array([])
    return phonon_frequencies


# %%
# dyn_mat_keys = ["normalmode_eigenvals", "normalmode_eigenvecs", "force_constants"]
dyn_mat_keys = ["normalmode_eigenvals"]
df_phonon = df_diel_from_task_coll(
    query={},
    fields=[f"calcs_reversed.output.{key}" for key in dyn_mat_keys],
    drop_dup_ids=True,
)

assert len(df_phonon) == 2532, f"{len(df_phonon)=}"


# %% %
df_tmp = pd.DataFrame(lst[-1]["output"] for lst in df_phonon.calcs_reversed)
df_tmp.index = df_phonon.index
col_map = dict(
    normalmode_eigenvals=Key.dyn_mat_eigen_vals,
    normalmode_eigenvecs=Key.dyn_mat_eigen_vecs,
)
df_tmp = df_tmp.rename(columns=col_map)
df_phonon[list(df_tmp)] = df_tmp

df_phonon[Key.phonon_freqs] = df_phonon[Key.dyn_mat_eigen_vals].map(
    ph_freqs_from_dyn_mat_evs
)

df_phonon.isna().sum()


# %%
# mat_data = dynamical_mats["mp-756175"]
for mat_id in ("mp-756175", "mp-1225854:W->Te"):
    phonon_freqs = df_phonon.loc[mat_id, Key.phonon_freqs]

    y_min = min(phonon_freqs) - 2
    imag_region = {"lower": y_min, "upper": imaginary_tol, "fill": "red"}
    imag_line = {"type": "horizontal", "y": imaginary_tol, "style": {"color": "red"}}
    n_imag_freqs = np.sum(phonon_freqs < imaginary_tol)
    imag_pct = n_imag_freqs / len(phonon_freqs)

    fig = mv.scatter_plot(
        [{"x": range(len(phonon_freqs)), "y": phonon_freqs, "markers": "points"}],
        x_axis={"label": "Eigenvalue Index"},
        y_axis={"label": "Frequency (THz)", "range": [y_min, None]},
        fill_regions=[imag_region | {"fill_opacity": 0.1}]
        if y_min < imaginary_tol
        else [],
        ref_lines=[imag_line] if y_min < imaginary_tol else [],
        title=mat_id.replace("->", "→"),
        annotation=f"{n_imag_freqs} imaginary frequencies = {imag_pct:.0%}",
    )
    fig.show()
    fig.to_img(f"{PAPER_FIGS}/{mat_id}-phonon-freqs.svg", width=300, height=200)


# %%
df_phonon[Key.min_ph_freq] = df_phonon[Key.phonon_freqs].map(
    lambda ph_freqs: np.min(ph_freqs) if isinstance(ph_freqs, np.ndarray) else np.nan
)

n_stable = (df_phonon[Key.min_ph_freq] > imaginary_tol).sum()

stable_report = (
    f"{n_stable:,} Stable Materials out of {len(df_phonon):,} = "
    f"{n_stable / len(df_phonon):.1%}"
)
print(stable_report)


# %%
x_min = -10
unstable = df_phonon.query(f"{x_min} < {Key.min_ph_freq} < {imaginary_tol}")
stable = df_phonon.query(f"{Key.min_ph_freq} > {imaginary_tol}")

threshold = {
    "type": "vertical",
    "x": imaginary_tol,
    "style": {"color": "red", "width": 4, "dash": "8 5", "opacity": 0.5},
    "annotation": {
        "text": f"Imaginary Threshold={imaginary_tol:.2f} THz",
        "color": "red",
        "position": "end",
        "side": "left",
    },
}
# mark min phonon freqs of synthesized compounds
synthesized = []
for mat_id, label_y in (("mp-756175", 60), ("mp-1225854:W->Te", 120)):
    min_ph_freq = df_phonon.loc[mat_id, Key.min_ph_freq]
    synthesized.append(
        {
            "type": "vertical",
            "x": min_ph_freq,
            "style": {"width": 1},
            "annotation": {
                "text": f"{mat_id.replace('->', '→')}: {min_ph_freq:.2f} THz",
                "position": "end",
                "offset": {"y": label_y},
                "side": "left",
            },
        }
    )

fig = mv.histogram(
    {"unstable": unstable[Key.min_ph_freq], "stable": stable[Key.min_ph_freq]},
    bins=200,
    x_axis={
        "label": "Minimum Phonon Frequency ω<sub>min</sub> (THz)",
        "range": [x_min, 0.5],
    },
    y_axis={"label": "Number of Materials"},
    ref_lines=[threshold, *synthesized],
    title=stable_report,
    show_legend=False,
)
fig.show()
fig.to_img(f"{PAPER_FIGS}/min-phonon-freq-hist.svg", width=600, height=400)
