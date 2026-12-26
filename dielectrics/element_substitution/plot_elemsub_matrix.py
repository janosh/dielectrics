# %%
import os

import matterviz as mv
import pandas as pd
from matterviz.formula import ELEMENTS
from matterviz.widgets.heatmap_matrix import HeatmapMatrixWidget
from numpy.typing import ArrayLike

from dielectrics import DATA_DIR
from dielectrics.element_substitution import load_icsd_trans_mat


module_dir = os.path.dirname(__file__)


# %%
substitution_matrix = load_icsd_trans_mat()

n_elements = 36


def plot_matrix(matrix: ArrayLike, title: str) -> HeatmapMatrixWidget:
    """Heatmap of the first n_elements rows and columns of a substitution matrix."""
    elements = ELEMENTS[:n_elements]
    df_matrix = pd.DataFrame(matrix).iloc[:n_elements, :n_elements]
    df_matrix.index = df_matrix.columns = elements
    return mv.heatmap_matrix(
        # a log scale can't show pairs that never substitute each other
        df_matrix.where(df_matrix > 0),
        color_scale={"scheme": "interpolateSpectral", "type": "log"},
        color_bar={"title": title},
        show_values=False,
    )


# %%
fig = plot_matrix(substitution_matrix, "ICSD elemental substitution probability")
fig.show()
fig.to_img(f"{module_dir}/plots/icsd-elem-substitution-matrix.pdf")


# %% downloaded from https://tddft.org/bmg/data.php
# file URL: https://tddft.org/bmg/files/data/pettifor/raw_data/substitution.dat
wbm_elem_sub_matrix = f"{DATA_DIR}/element-substitution/wbm-elem-sub-matrix.dat"
df_wbm_trans_mat = pd.read_csv(wbm_elem_sub_matrix, header=None).drop(0).drop(0, axis=1)


# %%
plot_matrix(df_wbm_trans_mat, "WBM dataset substitution matrix").show()
# from "The optimal one dimensional periodic table"
# https://doi.org/10.1088/1367-2630/18/9/093011
