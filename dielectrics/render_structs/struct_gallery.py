"""Gallery of the structures selected for synthesis next to the MP structures they were
derived from by elemental substitution.
"""

# %%
import matterviz as mv
from IPython.display import display
from mp_api.client import MPRester

from dielectrics import Key, SelectionStatus
from dielectrics.db.fetch_data import df_diel_from_task_coll


__author__ = "Janosh Riebesell"
__date__ = "2023-10-22"


# %%
df_synth = df_diel_from_task_coll(
    {str(Key.selection_status): SelectionStatus.selected_for_synthesis}
)


# %%
structures = {}
for mat_id, struct in df_synth[Key.structure].items():
    # composition.charge_balanced is experimental, returns None if can't determine
    # charge balance
    assert struct.composition.charge_balanced in {None, True}
    structures[f"{mat_id} ({struct.formula})"] = struct

    if "->" in mat_id and mat_id.startswith("mp-"):
        mp_id = mat_id.split(":")[0]
        parent = MPRester().get_structure_by_material_id(mp_id)
        structures[f"{mp_id} (parent structure)"] = parent

gallery = {
    title: mv.structure(struct, cell_type="primitive", show_image_atoms=False)
    for title, struct in structures.items()
}
display(mv.widget_grid(gallery, n_cols=2))
