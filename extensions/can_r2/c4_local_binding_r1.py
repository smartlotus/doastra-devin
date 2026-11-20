"""Reuse actual public T0 validation with the new C3 private access slot."""
from extensions.can_r2.construction_binding import load_binding as original_binding


def load_binding(root,report):
    storage,auxiliary=original_binding(root,report)
    storage['token_private_path']='/content/.doastra_private/can_c4_local_prerequisite_entry_r1/access_only.json'
    return storage,auxiliary
