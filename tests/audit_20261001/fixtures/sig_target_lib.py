"""A stand-in library with a keyword-only signature, for the scanner's positive control."""


def pair_material_report(table, *, minimum_base_families, minimum_pairs, tau=None):
    return {'table': table, 'n': minimum_base_families + minimum_pairs, 'tau': tau}
