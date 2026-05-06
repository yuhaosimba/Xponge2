"""
    This module includes regression tests for cached residue build templates.
"""

__all__ = ["test_residue_build_template_uses_local_indices",
           "test_residue_build_template_handles_reordered_residue_atoms",
           "test_mainchain_residue_link_templates_are_cached",
           "test_non_mainchain_residue_links_use_original_path"]


def test_residue_build_template_uses_local_indices():
    """ResidueType build templates should store reusable local atom indices."""
    import Xponge
    import Xponge.forcefield.amber.tip3p
    from Xponge import build

    wat = Xponge.ResidueType.get_type("WAT")
    Xponge.build_bonded_force(wat)

    template = build._get_residue_build_template(wat)

    assert template["signature"]
    assert set(template["atom_names"]) == {"O", "H1", "H2"}
    assert template["linked_atoms"]
    assert template["bonded_forces"]["bond"]
    assert all(isinstance(i, int) for i, _, _ in template["linked_atoms"])
    assert all(isinstance(j, int) for _, _, j in template["linked_atoms"])


def test_residue_build_template_handles_reordered_residue_atoms():
    """Cached templates should map by atom name when residue atom order differs."""
    import Xponge
    import Xponge.forcefield.amber.tip3p

    wat = Xponge.ResidueType.get_type("WAT")
    residue = Xponge.Residue(wat)
    for atom in reversed(wat.atoms):
        residue.Add_Atom(atom)

    mol = Xponge.Molecule("reordered_wat")
    mol.Add_Residue(residue)
    Xponge.build_bonded_force(mol)

    bond_pairs = sorted(tuple(sorted(atom.name for atom in bond.atoms))
                        for bond in mol.bonded_forces["bond"])

    assert bond_pairs == [("H1", "H2"), ("H1", "O"), ("H2", "O")]


def test_mainchain_residue_link_templates_are_cached():
    """Protein mainchain residue links should populate the private link cache."""
    import Xponge
    import Xponge.forcefield.amber.ff14sb
    from Xponge import build

    build._compiled_residue_link_build_templates.clear()

    mol = Xponge.get_peptide_from_sequence("AAAAAA")
    Xponge.build_bonded_force(mol)

    force_counts = {key: len(value) for key, value in mol.bonded_forces.items() if value}

    assert build._compiled_residue_link_build_templates
    assert force_counts == {
        "bond": 62,
        "angle": 111,
        "dihedral": 149,
        "improper": 11,
        "nb14": 149,
    }


def test_non_mainchain_residue_links_use_original_path():
    """Non-mainchain residue links should not populate the mainchain link cache."""
    import Xponge
    import Xponge.forcefield.amber.ff14sb
    from Xponge import build

    build._compiled_residue_link_build_templates.clear()

    cyx = Xponge.ResidueType.get_type("CYX")
    mol = Xponge.Molecule("linked_cyx")
    mol.Add_Residue(cyx)
    mol.Add_Residue(cyx)
    mol.Add_Residue_Link(mol.residues[0].SG, mol.residues[1].SG)

    Xponge.build_bonded_force(mol)

    assert build._compiled_residue_link_build_templates == {}
