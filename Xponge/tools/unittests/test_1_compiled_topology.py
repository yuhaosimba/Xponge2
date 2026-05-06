"""
    Regression tests for optional compiled topology arrays.
"""

__all__ = ["test_compiled_topology_arrays_for_tip3p",
           "test_compiled_save_matches_standard_tip3p",
           "test_compiled_save_matches_standard_peptide",
           "test_compiled_save_falls_back_without_backend"]


def _read_core_outputs(dirname, prefix):
    import os

    outputs = {}
    for key in ("bond", "angle", "dihedral", "nb14", "exclude"):
        path = os.path.join(dirname, f"{prefix}_{key}.txt")
        if os.path.exists(path):
            with open(path) as handle:
                outputs[key] = handle.read()
    return outputs


def test_compiled_topology_arrays_for_tip3p():
    """CompiledTopology should expose writer-ready numpy arrays."""
    import Xponge
    import Xponge.forcefield.amber.tip3p
    from Xponge.compiled_topology import compile_bonded_topology

    mol = Xponge.Molecule("compiled_wat")
    mol.Add_Residue(Xponge.ResidueType.get_type("WAT"))

    compiled = compile_bonded_topology(mol)

    assert compiled.atom_count == 3
    assert compiled.bond_atoms.shape[1] == 2
    assert compiled.angle_atoms.shape[1] == 3
    assert compiled.exclude_offsets.shape == (4,)
    assert compiled.exclude_indices.ndim == 1


def test_compiled_save_matches_standard_tip3p():
    """Compiled writer should match standard core writer outputs byte-for-byte."""
    import tempfile
    import Xponge
    import Xponge.forcefield.amber.tip3p

    with tempfile.TemporaryDirectory() as old_dir, tempfile.TemporaryDirectory() as compiled_dir:
        mol = Xponge.Molecule("compiled_wat_save")
        mol.Add_Residue(Xponge.ResidueType.get_type("WAT"))

        Xponge.save_sponge_input(mol, "wat", old_dir)
        Xponge.save_sponge_input(mol, "wat", compiled_dir, use_compiled=True)

        assert _read_core_outputs(old_dir, "wat") == _read_core_outputs(compiled_dir, "wat")


def test_compiled_save_matches_standard_peptide():
    """Compiled writer should match standard output for peptide mainchain links."""
    import tempfile
    import Xponge
    import Xponge.forcefield.amber.ff14sb

    with tempfile.TemporaryDirectory() as old_dir, tempfile.TemporaryDirectory() as compiled_dir:
        mol = Xponge.get_peptide_from_sequence("AAAAAA")

        Xponge.save_sponge_input(mol, "pep", old_dir)
        Xponge.save_sponge_input(mol, "pep", compiled_dir, use_compiled=True)

        assert _read_core_outputs(old_dir, "pep") == _read_core_outputs(compiled_dir, "pep")


def test_compiled_save_falls_back_without_backend():
    """use_compiled=True should work when the optional C++ backend is unavailable."""
    import tempfile
    import Xponge
    import Xponge.forcefield.amber.tip3p
    import Xponge.compiled_topology as compiled_topology

    old_backend = compiled_topology._BACKEND
    compiled_topology._BACKEND = None
    try:
        with tempfile.TemporaryDirectory() as old_dir, tempfile.TemporaryDirectory() as compiled_dir:
            mol = Xponge.Molecule("compiled_backend_fallback")
            mol.Add_Residue(Xponge.ResidueType.get_type("WAT"))

            Xponge.save_sponge_input(mol, "wat", old_dir)
            Xponge.save_sponge_input(mol, "wat", compiled_dir, use_compiled=True)

            assert _read_core_outputs(old_dir, "wat") == _read_core_outputs(compiled_dir, "wat")
    finally:
        compiled_topology._BACKEND = old_backend
