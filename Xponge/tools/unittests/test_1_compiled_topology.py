"""
    Regression tests for optional compiled topology arrays.
"""

__all__ = ["test_compiled_topology_arrays_for_tip3p",
           "test_compiled_save_matches_standard_tip3p",
           "test_compiled_save_matches_standard_peptide",
           "test_compiled_save_matches_standard_disulfide_fallback",
           "test_compiled_save_falls_back_without_backend",
           "test_compiled_save_skips_molecule_residue_build_for_tip3p",
           "test_compiled_fast_exclude_uses_integer_topology",
           "test_compiled_mainchain_link_templates_reduce_uncached_search"]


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


def test_compiled_save_matches_standard_disulfide_fallback():
    """Unsupported non-mainchain links should be merged through fallback forces."""
    import tempfile
    import Xponge
    import Xponge.forcefield.amber.ff14sb

    with tempfile.TemporaryDirectory() as old_dir, tempfile.TemporaryDirectory() as compiled_dir:
        cyx = Xponge.ResidueType.get_type("CYX")
        mol = Xponge.Molecule("compiled_cyx2")
        mol.Add_Residue(cyx)
        mol.Add_Residue(cyx)
        mol.Add_Residue_Link(mol.residues[0].SG, mol.residues[1].SG)

        Xponge.save_sponge_input(mol, "cyx", old_dir)
        Xponge.save_sponge_input(mol, "cyx", compiled_dir, use_compiled=True)

        assert _read_core_outputs(old_dir, "cyx") == _read_core_outputs(compiled_dir, "cyx")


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


def test_compiled_save_skips_molecule_residue_build_for_tip3p():
    """use_compiled=True should not build molecule residue BondedForceEntity objects."""
    import tempfile
    import Xponge
    import Xponge.build as build
    import Xponge.forcefield.amber.tip3p

    old_build_residue = build._build_residue

    def fail_build_residue(*_args, **_kwargs):
        raise AssertionError("_build_residue should not be called by compiled fast path")

    build._build_residue = fail_build_residue
    try:
        with tempfile.TemporaryDirectory() as compiled_dir:
            mol = Xponge.Molecule("compiled_fast_wat")
            mol.Add_Residue(Xponge.ResidueType.get_type("WAT"))

            Xponge.save_sponge_input(mol, "wat", compiled_dir, use_compiled=True)
    finally:
        build._build_residue = old_build_residue


def test_compiled_fast_exclude_uses_integer_topology():
    """Fast compiled save should not call the old linked_atoms exclude scan."""
    import tempfile
    import Xponge
    import Xponge.compiled_topology as compiled_topology
    import Xponge.forcefield.amber.tip3p

    old_exclude_rows = compiled_topology._exclude_rows

    def fail_exclude_rows(*_args, **_kwargs):
        raise AssertionError("_exclude_rows should not be called by compiled fast path")

    compiled_topology._exclude_rows = fail_exclude_rows
    try:
        with tempfile.TemporaryDirectory() as compiled_dir:
            mol = Xponge.Molecule("compiled_direct_exclude_wat")
            mol.Add_Residue(Xponge.ResidueType.get_type("WAT"))

            Xponge.save_sponge_input(mol, "wat", compiled_dir, use_compiled=True)
    finally:
        compiled_topology._exclude_rows = old_exclude_rows


def test_compiled_mainchain_link_templates_reduce_uncached_search():
    """Repeated peptide mainchain links should use writer templates after first contexts."""
    import tempfile
    import Xponge
    import Xponge.build as build
    import Xponge.compiled_topology as compiled_topology
    import Xponge.forcefield.amber.ff14sb

    build._compiled_residue_link_build_templates.clear()
    mol = Xponge.get_peptide_from_sequence("AAAAAAAAAA")
    link_count = len(mol.residue_links)
    old_uncached = build._build_residue_link_uncached
    calls = {"count": 0}

    def counted_uncached(*args, **kwargs):
        calls["count"] += 1
        return old_uncached(*args, **kwargs)

    build._build_residue_link_uncached = counted_uncached
    try:
        with tempfile.TemporaryDirectory() as compiled_dir:
            Xponge.save_sponge_input(mol, "pep", compiled_dir, use_compiled=True)
    finally:
        build._build_residue_link_uncached = old_uncached

    assert 0 < calls["count"] < link_count
