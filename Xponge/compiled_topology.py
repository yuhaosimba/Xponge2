"""
Compiled topology arrays for fast SPONGE writers.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np


try:
    from . import _compiled_topology_cpp as _BACKEND
except ImportError:  # pragma: no cover - depends on optional extension availability
    _BACKEND = None


CORE_WRITER_KEYS = {"bond", "angle", "dihedral", "nb14", "exclude"}


def has_compiled_backend():
    """
    Return whether the optional C++ compiled topology backend is available.
    """
    return _BACKEND is not None


def _empty_int(width):
    return np.empty((0, width), dtype=np.int32)


def _empty_float(width):
    return np.empty((0, width), dtype=np.float64)


def _int_array(rows, width):
    if rows:
        return np.asarray(rows, dtype=np.int32)
    return _empty_int(width)


def _float_array(rows, width):
    if rows:
        return np.asarray(rows, dtype=np.float64)
    return _empty_float(width)


def _int_vector(values):
    if values:
        return np.asarray(values, dtype=np.int32)
    return np.empty((0,), dtype=np.int32)


def _append_bond_array(atom_rows, param_rows, atoms, contents):
    if contents["k"] == 0:
        return
    if atoms[0] > atoms[-1]:
        atoms = list(reversed(atoms))
    atom_rows.append([atoms[0], atoms[1]])
    param_rows.append([contents["k"], contents["b"]])


def _append_angle_array(atom_rows, param_rows, atoms, contents):
    if contents["k"] == 0:
        return
    if atoms[0] > atoms[-1]:
        atoms = list(reversed(atoms))
    atom_rows.append([atoms[0], atoms[1], atoms[2]])
    param_rows.append([contents["k"], contents["b"]])


def _append_dihedral_array(atom_rows, periodicities, param_rows, atoms, contents):
    if atoms[0] > atoms[-1]:
        atoms = list(reversed(atoms))
    atom_row = [atoms[0], atoms[1], atoms[2], atoms[3]]
    if contents.get("multiple_numbers", None):
        for i in range(contents["multiple_numbers"]):
            if contents["ks"][i] == 0:
                continue
            atom_rows.append(atom_row)
            periodicities.append(contents["periodicitys"][i])
            param_rows.append([contents["ks"][i], contents["phi0s"][i]])
    elif contents["k"] != 0:
        atom_rows.append(atom_row)
        periodicities.append(contents["periodicity"])
        param_rows.append([contents["k"], contents["phi0"]])


def _append_nb14_array(atom_rows, param_rows, atoms, contents):
    if contents["kLJ"] == 0 or contents["kee"] == 0:
        return
    if atoms[0] > atoms[-1]:
        atoms = list(reversed(atoms))
    atom_rows.append([atoms[0], atoms[1]])
    param_rows.append([contents["kLJ"], contents["kee"]])


def _append_force_array(force_name, arrays, atoms, contents):
    if force_name == "bond":
        _append_bond_array(arrays["bond_atoms"], arrays["bond_params"], atoms, contents)
    elif force_name == "angle":
        _append_angle_array(arrays["angle_atoms"], arrays["angle_params"], atoms, contents)
    elif force_name in ("dihedral", "improper"):
        _append_dihedral_array(arrays["dihedral_atoms"], arrays["dihedral_periodicity"],
                               arrays["dihedral_params"], atoms, contents)
    elif force_name == "nb14":
        _append_nb14_array(arrays["nb14_atoms"], arrays["nb14_params"], atoms, contents)


def _new_array_lists():
    return {
        "bond_atoms": [],
        "bond_params": [],
        "angle_atoms": [],
        "angle_params": [],
        "dihedral_atoms": [],
        "dihedral_periodicity": [],
        "dihedral_params": [],
        "nb14_atoms": [],
        "nb14_params": [],
    }


@dataclass
class CompiledTopology:
    """
    Writer-ready integer topology and parameter arrays.
    """
    atom_count: int
    bond_atoms: np.ndarray
    bond_params: np.ndarray
    angle_atoms: np.ndarray
    angle_params: np.ndarray
    dihedral_atoms: np.ndarray
    dihedral_periodicity: np.ndarray
    dihedral_params: np.ndarray
    nb14_atoms: np.ndarray
    nb14_params: np.ndarray
    exclude_offsets: np.ndarray
    exclude_indices: np.ndarray
    backend_used: bool = False
    fallback_reason: Optional[str] = None

    def write_sponge_input(self, key):
        """
        Return a SPONGE input string for one core writer key.
        """
        if key == "bond":
            return self._write_bond()
        if key == "angle":
            return self._write_angle()
        if key == "dihedral":
            return self._write_dihedral()
        if key == "nb14":
            return self._write_nb14()
        if key == "exclude":
            return self._write_exclude()
        raise KeyError(key)

    def _write_bond(self):
        if _BACKEND is not None:
            towrite = _BACKEND.format_bond(self.bond_atoms, self.bond_params)
            return towrite or None
        bonds = ["%d %d %f %f" % (atoms[0], atoms[1], params[0], params[1])
                 for atoms, params in zip(self.bond_atoms, self.bond_params)]
        if not bonds:
            return None
        bonds.sort(key=lambda x: list(map(int, x.split()[:2])))
        return "%d\n%s" % (len(bonds), "\n".join(bonds))

    def _write_angle(self):
        if _BACKEND is not None:
            towrite = _BACKEND.format_angle(self.angle_atoms, self.angle_params)
            return towrite or None
        angles = ["%d %d %d %f %f" % (atoms[0], atoms[1], atoms[2], params[0], params[1])
                  for atoms, params in zip(self.angle_atoms, self.angle_params)]
        if not angles:
            return None
        angles.sort(key=lambda x: list(map(int, x.split()[:3])))
        return "%d\n%s" % (len(angles), "\n".join(angles))

    def _write_dihedral(self):
        if _BACKEND is not None:
            towrite = _BACKEND.format_dihedral(self.dihedral_atoms, self.dihedral_periodicity, self.dihedral_params)
            return towrite or None
        dihedrals = ["%d %d %d %d %d %f %f" % (atoms[0], atoms[1], atoms[2], atoms[3],
                                               periodicity, params[0], params[1])
                     for atoms, periodicity, params in zip(self.dihedral_atoms,
                                                           self.dihedral_periodicity,
                                                           self.dihedral_params)]
        if not dihedrals:
            return None
        dihedrals.sort(key=lambda x: list(map(float, x.split())))
        return "%d\n%s" % (len(dihedrals), "\n".join(dihedrals))

    def _write_nb14(self):
        if _BACKEND is not None:
            towrite = _BACKEND.format_nb14(self.nb14_atoms, self.nb14_params)
            return towrite or None
        nb14s = ["%d %d %f %f" % (atoms[0], atoms[1], params[0], params[1])
                 for atoms, params in zip(self.nb14_atoms, self.nb14_params)]
        if not nb14s:
            return None
        nb14s.sort(key=lambda x: list(map(int, x.split()[:2])))
        return "%d\n%s" % (len(nb14s), "\n".join(nb14s))

    def _write_exclude(self):
        if _BACKEND is not None:
            return _BACKEND.format_exclude(self.atom_count, self.exclude_offsets, self.exclude_indices)
        exclude_numbers = int(len(self.exclude_indices))
        lines = ["%d %d" % (self.atom_count, exclude_numbers)]
        for i in range(self.atom_count):
            start, end = self.exclude_offsets[i], self.exclude_offsets[i + 1]
            exclude = self.exclude_indices[start:end]
            if len(exclude):
                lines.append("%d %s" % (len(exclude), " ".join([str(int(atom_index)) for atom_index in exclude])))
            else:
                lines.append("0 ")
        return "\n".join(lines) + "\n"


def _ordered_atoms(force, atom_index):
    atoms = force.atoms
    if atom_index[atoms[0]] > atom_index[atoms[-1]]:
        return list(reversed(atoms))
    return atoms


def _compile_bond_arrays(mol):
    atom_index = mol.atom_index
    atom_rows = []
    param_rows = []
    for bond in mol.bonded_forces.get("bond", []):
        if bond.k == 0:
            continue
        atoms = _ordered_atoms(bond, atom_index)
        atom_rows.append([atom_index[atoms[0]], atom_index[atoms[1]]])
        param_rows.append([bond.k, bond.b])
    return _int_array(atom_rows, 2), _float_array(param_rows, 2)


def _compile_angle_arrays(mol):
    atom_index = mol.atom_index
    atom_rows = []
    param_rows = []
    for angle in mol.bonded_forces.get("angle", []):
        if angle.k == 0:
            continue
        atoms = _ordered_atoms(angle, atom_index)
        atom_rows.append([atom_index[atoms[0]], atom_index[atoms[1]], atom_index[atoms[2]]])
        param_rows.append([angle.k, angle.b])
    return _int_array(atom_rows, 3), _float_array(param_rows, 2)


def _compile_dihedral_arrays(mol):
    atom_index = mol.atom_index
    atom_rows = []
    periodicities = []
    param_rows = []
    for dihedral in mol.bonded_forces.get("dihedral", []):
        atoms = _ordered_atoms(dihedral, atom_index)
        atom_row = [atom_index[atom] for atom in atoms]
        for i in range(dihedral.multiple_numbers):
            if dihedral.ks[i] == 0:
                continue
            atom_rows.append(atom_row)
            periodicities.append(dihedral.periodicitys[i])
            param_rows.append([dihedral.ks[i], dihedral.phi0s[i]])
    for improper in mol.bonded_forces.get("improper", []):
        if improper.k == 0:
            continue
        atoms = _ordered_atoms(improper, atom_index)
        atom_rows.append([atom_index[atom] for atom in atoms])
        periodicities.append(improper.periodicity)
        param_rows.append([improper.k, improper.phi0])
    return _int_array(atom_rows, 4), _int_vector(periodicities), _float_array(param_rows, 2)


def _compile_nb14_arrays(mol):
    atom_index = mol.atom_index
    atom_rows = []
    param_rows = []
    for nb14 in mol.bonded_forces.get("nb14", []):
        if nb14.kLJ == 0 or nb14.kee == 0:
            continue
        atoms = _ordered_atoms(nb14, atom_index)
        atom_rows.append([atom_index[atoms[0]], atom_index[atoms[1]]])
        param_rows.append([nb14.kLJ, nb14.kee])
    return _int_array(atom_rows, 2), _float_array(param_rows, 2)


def _exclude_rows(mol):
    try:
        from .forcefield.base.exclude_base import Exclude
        exclude_n = Exclude.current.n if Exclude.current is not None else 4
    except ImportError:
        exclude_n = 4

    atom_index = mol.atom_index
    rows = []
    for atom in mol.atoms:
        temp = atom.extra_excluded_atoms.copy()
        atom_self_index = atom_index[atom]
        exclude = [atom_index[aton] for aton in temp if atom_index[aton] > atom_self_index]
        for i in range(2, exclude_n + 1):
            for aton in atom.linked_atoms.get(i, []):
                if atom_index[aton] > atom_self_index and aton not in temp:
                    temp.add(aton)
                    exclude.append(atom_index[aton])
        for aton in atom.linked_atoms.get("v", []):
            if atom_index[aton] > atom_self_index and aton not in temp:
                temp.add(aton)
                exclude.append(atom_index[aton])
        exclude.sort()
        rows.append(exclude)
    return rows


def _compile_exclude_arrays(mol):
    rows = _exclude_rows(mol)
    if _BACKEND is not None:
        offsets, indices = _BACKEND.rows_to_csr(len(rows), rows)
        return np.asarray(offsets, dtype=np.int32), np.asarray(indices, dtype=np.int32), True

    offsets = [0]
    indices = []
    for row in rows:
        indices.extend(row)
        offsets.append(len(indices))
    return np.asarray(offsets, dtype=np.int32), np.asarray(indices, dtype=np.int32), False


def _residue_atoms_for_template(residue, template):
    atom_names = template["atom_names"]
    if len(residue.atoms) == len(atom_names) and all(
            atom.name == atom_names[i] for i, atom in enumerate(residue.atoms)):
        return residue.atoms
    return [residue.name2atom(name) for name in atom_names]


def _prepare_fast_molecule_state(mol):
    mol.get_atoms()
    mol.atom_index = {mol.atoms[i]: i for i in range(len(mol.atoms))}


def _expand_residue_templates(mol, checked, arrays):
    from . import build

    for residue in mol.residues:
        if not residue.type.built:
            build.build_bonded_force(residue.type)
        template = build._get_residue_build_template(residue.type)
        residue_atoms = _residue_atoms_for_template(residue, template)
        residue_indices = [mol.atom_index[atom] for atom in residue_atoms]

        for atom_index, key, aton_index in template["linked_atoms"]:
            residue_atoms[atom_index].Link_Atom(key, residue_atoms[aton_index])

        for force_name, force_entities in template["bonded_forces"].items():
            for atom_indices, _finded_type, frc_name, contents in force_entities:
                atoms = [residue_indices[i] for i in atom_indices]
                _append_force_array(frc_name, arrays, atoms, contents)
            for pair in template["checked"].get(force_name, []):
                checked[force_name].add("-".join([repr(residue_atoms[i]) for i in pair]))


def _build_link_fallback_forces(mol, checked, arrays):
    from . import build
    from .helper import GlobalSetting

    if not mol.residue_links:
        return

    residue_index = {residue: i for i, residue in enumerate(mol.residues)}
    for link in mol.residue_links:
        link.bonded_forces = {frc.get_class_name(): [] for frc in GlobalSetting.BondedForces}
        build._build_reslink_preprosess(link.atom1, link.atom2)
    for link in mol.residue_links:
        build._build_residue_link(link, checked, mol, residue_index)
        for force_name, forces in link.bonded_forces.items():
            for force in forces:
                atoms = [mol.atom_index[atom] for atom in force.atoms]
                _append_force_array(force_name, arrays, atoms, force.contents)


def _arrays_to_compiled_topology(mol, arrays, backend_used, fallback_reason):
    exclude_offsets, exclude_indices, exclude_backend_used = _compile_exclude_arrays(mol)
    return CompiledTopology(
        atom_count=len(mol.atoms),
        bond_atoms=_int_array(arrays["bond_atoms"], 2),
        bond_params=_float_array(arrays["bond_params"], 2),
        angle_atoms=_int_array(arrays["angle_atoms"], 3),
        angle_params=_float_array(arrays["angle_params"], 2),
        dihedral_atoms=_int_array(arrays["dihedral_atoms"], 4),
        dihedral_periodicity=_int_vector(arrays["dihedral_periodicity"]),
        dihedral_params=_float_array(arrays["dihedral_params"], 2),
        nb14_atoms=_int_array(arrays["nb14_atoms"], 2),
        nb14_params=_float_array(arrays["nb14_params"], 2),
        exclude_offsets=exclude_offsets,
        exclude_indices=exclude_indices,
        backend_used=backend_used or exclude_backend_used,
        fallback_reason=fallback_reason,
    )


def compile_bonded_topology_fast(mol):
    """
    Compile a Molecule without materializing residue-level BondedForceEntity objects.
    """
    from .helper import GlobalSetting

    _prepare_fast_molecule_state(mol)
    checked = {frc.get_class_name(): set() for frc in GlobalSetting.BondedForces}
    arrays = _new_array_lists()

    _expand_residue_templates(mol, checked, arrays)
    _build_link_fallback_forces(mol, checked, arrays)

    return _arrays_to_compiled_topology(
        mol,
        arrays,
        backend_used=_BACKEND is not None,
        fallback_reason=None if _BACKEND is not None else "optional C++ backend unavailable",
    )


def compile_bonded_topology(mol):
    """
    Compile a built Molecule into writer-ready integer topology arrays.
    """
    from .build import build_bonded_force

    build_bonded_force(mol)

    bond_atoms, bond_params = _compile_bond_arrays(mol)
    angle_atoms, angle_params = _compile_angle_arrays(mol)
    dihedral_atoms, dihedral_periodicity, dihedral_params = _compile_dihedral_arrays(mol)
    nb14_atoms, nb14_params = _compile_nb14_arrays(mol)
    exclude_offsets, exclude_indices, backend_used = _compile_exclude_arrays(mol)

    return CompiledTopology(
        atom_count=len(mol.atoms),
        bond_atoms=bond_atoms,
        bond_params=bond_params,
        angle_atoms=angle_atoms,
        angle_params=angle_params,
        dihedral_atoms=dihedral_atoms,
        dihedral_periodicity=dihedral_periodicity,
        dihedral_params=dihedral_params,
        nb14_atoms=nb14_atoms,
        nb14_params=nb14_params,
        exclude_offsets=exclude_offsets,
        exclude_indices=exclude_indices,
        backend_used=backend_used,
        fallback_reason=None if backend_used else "optional C++ backend unavailable",
    )
