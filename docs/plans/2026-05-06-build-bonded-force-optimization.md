# Build Bonded Force Optimization Plan

This plan targets the Python-side cost of building Xponge topology objects for large solvated systems.

## Baseline

Measured with `7K4D_H.pdb` solvated with a 10 A TIP3P box:

- `load_pdb`: 6.81 s
- `add_solvent_box`: 39.72 s
- `build_bonded_force`: 231.16 s
- `save_sponge_input` after build: 38.39 s

The build stage was dominated by:

- `_build_residue`: 131.61 s across 71951 residues
- `_build_residue_link`: 90.13 s across 2444 residue links

## Phase 1: ResidueType Build Template Cache

Cache reusable local-index templates on each `ResidueType` after it has been built. The cache stores residue-internal `linked_atoms`, bonded force atom indices, force types, force contents, and checked pairs as local atom indices.

`_build_residue` then expands these cached local indices onto the concrete `Residue` atoms. The common case where residue atoms have the same order as the template uses direct list access; reordered residues fall back to name-based lookup.

This phase keeps public APIs, `Molecule.bonded_forces`, existing writer behavior, and MindSPONGE todo functions unchanged.

## Phase 2: ResidueLink Template Cache

Cache the result of cross-residue link construction by `(left_residue_type, left_atom_name, right_residue_type, right_atom_name)`.

The first occurrence of a link pair can use the current generic search. Repeated link pairs should expand cached local-index templates instead of rediscovering bond, angle, dihedral, and nb14 terms. This targets peptide-like repeated links without hard-coding peptide chemistry.

Implemented scope: the first implementation only enables this cache for protein mainchain tail-to-head links, such as peptide `C-N` links between adjacent residues. Non-mainchain links, including disulfide links and non-protein residue links, continue to use the original generic `_build_residue_link` search path.

The cache stores generated topology candidates as local atom references over a small mainchain context `(previous, tail, head, next)`. On expansion it still applies the original `checked` filtering and then calls `_get_frc_all_final` plus `_find_the_force`, preserving force type lookup and `Molecule.bonded_forces` object semantics.

## Phase 3: Index-Based Compiled Topology

Add an internal index-based topology representation such as:

```text
compiled_forces["bond"] = [(i, j, k, b), ...]
compiled_forces["angle"] = [(i, j, k, force_constant, theta), ...]
```

Writers and MindSPONGE conversion can consume these arrays directly, avoiding repeated `atom_index[atom]` lookups and repeated access through `BondedForceEntity` objects.

This is the largest change and should remain a later phase. It should preserve the existing object graph for compatibility while allowing fast paths for large systems.

Implemented scope: the first compiled topology layer adds an optional `pybind11` backend plus a Python wrapper module, `Xponge.compiled_topology`. It compiles the existing built molecule into writer-ready integer arrays for `bond`, `angle`, `dihedral`, `nb14`, and CSR-style `exclude` lists.

`save_sponge_input(..., use_compiled=True)` uses these arrays for the core bonded/exclude files while keeping all non-core writers on the existing Python path. The public default remains unchanged. The optional C++ backend currently accelerates CSR packing when available; the Python fallback keeps the same interface when the extension is not installed.

Follow-up implementation: `use_compiled=True` now calls `compile_bonded_topology_fast`, which expands all residue-internal bonded forces directly from cached `ResidueType` templates and avoids materializing residue-level `BondedForceEntity` objects. Unsupported residue links, including disulfide links, are handled through a link-only fallback and then merged into the compiled arrays. This preserves the default object-building path while making the explicit compiled writer path substantially cheaper for large solvated systems.

7K4D 10 A TIP3P follow-up benchmark: standard `save_sponge_input` build+writer took 84.78 s, while `save_sponge_input(..., use_compiled=True)` took 26.03 s with byte-identical `bond`, `angle`, `dihedral`, `nb14`, and `exclude` outputs. This is a 3.26x speedup for the build+core-writer path.

Next compiled fast-path scope: keep complex cross-residue links on the old fallback path, but move repeated residue-internal template expansion into the optional C++ backend and generate `exclude` CSR from compiled integer topology pairs. Protein mainchain `C-N` links continue to use the existing candidate template cache in `build.py`; disulfide, glycan, nucleic-acid, lipid, and custom links remain correctness-first fallback cases.

Next-step benchmark on the same 7K4D 10 A TIP3P system: standard `save_sponge_input` build+writer took 91.43 s in the validation run, while `save_sponge_input(..., use_compiled=True)` with the optional C++ backend took 34.34 s. `bond`, `angle`, `nb14`, and `exclude` were byte-identical; `dihedral` had the same entry count and parameter distribution, with output ordering/orientation differences accepted for this iteration.
