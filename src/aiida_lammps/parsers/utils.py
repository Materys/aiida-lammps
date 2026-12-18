"""Utility functions for the handling of the input files"""

from __future__ import annotations

from collections.abc import Iterable
import re
import shlex
from typing import Any

from aiida import orm
import numpy as np

from aiida_lammps.data.potential import (
    KIND_CHARGE_KEY,
    KIND_LAMMPS_TYPE_KEY,
    KIND_POTENTIAL_SYMBOL_KEY,
)

# atom_style -> LAMMPS atom-vec field flags
SUPPORTED_ATOM_STYLES = ("atomic", "charge", "molecular", "full")
_CHARGE_CAPABLE_STYLES = ("charge", "full")
_MOLECULAR_STYLES = ("molecular", "full")
_BOND_CAPABLE_STYLES = ("molecular", "full")

# number of whitespace-separated fields on an "Atoms" line per atom style
# (excluding the optional trailing image flags nx ny nz)
_ATOM_LINE_FIELDS = {"atomic": 5, "charge": 6, "molecular": 6, "full": 7}

# topology sections: (section title, header count label, types count label,
#                    connectivity array, type array, atoms per entry)
_TOPOLOGY_SECTIONS = [
    ("Bonds", "bonds", "bond types", "bonds", "bond_types", 2),
    ("Angles", "angles", "angle types", "angles", "angle_types", 3),
    ("Dihedrals", "dihedrals", "dihedral types", "dihedrals", "dihedral_types", 4),
    ("Impropers", "impropers", "improper types", "impropers", "improper_types", 4),
]

# per-atom named arrays on StructureData (aiida-core fork) read by the writer
_PER_ATOM_ARRAYS = ("charges", "molecule_ids")
_ALL_TOPOLOGY_ARRAYS = tuple(
    name
    for _title, _cl, _tl, arr, type_arr, _n in _TOPOLOGY_SECTIONS
    for name in (arr, type_arr)
)


def _kind_type_key(kind) -> str:
    """Atom-type key of a kind: its ``lammps_type`` (force-field label) when present,
    else its ``potential_symbol`` (element), else the kind name.

    Falls back to the kind name (the legacy first-appearance ordering), so
    structures without kind properties render byte-identically to before.
    Kinds sharing a key (e.g. several C kinds in a ReaxFF run) collapse onto the
    same atom type.
    """
    properties = getattr(kind, "properties", {}) or {}
    label = properties.get(KIND_LAMMPS_TYPE_KEY)
    if label is not None:
        return str(label)
    symbol = properties.get(KIND_POTENTIAL_SYMBOL_KEY)
    if symbol:
        return str(symbol)
    return kind.name


def _type_key_order(
    structure, type_order: list[str] | None = None
) -> tuple[list[str], dict[str, Any]]:
    """Ordered atom-type keys and the kind behind each key.

    Keys are the kinds' ``potential_symbol`` property when present, else the
    kind name, in order of first appearance over the sites. When ``type_order``
    is given (e.g. the potential's ``species``), the keys listed there come
    first in that order -- so atom-type ids follow the potential's element
    order and ``pair_coeff * * <file> <species>`` aligns -- and any remaining
    keys keep their first-appearance order.
    """
    kind_by_name = {kind.name: kind for kind in structure.kinds}
    first_appearance: list[str] = []
    kind_by_type_key: dict[str, Any] = {}
    for site in structure.sites:
        key = _kind_type_key(kind_by_name[site.kind_name])
        if key not in kind_by_type_key:
            first_appearance.append(key)
            kind_by_type_key[key] = kind_by_name[site.kind_name]
    if type_order:
        ordered = [key for key in type_order if key in kind_by_type_key]
        ordered += [key for key in first_appearance if key not in ordered]
    else:
        ordered = first_appearance
    return ordered, kind_by_type_key


def atom_type_id_map(structure, type_order: list[str] | None = None) -> dict[str, int]:
    """Atom-type key -> 1-based id, using the writer's ordering rule.

    Mirrors :func:`generate_lammps_structure` exactly (see :func:`_type_key_order`),
    so callers can compute e.g. label maps that match the rendered data file.
    """
    ordered, _kind_by_type_key = _type_key_order(structure, type_order)
    return {key: index + 1 for index, key in enumerate(ordered)}


def lammps_type_label_to_id_map(
    structure, type_order: list[str] | None = None
) -> dict[str, int]:
    """``lammps_type`` kind-property label -> 1-based atom-type id in the rendered
    data file (inverse of the ``Atom Type Labels`` section). Used to remap
    label-keyed coeff entries (e.g. from a typing-emitted coeff file) onto the
    data file's type numbering.
    """
    ordered, kind_by_type_key = _type_key_order(structure, type_order)
    out: dict[str, int] = {}
    for index, key in enumerate(ordered):
        label = (getattr(kind_by_type_key[key], "properties", {}) or {}).get(
            "lammps_type"
        )
        if label is not None:
            out[str(label)] = index + 1
    return out


def atom_type_label_pairs(
    structure, type_order: list[str] | None = None
) -> list[list[Any]]:
    """``[id, label]`` pairs for every atom type whose kind carries a
    ``lammps_type`` property, with ids from :func:`atom_type_id_map`.

    Used to build the ``labelmap atom <id label> ...`` command: the ids are the
    atom-type numbers the writer assigns, so labels line up with the data file.
    """
    ordered, kind_by_type_key = _type_key_order(structure, type_order)
    pairs: list[list[Any]] = []
    for index, key in enumerate(ordered):
        properties = getattr(kind_by_type_key[key], "properties", {}) or {}
        label = properties.get("lammps_type")
        if label is not None:
            pairs.append([index + 1, str(label)])
    return pairs


def _get_structure_array(structure, name: str):
    """Return a named array of the structure, or None if absent/unavailable."""
    try:
        if name in structure.get_arraynames():
            return structure.get_array(name)
    except (AttributeError, KeyError):
        # upstream aiida-core has no named arrays on StructureData
        return None
    return None


def _set_structure_array(structure, name: str, array) -> None:
    """Attach a named array to an (unstored) structure, if the backend supports it."""
    set_array = getattr(structure, "set_array", None)
    if set_array is None:
        return  # upstream aiida-core: no named arrays
    set_array(name, np.asarray(array))


def _transform_cell(cell) -> np.array:
    """Transform the cell to an orientation, compatible with LAMMPS

    LAMMPS requires the simulation cell to be in the format of a
    lower triangular matrix (right-handed basis).
    Therefore the cell and positions may require rotation and inversion.
    See https://lammps.sandia.gov/doc/Howto_triclinic.html

    :param cell: crystal cell of the original structure
    :returns: LAMMPS compatible cell, transformation between original and final cell
    :rtype: Union[np.array, np.array]
    """
    cell = np.array(cell)
    transform, upper_tri = np.linalg.qr(cell.T, mode="complete")
    new_cell = np.transpose(upper_tri)

    # LAMMPS also requires positive values on the diagonal of the,
    # so invert cell if necessary
    inversion = np.eye(3)
    for entry in range(3):
        if new_cell[entry, entry] < 0.0:
            inversion[entry, entry] = -1.0
    new_cell = np.dot(inversion, new_cell.T).T
    transform = np.dot(transform, inversion.T).T

    return new_cell, transform


def generate_lammps_structure(
    structure: orm.StructureData,
    atom_style: str = "atomic",
    charge_dict: dict[str, float] | None = None,
    round_dp: float | None = None,
    docstring: str = "generated by aiida_lammps",
    array_overrides: dict[str, Any] | None = None,
    type_order: list[str] | None = None,
) -> str | np.array:
    """Creation of the structure file content.

    As allowing the users to create their lattices using LAMMPS' would be too
    complex, one must ensure that the aiida StructureData is written to file in
    a format that is compatible to LAMMPS.

    In the case of non-orthogonal structures, this will take care of generating
    a triclinic cell compatible with what LAMMPS expects.

    :param structure: the structure to use in the simulation
    :type structure: orm.StructureData
    :param atom_style: treatment of the particles according to lammps, defaults to 'atomic';
        one of 'atomic', 'charge', 'molecular', 'full'. Only the fields the selected atom
        style supports are rendered: a q column for charge-capable styles, a molecule
        column for molecular styles, and Bonds/Angles/Dihedrals/Impropers sections plus
        header counts for bond-capable styles -- and only when the corresponding named
        arrays ('charges', 'molecule_ids', 'bonds', 'bond_types', 'angles', 'angle_types',
        'dihedrals', 'dihedral_types', 'impropers', 'improper_types') exist on the
        structure ('molecule_ids' follows the LAMMPS data-file convention: 1-based,
        0 = no molecule). Atom-type numbering follows the kinds' 'potential_symbol' property
        order when available (kinds sharing a symbol share one atom type), falling back
        to first-appearance order of the kind names (or the potential's species order when
        ``type_order`` is given). For molecular-capable styles (``molecular``/``full``)
        molecules are unwrapped across periodic boundaries (following the bonds) and
        image flags (nx ny nz) are appended on every Atoms line whenever any atom
        carries one -- ``atomic``/``charge`` output stays byte-identical to the legacy
        writer.
    :type atom_style: str, optional
    :param charge_dict: dictionary with the charge for the particles, defaults to None
        (used when the structure carries no 'charges' array and the kind carries no
        'charge' property)
    :type charge_dict: dict, optional
    :param round_dp: precision to which to round the positions, defaults to None
    :type round_dp: float, optional
    :param docstring: header for the structure file, defaults to 'generated by aiida_lammps'
    :type docstring: str, optional
    :param array_overrides: optional named arrays (e.g. computed ``molecule_ids``) that
        take precedence over arrays stored on the structure, defaults to None
    :type array_overrides: dict, optional
    :param type_order: optional ordering of the atom-type keys (typically the
        potential's ``species``): type ids are assigned following this order, so
        ``pair_coeff * * <file> <species>`` aligns with the atom-type numbering;
        keys not listed keep their first-appearance order, defaults to None
    :type type_order: list[str], optional
    :raises ValueError: if the atom_style is not supported
    :return: the structure file content, the transformation matrix applied to
        the structure cell and coordinates
    :rtype: Union[str, np.array]
    """
    # pylint: disable=too-many-locals, too-many-branches

    if atom_style not in SUPPORTED_ATOM_STYLES:
        raise ValueError(
            f"atom_style must be in {list(SUPPORTED_ATOM_STYLES)}, not '{atom_style}'"
        )
    if charge_dict is None:
        charge_dict = {}

    has_charge = atom_style in _CHARGE_CAPABLE_STYLES
    has_molecule = atom_style in _MOLECULAR_STYLES
    has_topology = atom_style in _BOND_CAPABLE_STYLES

    # mapping of atom type key (potential symbol when available, else kind name)
    # to id number: first appearance in the sites, reordered by type_order when
    # given (potential element order), so pair_coeff <species> aligns
    kind_by_name = {kind.name: kind for kind in structure.kinds}
    _ordered_keys, kind_by_type_key = _type_key_order(structure, type_order)
    type_key_id_map: dict[str, int] = {
        key: index + 1 for index, key in enumerate(_ordered_keys)
    }

    # per-atom / topology named arrays (None when absent); overrides win
    overrides = array_overrides or {}
    arrays = {}
    for name in _PER_ATOM_ARRAYS + _ALL_TOPOLOGY_ARRAYS:
        override = overrides.get(name)
        arrays[name] = (
            override if override is not None else _get_structure_array(structure, name)
        )
    charges = arrays["charges"]
    molecule_ids = arrays["molecule_ids"]

    filestring = ""
    filestring += f"# {docstring}\n\n"
    filestring += f"{len(structure.sites)} atoms\n"
    filestring += f"{len(type_key_id_map)} atom types\n"
    if has_topology:
        for _title, count_label, types_label, arr, type_arr, _n in _TOPOLOGY_SECTIONS:
            data = arrays[arr]
            # skip absent AND empty sections: LAMMPS read_data rejects a
            # section header whose header count is 0 ("Invalid data file
            # section"), e.g. the empty Dihedrals of a linear molecule
            if data is None or len(data) == 0:
                continue
            type_data = arrays[type_arr]
            ntypes = (
                int(np.max(type_data))
                if type_data is not None and len(type_data)
                else 1
            )
            filestring += f"{len(data)} {count_label}\n"
            filestring += f"{ntypes} {types_label}\n"
    filestring += "\n"

    cell, coord_transform = _transform_cell(structure.cell)
    positions = np.transpose(
        np.dot(
            coord_transform, np.transpose([_site.position for _site in structure.sites])
        )
    )

    if round_dp:
        cell = np.round(cell, round_dp) + 0.0
        positions = np.round(positions, round_dp) + 0.0

    # Image flags for molecular-capable styles: unwrap each molecule across
    # periodic boundaries (following the bonds) so bonded atoms stay contiguous,
    # then wrap every position into the box and record the image flags
    # (nx ny nz). Without this, molecules straddling a box face get
    # inconsistent image flags and LAMMPS warns "Inconsistent image flags"
    # (and fix rigid/SHAKE then misbehave). atomic/charge output stays
    # byte-identical to the legacy writer (no wrapping, no image flags).
    image_flags = np.zeros((len(positions), 3), dtype=np.int64)
    if has_molecule:
        inv_cell = np.linalg.inv(cell)
        bonds = arrays["bonds"]
        n = len(positions)
        offsets = np.zeros((n, 3), dtype=np.int64)
        if bonds is not None and len(bonds):
            adj: list[list[int]] = [[] for _ in range(n)]
            for a, b in np.asarray(bonds, dtype=int)[:, :2]:
                adj[a].append(b)
                adj[b].append(a)
            seen = np.zeros(n, dtype=bool)
            for seed in range(n):
                if seen[seed]:
                    continue
                seen[seed] = True
                stack = [seed]
                while stack:
                    i = stack.pop()
                    ui = positions[i] + offsets[i] @ cell
                    for j in adj[i]:
                        if seen[j]:
                            continue
                        seen[j] = True
                        # place j within half a box of i's unwrapped position
                        # (ui already carries i's offset, so this is absolute)
                        offsets[j] = np.floor(
                            (ui - positions[j]) @ inv_cell + 0.5
                        ).astype(np.int64)
                        stack.append(j)
            unwrapped = positions + offsets @ cell
        else:
            unwrapped = positions
        image_flags = np.floor(unwrapped @ inv_cell).astype(np.int64)
        positions = unwrapped - image_flags @ cell
    # read_data requires a uniform token count on every Atoms line, so image
    # flags are written on ALL atom lines whenever any atom carries one
    write_image_flags = bool(has_molecule and image_flags.any())

    filestring += f"0.0 {cell[0, 0]:20.10f} xlo xhi\n"
    filestring += f"0.0 {cell[1, 1]:20.10f} ylo yhi\n"
    filestring += f"0.0 {cell[2, 2]:20.10f} zlo zhi\n"
    filestring += (
        f"{cell[1, 0]:20.10f} {cell[2, 0]:20.10f} {cell[2, 1]:20.10f} xy xz yz\n\n"
    )

    # Atom Type Labels section, emitted only when every atom type carries a
    # 'lammps_type' kind property (e.g. from the typing calcfunction). It MUST
    # precede Masses/Atoms: LAMMPS read_data rejects type labels read after a
    # section that already uses type ids ("Must read Type Labels before any
    # section involving types").
    type_labels = {
        type_key_id_map[key]: (
            getattr(kind_by_type_key[key], "properties", {}) or {}
        ).get("lammps_type")
        for key in type_key_id_map
    }
    if all(label is not None for label in type_labels.values()):
        filestring += "Atom Type Labels\n\n"
        for type_id in sorted(type_labels):
            filestring += f"{type_id} {type_labels[type_id]}\n"
        filestring += "\n"

    filestring += "Masses\n\n"
    for type_key in sorted(type_key_id_map.keys()):
        filestring += (
            f"{type_key_id_map[type_key]} {kind_by_type_key[type_key].mass:20.10f} \n"
        )
    filestring += "\n"

    if atom_style in ("atomic", "charge"):
        # legacy header without a style comment (byte-identical output)
        filestring += "Atoms\n\n"
    else:
        filestring += f"Atoms # {atom_style}\n\n"

    for site_index, (pos, site) in enumerate(zip(positions, structure.sites)):
        type_id = type_key_id_map[_kind_type_key(kind_by_name[site.kind_name])]

        line = f"{site_index + 1}"
        if has_molecule:
            molecule = int(molecule_ids[site_index]) if molecule_ids is not None else 0
            line += f" {molecule}"
        line += f" {type_id}"
        if has_charge:
            if charges is not None:
                charge = float(charges[site_index])
            else:
                # no 'charges' array: fall back to the kind's 'charge' property,
                # then the legacy charge_dict (keyed by kind name), then 0.0
                kind_properties = (
                    getattr(kind_by_name[site.kind_name], "properties", {}) or {}
                )
                if KIND_CHARGE_KEY in kind_properties:
                    charge = float(kind_properties[KIND_CHARGE_KEY])
                else:
                    charge = charge_dict.get(site.kind_name, 0.0)
            line += f" {charge}"
        line += f" {pos[0]:20.10f} {pos[1]:20.10f} {pos[2]:20.10f}"
        if write_image_flags:
            line += (
                f" {image_flags[site_index, 0]}"
                f" {image_flags[site_index, 1]}"
                f" {image_flags[site_index, 2]}"
            )
        filestring += line + "\n"

    if has_topology:
        for title, _cl, _tl, arr, type_arr, natoms in _TOPOLOGY_SECTIONS:
            data = arrays[arr]
            if data is None or len(data) == 0:
                continue
            type_data = arrays[type_arr]
            filestring += f"\n{title}\n\n"
            for entry_index, entry in enumerate(data):
                entry_type = int(type_data[entry_index]) if type_data is not None else 1
                atom_ids = " ".join(str(int(idx) + 1) for idx in entry[:natoms])
                filestring += f"{entry_index + 1} {entry_type} {atom_ids}\n"

    return filestring, coord_transform


def parse_lammps_data_file(
    content: str, input_structure: orm.StructureData | None = None
) -> orm.StructureData:
    """Parse a LAMMPS data file (as written by ``write_data``) into a StructureData.

    The atom type ids map back to the input structure's kinds by order of first
    appearance (the same potential-symbol-aware mapping ``generate_lammps_structure``
    uses), so the returned structure reuses the input ``Kind`` objects -- including their
    ``properties`` on the aiida-core fork. If ``input_structure`` is None (raw
    scripts have no structure input), placeholder kinds named ``kind<id>`` with
    dummy symbol ``X`` are created from the type ids found in the file.

    Besides the ``atomic``/``charge`` layout, ``molecular``/``full`` data files are
    read back into a typed StructureData: the q column becomes a per-atom
    ``charges`` array, the molecule column a ``molecule_ids`` array, and the
    Bonds/Angles/Dihedrals/Impropers sections become ``bonds``/``angles``/
    ``dihedrals``/``impropers`` connectivity arrays (0-based site indices) plus
    their ``*_types`` arrays -- so ``write_data`` outputs round-trip.
    """
    # pylint: disable=too-many-locals, too-many-branches
    lines = [line.rstrip() for line in content.splitlines()]
    box = None
    tilt = None
    masses: dict[int, float] = {}
    # (atom id, type id, molecule id or None, charge or None, coords)
    atoms: list[tuple[int, int, int | None, float | None, list[float], list[int]]] = []
    # section name -> list of (entry type, [atom ids as written in the file])
    topology: dict[str, list[tuple[int, list[int]]]] = {
        section: [] for section in ("bonds", "angles", "dihedrals", "impropers")
    }
    sections_seen: set[str] = set()
    section = None
    atom_style = "atomic"
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        parts = line.split()
        if len(parts) >= 4 and parts[2:] == ["xlo", "xhi"]:
            box = box or [0.0] * 6
            box[0], box[1] = float(parts[0]), float(parts[1])
        elif len(parts) >= 4 and parts[2:] == ["ylo", "yhi"]:
            box = box or [0.0] * 6
            box[2], box[3] = float(parts[0]), float(parts[1])
        elif len(parts) >= 4 and parts[2:] == ["zlo", "zhi"]:
            box = box or [0.0] * 6
            box[4], box[5] = float(parts[0]), float(parts[1])
        elif len(parts) >= 6 and parts[3:] == ["xy", "xz", "yz"]:
            tilt = [float(parts[0]), float(parts[1]), float(parts[2])]
        elif parts[0] == "Masses":
            section = "masses"
        elif parts[0] == "Atoms":
            # write_data emits "Atoms # full" (with a style comment)
            section = "atoms"
            if len(parts) >= 3 and parts[1] == "#":
                atom_style = parts[2]
        elif parts[0] in ("Bonds", "Angles", "Dihedrals", "Impropers"):
            section = parts[0].lower()
            sections_seen.add(section)
        elif line and line[0].isupper() and not parts[0][0].isdigit():
            # any other capitalized non-numeric line is a section header
            # (Velocities, Pair Coeffs # ..., Bond Coeffs, ...)
            section = None
        elif section == "masses" and len(parts) >= 2:
            masses[int(parts[0])] = float(parts[1])
        elif section == "atoms" and len(parts) >= 5:
            # write_data appends image flags (nx ny nz) as three trailing
            # integers; the expected field count depends on the atom style
            # (atomic: id type x y z, charge: id type q x y z,
            #  molecular: id molecule type x y z, full: id molecule type q x y z)
            expected = _ATOM_LINE_FIELDS.get(atom_style, 5)
            fields = len(parts)
            img = [0, 0, 0]
            if fields >= expected + 3 and all(
                v.lstrip("+-").isdigit() for v in parts[-3:]
            ):
                img = [int(v) for v in parts[-3:]]
                fields = expected
            if fields < expected:
                i += 1
                continue
            index = 1
            molecule = None
            if atom_style in _MOLECULAR_STYLES:
                molecule = int(parts[index])
                index += 1
            type_id = int(parts[index])
            index += 1
            charge = None
            if atom_style in _CHARGE_CAPABLE_STYLES:
                charge = float(parts[index])
                index += 1
            coords = [float(v) for v in parts[fields - 3 : fields]]
            atoms.append((int(parts[0]), type_id, molecule, charge, coords, img))
        elif (
            section in topology
            and len(parts) >= 4
            and all(v.lstrip("+-").isdigit() for v in parts)
        ):
            topology[section].append((int(parts[1]), [int(v) for v in parts[2:]]))
        i += 1

    if box is None:
        raise ValueError("Could not parse box bounds from the data file")

    # cell
    if tilt:
        xy, xz, yz = tilt
        cell = [
            [box[1] - box[0], 0.0, 0.0],
            [xy, box[3] - box[2], 0.0],
            [xz, yz, box[5] - box[4]],
        ]
    else:
        cell = [
            [box[1] - box[0], 0.0, 0.0],
            [0.0, box[3] - box[2], 0.0],
            [0.0, 0.0, box[5] - box[4]],
        ]

    if input_structure is not None:
        # type keys in order of first appearance in the input structure
        # (as the writer used: potential symbol when available, else kind name)
        kind_by_name = {kind.name: kind for kind in input_structure.kinds}
        kind_order: list[str] = []
        key_to_kind: dict[str, object] = {}
        for site in input_structure.sites:
            key = _kind_type_key(kind_by_name[site.kind_name])
            if key not in key_to_kind:
                key_to_kind[key] = kind_by_name[site.kind_name]
                kind_order.append(key)
        # reuse the input Kind objects (incl. `properties` on the aiida-core fork)
        new_kinds = list(input_structure.kinds)
    else:
        # raw script: synthesize placeholder kinds from the type ids in the file
        kind_order = []
        for _atom_id, type_id, _mol, _q, _coords, _img in atoms:
            name = f"kind{type_id}"
            if name not in kind_order:
                kind_order.append(name)
        key_to_kind = {}
        new_kinds = []
        for name in kind_order:
            kind = orm.Kind(symbols="X", name=name)
            key_to_kind[name] = kind
            new_kinds.append(kind)

    structure = orm.StructureData(cell=cell)
    for kind in new_kinds:
        structure.append_kind(kind)
    # the box may not be origin-aligned (e.g. after box/relax); shift the
    # parsed cartesian coordinates so they are relative to the cell origin,
    # then undo the image flags (unwrapped = x + image @ cell) so unwrapped
    # molecules round-trip exactly
    origin = [box[0], box[2], box[4]]
    cell_np = np.array(cell, dtype=float)
    id_to_index = {atom_id: index for index, (atom_id, *_rest) in enumerate(atoms)}
    for _atom_id, type_id, _mol, _q, coords, img in atoms:
        # image flags are only meaningful (and only written by our writer) for
        # molecular-capable styles; for atomic/charge they stay discarded
        shift = (
            np.array(img, dtype=float) @ cell_np
            if atom_style in _MOLECULAR_STYLES
            else np.zeros(3)
        )
        coords = [c - o + s for c, o, s in zip(coords, origin, shift)]
        if not 1 <= type_id <= len(kind_order):
            raise ValueError(
                f"Atom type id {type_id} out of range (1..{len(kind_order)}) in data file"
            )
        kind = key_to_kind[kind_order[type_id - 1]]
        structure.append_atom(position=coords, kind=kind)

    # typed arrays: only what the file actually carries
    if atom_style in _CHARGE_CAPABLE_STYLES:
        _set_structure_array(
            structure, "charges", np.array([a[3] for a in atoms], dtype=float)
        )
    if atom_style in _MOLECULAR_STYLES:
        _set_structure_array(
            structure, "molecule_ids", np.array([a[2] for a in atoms], dtype=int)
        )
    for _title, _cl, _tl, arr, type_arr, natoms in _TOPOLOGY_SECTIONS:
        section_name = arr  # "bonds"/"angles"/"dihedrals"/"impropers"
        if section_name not in sections_seen:
            continue
        entries = topology[section_name]
        try:
            connectivity = [
                [id_to_index[atom_id] for atom_id in entry[1][:natoms]]
                for entry in entries
            ]
        except KeyError as exc:
            raise ValueError(
                f"{section_name.capitalize()} entry references unknown atom id {exc.args[0]}"
            ) from exc
        _set_structure_array(
            structure, arr, np.array(connectivity, dtype=int).reshape(-1, natoms)
        )
        _set_structure_array(
            structure, type_arr, np.array([entry[0] for entry in entries], dtype=int)
        )
    return structure


def generate_header(value: str) -> str:
    """
    Generate the header for the blocks.

    :param value: string indicating the input block
    :type value: str
    :return: header/footer for the input block
    :rtype: str
    """
    return "#" + value.center(80, "-") + "#\n"


def flatten(full_list: list) -> list:
    """Flattens a list of list into a flat list.

    :param full_list: list of lists to be flattened
    :type full_list: list
    :yield: flattened list
    :rtype: list
    """
    for element in full_list:
        if isinstance(element, Iterable) and not isinstance(element, str | bytes):
            yield from flatten(element)
        else:
            yield element


def convert_to_str(value) -> str:
    """convert True/False to yes/no and all values to strings"""
    if isinstance(value, bool):
        if value:
            return "yes"
        return "no"
    return str(value)


def _convert_values(value) -> str:
    if isinstance(value, tuple | list):
        return " ".join([convert_to_str(v) for v in value])
    return convert_to_str(value)


def join_keywords(dct, ignore=None) -> str:
    """join a dict of {keyword: value, ...} into a string 'keyword value ...'

    value can be a single value or a list/tuple of values
    """
    ignore = ignore if ignore else []
    return " ".join(
        [
            f"{k} {_convert_values(dct[k])}"
            for k in sorted(dct.keys())
            if k not in ignore
        ]
    )


def link_key(name: str) -> str:
    """Sanitize a filename/dump-id into a valid dynamic-output namespace key."""
    key = re.sub(r"[^0-9A-Za-z_]", "_", name)
    if not key or key[0].isdigit():
        key = "f_" + key
    return key


def script_to_commands(text: str) -> list[dict]:
    """Split a raw LAMMPS input script into a v2-style command list.

    Handles ``#`` comments and ``&`` line continuations. Used for raw
    scripts (``lammps.raw``) where there is no structured ``parameters`` input:
    the result is only used for denylist scanning, filename sanitization and
    output-file discovery -- never rendered back.

    :param text: the raw LAMMPS input script
    :return: list of ``{"command": str, "args": [str, ...]}`` dicts
    """
    # join continuation lines, strip comments
    logical: list[str] = []
    buffer = ""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if line.endswith("&"):
            buffer += line[:-1] + " "
            continue
        buffer += line
        if buffer.strip():
            logical.append(buffer.strip())
        buffer = ""
    if buffer.strip():
        logical.append(buffer.strip())

    commands: list[dict] = []
    for line in logical:
        try:
            tokens = shlex.split(line)
        except ValueError:
            # unbalanced quotes: fall back to whitespace splitting
            tokens = line.split()
        if not tokens:
            continue
        commands.append({"command": tokens[0], "args": tokens[1:]})
    return commands


def last_write_data_name(commands: list[dict]) -> str | None:
    """Filename of the last ``write_data`` command in the list, if any."""
    names = [
        e["args"][0] for e in commands if e["command"] == "write_data" and e["args"]
    ]
    return names[-1] if names else None


def structure_output_for(name: str, outputs) -> orm.StructureData | None:
    """The ``structures`` namespace entry for a write_data filename, if present."""
    try:
        structures = outputs.structures
    except AttributeError:
        return None
    return structures.get(link_key(name))


def restartfile_output_for(name: str, outputs) -> orm.SinglefileData | None:
    """The ``restartfiles`` namespace entry for a restart filename, if present."""
    try:
        restartfiles = outputs.restartfiles
    except AttributeError:
        return None
    return restartfiles.get(link_key(name))
