"""``lammps.typing`` calcfunction: similarity-grouped force-field typing.

The :func:`lammps_typing` calcfunction takes a :class:`orm.StructureData` carrying
a ``bonds`` named array (required; bonds are user input only and are never
inferred from coordinates) and a ``force_field`` name (an :class:`orm.Str`,
default ``'opls-aa'``), and returns a **new** ``StructureData`` (the input is
never mutated) carrying per-atom ``typing`` (N,) int force-field type ids,
``charges`` (N,) float, ``molecule_ids``, all topology arrays copied from the
input, and kinds rebuilt with ``properties['lammps_type']`` (the force-field
label string) and ``properties['potential_symbol']`` (the element symbol). A
:class:`~aiida_lammps.data.potential.LammpsPotentialData` holding the
force-field file is emitted alongside as output ``potential``.

Typing is **grouped**: molecules are inferred from the ``bonds`` array and
bucketed into similarity categories via :mod:`aiida_lammps.topology`; the force
field is run **once per category** on the category representative and the
per-atom results are back-mapped to every member through the isomorphism
mapping. A box of N identical chains therefore costs one force-field call, and
all chains receive identical ``typing``/``charges``.

If the input structure already carries a ``typing`` array, typing is skipped
entirely (presence of ``typing`` prevents typing): the calcfunction returns a
copy of the structure with its arrays unchanged and no backend is invoked,
which makes repeated runs idempotent and respects user-supplied typing.

Type ids in the ``typing`` array are assigned by this calcfunction as 1..K in
order of first appearance over the atoms, so atom ``i``'s ``typing[i]`` equals
the atom-type number the ``structure.dat`` writer assigns to its kind (the
writer orders atom types by first appearance of the kind's
``potential_symbol``). The label behind each id is recorded on the potential
node under the ``type_labels`` attribute for ``pair_coeff`` generation.

**Bonded topology and coefficient file.** The calcfunction also derives
``angles``/``dihedrals``/``impropers`` arrays from the ``bonds`` graph (graph
paths of length 2/3/4, canonical ordering; see :mod:`aiida_lammps.topology`)
and assigns ``bond_types``/``angle_types``/``dihedral_types``/
``improper_types`` from the force-field handlers when the backend provides them
(``ForceFieldResult.bonded_types``). Type ids are **1-based**, assigned in
order of first appearance over the derived entries, matching the type columns of
the Bonds/Angles/Dihedrals/Impropers sections of ``structure.dat`` and the type
columns of the coeff sections the backend emits. When the backend cannot
provide bonded types, the type arrays default to 1 (a user-supplied
``bond_types`` array is kept as-is). Backends that can export their force field
to LAMMPS additionally emit a **coeff file** -- a LAMMPS data-file fragment
with ``Pair Coeffs``/``Bond Coeffs``/``Angle Coeffs``/``Dihedral Coeffs``/
``Improper Coeffs`` sections extracted from the engine's own LAMMPS export
(openff-interchange ``Interchange.to_lammps`` for SMIRNOFF, the parmed LAMMPS
data writer for OPLS-AA/Foyer) via the standalone :func:`extract_coeff_sections`
parser. The coeff file becomes the content of the emitted potential node (the
``pair_coeff``/``bond_coeff`` target), while the serialized force-field object
(e.g. the OpenFF XML) is kept on the node as the ``force_field_source``
attribute (provenance only). Coeff extraction is lazy and best-effort: when the
extra engine needed for the export is not installed the backend still returns
typing/charges and leaves the coeff file empty; a :class:`TypingError` is
raised only when typing itself is impossible (missing engine), never because
coeff extraction failed.

Force-field backends live in the injectable :data:`FORCE_FIELD_BACKENDS`
registry (name -> callable). Bundled backends: ``'opls-aa'`` (Foyer, lazy import),
``'smirnoff'`` (OpenFF toolkit, lazy import), ``'trappe'`` (united-atom
parameters with q=0, no extra dependency). A backend is called as
``backend(structure, atoms, inference)`` with ``atoms`` the representative
molecule's atom indices and must return a mapping (or :class:`ForceFieldResult`)
with per-representative-atom ``atom_types`` labels (``None`` marks an atom the
force field cannot type), ``charges``, and optionally ``potential_file``
(bytes) and ``pair_style``. Atoms the chosen force field cannot type raise a
:class:`TypingError` naming the atoms and suggesting the alternative force
field.

.. note::
    A calcfunction runs in the Python environment of the profile that executes
    it -- for daemon-submitted processes that is the **daemon profile**, so the
    optional typing dependencies must be installed there
    (``pip install 'aiida-lammps[typing]'``). For profiles without the extra,
    the alternative is to run typing through a CalcJob on a dedicated typing
    code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import contextlib
from dataclasses import dataclass
import functools
import io
import os
from typing import Any

from aiida import orm
from aiida.engine import calcfunction
import numpy as np

from aiida_lammps import topology
from aiida_lammps.data.potential import (
    KEY_MODEL_FAMILY,
    KEY_PAIR_STYLE,
    KEY_SCAN_VERDICT,
    KEY_SPECIES,
    KIND_LAMMPS_TYPE_KEY,
    KIND_POTENTIAL_SYMBOL_KEY,
    LammpsPotentialData,
)

#: Named array on the typed structure holding the per-atom FF type id.
TYPING_ARRAY = "typing"
#: Named array on the typed structure holding the per-atom charge.
CHARGES_ARRAY = "charges"
#: Kind property holding the per-atom FF type id (int).
#: Attribute on the emitted potential node mapping type id -> FF type label.
KEY_TYPE_LABELS = "type_labels"
#: Attribute on the emitted potential node holding the serialized force-field
#: object (e.g. the OpenFF XML) as provenance, when the node content is the
#: extracted LAMMPS coeff file instead.
KEY_FF_SOURCE = "force_field_source"
#: Attribute on the emitted potential node mapping bonded kind -> type id ->
#: force-field label (e.g. ``{"bonds": {"1": "[*:1]-[*:2]"}}``).
KEY_BONDED_TYPE_LABELS = "bonded_type_labels"

#: Canonical LAMMPS data-file coeff sections, in the order they appear in a
#: data file written by LAMMPS / the FF engines.
COEFF_SECTIONS = (
    "Pair Coeffs",
    "PairIJ Coeffs",
    "Bond Coeffs",
    "Angle Coeffs",
    "Dihedral Coeffs",
    "Improper Coeffs",
)

#: Default force field of the ``lammps.typing`` calcfunction.
DEFAULT_FORCE_FIELD = "opls-aa"

#: Fallback pair styles per bundled force field (used when the backend does not
#: report one).
DEFAULT_PAIR_STYLES = {
    "opls-aa": "lj/cut/coul/long",
    "smirnoff": "lj/cut/coul/long",
    "trappe": "lj/cut",
}

#: Charge-free families: no Coulomb term, plain LJ. GAFF's bare XML (openmmforcefields)
#: carries q=0 as well — AM1-BCC charges require AmberTools antechamber on top, i.e. a
#: custom backend that can also report its own pair_style.
_CHARGE_FREE_PREFIXES = ("trappe", "uff", "dreiding", "gaff")


def _default_pair_style(ff_name: str) -> str:
    """Family-aware default LAMMPS pair style for a force-field name.

    Exact entries of :data:`DEFAULT_PAIR_STYLES` win; otherwise the family is
    derived from the name (dynamic ``prefix:name`` forms included): CHARMM ->
    ``lj/charmm/coul/long``, charge-free families (TraPPE/UFF/Dreiding) -> ``lj/cut``,
    everything else (OPLS/AMBER/GAFF/SMIRNOFF/OpenFF, all charge-bearing) ->
    ``lj/cut/coul/long``.
    """
    if ff_name in DEFAULT_PAIR_STYLES:
        return DEFAULT_PAIR_STYLES[ff_name]
    base = ff_name.split(":")[-1].lower()
    if base.startswith(_CHARGE_FREE_PREFIXES) and not base.endswith(("-bcc", "-resp")):
        return "lj/cut"
    if base.startswith("charmm"):
        return "lj/charmm/coul/long"
    return "lj/cut/coul/long"


class TypingError(ValueError):
    """Raised when typing cannot proceed or the force field cannot type an atom."""


@dataclass(frozen=True)
class ForceFieldResult:
    """Per-atom typing result of one force-field backend call.

    All arrays are per atom of the *representative* molecule the backend was
    called with, in the order of ``atoms``.

    :param atom_types: ``(n,)`` array of force-field type labels (any hashable
        scalar); ``None`` marks an atom the force field cannot type.
    :param charges: ``(n,)`` float array of partial charges.
    :param potential_file: bytes of the serialized force-field object (e.g. the
        OpenFF XML) -- kept as provenance on the potential node, *not* used as
        the coeff target when ``coeff_file`` is given.
    :param pair_style: LAMMPS pair style matching the force field.
    :param coeff_file: bytes of a LAMMPS-consumable coeff file (a data-file
        fragment with ``Pair Coeffs``/``Bond Coeffs``/``Angle Coeffs``/
        ``Dihedral Coeffs``/``Improper Coeffs`` sections, extracted from the
        engine's own LAMMPS export; see :func:`extract_coeff_sections`). When
        non-empty it becomes the content of the emitted potential node.
    :param bonded_types: optional mapping of bonded kind (``'bonds'`` /
        ``'angles'`` / ``'dihedrals'`` / ``'impropers'``) to a sequence of
        per-entry force-field labels for the *representative* molecule, in
        the order of :func:`representative_bonded_entries`. Entries the
        backend cannot type may be ``None`` (they default to type 1).
    """

    atom_types: np.ndarray
    charges: np.ndarray
    potential_file: bytes = b""
    pair_style: str = ""
    coeff_file: bytes = b""
    bonded_types: Any = None


#: A force-field backend: ``backend(structure, atoms, inference)`` called once
#: per similarity category with the representative molecule's atom indices.
ForceFieldBackend = Callable[
    [orm.StructureData, np.ndarray, topology.MoleculeInference], Any
]

#: Injectable registry of force-field backends, name -> callable.
FORCE_FIELD_BACKENDS: dict[str, ForceFieldBackend] = {}


def register_force_field(name: str, backend: ForceFieldBackend) -> None:
    """Register a force-field backend under ``name`` (replacing any existing one)."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"force-field name must be a non-empty string, got {name!r}")
    if not callable(backend):
        raise TypeError(
            f"force-field backend for {name!r} must be callable, got {backend!r}"
        )
    FORCE_FIELD_BACKENDS[name] = backend


DEFAULT_OPENFF_FORCE_FIELD = "openff-2.1.0"  # Sage


@functools.lru_cache(maxsize=None)
def _load_openff_force_field(ff_name: str):
    """Parse an OpenFF offxml force field. LAZY: imports openff-toolkit and reads the
    parameter file only on first use of a given name, then cached in-process."""
    from openff.toolkit import ForceField

    if not ff_name.endswith(".offxml"):
        ff_name = ff_name + ".offxml"
    return ForceField(ff_name)


def _openmm_data_path(rel: str) -> str:
    """Resolve ``rel`` against openmm's app-data dir (lazy import of openmm)."""
    import os

    import openmm.app.data

    return os.path.join(os.path.dirname(openmm.app.data.__file__), rel)


def _openmmforcefields_xml(name: str) -> str:
    """Resolve an XML shipped by the ``openmmforcefields`` package (GAFF2, CHARMM, ...)
    lazily via importlib.resources."""
    import importlib.resources

    return str(importlib.resources.files("openmmforcefields") / name)


@functools.lru_cache(maxsize=None)
def _load_foyer_force_field(ff_spec: str):
    """Build a Foyer ForceField. LAZY: imports foyer and parses the XML only on first
    use of a given spec, then cached in-process. ``ff_spec`` is a builtin foyer name
    (e.g. 'oplsaa'), a path/URL to an OpenMM XML file, a comma-separated list of such
    files, or 'openmm-data:<rel>' (resolved against openmm's app-data dir, optionally
    comma-separated)."""
    import foyer

    specs = [part.strip() for part in ff_spec.split(",")]
    resolved = [
        _openmm_data_path(part[len("openmm-data:") :])
        if part.startswith("openmm-data:")
        else part
        for part in specs
    ]
    if len(resolved) == 1 and not (
        resolved[0].endswith(".xml")
        or resolved[0].startswith(("http://", "https://", "/"))
    ):
        return foyer.Forcefield(name=resolved[0])
    return foyer.Forcefield(forcefield_files=resolved)


def get_force_field_backend(name: str) -> ForceFieldBackend:
    """Return the backend for ``name``.

    Exact registered names (``opls-aa``, ``trappe``, ``smirnoff``, plus anything added
    via :func:`register_force_field`) resolve directly. Dynamic families:

    - ``smirnoff`` / ``smirnoff:<ff>`` / ``openff:<ff>``: any OpenFF offxml (Sage
      ``openff-2.x``, Parsley ``openff-1.x``, ... shipped by ``openff-forcefields``);
      default ``openff-2.1.0``.
    - ``foyer:<spec>``: any OpenMM XML force field (foyer builtin name like ``oplsaa``,
      a path to an XML, ``openmm-data:<rel>`` for openmm's app-data dir,
      ``ommff:<xml>`` for the openmmforcefields package, e.g. GAFF2).
    - ``espaloma:<model>``: ML force field via ``openff-esp`` (best effort; register a
      custom backend with :func:`register_force_field` for full control).

    Engine packages and parameter files are imported/parsed LAZILY, only when the
    resolved backend is actually called (and cached in-process afterwards).

    :raises TypingError: if ``name`` matches nothing.
    """
    if name in FORCE_FIELD_BACKENDS:
        return FORCE_FIELD_BACKENDS[name]
    if name == "smirnoff" or name.startswith(("smirnoff:", "openff:")):
        ff = name.split(":", 1)[1] if ":" in name else DEFAULT_OPENFF_FORCE_FIELD
        return _make_openff_backend(ff)
    if name.startswith("foyer:"):
        return _make_foyer_backend(name.split(":", 1)[1])
    if name.startswith("espaloma:"):
        return _make_espaloma_backend(name.split(":", 1)[1] or "latest")
    raise TypingError(
        f"unknown force field {name!r}; registered: {sorted(FORCE_FIELD_BACKENDS)}; "
        "dynamic families: 'smirnoff[:<offxml-name>]' (default "
        f"{DEFAULT_OPENFF_FORCE_FIELD}), 'foyer:<builtin-or-xml-path>', 'espaloma:<model>'"
    )


# ---------------------------------------------------------------------------
# LAMMPS data-file coeff-section extraction (pure Python, standalone)
# ---------------------------------------------------------------------------


def _section_header(line: str) -> str | None:
    """Section name if ``line`` is a LAMMPS data-file section header, else None.

    Data-file section headers start with an uppercase letter and either end
    with ``Coeffs`` (coeff sections, optionally followed by a style comment,
    e.g. ``Pair Coeffs # lj/cut/coul/long``) or contain no digits at all
    (``Atoms # full``, ``Masses``, ``Bonds``, ...). Count lines, box bounds and
    entries all start with a digit (or a type label followed by numbers), so
    they are never mistaken for headers.
    """
    stripped = line.split("#", 1)[0].strip()
    if not stripped or not stripped[0].isalpha() or not stripped[0].isupper():
        return None
    tokens = stripped.split()
    if "Coeffs" in tokens:
        idx = tokens.index("Coeffs")
        return " ".join(tokens[: idx + 1])
    if not any(ch.isdigit() for ch in stripped):
        return tokens[0]
    return None


def extract_coeff_sections(text: str) -> dict[str, list[str]]:
    """Extract the ``* Coeffs`` sections of a LAMMPS data file.

    Pure-Python, standalone parser (no LAMMPS, no aiida): sections are
    whitespace-delimited blocks introduced by a header line such as
    ``Pair Coeffs`` or ``Bond Coeffs # harmonic``; entries are the
    comment-stripped, non-blank lines of the block. Returns a mapping of
    canonical section name (``'Pair Coeffs'``, ``'Bond Coeffs'``, ...) to the
    list of its entry lines (e.g. ``['1 0.1 1.0', '2 0.2 1.1']``), in file
    order. Sections without entries are dropped; non-coeff sections (Atoms,
    Masses, Bonds, ...) are ignored.
    """
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        header = _section_header(raw)
        if header is not None:
            current = header if header.endswith("Coeffs") else None
            if current is not None:
                sections.setdefault(current, [])
            continue
        stripped = raw.split("#", 1)[0].strip()
        if current is None or not stripped:
            continue
        sections[current].append(stripped)
    return {name: entries for name, entries in sections.items() if entries}


def render_coeff_file(
    sections: Mapping[str, Any],
    comment: str = "LAMMPS coefficient sections extracted from the force-field "
    "engine's LAMMPS export by aiida_lammps.typing",
) -> bytes:
    """Render extracted coeff sections as a LAMMPS-consumable coeff file.

    The output is a LAMMPS data-file fragment carrying only the given
    ``* Coeffs`` sections (in canonical data-file order), so it can be consumed
    where LAMMPS reads coeff sections (data file / ``bond_coeff * * <file>``
    style consumers). Returns bytes.
    """
    lines = [f"# {comment}"]
    ordered = [name for name in COEFF_SECTIONS if name in sections]
    ordered += [name for name in sections if name not in COEFF_SECTIONS]
    for name in ordered:
        entries = [str(e) for e in sections[name] if str(e).strip()]
        if not entries:
            continue
        lines.append("")
        lines.append(name)
        lines.append("")
        lines.extend(entries)
    lines.append("")
    return "\n".join(lines).encode()


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _element(structure, atom_index: int) -> str:
    """Element label of an atom (first symbol, or a parenthesized alloy list)."""
    kind = structure.get_kind(structure.sites[int(atom_index)].kind_name)
    symbols = tuple(kind.symbols)
    return symbols[0] if len(symbols) == 1 else "(" + ",".join(symbols) + ")"


def _norm_label(label: Any) -> Any:
    """Normalize a backend-returned label to a hashable Python scalar."""
    if label is None:
        return None
    if isinstance(label, np.generic):
        return label.item()
    return label


def _normalize_result(raw: Any, n_atoms: int, ff_name: str) -> ForceFieldResult:
    """Validate/normalize a backend return value (mapping or ForceFieldResult)."""
    if isinstance(raw, ForceFieldResult):
        result = raw
    elif isinstance(raw, Mapping):
        if "atom_types" not in raw:
            raise TypingError(
                f"force field {ff_name!r} backend returned a mapping without 'atom_types': {sorted(raw)}"
            )
        result = ForceFieldResult(
            atom_types=raw["atom_types"],
            charges=raw.get("charges"),
            potential_file=raw.get("potential_file") or b"",
            pair_style=raw.get("pair_style") or "",
            coeff_file=raw.get("coeff_file") or b"",
            bonded_types=raw.get("bonded_types"),
        )
    else:
        raise TypingError(
            f"force field {ff_name!r} backend returned an unsupported result of type "
            f"{type(raw).__name__}; expected a mapping with 'atom_types'/'charges' or a ForceFieldResult"
        )
    labels = np.asarray(result.atom_types, dtype=object).reshape(-1)
    if labels.shape != (n_atoms,):
        raise TypingError(
            f"force field {ff_name!r} backend returned {labels.shape[0]} atom type(s) for a "
            f"representative molecule of {n_atoms} atom(s)"
        )
    charges = (
        np.zeros(n_atoms, dtype=np.float64)
        if result.charges is None
        else np.asarray(result.charges, dtype=np.float64).reshape(-1)
    )
    if charges.shape != (n_atoms,):
        raise TypingError(
            f"force field {ff_name!r} backend returned {charges.shape[0]} charge(s) for a "
            f"representative molecule of {n_atoms} atom(s)"
        )
    potential_file = result.potential_file or b""
    if isinstance(potential_file, str):
        potential_file = potential_file.encode()
    coeff_file = result.coeff_file or b""
    if isinstance(coeff_file, str):
        coeff_file = coeff_file.encode()
    bonded_types = result.bonded_types
    if bonded_types is not None:
        if not isinstance(bonded_types, Mapping):
            raise TypingError(
                f"force field {ff_name!r} backend returned 'bonded_types' of type "
                f"{type(bonded_types).__name__}; expected a mapping of kind -> per-entry labels"
            )
        unknown = set(bonded_types) - set(topology.TOPOLOGY_KINDS)
        if unknown:
            raise TypingError(
                f"force field {ff_name!r} backend returned 'bonded_types' with unknown "
                f"kinds {sorted(unknown)}; expected a subset of {list(topology.TOPOLOGY_KINDS)}"
            )
    return ForceFieldResult(
        labels,
        charges,
        bytes(potential_file),
        result.pair_style or "",
        bytes(coeff_file),
        bonded_types,
    )


# ---------------------------------------------------------------------------
# bonded-topology entries of a representative molecule
# ---------------------------------------------------------------------------


def _kind_entries(
    inference: topology.MoleculeInference, derived, kind: str
) -> np.ndarray:
    """Global connectivity entries of one kind (bonds from the inference,
    angles/dihedrals/impropers from the derived topology)."""
    if kind == "bonds":
        return inference.bonds
    return getattr(derived, kind)


def representative_bonded_entries(
    inference, derived, kind: str, atoms
) -> list[tuple[int, tuple]]:
    """The derived entries of ``kind`` that lie inside the representative molecule.

    Returns a list of ``(global_entry_index, entry)`` in global entry order --
    the order a backend must use for the per-entry labels of
    ``ForceFieldResult.bonded_types[kind]`` so the calcfunction can back-map
    them onto every molecule of the category.
    """
    member = {int(a) for a in atoms}
    entries = _kind_entries(inference, derived, kind)
    return [
        (idx, tuple(int(x) for x in entry))
        for idx, entry in enumerate(entries)
        if all(int(x) in member for x in entry)
    ]


def _copy_structure(structure: orm.StructureData) -> orm.StructureData:
    """Content-identical copy of a structure (new node, same arrays and kinds)."""
    copy = orm.StructureData(cell=structure.cell, pbc=structure.pbc)
    for name in structure.get_arraynames():
        copy.set_array(name, np.array(structure.get_array(name), copy=True))
    for site in structure.sites:
        kind = structure.get_kind(site.kind_name)
        copy.append_atom(
            position=list(site.position),
            symbols=list(kind.symbols),
            weights=list(kind.weights),
            mass=kind.mass,
            name=kind.name,
            properties=dict(getattr(kind, "properties", {}) or {}),
        )
    return copy


def _build_typed_structure(
    structure: orm.StructureData, typing: np.ndarray, atom_labels: list
) -> orm.StructureData:
    """New StructureData with all input arrays plus rebuilt, typed kinds.

    Each kind is renamed to ``<old kind name>_<lammps_type>`` and gains the
    ``lammps_type`` (the force-field label string, e.g. ``'CT'``) and
    ``potential_symbol`` (the element symbol, kept for the species check)
    properties, preserving any pre-existing kind properties.
    """
    typed = orm.StructureData(cell=structure.cell, pbc=structure.pbc)
    for name in structure.get_arraynames():
        typed.set_array(name, np.array(structure.get_array(name), copy=True))
    used_names: set[str] = set()
    for i, site in enumerate(structure.sites):
        kind = structure.get_kind(site.kind_name)
        type_id = int(typing[i])
        name = f"{kind.name}_{type_id}"
        suffix = 1
        while name in used_names:  # paranoia: keep kind names unique
            name = f"{kind.name}_{type_id}_{suffix}"
            suffix += 1
        used_names.add(name)
        properties = dict(getattr(kind, "properties", {}) or {})
        properties[KIND_LAMMPS_TYPE_KEY] = str(atom_labels[i])
        # potential_symbol stays the ELEMENT (species check); keep a user-set one
        if KIND_POTENTIAL_SYMBOL_KEY not in properties:
            properties[KIND_POTENTIAL_SYMBOL_KEY] = str(kind.symbols[0])
        typed.append_atom(
            position=list(site.position),
            symbols=list(kind.symbols),
            weights=list(kind.weights),
            mass=kind.mass,
            name=name,
            properties=properties,
        )
    return typed


def _make_potential(
    ff_name: str,
    potential_file: bytes,
    pair_style: str,
    structure: orm.StructureData,
    label_to_id: dict,
    coeff_file: bytes = b"",
    bonded_type_labels: dict | None = None,
) -> LammpsPotentialData:
    """Wrap the force-field output in a ``LammpsPotentialData`` carrier node.

    When the backend extracted a LAMMPS coeff file, the node content is that
    coeff file (the ``pair_coeff``/``bond_coeff`` target) and the serialized
    force-field object is stored under the ``force_field_source`` attribute as
    provenance. Otherwise the node content is the serialized force-field file
    itself, as before.
    """
    if coeff_file:
        content = bytes(coeff_file)
        filename = f"{ff_name}.coeffs.dat"
    else:
        content = potential_file or (
            f"# force field {ff_name!r} (backend emitted no file)\n".encode()
        )
        filename = f"{ff_name}.ff"
    node = LammpsPotentialData(io.BytesIO(content), filename=filename)
    node.base.attributes.set(KEY_PAIR_STYLE, pair_style or _default_pair_style(ff_name))
    node.base.attributes.set(
        KEY_SPECIES,
        sorted({_element(structure, i) for i in range(len(structure.sites))}),
    )
    node.base.attributes.set(KEY_MODEL_FAMILY, "forcefield")
    # carrier node for the FF file: the stored verdict is never trusted (the
    # calculation re-scans the stored file), so this is informational only
    node.base.attributes.set(KEY_SCAN_VERDICT, "allow")
    node.base.attributes.set(
        KEY_TYPE_LABELS,
        {str(type_id): str(label) for label, type_id in label_to_id.items()},
    )
    if coeff_file and potential_file:
        # provenance only: the serialized FF object is NOT the coeff target
        node.base.attributes.set(
            KEY_FF_SOURCE, bytes(potential_file).decode("utf-8", errors="replace")
        )
    if bonded_type_labels:
        node.base.attributes.set(KEY_BONDED_TYPE_LABELS, bonded_type_labels)
    return node


# ---------------------------------------------------------------------------
# typing core
# ---------------------------------------------------------------------------


def _typing_impl(structure: orm.StructureData, ff_name: str) -> dict:
    """Implementation of :func:`lammps_typing` (plain function, no process machinery)."""
    backend = get_force_field_backend(ff_name)

    # presence of a 'typing' array prevents typing: pass through untouched
    if TYPING_ARRAY in structure.get_arraynames():
        return {"structure": _copy_structure(structure)}

    if topology.BONDS_ARRAY not in structure.get_arraynames():
        raise TypingError(
            "lammps.typing requires the structure to carry a 'bonds' named array "
            "(Mx2, 0-based atom index pairs); bonds are user input only and are "
            "never inferred from coordinates"
        )

    inference = topology.infer_molecules(structure)
    grouping = topology.group_molecules_by_similarity(structure, inference)
    n_atoms = len(structure.sites)
    n_molecules = len(inference.components)

    # bonded topology derived from the bonds graph (paths of length 2/3/4)
    derived = topology.derive_topology(inference.bonds, n_atoms)
    kind_entries = {
        kind: _kind_entries(inference, derived, kind)
        for kind in topology.TOPOLOGY_KINDS
    }
    entry_index = {
        kind: {
            topology.canonical_key(kind, entry): idx
            for idx, entry in enumerate(entries)
        }
        for kind, entries in kind_entries.items()
    }

    atom_labels: list = [None] * n_atoms
    charges = np.zeros(n_atoms, dtype=np.float64)
    potential_file = b""
    pair_style = ""
    coeff_file = b""
    # per-kind global per-entry FF labels (None = not provided by the backend)
    bonded_labels: dict[str, list] = {
        kind: [None] * len(kind_entries[kind]) for kind in topology.TOPOLOGY_KINDS
    }

    # one force-field call per similarity category, on the representative
    for category in range(len(grouping.representatives)):
        rep = int(grouping.representatives[category])
        atoms = inference.components[rep]
        result = _normalize_result(
            backend(structure, atoms, inference), len(atoms), ff_name
        )
        if not potential_file and result.potential_file:
            potential_file = result.potential_file
        if not pair_style and result.pair_style:
            pair_style = result.pair_style
        if not coeff_file and result.coeff_file:
            coeff_file = result.coeff_file
        local_of = {int(a): r for r, a in enumerate(atoms)}
        # back-map the representative's per-atom results to every category member
        for molecule in range(n_molecules):
            if int(grouping.category_ids[molecule]) != category:
                continue
            mapping = grouping.mappings[molecule]
            for r in range(len(atoms)):
                atom = int(mapping[r])
                atom_labels[atom] = _norm_label(result.atom_types[r])
                charges[atom] = float(result.charges[r])
            # back-map the representative's per-entry bonded-type labels
            if result.bonded_types:
                for kind in topology.TOPOLOGY_KINDS:
                    seq = result.bonded_types.get(kind)
                    if seq is None:
                        continue
                    rep_entries = representative_bonded_entries(
                        inference, derived, kind, atoms
                    )
                    if len(seq) != len(rep_entries):
                        raise TypingError(
                            f"force field {ff_name!r} backend returned {len(seq)} {kind} "
                            f"type label(s) for a representative molecule with "
                            f"{len(rep_entries)} {kind} entries"
                        )
                    for (_global_idx, entry), label in zip(rep_entries, seq):
                        mapped = [int(mapping[local_of[int(g)]]) for g in entry]
                        key = topology.canonical_key(kind, mapped)
                        j = entry_index[kind].get(key)
                        if j is None:
                            raise TypingError(
                                f"force field {ff_name!r} backend returned a {kind} type "
                                f"for atoms {mapped}, which is not a derived {kind} entry"
                            )
                        bonded_labels[kind][j] = _norm_label(label)

    untyped = [i for i, label in enumerate(atom_labels) if label is None]
    if untyped:
        alternative = "opls-aa" if ff_name == "smirnoff" else "smirnoff"
        named = ", ".join(f"{i} ({_element(structure, i)})" for i in untyped)
        raise TypingError(
            f"force field {ff_name!r} could not type {len(untyped)} atom(s): {named}; "
            f"try the {alternative!r} force field instead, or supply your own 'typing' "
            "array on the structure to skip typing"
        )

    # global 1-based type ids in order of first appearance over the atoms, so
    # typing[i] matches the atom-type number the structure.dat writer assigns
    label_to_id: dict = {}
    typing = np.empty(n_atoms, dtype=np.int64)
    for i, label in enumerate(atom_labels):
        if label not in label_to_id:
            label_to_id[label] = len(label_to_id) + 1
        typing[i] = label_to_id[label]

    # per-kind bonded type ids: 1-based, in order of first appearance over the
    # derived entries, so they match the type columns of the Bonds/Angles/...
    # sections of structure.dat and of the backend-emitted coeff sections.
    # Kinds the backend could not type fall back to a user-supplied type array
    # when present, else to all-1 (the documented default).
    bonded_type_arrays: dict[str, np.ndarray] = {}
    bonded_type_labels: dict[str, dict] = {}
    for kind in topology.TOPOLOGY_KINDS:
        entries = kind_entries[kind]
        labels = bonded_labels[kind]
        type_array = topology.TOPOLOGY_TYPE_ARRAYS[kind]
        if any(label is not None for label in labels):
            kind_label_to_id: dict = {}
            ids = np.ones(len(entries), dtype=np.int64)
            for i, label in enumerate(labels):
                if label is None:
                    continue  # untyped entry -> default type 1
                if label not in kind_label_to_id:
                    kind_label_to_id[label] = len(kind_label_to_id) + 1
                ids[i] = kind_label_to_id[label]
            bonded_type_arrays[kind] = ids
            bonded_type_labels[kind] = {
                str(type_id): str(label) for label, type_id in kind_label_to_id.items()
            }
        elif type_array in structure.get_arraynames():
            bonded_type_arrays[kind] = np.asarray(
                structure.get_array(type_array), dtype=np.int64
            ).reshape(-1)
        else:
            bonded_type_arrays[kind] = np.ones(len(entries), dtype=np.int64)

    typed = _build_typed_structure(structure, typing, atom_labels)
    typed.set_array(TYPING_ARRAY, typing)
    typed.set_array(CHARGES_ARRAY, charges)
    typed.set_array(
        topology.MOLECULE_IDS_ARRAY, np.asarray(inference.molecule_ids, dtype=np.int64)
    )
    for kind in topology.TOPOLOGY_KINDS:
        typed.set_array(
            topology.TOPOLOGY_ARRAYS[kind],
            np.asarray(kind_entries[kind], dtype=np.int64),
        )
        typed.set_array(topology.TOPOLOGY_TYPE_ARRAYS[kind], bonded_type_arrays[kind])
    potential = _make_potential(
        ff_name,
        potential_file,
        pair_style,
        structure,
        label_to_id,
        coeff_file=coeff_file,
        bonded_type_labels=bonded_type_labels or None,
    )
    return {"structure": typed, "potential": potential}


@calcfunction
def lammps_typing(
    structure: orm.StructureData, force_field: orm.Str = DEFAULT_FORCE_FIELD
) -> dict:
    """Type a molecular structure with a force field, grouped by similarity.

    :param structure: a StructureData carrying a ``bonds`` named array (Mx2,
        0-based index pairs). Skipped entirely when it already carries a
        ``typing`` array.
    :param force_field: name of the force field to apply (default
        ``'opls-aa'``); one of the registered :data:`FORCE_FIELD_BACKENDS`
        (``'opls-aa'`` via Foyer, ``'smirnoff'`` via OpenFF, ``'trappe'``).
    :returns: ``{'structure': typed StructureData, 'potential':
        LammpsPotentialData with the force-field file}``; only ``'structure'``
        (a copy with the typing unchanged) when the input was already typed.
        The typed structure additionally carries the derived
        ``angles``/``dihedrals``/``impropers`` arrays and the
        ``bond_types``/``angle_types``/``dihedral_types``/``improper_types``
        arrays (1-based ids, from the FF handlers when the backend provides
        them, else 1). When the backend extracted a LAMMPS coeff file, the
        potential node content is that coeff file and the serialized FF is
        kept under the ``force_field_source`` attribute.
    :raises TypingError: on unknown force field, missing ``bonds`` array, or
        atoms the force field cannot type (the error names the atoms and
        suggests the alternative force field).
    """
    return _typing_impl(structure, force_field.value)


# ---------------------------------------------------------------------------
# bundled backends (optional dependencies are lazy-imported inside the functions)
# ---------------------------------------------------------------------------


def _serialize_force_field(obj, hints=("to_xml", "to_string")) -> bytes:
    """Best-effort serialization of a force-field object to bytes."""
    for hint in hints:
        fn = getattr(obj, hint, None)
        if callable(fn):
            serialized = _try_serialize(fn)
            if serialized is not None:
                return serialized
    return b""


def _try_serialize(fn) -> bytes | None:
    """Call ``fn()`` and return its output as bytes, or None on any failure."""
    out = None
    with contextlib.suppress(Exception):
        out = fn()
    if isinstance(out, str):
        return out.encode()
    if isinstance(out, bytes | bytearray):
        return bytes(out)
    return None


def _representative_parmed(structure, atoms, inference):
    """parmed ``Structure`` of a representative molecule with full topology.

    Built from the ``bonds`` array plus the angles/dihedrals/impropers derived
    from it (parmed does not perceive them from bonds alone), so the force
    field can type every bonded term. Lazy import of parmed (a Foyer
    dependency).
    """
    import parmed as pmd
    from parmed.periodic_table import AtomicNum, Mass

    atoms = [int(a) for a in atoms]
    local = {a: k for k, a in enumerate(atoms)}
    member = set(atoms)
    positions = np.asarray(inference.unwrapped_positions)[atoms]
    struct = pmd.Structure()
    for a, pos in zip(atoms, positions):
        symbol = _element(structure, a)
        try:
            atomic_number = int(AtomicNum[symbol])
        except KeyError:
            atomic_number = 0
        try:
            mass = float(Mass[symbol])
        except KeyError:
            mass = 0.0
        atom = pmd.Atom(name=symbol, atomic_number=atomic_number, mass=mass)
        atom.xx, atom.xy, atom.xz = (float(v) for v in pos)
        struct.add_atom(atom, resname="MOL", resnum=1)
    for i, j in inference.bonds:
        i, j = int(i), int(j)
        if i in member and j in member:
            struct.bonds.append(
                pmd.Bond(struct.atoms[local[i]], struct.atoms[local[j]])
            )
    n_atoms = len(structure.sites)
    derived = topology.derive_topology(inference.bonds, n_atoms)
    for entry in derived.angles:
        if all(int(x) in member for x in entry):
            struct.angles.append(
                pmd.Angle(*[struct.atoms[local[int(x)]] for x in entry])
            )
    for entry in derived.dihedrals:
        if all(int(x) in member for x in entry):
            struct.dihedrals.append(
                pmd.Dihedral(*[struct.atoms[local[int(x)]] for x in entry])
            )
    for entry in derived.impropers:
        if all(int(x) in member for x in entry):
            struct.impropers.append(
                pmd.Improper(*[struct.atoms[local[int(x)]] for x in entry])
            )
    struct.coordinates = np.asarray(positions, dtype=np.float64)
    return struct, derived


def _parmed_term_label(term) -> str | None:
    """Force-field label of a typed parmed term (``.type``), or None if untyped."""
    ptype = getattr(term, "type", None)
    if ptype is None:
        return None
    for attr in ("smirks", "name", "id"):
        value = getattr(ptype, attr, None)
        if value:
            return str(value)
    return str(ptype)


def _parmed_bonded_types(typed, inference, derived, atoms) -> dict[str, list]:
    """Per-entry FF labels of a typed parmed structure, in derived order."""
    atoms = [int(a) for a in atoms]
    term_lists = {
        "bonds": list(typed.bonds),
        "angles": list(typed.angles),
        "dihedrals": [d for d in typed.dihedrals if not getattr(d, "improper", False)],
        "impropers": list(typed.impropers),
    }
    bonded: dict[str, list] = {}
    for kind, terms in term_lists.items():
        label_by_key: dict = {}
        for term in terms:
            indices = [int(a.idx) for a in term.atoms]
            key = topology.canonical_key(kind, [atoms[i] for i in indices])
            label_by_key[key] = _parmed_term_label(term)
        rep_entries = representative_bonded_entries(inference, derived, kind, atoms)
        bonded[kind] = [
            label_by_key.get(topology.canonical_key(kind, entry))
            for _global_idx, entry in rep_entries
        ]
    return bonded


def _lammps_data_text_from_parmed(struct) -> str:
    """Export a parmed Structure to LAMMPS data-file text (best effort)."""
    from parmed.lammps import LammpsDataFile

    buf = io.StringIO()
    with contextlib.suppress(Exception):
        LammpsDataFile.write(struct, buf)
        return buf.getvalue()
    with contextlib.suppress(Exception):
        LammpsDataFile.from_structure(struct).write(buf)
        return buf.getvalue()
    import os
    import tempfile

    fd, path = tempfile.mkstemp(suffix=".data")
    os.close(fd)
    try:
        struct.save(path, format="lammps")
        with open(path, encoding="utf8") as handle:
            return handle.read()
    finally:
        os.unlink(path)


def _backend_foyer(
    structure, atoms, inference, ff_spec: str = "oplsaa"
) -> ForceFieldResult:
    """Any OpenMM-XML force field via Foyer (lazy import; ``[typing]`` extra).

    ``ff_spec`` is a builtin foyer name (``oplsaa``) or a path to an OpenMM XML
    force-field file (e.g. amber14/ff14SB, charmm36, dreiding, uff from the openmm
    data dir). The representative molecule is built as a parmed Structure carrying
    the bonds plus the derived angles/dihedrals/impropers, so Foyer types every
    bonded term. The typed structure is exported to a LAMMPS data file and the
    ``* Coeffs`` sections are extracted into the coeff file (best effort, lazy);
    the serialized force field remains the provenance attribute.
    """
    try:
        import foyer  # noqa: F401  (import check; the object comes from the cached loader)
    except ImportError as exc:
        raise TypingError(
            f"force field {ff_spec!r} (foyer) requires the optional 'foyer' package; install "
            "the typing extra (`pip install 'aiida-lammps[typing]'`) into the Python "
            "environment of the profile running this calcfunction (the daemon profile for "
            "daemon workers)"
        ) from exc
    parmed_molecule, derived = _representative_parmed(structure, atoms, inference)
    force_field = _load_foyer_force_field(ff_spec)
    try:
        typed = force_field.apply(parmed_molecule)
    except Exception as exc:
        raise TypingError(
            f"force field {ff_spec!r} (foyer) could not type the representative molecule "
            f"(atoms {[int(a) for a in atoms]}): {exc}; try the 'smirnoff' force field instead"
        ) from exc
    labels = [
        None if getattr(atom, "type", None) is None else str(atom.type.name)
        for atom in typed.atoms
    ]
    charges = np.asarray(
        [float(getattr(atom, "charge", 0.0) or 0.0) for atom in typed.atoms],
        dtype=np.float64,
    )
    # coeff file: extract the * Coeffs sections of the engine's LAMMPS export
    # (lazy and best effort: a missing export engine never fails typing)
    coeff_file = b""
    with contextlib.suppress(Exception):
        sections = extract_coeff_sections(_lammps_data_text_from_parmed(typed))
        if sections:
            coeff_file = render_coeff_file(sections)
    bonded_types = _parmed_bonded_types(typed, inference, derived, atoms)
    return ForceFieldResult(
        np.asarray(labels, dtype=object),
        charges,
        _serialize_force_field(force_field),
        "",  # pair style falls back to _default_pair_style(ff_name)
        coeff_file=coeff_file,
        bonded_types=bonded_types,
    )


_BOND_ORDER_TO_RDKIT = {1.0: "SINGLE", 2.0: "DOUBLE", 3.0: "TRIPLE"}


def _representative_rdkit(structure, atoms, inference):
    """RDKit molecule of a representative molecule built from the bonds array."""
    from rdkit import Chem

    atoms = [int(a) for a in atoms]
    local = {a: k for k, a in enumerate(atoms)}
    rw_mol = Chem.RWMol()
    for a in atoms:
        rw_mol.AddAtom(Chem.Atom(_element(structure, a)))
    for (i, j), order in zip(inference.bonds, inference.bond_orders):
        i, j = int(i), int(j)
        if i in local and j in local:
            bond_type = getattr(
                Chem.BondType, _BOND_ORDER_TO_RDKIT.get(float(order), "SINGLE")
            )
            rw_mol.AddBond(local[i], local[j], bond_type)
    mol = rw_mol.GetMol()
    Chem.SanitizeMol(mol, catchErrors=True)  # best effort; bonds are user input
    return mol


def _backend_openff_smirnoff(
    structure, atoms, inference, ff_name: str = DEFAULT_OPENFF_FORCE_FIELD
) -> ForceFieldResult:
    """Any SMIRNOFF offxml via the OpenFF toolkit (lazy import; ``[typing]`` extra).

    ``ff_name`` is any offxml shipped by ``openff-forcefields`` (Sage ``openff-2.x``,
    Parsley ``openff-1.x``, ...) or a path to one; default Sage ``openff-2.1.0``.
    """
    try:
        from openff.toolkit import Molecule  # noqa: F401
    except ImportError as exc:
        raise TypingError(
            f"force field {ff_name!r} (smirnoff) requires the optional 'openff-toolkit' and "
            "'openff-forcefields' packages; install the typing extra "
            "(`pip install 'aiida-lammps[typing]'`) into the Python environment of the "
            "profile running this calcfunction (the daemon profile for daemon workers)"
        ) from exc
    rdkit_mol = _representative_rdkit(structure, atoms, inference)
    molecule = Molecule.from_rdkit(rdkit_mol, allow_undefined_stereo=True)
    force_field = _load_openff_force_field(ff_name)
    openff_topology = molecule.to_topology()

    # per-atom vdW SMIRKS label; atoms covered by no match stay None (untyped)
    label_by_atom: dict[int, str] = {}
    vdw_handler = force_field.get_parameter_handler("vdW")
    for indices, parameter in vdw_handler.find_matches(openff_topology).items():
        for i in indices:
            label_by_atom[int(i)] = parameter.smirks
    labels = [label_by_atom.get(i) for i in range(molecule.n_atoms)]

    system = force_field.create_openmm_system(openff_topology)
    charges = np.zeros(molecule.n_atoms, dtype=np.float64)
    for force in system.getForces():
        if force.__class__.__name__ == "NonbondedForce":
            for i in range(force.getNumParticles()):
                charge, _sigma, _epsilon = force.getParticleParameters(i)
                charges[i] = charge / charge.unit  # elementary charges

    # per-entry bonded types from the Bond/Angle/Dihedral/Improper handlers,
    # aligned with the derived entries of the representative molecule
    atoms = [int(a) for a in atoms]
    derived = topology.derive_topology(inference.bonds, len(structure.sites))
    bonded_types: dict[str, list] = {}
    for kind, handler_name in (
        ("bonds", "Bond"),
        ("angles", "Angle"),
        ("dihedrals", "Dihedral"),
        ("impropers", "Improper"),
    ):
        label_by_key: dict = {}
        matches = {}
        with contextlib.suppress(Exception):
            handler = force_field.get_parameter_handler(handler_name)
            matches = handler.find_matches(openff_topology)
        for indices, parameter in matches.items():
            key = topology.canonical_key(kind, [atoms[int(i)] for i in indices])
            label_by_key[key] = str(parameter.smirks)
        rep_entries = representative_bonded_entries(inference, derived, kind, atoms)
        bonded_types[kind] = [
            label_by_key.get(topology.canonical_key(kind, entry))
            for _global_idx, entry in rep_entries
        ]

    # coeff file: extract the * Coeffs sections of the engine's own LAMMPS
    # export (openff-interchange Interchange.to_lammps); lazy and best effort
    coeff_file = b""
    with contextlib.suppress(Exception):
        import os
        import tempfile

        from openff.interchange import Interchange

        try:
            interchange = Interchange.from_smirnoff(
                force_field=force_field, topology=openff_topology
            )
        except TypeError:
            interchange = Interchange.from_smirnoff(force_field, openff_topology)
        fd, path = tempfile.mkstemp(suffix=".data")
        os.close(fd)
        try:
            interchange.to_lammps(path)
            with open(path, encoding="utf8") as handle:
                sections = extract_coeff_sections(handle.read())
            if sections:
                coeff_file = render_coeff_file(sections)
        finally:
            os.unlink(path)
    return ForceFieldResult(
        np.asarray(labels, dtype=object),
        charges,
        _serialize_force_field(force_field),
        "",  # pair style falls back to _default_pair_style(ff_name)
        coeff_file=coeff_file,
        bonded_types=bonded_types,
    )


def _parse_mol2_atoms(text: str) -> list[tuple[str, float]]:
    """(gaff atom type, charge) per atom from a mol2 ``@<TRIPOS>ATOM`` block, in order."""
    lines = text.splitlines()
    try:
        start = (
            next(i for i, ln in enumerate(lines) if ln.strip() == "@<TRIPOS>ATOM") + 1
        )
    except StopIteration:
        raise TypingError(
            "antechamber produced no @<TRIPOS>ATOM block in the mol2 output"
        )
    out = []
    for ln in lines[start:]:
        if ln.strip().startswith("@<TRIPOS>"):
            break
        parts = ln.split()
        if len(parts) >= 8:
            out.append((parts[4], float(parts[7])))
    return out


def _backend_gaff_bcc(
    structure,
    atoms,
    inference,
    gaff_version: str = "gaff-2.4.xml",
    charge_method: str = "bcc",
) -> ForceFieldResult:
    """GAFF2 WITH per-molecule charges via AmberTools (lazy; needs ``antechamber`` and
    ``parmchk2`` on PATH — install AmberTools via conda; parmed optional, for coeffs).

    Pipeline: RDKit molecule from the bonds array (3D coords from the unwrapped
    representative) -> PDB -> ``antechamber -at gaff2 -c <charge_method>`` -> mol2 with
    GAFF types + AM1-BCC/RESP charges -> ``parmchk2`` -> frcmod -> parmed LAMMPS export ->
    coeff sections. Unlike the bare-XML ``gaff`` aliases, this yields real charges.
    """
    import shutil
    import subprocess
    import tempfile

    antechamber = shutil.which("antechamber")
    parmchk2 = shutil.which("parmchk2")
    if not antechamber or not parmchk2:
        raise TypingError(
            f"force field 'gaff-bcc' requires AmberTools on PATH (antechamber, parmchk2); "
            "install via `conda install -c conda-forge ambertools`. For charge-free GAFF "
            "use the 'gaff'/'gaff2' aliases (bare XML, q=0) instead."
        )
    from rdkit import Chem

    atoms = [int(a) for a in atoms]
    rdkit_mol = _representative_rdkit(structure, atoms, inference)
    conf = Chem.Conformer(len(atoms))
    unwrapped = inference.unwrapped_positions
    for k, a in enumerate(atoms):
        conf.SetAtomPosition(k, [float(x) for x in unwrapped[a]])
    rdkit_mol.RemoveAllConformers()
    rdkit_mol.AddConformer(conf)
    gaff_at = "gaff2" if "2" in gaff_version else "gaff"

    with tempfile.TemporaryDirectory() as td:
        pdb_path = f"{td}/rep.pdb"
        mol2_path = f"{td}/rep.mol2"
        frcmod_path = f"{td}/rep.frcmod"
        Chem.MolToPDBFile(rdkit_mol, pdb_path)
        res = subprocess.run(
            [
                antechamber,
                "-i",
                pdb_path,
                "-fi",
                "pdb",
                "-o",
                mol2_path,
                "-fo",
                "mol2",
                "-c",
                charge_method,
                "-at",
                gaff_at,
                "-nc",
                "0",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not os.path.exists(mol2_path):
            raise TypingError(
                f"antechamber failed (rc={res.returncode}): {res.stderr[-500:]}"
            )
        subprocess.run(
            [
                parmchk2,
                "-i",
                mol2_path,
                "-f",
                "mol2",
                "-o",
                frcmod_path,
                "-s",
                "2" if gaff_at == "gaff2" else "1",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        with open(mol2_path, encoding="utf8") as handle:
            typed_atoms = _parse_mol2_atoms(handle.read())
        if len(typed_atoms) != len(atoms):
            raise TypingError(
                f"antechamber returned {len(typed_atoms)} atoms for a {len(atoms)}-atom "
                "representative; atom order was not preserved"
            )
        labels = [t for t, _q in typed_atoms]
        charges = np.asarray([q for _t, q in typed_atoms], dtype=np.float64)
        # coeff file: parmed AMBER -> LAMMPS export, best effort (parmed optional)
        coeff_file = b""
        with contextlib.suppress(Exception):
            import parmed

            struct = parmed.load_file(mol2_path)
            struct.load_parameters(parmed.load_file(frcmod_path))
            sections = extract_coeff_sections(_lammps_data_text_from_parmed(struct))
            if sections:
                coeff_file = render_coeff_file(sections)
        return ForceFieldResult(
            np.asarray(labels, dtype=object),
            charges,
            open(mol2_path, "rb").read(),  # charged mol2 as provenance
            "",  # pair style falls back to _default_pair_style -> lj/cut/coul/long for *-bcc
            coeff_file=coeff_file,
            bonded_types=None,  # frcmod->bonded labels conversion is a documented follow-up
        )


def _backend_trappe(structure, atoms, inference) -> ForceFieldResult:
    """TraPPE united-atom typing: label = element + bond count, q = 0 (no extra deps).

    .. note::
        TraPPE ships no engine LAMMPS export here, so this backend emits no
        coeff file (``coeff_file`` stays empty) and the potential node content
        remains the generated comment header -- the shipped-parameter table
        is a known gap, documented in the topics docs. The label scheme
        (element + bond count, e.g. ``'C3'`` = CH3) is unchanged.
    """
    atoms = [int(a) for a in atoms]
    member = set(atoms)
    degree = dict.fromkeys(atoms, 0)
    for i, j in inference.bonds:
        i, j = int(i), int(j)
        if i in member and j in member:
            degree[i] += 1
            degree[j] += 1
    labels = [f"{_element(structure, a)}{degree[a]}" for a in atoms]  # e.g. 'C3' = CH3
    charges = np.zeros(len(atoms), dtype=np.float64)  # united-atom TraPPE: q = 0
    lines = [
        "# TraPPE united-atom parameters generated by aiida_lammps.typing",
        "# type label = element + number of bonds (united atom); all charges are 0",
        *[f"# {label}" for label in sorted(set(labels))],
    ]
    return ForceFieldResult(
        np.asarray(labels, dtype=object),
        charges,
        ("\n".join(lines) + "\n").encode(),
        "lj/cut",
    )


def _make_openff_backend(ff_name: str) -> ForceFieldBackend:
    def backend(structure, atoms, inference):
        return _backend_openff_smirnoff(structure, atoms, inference, ff_name=ff_name)

    return backend


def _make_foyer_backend(ff_spec: str) -> ForceFieldBackend:
    def backend(structure, atoms, inference):
        return _backend_foyer(structure, atoms, inference, ff_spec=ff_spec)

    return backend


def _make_gaff_bcc_backend(gaff_version: str, charge_method: str) -> ForceFieldBackend:
    def backend(structure, atoms, inference):
        return _backend_gaff_bcc(
            structure,
            atoms,
            inference,
            gaff_version=gaff_version,
            charge_method=charge_method,
        )

    return backend


def _make_espaloma_backend(model: str) -> ForceFieldBackend:
    def backend(structure, atoms, inference):
        try:
            import espaloma as esp  # noqa: F401
            from openff.interchange import Interchange  # noqa: F401
            from openff.toolkit import Molecule  # noqa: F401
        except ImportError as exc:
            raise TypingError(
                f"force field 'espaloma:{model}' requires the optional 'espaloma' package "
                "(`pip install openff-esp`); it is best-effort — for full control register a "
                "custom backend with register_force_field('espaloma', ...)"
            ) from exc
        raise TypingError(
            f"force field 'espaloma:{model}': build an Interchange from the espaloma graph and "
            "register it via register_force_field (see docs/source/topics/system_presets.md); "
            "the bundled smirnoff/foyer backends cover Sage/Parsley/OPLS-AA/AMBER/CHARMM/UFF"
        )

    return backend


# --- bundled force-field registry -------------------------------------------------
# Names resolve to backend factories; the parameter files themselves are parsed lazily
# on first use (see _load_openff_force_field / _load_foyer_force_field) and cached
# in-process. Versioned offxml names depend on the installed openff-forcefields package;
# 'openmm-data:' specs depend on the installed openmm package. Using a name whose files
# are absent raises a clear error at typing time.
register_force_field("opls-aa", _make_foyer_backend("oplsaa"))
register_force_field("oplsaa", _make_foyer_backend("oplsaa"))
register_force_field("smirnoff", _make_openff_backend(DEFAULT_OPENFF_FORCE_FIELD))
register_force_field("sage", _make_openff_backend("openff-2.2.1"))
for _v in ("2.2.1", "2.2.0", "2.1.0", "2.0.0"):
    register_force_field(f"smirnoff-{_v}", _make_openff_backend(f"openff-{_v}"))
    register_force_field(f"openff-{_v}", _make_openff_backend(f"openff-{_v}"))
register_force_field("parsley", _make_openff_backend("openff-1.5.1"))
for _v in ("1.5.1", "1.4.0"):
    register_force_field(f"smirnoff-{_v}", _make_openff_backend(f"openff-{_v}"))
register_force_field(
    "amber14",
    _make_foyer_backend(
        "openmm-data:amber14/protein.ff14SB.xml,openmm-data:amber14/tip3p.xml"
    ),
)
# uff/dreiding ARE registered: q=0 is the honest, intended result for the nonpolar /
# organometallic systems they cover (pair style lj/cut, atom_style molecular presets).
# Bare GAFF XML is NOT registered (GAFF implies charges; use the gaff-bcc family instead);
# it stays reachable explicitly via foyer:ommff:gaff-2.4.xml.
register_force_field("uff", _make_foyer_backend("openmm-data:uff.xml"))
register_force_field("dreiding", _make_foyer_backend("openmm-data:dreiding.xml"))
register_force_field("charmm36", _make_foyer_backend("openmm-data:charmm36.xml"))
register_force_field("charmm36m", _make_foyer_backend("openmm-data:charmm36m.xml"))
register_force_field("amber03", _make_foyer_backend("openmm-data:amber03.xml"))
register_force_field("amber10", _make_foyer_backend("openmm-data:amber10.xml"))
register_force_field("amber99sb", _make_foyer_backend("openmm-data:amber99sb.xml"))
register_force_field(
    "amber99sbildn", _make_foyer_backend("openmm-data:amber99sbildn.xml")
)
# NOTE: amoeba2013/eef1/absinth in openmm's data dir are polarizable or implicit-solvent
# FFs with no plain-LJ LAMMPS equivalent — deliberately NOT registered.
register_force_field("smirnoff99frosst", _make_openff_backend("smirnoff99Frosst"))
# GAFF2 with real charges via AmberTools; the bare openmmforcefields XML (q=0) is NOT
# registered — see the note above.
register_force_field("gaff-bcc", _make_gaff_bcc_backend("gaff-2.4.xml", "bcc"))
register_force_field("gaff2-bcc", _make_gaff_bcc_backend("gaff-2.4.xml", "bcc"))
register_force_field("gaff2-resp", _make_gaff_bcc_backend("gaff-2.4.xml", "resp"))
register_force_field("trappe", _backend_trappe)
register_force_field("espaloma", _make_espaloma_backend("latest"))
