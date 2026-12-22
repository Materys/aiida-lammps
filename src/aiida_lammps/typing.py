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
``bond_types`` array is kept as-is). Backends additionally emit a **coeff file**
-- a LAMMPS data-file fragment with ``Pair Coeffs``/``Bond Coeffs``/
``Angle Coeffs``/``Dihedral Coeffs``/``Improper Coeffs`` sections, label-keyed
by the force-field type labels, in LAMMPS ``real`` units: extracted from the
engine's own LAMMPS export (openff-interchange ``Interchange.to_lammps``) for
SMIRNOFF, or built directly from the typed structure / openmm System
(:func:`_coeff_sections_from_typed`) for the Foyer and OpenMM-direct backends
(parmed 4.x ships no LAMMPS writer anymore, so the sections are built in-process).
The coeff file becomes the content of the emitted potential node (the
``pair_coeff``/``bond_coeff`` target), while the serialized force-field object
(e.g. the OpenFF XML) is kept on the node as the ``force_field_source``
attribute (provenance only). Coeff extraction is lazy and best-effort: when it
fails the backend still returns typing/charges and leaves the coeff file
empty; a :class:`TypingError` is raised only when typing itself is impossible
(missing engine), never because coeff extraction failed.

Force-field backends live in the injectable :data:`FORCE_FIELD_BACKENDS`
registry (name -> callable). The bundled registry is **static**: every
supported force field is registered under a fixed name (see the bottom of this
module) — there is no free-form ``prefix:<spec>`` syntax. Three engine
families, all imported lazily on first use of a name:

- ``openff-<version>`` / ``smirnoff`` / ``sage`` / ``parsley`` — SMIRNOFF
  offxml via the OpenFF toolkit (``openff-<version>`` names the offxml shipped
  by ``openff-forcefields``; ``smirnoff`` defaults to the latest stable one).
- ``opls-aa`` / ``oplsaa`` — OPLS-AA via Foyer (SMARTS-based OpenMM XML).
- ``amber19`` / ``amber14`` / ``charmm36`` / ``charmm36-2024`` / ``lipid17`` /
  ``lipid21`` / water models (``tip3p``, ``spce``) —
  template-based OpenMM XML typed **directly with ``openmm.app.ForceField``**
  (charges are in the XML files; no AmberTools needed).
- ``gaff2-bcc`` / ``gaff2-resp`` — GAFF2 with real charges via AmberTools
  ``antechamber`` (the canonical GAFF charge model; more reliable for GAFF than
  the OpenFF route, which itself needs AmberTools for am1bcc).

A backend is called as ``backend(structure, atoms, inference)`` with
``atoms`` the representative molecule's atom indices and must return a
mapping (or :class:`ForceFieldResult`) with per-representative-atom
``atom_types`` labels (``None`` marks an atom the force field cannot type),
``charges``, and optionally ``potential_file`` (bytes) and ``pair_style``.
Atoms the chosen force field cannot type raise a :class:`TypingError` naming
the atoms and suggesting the alternative force field. Custom force fields are
added with :func:`register_force_field`.

.. note::
    A calcfunction runs in the Python environment of the profile that executes
    it -- for daemon-submitted processes that is the **daemon profile**, so the
    optional typing dependencies must be installed there
    (``pip install 'aiida-lammps[typing]'``). For profiles without the extra,
    the alternative is to run typing through a CalcJob on a dedicated typing
    code.
"""

from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping
import contextlib
from dataclasses import dataclass
import functools
import inspect
import io
import logging
import os
from typing import Any, NamedTuple

from aiida import orm
from aiida.engine import calcfunction
import numpy as np

from aiida_lammps import topology
from aiida_lammps import water as water_module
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

logger = logging.getLogger(__name__)

#: Fallback pair styles per bundled force field (used when the backend does not
#: report one).
DEFAULT_PAIR_STYLES = {
    "opls-aa": "lj/cut/coul/long",
    "smirnoff": "lj/cut/coul/long",
}


def _default_pair_style(ff_name: str) -> str:
    """Family-aware default LAMMPS pair style for a force-field name.

    Exact entries of :data:`DEFAULT_PAIR_STYLES` win; CHARMM-family names get
    ``lj/charmm/coul/long``; everything else registered is charge-bearing
    (OPLS/AMBER/CHARMM/GAFF-bcc/SMIRNOFF/water models) -> ``lj/cut/coul/long``.
    """
    if ff_name in DEFAULT_PAIR_STYLES:
        return DEFAULT_PAIR_STYLES[ff_name]
    if ff_name.lower().startswith("charmm"):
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
    :param untyped_dihedrals: optional list of records
        ``{'atoms': [i, j, k, l], 'description': str}`` for proper dihedrals of
        the representative molecule (``atoms`` are GLOBAL structure indices)
        the force field defines no torsion for. Reported — never silently
        dropped: :func:`_typing_impl` raises :class:`TypingError` on them unless
        ``allow_untyped_dihedrals`` is set, in which case the entries are
        removed from the typed topology (a missing torsion term is zero by the
        OPLS convention, so no coeff is needed for them).
    """

    atom_types: np.ndarray
    charges: np.ndarray
    potential_file: bytes = b""
    pair_style: str = ""
    coeff_file: bytes = b""
    bonded_types: Any = None
    untyped_dihedrals: Any = None


#: A force-field backend: ``backend(structure, atoms, inference)`` called once
#: per similarity category with the representative molecule's atom indices.
#: Backends may additionally declare an ``options`` parameter (or ``**kwargs``)
#: to receive the typing options dict — see :func:`_call_backend`.
ForceFieldBackend = Callable[
    [orm.StructureData, np.ndarray, topology.MoleculeInference], Any
]

#: Injectable registry of force-field backends, name -> callable.
FORCE_FIELD_BACKENDS: dict[str, ForceFieldBackend] = {}

class ForceFieldSpec(NamedTuple):
    """Bundled-registry entry of a combinable force field: engine kind + spec string."""

    kind: str
    spec: str


#: bundled-registry specs per name; used to resolve ``"ff1+ff2"`` combination names
#: (same engine kind only)
_FORCE_FIELD_SPECS: dict[str, ForceFieldSpec] = {}

#: cache for resolved ``"ff1+ff2"`` combination backends (kept out of the public
#: FORCE_FIELD_BACKENDS so the bundled registry stays static)
_COMBINED_BACKENDS: dict[str, ForceFieldBackend] = {}


def register_force_field(name: str, backend: ForceFieldBackend) -> None:
    """Register a force-field backend under ``name`` (replacing any existing one)."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"force-field name must be a non-empty string, got {name!r}")
    if not callable(backend):
        raise TypeError(
            f"force-field backend for {name!r} must be callable, got {backend!r}"
        )
    FORCE_FIELD_BACKENDS[name] = backend


DEFAULT_OPENFF_FORCE_FIELD = "openff-2.3.0"  # latest stable Sage-line offxml


@functools.lru_cache(maxsize=None)
def _load_openff_force_field(ff_name: str):
    """Parse an OpenFF offxml force field. LAZY: imports openff-toolkit and reads the
    parameter file only on first use of a given name, then cached in-process."""
    from openff.toolkit import ForceField

    names = [p.strip() for p in ff_name.split(",")]
    names = [n if n.endswith(".offxml") else n + ".offxml" for n in names]
    return ForceField(names if len(names) > 1 else names[0])


def _openmm_data_path(rel: str) -> str:
    """Resolve ``rel`` against openmm's app-data dir (lazy; namespace-package safe)."""
    import importlib.resources

    return str(importlib.resources.files("openmm.app.data") / rel)


def _openmmforcefields_xml(name: str) -> str:
    """Resolve an XML shipped by the ``openmmforcefields`` package under ``ffxml/``
    (GAFF2, CHARMM, lipids, ...) lazily via importlib.resources."""
    import importlib.resources

    return str(importlib.resources.files("openmmforcefields") / "ffxml" / name)


def _resolve_ff_files(ff_spec: str) -> list[str]:
    """Resolve a comma-separated force-field spec to concrete file paths / URLs.

    Each part is either ``openmm-data:<rel>`` (openmm's app-data dir),
    ``ommff:<rel>`` (the openmmforcefields package's ``ffxml`` dir),
    ``foyer-xml:<rel>`` (foyer's bundled ``forcefields/xml`` dir, e.g. oplsaa.xml),
    a plain path/URL, or a builtin engine name (kept as-is; only meaningful to the
    engine that consumes it).
    """
    resolved = []
    for part in ff_spec.split(","):
        part = part.strip()
        if part.startswith("openmm-data:"):
            resolved.append(_openmm_data_path(part[len("openmm-data:") :]))
        elif part.startswith("ommff:"):
            resolved.append(_openmmforcefields_xml(part[len("ommff:") :]))
        elif part.startswith("foyer-xml:"):
            import importlib.resources

            resolved.append(
                str(
                    importlib.resources.files("foyer")
                    / "forcefields"
                    / "xml"
                    / part[len("foyer-xml:") :]
                )
            )
        else:
            resolved.append(part)
    return resolved


#: temp dirs holding rewritten XML copies (removed at process exit; the returned
#: paths must stay alive until the force field has been parsed)
_TMP_FF_DIRS: list[str] = []


def _tmp_ff_dir() -> str:
    import tempfile

    path = tempfile.mkdtemp(prefix="aiida-lammps-ff-")
    _TMP_FF_DIRS.append(path)
    return path


def _cleanup_tmp_ff_dirs() -> None:
    import shutil

    for path in _TMP_FF_DIRS:
        shutil.rmtree(path, ignore_errors=True)


atexit.register(_cleanup_tmp_ff_dirs)


def _normalize_14_scales(files: list[str]) -> list[str]:
    """Make combined XMLs acceptable to ``openmm.app.ForceField``.

    openmm requires all ``<NonbondedForce>`` tags to share the same
    ``coulomb14scale``/``lj14scale``; combining e.g. a protein FF (0.5/0.5) with a
    water model (0/0) trips that check. The reference tag is the first one whose
    scales are NOT both zero — a water model must never become the reference:
    water has no 1-4 pairs, so rewriting the water tag is physically harmless,
    while rewriting the protein's scales to 0/0 would silently zero its 1-4
    interactions. Files whose tag differs from the reference are rewritten into
    temp copies."""
    import re

    def _tag_of(path: str) -> str | None:
        if path.startswith(("http://", "https://")) or not os.path.exists(path):
            return None
        with open(path, encoding="utf8") as handle:
            match = re.search(r"<NonbondedForce\b[^>]*>", handle.read())
        return match.group(0) if match else None

    tags = {path: _tag_of(path) for path in files}
    ref_tag = None
    for tag in tags.values():
        if tag is None:
            continue
        scales = re.findall(r'(?:coulomb14scale|lj14scale)="([^"]+)"', tag)
        if scales and any(float(v) != 0.0 for v in scales):
            ref_tag = tag
            break
    if ref_tag is None:  # all-zero or no parseable tags: fall back to the first one
        ref_tag = next((t for t in tags.values() if t is not None), None)
    if ref_tag is None:
        return list(files)

    scales = dict(re.findall(r'(coulomb14scale|lj14scale)="([^"]+)"', ref_tag))
    out: list[str] = []
    for path in files:
        tag = tags[path]
        if tag is None or tag == ref_tag:
            out.append(path)
            continue
        with open(path, encoding="utf8") as handle:
            text = handle.read()
        new_tag = tag
        for key, value in scales.items():
            new_tag = re.sub(rf'{key}="[^"]*"', f'{key}="{value}"', new_tag)
        text = text.replace(tag, new_tag, 1)
        new_path = os.path.join(_tmp_ff_dir(), os.path.basename(path))
        with open(new_path, "w", encoding="utf8") as handle:
            handle.write(text)
        out.append(new_path)
    return out


@functools.lru_cache(maxsize=None)
def _load_foyer_force_field(ff_spec: str):
    """Build a Foyer ForceField. LAZY: imports foyer and parses the XML only on first
    use of a given spec, then cached in-process. ``ff_spec`` is a builtin foyer name
    (e.g. 'oplsaa') or a comma-separated list of OpenMM XML files given as plain
    paths/URLs, 'openmm-data:<rel>' or 'ommff:<rel>' (see :func:`_resolve_ff_files`)."""
    import foyer

    resolved = _resolve_ff_files(ff_spec)
    if len(resolved) == 1 and not (
        resolved[0].endswith(".xml")
        or resolved[0].startswith(("http://", "https://", "/"))
    ):
        return foyer.Forcefield(name=resolved[0])
    # File-based specs are validated by the engine that ships them: openmm 8.x XMLs
    # carry <Info>/<Residues> elements foyer's bundled ff.xsd does not know, so
    # validating here would only fail spuriously.
    return foyer.Forcefield(forcefield_files=resolved, validation=False)


@functools.lru_cache(maxsize=None)
def _load_openmm_force_field(ff_spec: str):
    """Build an ``openmm.app.ForceField``. LAZY: imports openmm and parses the XML
    only on first use of a given spec, then cached in-process. ``ff_spec`` is a
    comma-separated list of XML files ('openmm-data:<rel>', 'ommff:<rel>' or plain
    paths; see :func:`_resolve_ff_files`)."""
    from openmm import app

    files = _resolve_ff_files(ff_spec)
    if len(files) > 1:
        files = _normalize_14_scales(files)
    return app.ForceField(*files)


#: Bundled standalone water-model names. Combining one of these with a force field
#: that already bundles its own water XML (amber19/amber14/charmm36*/lipid*) drops
#: the bundled water file, so the combination loads exactly one water model.
_STANDALONE_WATER_MODELS = frozenset({"tip3p", "spce"})


def _is_water_file(spec_part: str) -> bool:
    """Whether a spec part points at a water-model XML (tip3p/spce/water)."""
    base = spec_part.rsplit("/", 1)[-1].lower()
    return "tip3p" in base or "spce" in base or "water" in base


def _combined_spec(parts: list[str]) -> str:
    """Build the comma-separated spec for a ``"ff1+ff2+..."`` combination.

    Exactly one water model is kept: an explicitly requested standalone water model
    (``tip3p``/``spce``) replaces the water XML bundled inside another part, and
    duplicate files are removed while preserving order.
    """
    water_parts = [p for p in parts if p in _STANDALONE_WATER_MODELS]
    if len(water_parts) > 1:
        raise TypingError(
            f"cannot combine multiple water models {water_parts} in one force field; "
            "pick exactly one"
        )
    files: list[str] = []
    for part in parts:
        for f in (p.strip() for p in _FORCE_FIELD_SPECS[part].spec.split(",")):
            if not f:
                continue
            if water_parts and part not in _STANDALONE_WATER_MODELS and _is_water_file(f):
                continue  # the explicit water model replaces the bundled one
            if f not in files:
                files.append(f)
    return ",".join(files)


def _unknown_force_field_error(name: str) -> TypingError:
    return TypingError(
        f"unknown force field {name!r}; registered force fields: "
        f"{sorted(FORCE_FIELD_BACKENDS)}; register a custom one with "
        "register_force_field(name, backend)"
    )


def get_force_field_backend(name: str) -> ForceFieldBackend:
    """Return the backend registered under ``name``.

    The bundled registry is static (see the bottom of this module): ``opls-aa``,
    ``smirnoff``/``sage``/``parsley``/``openff-<version>``, the OpenMM-direct
    template force fields (``amber19``, ``amber14``, ``charmm36``,
    ``charmm36-2024``, ``lipid17``, ``lipid21``, ``tip3p``/``spce``), and
    ``gaff2-bcc``/``gaff2-resp`` — plus anything added via
    :func:`register_force_field`. There is deliberately no free-form
    ``prefix:<spec>`` syntax: register the exact name you want to use.

    A name of the form ``"ff1+ff2+..."`` (not itself registered) is resolved as a
    combination of bundled force fields of the SAME engine kind: the combined spec
    is built by :func:`_combined_spec` (an explicit standalone water model replaces
    the water bundled in another part, so exactly one water model is loaded) and the
    resulting backend is cached in ``_COMBINED_BACKENDS``, keeping the public
    registry static.

    Engine packages and parameter files are imported/parsed LAZILY, only when the
    resolved backend is actually called (and cached in-process afterwards).

    :raises TypingError: if ``name`` is not registered (or not a valid combination).
    """
    if name in FORCE_FIELD_BACKENDS:
        return FORCE_FIELD_BACKENDS[name]
    if "+" in name and name in _COMBINED_BACKENDS:
        return _COMBINED_BACKENDS[name]
    if "+" in name:  # combination: "ff1+ff2+...", all parts same engine kind
        parts = [p.strip() for p in name.split("+") if p.strip()]
        unknown = [
            p
            for p in parts
            if p not in _FORCE_FIELD_SPECS and p not in FORCE_FIELD_BACKENDS
        ]
        if unknown:
            raise TypingError(
                f"unknown force field part(s) {unknown} in combination {name!r}; "
                f"combinable bundled force fields: {sorted(_FORCE_FIELD_SPECS)}; "
                "register a custom one with register_force_field(name, backend)"
            )
        if len(parts) < 2:
            raise _unknown_force_field_error(name)
        not_combinable = [
            p for p in parts if p in FORCE_FIELD_BACKENDS and p not in _FORCE_FIELD_SPECS
        ]
        if not_combinable:
            raise TypingError(
                f"force field(s) {not_combinable} are registered but not combinable "
                "(no bundled spec); register a custom combination with "
                "register_force_field(name, backend)"
            )
        kinds = {_FORCE_FIELD_SPECS[p].kind for p in parts}
        if len(kinds) != 1:
            raise TypingError(
                f"cannot combine force fields {parts} of different engine kinds "
                f"({sorted(kinds)}); combine within one engine (openmm / openff / foyer)"
            )
        kind = kinds.pop()
        backend = _BACKEND_MAKERS[kind](_combined_spec(parts))
        _COMBINED_BACKENDS[name] = backend  # cache, but keep the public registry static
        return backend
    raise _unknown_force_field_error(name)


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


def _kinds_by_name(structure) -> dict:
    """``kind name -> Kind`` map, built in one pass (``structure.kinds`` and
    ``structure.sites`` each rebuild their full list on every access, so
    per-atom ``structure.get_kind(structure.sites[i]...)`` is O(N^2))."""
    return {kind.name: kind for kind in structure.kinds}


def _element_of(site, kind_by_name: dict) -> str:
    """Element label of a site (first symbol, or a parenthesized alloy list)."""
    return topology._kind_label(kind_by_name[site.kind_name])


def _element(structure, atom_index: int) -> str:
    """Element label of an atom (first symbol, or a parenthesized alloy list)."""
    return _element_of(structure.sites[int(atom_index)], _kinds_by_name(structure))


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
            untyped_dihedrals=raw.get("untyped_dihedrals"),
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
        untyped_dihedrals=result.untyped_dihedrals,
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
    kind_by_name = _kinds_by_name(structure)
    for site in structure.sites:
        kind = kind_by_name[site.kind_name]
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
    kind_by_name = _kinds_by_name(structure)
    # one kind name per (kind, type id): atoms sharing both get identical kind
    # properties, so append_atom reuses the existing kind (identical-name kinds
    # are merged, not duplicated)
    name_by_key: dict[tuple[str, int], str] = {}
    used_names: set[str] = set()
    for i, site in enumerate(structure.sites):
        kind = kind_by_name[site.kind_name]
        type_id = int(typing[i])
        key = (kind.name, type_id)
        name = name_by_key.get(key)
        if name is None:
            name = f"{kind.name}_{type_id}"
            suffix = 1
            while name in used_names:  # paranoia: keep kind names unique
                name = f"{kind.name}_{type_id}_{suffix}"
                suffix += 1
            used_names.add(name)
            name_by_key[key] = name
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
        sorted(set(topology._element_labels(structure))),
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


def _water_bonded_types(
    model: water_module.WaterModel, inference, derived, atoms
) -> dict[str, list]:
    """Per-entry bonded type labels of a water representative: the model's bond /
    angle labels (a 3-atom molecule has no dihedrals/impropers)."""
    bonded: dict[str, list] = {}
    for kind, label in (("bonds", model.bond_label), ("angles", model.angle_label)):
        entries = representative_bonded_entries(inference, derived, kind, atoms)
        bonded[kind] = [label] * len(entries)
    return bonded


def _call_backend(
    backend: ForceFieldBackend,
    structure: orm.StructureData,
    atoms: np.ndarray,
    inference: topology.MoleculeInference,
    options: dict | None = None,
) -> Any:
    """Call a force-field backend, passing ``options`` when it accepts them.

    Backends registered via :func:`register_force_field` keep the historical
    3-argument signature ``(structure, atoms, inference)``; backends that declare
    an ``options`` parameter (or ``**kwargs``) additionally receive the typing
    options dict (currently ``{'allow_untyped_dihedrals': bool}``).
    """
    try:
        params = inspect.signature(backend).parameters
    except (TypeError, ValueError):
        params = {}
    if options and (
        "options" in params
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    ):
        return backend(structure, atoms, inference, options=options)
    return backend(structure, atoms, inference)


def _typing_impl(
    structure: orm.StructureData,
    ff_name: str,
    water_model: str | None = None,
    allow_untyped_dihedrals: bool = False,
) -> dict:
    """Implementation of :func:`lammps_typing` (plain function, no process machinery).

    When ``water_model`` is given, water molecule categories (H2O by similarity)
    are typed from the bundled :data:`aiida_lammps.water.WATER_MODELS` table and
    the force field is never asked to type them; all other categories go through
    the ``ff_name`` backend as usual.

    When ``allow_untyped_dihedrals`` is False (the default, "strict typing"), any
    proper dihedral a backend reports as untyped aborts typing with a
    :class:`TypingError` naming the quartets — bonds and angles are ALWAYS strict
    (a missing bond/angle means a broken topology). When True, untyped proper
    dihedrals are treated as zero (the OPLS convention: an untabulated dihedral
    has no torsional term), removed from the typed topology so the LAMMPS data
    file omits them, and recorded on the typed structure's ``untyped_dihedrals``
    extra plus a log warning.
    """
    backend = get_force_field_backend(ff_name)
    options = {"allow_untyped_dihedrals": bool(allow_untyped_dihedrals)}

    # presence of a 'typing' array prevents typing: pass through untouched
    if TYPING_ARRAY in structure.get_arraynames():
        return {"structure": _copy_structure(structure)}

    if topology.BONDS_ARRAY not in structure.get_arraynames():
        raise TypingError(
            "lammps.typing requires the structure to carry a 'bonds' named array "
            "(Mx2, 0-based atom index pairs); bonds are user input only and are "
            "never inferred from coordinates"
        )

    model = None
    if water_model is not None:
        if not water_module.is_water_model(water_model):
            raise TypingError(
                f"unknown water model {water_model!r}; available: "
                f"{sorted(water_module.WATER_MODELS)}"
            )
        model = water_module.WATER_MODELS[water_model]

    inference = topology.infer_molecules(structure)
    grouping = topology.group_molecules_by_similarity(structure, inference)
    water_categories = (
        set(water_module.find_water_categories(structure, inference, grouping))
        if model is not None
        else set()
    )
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
    # per-category coeff files, merged (with label namespacing, see below)
    # after the loop: each backend call emits the coeff file of its own
    # representative's labels, but type ids are global (one id per FF label
    # across the whole system), so the emitted potential must carry the union
    category_coeff_files: dict[int, bytes] = {}
    # per-kind global per-entry FF labels (None = not provided by the backend)
    bonded_labels: dict[str, list] = {
        kind: [None] * len(kind_entries[kind]) for kind in topology.TOPOLOGY_KINDS
    }
    # category each label came from (labels are per-category, see below)
    bonded_cat: dict[str, list] = {
        kind: [None] * len(kind_entries[kind]) for kind in topology.TOPOLOGY_KINDS
    }
    atom_cat = np.empty(n_atoms, dtype=np.int64)

    # one force-field call per similarity category, on the representative
    molecules_by_category: list[list[int]] = [[] for _ in grouping.representatives]
    for molecule in range(n_molecules):
        molecules_by_category[int(grouping.category_ids[molecule])].append(molecule)
    # proper dihedrals a backend could not parameterize: canonical entry keys
    # plus human-readable descriptions (global atom indices)
    untyped_dihedral_keys: set = set()
    untyped_dihedral_msgs: list[str] = []
    # kinds at least one category's backend reported bonded types for
    provided_kinds: set = set()
    for category, members in enumerate(molecules_by_category):
        rep = int(grouping.representatives[category])
        atoms = inference.components[rep]
        if category in water_categories:
            # rigid water: typed from the bundled water model, the force field is
            # never asked to type water (e.g. foyer's OPLS-AA XML cannot)
            result = _normalize_result(
                ForceFieldResult(
                    atom_types=water_module.water_atom_labels(model, structure, atoms),
                    charges=water_module.water_atom_charges(model, structure, atoms),
                    bonded_types=_water_bonded_types(model, inference, derived, atoms),
                ),
                len(atoms),
                str(water_model),
            )
        else:
            result = _normalize_result(
                _call_backend(backend, structure, atoms, inference, options),
                len(atoms),
                ff_name,
            )
        for rec in result.untyped_dihedrals or []:
            # backends may report the quartet with the two end-pairs internally
            # swapped (e.g. foyer's sorted-pairs key); add the canonical key of
            # every pair-preserving ordering so the drop below matches the
            # derived entry regardless of ordering
            a = [int(x) for x in rec["atoms"]]
            for v in (
                (a[0], a[1], a[2], a[3]),
                (a[1], a[0], a[2], a[3]),
                (a[0], a[1], a[3], a[2]),
                (a[1], a[0], a[3], a[2]),
            ):
                untyped_dihedral_keys.add(topology.canonical_key("dihedrals", v))
            untyped_dihedral_msgs.append(
                f"atoms {list(rec['atoms'])}: {rec.get('description', '')}".strip()
            )
        if result.bonded_types:
            provided_kinds.update(result.bonded_types)
        if not potential_file and result.potential_file:
            potential_file = result.potential_file
        if not pair_style and result.pair_style:
            pair_style = result.pair_style
        if result.coeff_file:
            category_coeff_files[category] = result.coeff_file
        local_of = {int(a): r for r, a in enumerate(atoms)}
        # back-map the representative's per-atom results to every category member
        for molecule in members:
            mapping = grouping.mappings[molecule]
            for r in range(len(atoms)):
                atom = int(mapping[r])
                atom_labels[atom] = _norm_label(result.atom_types[r])
                atom_cat[atom] = category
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
                        # multi-term dihedrals arrive as a list of per-term labels
                        bonded_labels[kind][j] = (
                            [_norm_label(l) for l in label]
                            if isinstance(label, list)
                            else _norm_label(label)
                        )
                        bonded_cat[kind][j] = category

    # untyped proper dihedrals: strict by default; when allowed, drop the entries
    # from the typed topology (a missing torsion term is zero by the OPLS
    # convention, so the LAMMPS data file must not carry them — a dihedral type
    # without coeffs aborts LAMMPS at run time with "All dihedral coeffs are not
    # set")
    if untyped_dihedral_keys:
        if not allow_untyped_dihedrals:
            raise TypingError(
                f"force field {ff_name!r} could not parameterize "
                f"{len(untyped_dihedral_msgs)} proper dihedral(s): "
                f"{'; '.join(untyped_dihedral_msgs)}; the force field defines no "
                "torsion for these atom-type combinations — pass "
                "allow_untyped_dihedrals=True to treat untyped dihedrals as zero "
                "(the OPLS convention), or try 'charmm36' (carbohydrate coverage) or "
                "'smirnoff' instead"
            )
        logger.warning(
            "force field %r left %d proper dihedral(s) untyped; treating them as "
            "zero (allow_untyped_dihedrals=True): %s",
            ff_name,
            len(untyped_dihedral_msgs),
            "; ".join(untyped_dihedral_msgs),
        )
        entries = np.asarray(kind_entries["dihedrals"])
        keys = [topology.canonical_key("dihedrals", e) for e in entries]
        keep = [j for j, k in enumerate(keys) if k not in untyped_dihedral_keys]
        kind_entries["dihedrals"] = entries[keep]
        bonded_labels["dihedrals"] = [bonded_labels["dihedrals"][j] for j in keep]
        bonded_cat["dihedrals"] = [bonded_cat["dihedrals"][j] for j in keep]
        entry_index["dihedrals"] = {
            topology.canonical_key("dihedrals", e): i
            for i, e in enumerate(kind_entries["dihedrals"])
        }

    # kinds that no category typed at all (e.g. OPLS defines no impropers) must
    # not produce a data-file section: the writer would emit the default
    # type-1 entries and LAMMPS would then abort at run time with "All
    # <kind> coeffs are not set". Kinds whose backend never reported
    # bonded_types at all (e.g. the GAFF backend) are left alone — their
    # entries keep the documented all-1 default.
    for kind in topology.TOPOLOGY_KINDS:
        entries = kind_entries[kind]
        if kind not in provided_kinds or entries is None or len(entries) == 0:
            continue
        if all(label is None for label in bonded_labels[kind]):
            ncol = int(np.asarray(entries).shape[1])
            kind_entries[kind] = np.zeros((0, ncol), dtype=np.int64)
            bonded_labels[kind] = []
            bonded_cat[kind] = []
            entry_index[kind] = {}

    # Labels are produced per category (each representative molecule is typed on
    # its own), and backends often reuse generic label strings across molecules
    # (e.g. parmed/openmm name types 'C1', 'O1', ... per structure). The same
    # string in two categories usually means DIFFERENT force-field types, so a
    # label that appears in more than one category is namespaced with the
    # category ('O1~c2') -- this keeps one type id per (category, FF label) and
    # prevents conflicting coeff lines for a shared label.
    label_cats: dict[Any, set[int]] = {}
    for i, label in enumerate(atom_labels):
        if label is not None:
            label_cats.setdefault(label, set()).add(int(atom_cat[i]))
    for kind in topology.TOPOLOGY_KINDS:
        for j, label in enumerate(bonded_labels[kind]):
            if label is None or bonded_cat[kind][j] is None:
                continue
            for lab in label if isinstance(label, list) else [label]:
                label_cats.setdefault(lab, set()).add(int(bonded_cat[kind][j]))

    def _eff_label(label, cat) -> Any:
        if label is None or len(label_cats.get(label, ())) <= 1:
            return label
        # '~' not '#': '#' starts a comment in LAMMPS data files / coeff files
        return f"{label}~c{cat}"

    for i in range(n_atoms):
        atom_labels[i] = _eff_label(atom_labels[i], int(atom_cat[i]))
    # per-category raw-label -> effective-label map, used to rewrite the coeff
    # files' label tokens when merging them below
    cat_label_map: dict[int, dict[Any, Any]] = {}
    for category in category_coeff_files:
        cmap: dict[Any, Any] = {}
        for raw, cats in label_cats.items():
            if category in cats:
                cmap[raw] = _eff_label(raw, category)
        cat_label_map[category] = cmap
    for kind in topology.TOPOLOGY_KINDS:
        for j, label in enumerate(bonded_labels[kind]):
            if label is None or bonded_cat[kind][j] is None:
                continue
            cat = int(bonded_cat[kind][j])
            if isinstance(label, list):
                bonded_labels[kind][j] = [_eff_label(l, cat) for l in label]
            else:
                bonded_labels[kind][j] = _eff_label(label, cat)

    # merge the per-category coeff files, rewriting label tokens to the
    # effective (namespaced) labels so each coeff line maps to exactly one id
    namespaced = any(len(cats) > 1 for cats in label_cats.values())
    unique_coeff_files = set(category_coeff_files.values())
    if not namespaced and len(unique_coeff_files) == 1:
        # single (or identical) coeff file and no cross-category label
        # collisions: keep the backend bytes verbatim
        coeff_file = next(iter(unique_coeff_files)) if unique_coeff_files else b""
    else:
        coeff_sections: dict[str, list[str]] = {}
        coeff_seen: dict[str, set[str]] = {}
        for category, cf in category_coeff_files.items():
            cmap = cat_label_map[category]
            for name, entries in extract_coeff_sections(
                cf.decode("utf-8", errors="replace")
            ).items():
                bucket = coeff_sections.setdefault(name, [])
                seen = coeff_seen.setdefault(name, set())
                for entry in entries:
                    tokens = entry.split()
                    for pos in (0, 1) if name == "PairIJ Coeffs" else (0,):
                        if pos < len(tokens) and tokens[pos] in cmap:
                            tokens[pos] = str(cmap[tokens[pos]])
                    entry = " ".join(tokens)
                    if entry not in seen:
                        seen.add(entry)
                        bucket.append(entry)
        coeff_file = render_coeff_file(coeff_sections) if coeff_sections else b""

    untyped = [i for i, label in enumerate(atom_labels) if label is None]
    if untyped:
        alternative = "opls-aa" if ff_name == "smirnoff" else "smirnoff"
        elabels = topology._element_labels(structure)
        named = ", ".join(f"{i} ({elabels[i]})" for i in untyped)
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
    # Multi-term dihedral entries (label is a list) are EXPANDED: the quartet is
    # listed once per term with the per-term type id, matching the per-term
    # Dihedral Coeffs lines of the coeff file.
    bonded_type_arrays: dict[str, np.ndarray] = {}
    bonded_type_labels: dict[str, dict] = {}
    expanded_entries: dict[str, list] = {}
    for kind in topology.TOPOLOGY_KINDS:
        entries = kind_entries[kind]
        labels = bonded_labels[kind]
        type_array = topology.TOPOLOGY_TYPE_ARRAYS[kind]
        if any(label is not None for label in labels):
            kind_label_to_id: dict = {}
            exp_entries: list = []
            exp_labels: list = []
            for entry, label in zip(entries, labels):
                if isinstance(label, list):
                    for sub in label:
                        exp_entries.append(entry)
                        exp_labels.append(sub)
                else:
                    exp_entries.append(entry)
                    exp_labels.append(label)
            ids = np.ones(len(exp_entries), dtype=np.int64)
            for i, label in enumerate(exp_labels):
                if label is None:
                    continue  # untyped entry -> default type 1
                if label not in kind_label_to_id:
                    kind_label_to_id[label] = len(kind_label_to_id) + 1
                ids[i] = kind_label_to_id[label]
            expanded_entries[kind] = exp_entries
            bonded_type_arrays[kind] = ids
            bonded_type_labels[kind] = {
                str(type_id): str(label) for label, type_id in kind_label_to_id.items()
            }
        elif type_array in structure.get_arraynames():
            expanded_entries[kind] = entries
            bonded_type_arrays[kind] = np.asarray(
                structure.get_array(type_array), dtype=np.int64
            ).reshape(-1)
        else:
            expanded_entries[kind] = entries
            bonded_type_arrays[kind] = np.ones(len(entries), dtype=np.int64)

    typed = _build_typed_structure(structure, typing, atom_labels)
    typed.set_array(TYPING_ARRAY, typing)
    typed.set_array(CHARGES_ARRAY, charges)
    if untyped_dihedral_msgs:
        typed.set_extra("untyped_dihedrals", untyped_dihedral_msgs)
    typed.set_array(
        topology.MOLECULE_IDS_ARRAY, np.asarray(inference.molecule_ids, dtype=np.int64)
    )
    for kind in topology.TOPOLOGY_KINDS:
        typed.set_array(
            topology.TOPOLOGY_ARRAYS[kind],
            np.asarray(expanded_entries[kind], dtype=np.int64),
        )
        typed.set_array(topology.TOPOLOGY_TYPE_ARRAYS[kind], bonded_type_arrays[kind])
    # keep the chemical bond orders separate from the LAMMPS bond-type ids
    # written into ``bond_types`` above: readers that need the order (bond
    # perception on re-typing, the trajectory bonds sidecar, the proto stream)
    # read ``bond_orders`` first and only fall back to ``bond_types``
    typed.set_array(
        topology.BOND_ORDERS_ARRAY, np.asarray(inference.bond_orders, dtype=np.float64)
    )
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
    structure: orm.StructureData,
    force_field: orm.Str = DEFAULT_FORCE_FIELD,
    water_model: orm.Str | None = None,
    allow_untyped_dihedrals: orm.Bool | None = None,
) -> dict:
    """Type a molecular structure with a force field, grouped by similarity.

    :param structure: a StructureData carrying a ``bonds`` named array (Mx2,
        0-based index pairs). Skipped entirely when it already carries a
        ``typing`` array.
    :param force_field: name of the force field to apply (default
        ``'opls-aa'``); one of the registered :data:`FORCE_FIELD_BACKENDS`
        (``'opls-aa'`` via Foyer, ``'smirnoff'``/``openff-*`` via OpenFF,
        ``'amber19'``/``'charmm36'``/... via OpenMM directly, ``'gaff2-bcc'``
        via AmberTools).
    :param water_model: optional name of a bundled rigid water model
        (:data:`aiida_lammps.water.WATER_MODELS`: ``'opls-tip3p'`` (default of
        the ``rigid/water`` preset), ``'tip3p'``, ``'spce'``). Water molecule
        categories (H2O by topological similarity) are typed from this table
        and the force field is never asked to type them; all other categories
        use ``force_field``.
    :param allow_untyped_dihedrals: when True, proper dihedrals the force field
        defines no torsion for are treated as zero (the OPLS convention: an
        untabulated dihedral has no torsional term) instead of failing typing;
        they are dropped from the typed topology and recorded on the typed
        structure's ``untyped_dihedrals`` extra. Default False (strict typing):
        any untyped proper dihedral raises. Bonds and angles are always strict
        (a missing bond/angle means a broken topology). Template-based backends
        (amber*/charmm36/lipid*/water XML via OpenMM) are all-or-nothing per
        residue and always strict; GAFF via parmchk2 estimates missing terms,
        so it never reports untyped dihedrals.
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
    return _typing_impl(
        structure,
        force_field.value,
        water_model=water_model.value if water_model is not None else None,
        allow_untyped_dihedrals=(
            bool(allow_untyped_dihedrals.value)
            if allow_untyped_dihedrals is not None
            else False
        ),
    )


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
    sites = structure.sites
    kind_by_name = _kinds_by_name(structure)
    struct = pmd.Structure()
    for a, pos in zip(atoms, positions):
        symbol = _element_of(sites[a], kind_by_name)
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
    """Force-field label of a typed parmed term (``.type``), or None if untyped.

    SMIRKS (foyer/openff-style) and named types (OPLS) win; template-FF types carry
    no name, so the label falls back to the atom-type names joined by ``-``
    (CHARMM/AMBER convention, e.g. ``CT-CT``, ``CT-CT-CT-CT``).
    """
    ptype = getattr(term, "type", None)
    if ptype is None:
        return None
    if isinstance(ptype, list):  # multi-term dihedral: label from the atoms
        ptype = ptype[0] if ptype else None
        if ptype is None:
            return None
    for attr in ("smirks", "name", "id"):
        value = getattr(ptype, attr, None)
        if value:
            return str(value)
    with contextlib.suppress(Exception):
        return "-".join(
            str(a.atom_type.name if a.atom_type is not None else "?")
            for a in _term_atoms(term)
        )
    return str(ptype)


def _term_atoms(term) -> list:
    """Atoms of a parmed bond/angle/dihedral/improper (parmed 3.x ``.atoms`` or
    4.x ``atom1..N``)."""
    term_atoms = getattr(term, "atoms", None)
    if term_atoms is not None:
        return list(term_atoms)
    out = []
    idx = 1
    while hasattr(term, f"atom{idx}"):
        out.append(getattr(term, f"atom{idx}"))
        idx += 1
    return out


def _typed_terms_by_entry(typed, inference, derived, atoms) -> dict[str, list]:
    """The typed parmed terms that correspond to the representative molecule's real
    derived entries, per kind, in representative-entry order. Each element is the
    LIST of typed terms sharing the entry's canonical key (empty where untyped):
    multi-term dihedrals arrive as several ``Dihedral`` objects over the same
    quartet. ``load_topology`` also materializes 1-4 exception "bonds" — those are
    NOT real connectivity and are excluded here."""
    atoms = [int(a) for a in atoms]
    # note: parmed flags CHARMM wildcard (X-CT-CT-X) torsions as improper=True, so
    # the dihedral term list must include ALL typed.dihedrals, not just the
    # proper ones; Ryckaert-Bellemans torsions (all OPLS-AA torsions via Foyer)
    # live in typed.rb_torsions — matching is by canonical key against the
    # derived entries anyway
    term_lists = {
        "bonds": list(typed.bonds),
        "angles": list(typed.angles),
        "dihedrals": list(typed.dihedrals) + list(getattr(typed, "rb_torsions", [])),
        "impropers": list(typed.impropers),
    }
    out: dict[str, list] = {}
    for kind, terms in term_lists.items():
        by_key: dict = {}
        for term in terms:
            indices = [int(a.idx) for a in _term_atoms(term)]
            # indices are LOCAL (typed-structure atom indices); terms touching an
            # extra particle appended after the real atoms have idx >= len(atoms)
            if any(i < 0 or i >= len(atoms) for i in indices):
                continue
            key = topology.canonical_key(kind, [atoms[i] for i in indices])
            by_key.setdefault(key, []).append(term)
        rep_entries = representative_bonded_entries(inference, derived, kind, atoms)
        out[kind] = [
            by_key.get(topology.canonical_key(kind, entry), [])
            for _global_idx, entry in rep_entries
        ]
    return out


def _rb_to_fourier(rtype) -> list:
    """Ryckaert-Bellemans coefficients -> periodic Fourier ``(phi_k, per, phase)`` terms.

    parmed/openmm R-B form is ``E = sum_n c_n cos^n(psi)`` with ``psi = phi - 180``
    (verified against ``openmm.RBTorsionForce``). Matching to the OPLS/CHARMM
    Fourier form ``A (1 + cos(n phi - d))`` gives, per ``n``:
    ``A1 = -c1 - 3/4 c3`` (d=0), ``A2 = -(c2 + c4)/2`` (d=180),
    ``A3 = -c3/4`` (d=0), ``A4 = -c4/8`` (d=180).
    """
    from types import SimpleNamespace

    c = [float(getattr(rtype, f"c{i}", 0.0) or 0.0) for i in range(6)]
    out = []
    for k_n, per, phase in (
        (-c[1] - 0.75 * c[3], 1, 0.0),
        (-0.5 * (c[2] + c[4]), 2, 180.0),
        (-0.25 * c[3], 3, 0.0),
        (-0.125 * c[4], 4, 180.0),
    ):
        if abs(k_n) > 1e-12:
            out.append(SimpleNamespace(phi_k=k_n, per=per, phase=phase))
    return out


def _dihedral_term_params(term) -> list:
    """Periodic Fourier parameters of a parmed dihedral or R-B torsion.

    Plain dihedrals carry ``phi_k`` types; ``rb_torsions`` (Ryckaert-Bellemans,
    e.g. all OPLS-AA torsions via Foyer) carry ``c0..c5`` and are converted with
    :func:`_rb_to_fourier`."""
    ptype = getattr(term, "type", None)
    if ptype is None:
        return []
    if hasattr(ptype, "c0"):  # RBTorsionType
        return _rb_to_fourier(ptype)
    types = ptype if isinstance(ptype, list) else [ptype]
    return [t for t in types if t is not None and hasattr(t, "phi_k")]


def _dihedral_entry_labels(terms) -> list[str] | None:
    """One LAMMPS dihedral-type label per periodic Fourier term of a dihedral entry.

    LAMMPS' ``dihedral_style charmm`` holds a single (K, n, d, weight) per dihedral
    type, so a multi-term CHARMM/AMBER torsion is represented as the same quartet
    listed once per term with distinct type ids. The first term of a type carries
    weight 1.0 (the 1-4 nonbonded is then counted exactly once per quartet, by that
    entry), the remaining terms carry weight 0.0. Labels are ``<base>``,
    ``<base>~2``, ``<base>~3`` ... so several quartets sharing one FF type reuse the
    same type ids.
    """
    if not terms:
        return None
    base = _parmed_term_label(terms[0])
    if base is None:
        return None
    n = sum(len(_dihedral_term_params(t)) for t in terms)
    return [base] + [f"{base}~{k + 1}" for k in range(1, n)]


def _parmed_bonded_types(typed, inference, derived, atoms) -> dict[str, list]:
    """Per-entry FF labels of a typed parmed structure, in derived order.

    Dihedral entries with several periodic terms map to a LIST of labels (one per
    term, see :func:`_dihedral_entry_labels`); all other kinds map to a single
    label or None."""
    terms_by_entry = _typed_terms_by_entry(typed, inference, derived, atoms)
    out: dict[str, list] = {}
    for kind, term_lists in terms_by_entry.items():
        labels = []
        for terms in term_lists:
            if kind == "dihedrals":
                labels.append(_dihedral_entry_labels(terms))
            else:
                labels.append(_parmed_term_label(terms[0]) if terms else None)
        out[kind] = labels
    return out


def _lj_per_particle(system, n: int) -> list[tuple[float, float, float]]:
    """Per-particle ``(charge[e], sigma[A], epsilon[kcal/mol])`` from an openmm System.

    AMBER-style XMLs carry LJ in the ``NonbondedForce``; CHARMM-style XMLs put it in a
    ``CustomNonbondedForce`` with ``acoef``/``bcoef`` type tables (``acoef = 4*eps*sig^12``,
    ``bcoef = 4*eps*sig^6``), recovered here from the table diagonal.
    """
    import openmm.unit as unit

    nb = cnb = None
    for force in system.getForces():
        name = force.__class__.__name__
        if name == "NonbondedForce":
            nb = force
        elif name == "CustomNonbondedForce" and "acoef" in force.getEnergyFunction():
            cnb = force
    out: list[tuple[float, float, float]] = []
    if nb is not None:
        for i in range(n):
            q, sig, eps = nb.getParticleParameters(i)
            out.append(
                (
                    q.value_in_unit(unit.elementary_charge),
                    sig.value_in_unit(unit.angstrom),
                    eps.value_in_unit(unit.kilocalorie_per_mole),
                )
            )
        if any(eps != 0.0 for _q, _s, eps in out):
            return out
    if cnb is None:
        return out or [(0.0, 0.0, 0.0)] * n
    ptypes = [int(cnb.getParticleParameters(i)[0]) for i in range(n)]
    tables = {
        cnb.getTabulatedFunctionName(k): cnb.getTabulatedFunction(k)
        for k in range(cnb.getNumTabulatedFunctions())
    }
    a_tab, b_tab = tables["acoef"], tables["bcoef"]
    xs, ys, avals = a_tab.getFunctionParameters()
    _xs2, _ys2, bvals = b_tab.getFunctionParameters()
    type_lj: dict[int, tuple[float, float]] = {}
    for t in set(ptypes):
        a = avals[t * xs + t]  # kJ/mol * nm^12
        b = bvals[t * xs + t]  # kJ/mol * nm^6
        sig_nm = (a / b) ** (1.0 / 6.0) if b else 0.0
        eps_kj = b * b / (4.0 * a) if a else 0.0
        type_lj[t] = (sig_nm * 10.0, eps_kj / 4.184)
    charges = []
    if nb is not None:
        for i in range(n):
            charges.append(
                nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
            )
    else:
        charges = [0.0] * n
    return [(charges[i], *type_lj[ptypes[i]]) for i in range(n)]


def _coeff_sections_from_typed(
    typed, pair_lj, real_terms: dict | None = None, dihedral_14_weight: float = 1.0
) -> dict[str, list[str]]:
    """Label-keyed LAMMPS coeff sections (LAMMPS ``real`` units) from a typed parmed
    Structure. ``pair_lj`` is a per-atom list of ``(charge, sigma[A], epsilon[kcal/mol])``.
    ``real_terms`` (from :func:`_typed_terms_by_entry`) restricts the bonded terms to the
    representative molecule's real derived entries; when None, all terms are used.
    ``dihedral_14_weight`` is the charmm-dihedral weighting factor written on the
    first Fourier term of each dihedral type: 1.0 for CHARMM-family force fields
    (the dihedral style then re-adds the 1-4 nonbonded at full scale, matching the
    XMLs' ``lj14scale=coulomb14scale=1.0``), 0.0 otherwise (the 1-4 terms are then
    handled by the pair style via ``special_bonds`` — amber 0.5/0.8333, OPLS 0.5/0.5).

    - ``Pair Coeffs``: one ``label eps sigma`` entry per atom type (i != j cross terms
      come from ``pair_modify mix geometric`` at run time).
    - ``Bond Coeffs`` (bond_style harmonic): ``label K r0`` with K in kcal/mol/A^2.
    - ``Angle Coeffs`` (angle_style harmonic): ``label K theta0``, theta0 in degrees.
    - ``Dihedral Coeffs`` (dihedral_style charmm): ``label K n d 1.0`` per Fourier term.
    - ``Improper Coeffs`` (improper_style cvff): ``label K d n`` for periodic impropers
      (d = -1 for phase 180 deg).

    Labels are the same force-field labels reported in ``ForceFieldResult.bonded_types``
    / ``atom_types`` (see :func:`_parmed_term_label`), so the calc can remap them to the
    structure.dat type ids via the potential node's label attributes.
    """
    pair: dict[str, tuple[float, float]] = {}
    for atom, (_q, sig, eps) in zip(typed.atoms, pair_lj):
        label = str(atom.atom_type.name) if atom.atom_type is not None else "?"
        pair[label] = (eps, sig)
    sections: dict[str, list[str]] = {
        "Pair Coeffs": [f"{l} {e:.10g} {s:.10g}" for l, (e, s) in sorted(pair.items())]
    }
    term_lists = real_terms or {
        kind: [[term] for term in terms]
        for kind, terms in {
            "bonds": list(typed.bonds),
            "angles": list(typed.angles),
            "dihedrals": list(typed.dihedrals)
            + list(getattr(typed, "rb_torsions", [])),
            "impropers": list(typed.impropers),
        }.items()
    }
    bonds: dict[str, tuple[float, float]] = {}
    for terms in term_lists["bonds"]:
        for term in terms:
            if term is None or term.type is None:
                continue
            bonds.setdefault(
                _parmed_term_label(term), (float(term.type.k), float(term.type.req))
            )
    if bonds:
        sections["Bond Coeffs"] = [
            f"{l} {k:.10g} {r:.10g}" for l, (k, r) in sorted(bonds.items())
        ]
    # Urey-Bradley: CHARMM-style XMLs carry the 1-3 harmonic term as extra "bonds"
    # in the bond list (parmed exposes them there, not via urey_bradleys); match
    # them to the angle endpoints (atoms 1 and 3) and emit 5-arg angle coeffs
    # (angle_style charmm: E = K (th - th0)^2 + Kub (r13 - r13_0)^2)
    atom_pos = {id(a): i for i, a in enumerate(typed.atoms)}

    def _idx(atom) -> int:
        # parmed atoms carry .idx; duck-typed stubs fall back to list position
        return int(atom_pos.get(id(atom), getattr(atom, "idx", -1)))

    ub_by_pair: dict[tuple[int, int], tuple[float, float]] = {}
    for term in typed.bonds:  # ALL bonds: the 1-3 UB terms are not derived bond entries
        if term is None or term.type is None:
            continue
        idx = sorted(_idx(a) for a in _term_atoms(term))
        if len(idx) == 2:
            ub_by_pair.setdefault(
                (idx[0], idx[1]), (float(term.type.k), float(term.type.req))
            )
    angles: dict[str, list[str]] = {}
    any_ub = False
    for terms in term_lists["angles"]:
        for term in terms:
            if term is None or term.type is None:
                continue
            label = _parmed_term_label(term)
            k, th = float(term.type.k), float(term.type.theteq)
            idx = [_idx(a) for a in _term_atoms(term)]
            ub = (
                ub_by_pair.get((min(idx[0], idx[2]), max(idx[0], idx[2])))
                if len(idx) >= 3
                else None
            )
            if ub is not None:
                any_ub = True
                # parmed already halves the openmm HarmonicBond k, so ub[0] is
                # directly the LAMMPS angle_style charmm K_UB
                angles.setdefault(label, []).append(
                    f"{label} {k:.10g} {th:.10g} {ub[0]:.10g} {ub[1]:.10g}"
                )
            else:
                angles.setdefault(label, []).append(f"{label} {k:.10g} {th:.10g}")
    if angles:
        if any_ub:
            # angle_style charmm needs all angle coeffs in 5-arg form; pad the
            # UB-less ones with zero UB
            for label, ls in angles.items():
                angles[label] = [
                    ln if len(ln.split()) == 5 else f"{ln} 0 0" for ln in ls
                ]
        seen: set[str] = set()
        lines = []
        for _l, ls in sorted(angles.items()):
            for ln in ls:
                if ln not in seen:
                    seen.add(ln)
                    lines.append(ln)
        sections["Angle Coeffs"] = lines
    # dihedrals: one coeff line per periodic Fourier term, with per-term type
    # labels (see _dihedral_entry_labels); weight 1.0 on the first term of each
    # type so the 1-4 nonbonded is counted exactly once per quartet
    dihedrals: dict[str, list[str]] = {}
    for terms in term_lists["dihedrals"]:
        labels = _dihedral_entry_labels(terms)
        if labels is None:
            continue
        li = 0
        for term in terms:
            for t in _dihedral_term_params(term):
                label = labels[li]
                weight = dihedral_14_weight if li == 0 else 0.0
                li += 1
                dihedrals.setdefault(label, []).append(
                    f"{label} {float(t.phi_k):.10g} {int(round(t.per))} "
                    f"{float(t.phase):.10g} {weight:.10g}"
                )
        # entries whose terms carry no Fourier parameters (e.g. an all-zero
        # Ryckaert-Bellemans type) still own their type label in the data file
        # — emit a zero coeff line for the remaining labels, otherwise LAMMPS
        # aborts at run time with "All dihedral coeffs are not set"
        while li < len(labels):
            label = labels[li]
            weight = dihedral_14_weight if li == 0 else 0.0
            # n and d must be integers for dihedral_style charmm (LAMMPS
            # rejects '0.0' with "Expected integer parameter")
            dihedrals.setdefault(label, []).append(f"{label} 0 1 0 {weight:.10g}")
            li += 1
    if dihedrals:
        # dedup identical (label, params) lines: several entries may share one type
        seen: set[str] = set()
        lines = []
        for _l, ls in sorted(dihedrals.items()):
            for ln in ls:
                if ln not in seen:
                    seen.add(ln)
                    lines.append(ln)
        sections["Dihedral Coeffs"] = lines
    impropers: dict[str, list[str]] = {}
    for terms in term_lists["impropers"]:
        for term in terms:
            if term is None:
                continue
            types = term.type if isinstance(term.type, list) else [term.type]
            label = _parmed_term_label(term)
            for t in types:
                if t is None:
                    continue
                if hasattr(t, "phi_k"):  # periodic -> cvff: E = K (1 + d cos(n phi))
                    d = -1 if abs(abs(float(t.phase)) - 180.0) < 1e-6 else 1
                    impropers.setdefault(label, []).append(
                        f"{label} {float(t.phi_k):.10g} {d} {int(round(t.per))}"
                    )
                elif hasattr(t, "psi_k"):  # harmonic (CHARMM): improper_style harmonic
                    impropers.setdefault(label, []).append(
                        f"{label} {float(t.psi_k):.10g} {float(t.psi_eq):.10g}"
                    )
    if impropers:
        seen: set[str] = set()
        lines = []
        for _l, ls in sorted(impropers.items()):
            for ln in ls:
                if ln not in seen:
                    seen.add(ln)
                    lines.append(ln)
        sections["Improper Coeffs"] = lines
    return sections


def _backend_foyer(
    structure, atoms, inference, ff_spec: str = "oplsaa"
) -> ForceFieldResult:
    """SMARTS-based OpenMM-XML force field via Foyer (lazy import; ``[typing]`` extra).

    ``ff_spec`` is a builtin foyer name (``oplsaa``) or an OpenMM XML file (plain
    path, 'openmm-data:<rel>', 'ommff:<rel>'; comma-separated lists allowed) that
    defines SMARTS atom types (``def``/``smirks``) — e.g. oplsaa. Template-based XMLs
    (amber/charmm/lipid) parse to zero SMARTS definitions in Foyer and are served
    by the OpenMM-direct backend (:func:`_backend_openmm`) instead. The
    representative molecule is built as a parmed Structure carrying the bonds plus
    the derived angles/dihedrals/impropers, so Foyer types every bonded term. The
    typed structure is exported to a LAMMPS data file and the ``* Coeffs``
    sections are extracted into the coeff file (best effort, lazy; parmed 4.x
    ships no LAMMPS writer, so this may stay empty); the serialized force field
    remains the provenance attribute.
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
    # apply with the dihedral/improper asserts off so unparameterized torsions are
    # reported below with their atom types instead of foyer's raw counts
    # (OPLS defines no impropers by design, so untyped impropers are normal)
    try:
        typed = force_field.apply(
            parmed_molecule, assert_dihedral_params=False, assert_improper_params=False
        )
    except Exception as exc:
        raise TypingError(
            f"force field {ff_spec!r} (foyer) could not type the representative molecule "
            f"(atoms {[int(a) for a in atoms]}): {exc}; try the 'smirnoff' or 'charmm36' "
            "force field instead"
        ) from exc
    # untyped proper torsions: terms left without a type, plus quartets foyer
    # dropped entirely (it removes unparameterized dihedrals from the structure)
    def _quartet(term) -> tuple:
        idx = [int(a.idx) for a in _term_atoms(term)]
        return tuple(sorted(idx[:2])) + tuple(sorted(idx[2:]))

    before = {_quartet(d) for d in parmed_molecule.dihedrals}
    typed_terms = list(typed.dihedrals) + list(getattr(typed, "rb_torsions", []))
    after = {_quartet(d) for d in typed_terms}
    untyped = {q for q in before - after}
    untyped |= {_quartet(d) for d in typed_terms if getattr(d, "type", None) is None}
    # report untyped proper dihedrals instead of raising: _typing_impl enforces
    # strict typing (raise) vs allow_untyped_dihedrals (treat as zero) generically
    untyped_records = []
    if untyped:
        type_of = {
            int(a.idx): str(getattr(a, "type", None) or "?") for a in typed.atoms
        }
        atom_list = [int(a) for a in atoms]
        for q in sorted(untyped):
            desc = "-".join(
                f"{atom_list[q[k]]}({type_of.get(q[k], '?')})" for k in range(4)
            )
            untyped_records.append(
                {"atoms": [atom_list[q[k]] for k in range(4)], "description": desc}
            )
    labels = [
        # parmed 4.x stores atom.type as a plain str; foyer <=0.7 set an AtomType
        # object — accept both
        None
        if getattr(atom, "type", None) is None
        else str(getattr(atom.type, "name", atom.type))
        for atom in typed.atoms
    ]
    charges = np.asarray(
        [float(getattr(atom, "charge", 0.0) or 0.0) for atom in typed.atoms],
        dtype=np.float64,
    )
    # coeff file: label-keyed * Coeffs sections built from the typed parmed
    # structure (parmed 4.x ships no LAMMPS writer, so the sections are built
    # directly here; best effort — a failure never fails typing)
    coeff_file = b""
    with contextlib.suppress(Exception):
        pair_lj = [
            (
                float(getattr(atom, "charge", 0.0) or 0.0),
                float(atom.atom_type.sigma),
                float(atom.atom_type.epsilon),
            )
            for atom in typed.atoms
        ]
        real_terms = _typed_terms_by_entry(typed, inference, derived, atoms)
        # OPLS 1-4 scaling is 0.5/0.5 via special_bonds, not via the dihedral style
        sections = _coeff_sections_from_typed(
            typed, pair_lj, real_terms, dihedral_14_weight=0.0
        )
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
        untyped_dihedrals=untyped_records or None,
    )


def _match_parameter(match):
    """ParameterType behind a ``find_matches()`` entry (openff-toolkit >= 0.19 wraps it
    in a ``_Match`` object exposing ``parameter_type``; older versions return the
    ParameterType directly)."""
    for attr in ("parameter_type", "parameter"):
        value = getattr(match, attr, None)
        if value is not None:
            return value
    return match


_BOND_ORDER_TO_RDKIT = {1.0: "SINGLE", 2.0: "DOUBLE", 3.0: "TRIPLE"}


def _representative_rdkit(structure, atoms, inference):
    """RDKit molecule of a representative molecule built from the bonds array."""
    from rdkit import Chem

    atoms = [int(a) for a in atoms]
    local = {a: k for k, a in enumerate(atoms)}
    sites = structure.sites
    kind_by_name = _kinds_by_name(structure)
    rw_mol = Chem.RWMol()
    for a in atoms:
        rw_mol.AddAtom(Chem.Atom(_element_of(sites[a], kind_by_name)))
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


def _smirks_label(smirks) -> str:
    """SMIRKS as a coeff-file-safe label: whitespace is dropped (coeff files are
    whitespace-tokenized) and ``#`` becomes ``at`` (``#`` starts a comment in
    LAMMPS data files, and SMIRKS are full of atomic-number ``#``)."""
    return "".join(str(smirks).split()).replace("#", "at")


def _as_quantity_list(value) -> list:
    """openff parameter attribute as a list (multi-term torsions carry lists)."""
    try:
        return list(value)
    except TypeError:
        return [value]


def _qval(value, unit) -> float:
    """Quantity -> float in ``unit``; plain numbers pass through."""
    m_as = getattr(value, "m_as", None)
    return float(m_as(unit)) if m_as is not None else float(value)


def _openff_dihedral_labels(matches) -> list[str] | None:
    """One LAMMPS dihedral-type label per Fourier term of an OpenFF torsion entry
    (same ``<smirks>`` / ``<smirks>~2`` scheme as the parmed exporter)."""
    if not matches:
        return None
    base = _smirks_label(matches[0].smirks)
    n = sum(len(_as_quantity_list(p.k)) for p in matches)
    return [base] + [f"{base}~{k + 1}" for k in range(1, n)]


def _coeff_sections_from_openff(
    force_field, openff_topology, matches_by_entry
) -> dict[str, list[str]]:
    """Label-keyed LAMMPS coeff sections (LAMMPS ``real`` units) from SMIRNOFF
    parameter matches. Labels are the SMIRKS strings, identical to the
    ``bonded_types`` labels. Unit conversions (verified against the toolkit's own
    OpenMM system): bond/angle openmm k == SMIRNOFF k with E = k/2 (x-x0)^2, so
    LAMMPS harmonic K = k/2 (angles: rad^2 -> deg^2); torsion k is used directly
    in the charmm form K (1 + cos(n phi - d)) with 1-4 weight 0.0 (OpenFF scales
    1-4 by 0.5/0.8333 via ``special_bonds amber``)."""
    from openff.units import unit as off_unit

    sections: dict[str, list[str]] = {}
    pair: dict[str, tuple[float, float]] = {}
    vdw = force_field.get_parameter_handler("vdW")
    for _indices, match in vdw.find_matches(openff_topology).items():
        p = _match_parameter(match)
        pair[_smirks_label(p.smirks)] = (
            _qval(p.epsilon, off_unit.kilocalorie_per_mole),
            _qval(p.sigma, off_unit.angstrom),
        )
    if pair:
        sections["Pair Coeffs"] = [
            f"{l} {e:.10g} {s:.10g}" for l, (e, s) in sorted(pair.items())
        ]
    bonds: dict[str, tuple[float, float]] = {}
    for ms in matches_by_entry["bonds"]:
        for p in ms:
            bonds[_smirks_label(p.smirks)] = (
                _qval(p.k, off_unit.kilocalorie_per_mole / off_unit.angstrom**2) / 2.0,
                _qval(p.length, off_unit.angstrom),
            )
    if bonds:
        sections["Bond Coeffs"] = [
            f"{l} {k:.10g} {r:.10g}" for l, (k, r) in sorted(bonds.items())
        ]
    # LAMMPS angle_style harmonic takes K per radian^2 (theta0 in degrees), so
    # K = SMIRNOFF k / 2 directly (no rad->deg conversion)
    angles: dict[str, tuple[float, float]] = {}
    for ms in matches_by_entry["angles"]:
        for p in ms:
            angles[_smirks_label(p.smirks)] = (
                _qval(p.k, off_unit.kilocalorie_per_mole / off_unit.radian**2) / 2.0,
                _qval(p.angle, off_unit.degree),
            )
    if angles:
        sections["Angle Coeffs"] = [
            f"{l} {k:.10g} {th:.10g}" for l, (k, th) in sorted(angles.items())
        ]
    # dihedrals: one charmm-style line per Fourier term, per-term labels, weight 0.0
    dihedrals: dict[str, list[str]] = {}
    for ms in matches_by_entry["dihedrals"]:
        labels = _openff_dihedral_labels(ms)
        if labels is None:
            continue
        li = 0
        for p in ms:
            ks = _as_quantity_list(p.k)
            pers = _as_quantity_list(p.periodicity)
            phases = _as_quantity_list(p.phase)
            for k_q, per_q, ph_q in zip(ks, pers, phases):
                label = labels[li]
                li += 1
                dihedrals.setdefault(label, []).append(
                    f"{label} {_qval(k_q, off_unit.kilocalorie_per_mole):.10g} "
                    f"{int(_qval(per_q, off_unit.dimensionless))} "
                    f"{_qval(ph_q, off_unit.degree):.10g} 0"
                )
    if dihedrals:
        seen: set[str] = set()
        lines = []
        for _l, ls in sorted(dihedrals.items()):
            for ln in ls:
                if ln not in seen:
                    seen.add(ln)
                    lines.append(ln)
        sections["Dihedral Coeffs"] = lines
    impropers: dict[str, list[str]] = {}
    for ms in matches_by_entry["impropers"]:
        for p in ms:
            label = _smirks_label(p.smirks)
            ks = _as_quantity_list(p.k)
            pers = _as_quantity_list(p.periodicity)
            phases = _as_quantity_list(p.phase)
            for k_q, per_q, ph_q in zip(ks, pers, phases):
                d = -1 if abs(abs(_qval(ph_q, off_unit.degree)) - 180.0) < 1e-6 else 1
                impropers.setdefault(label, []).append(
                    f"{label} {_qval(k_q, off_unit.kilocalorie_per_mole):.10g} {d} "
                    f"{int(_qval(per_q, off_unit.dimensionless))}"
                )
    if impropers:
        seen: set[str] = set()
        lines = []
        for _l, ls in sorted(impropers.items()):
            for ln in ls:
                if ln not in seen:
                    seen.add(ln)
                    lines.append(ln)
        sections["Improper Coeffs"] = lines
    return sections


def _backend_openff_smirnoff(
    structure, atoms, inference, ff_name: str = DEFAULT_OPENFF_FORCE_FIELD,
    options: dict | None = None,
) -> ForceFieldResult:
    """Any SMIRNOFF offxml via the OpenFF toolkit (lazy import; ``[typing]`` extra).

    ``ff_name`` is any offxml shipped by ``openff-forcefields`` (Sage ``openff-2.x``,
    Parsley ``openff-1.x``, ...) or a path to one; default Sage ``openff-2.1.0``.
    ``options['allow_untyped_dihedrals']`` relaxes unparameterized proper
    torsions (zero full-wildcard torsion added to a COPY of the force field) —
    see :func:`_typing_impl`.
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
    # hydrogens_are_explicit: the RWMol already carries every H (built from the
    # bonds array), so from_rdkit must not add implicit ones
    molecule = Molecule.from_rdkit(
        rdkit_mol, allow_undefined_stereo=True, hydrogens_are_explicit=True
    )
    force_field = _load_openff_force_field(ff_name)
    openff_topology = molecule.to_topology()
    atoms = [int(a) for a in atoms]
    derived = topology.derive_topology(inference.bonds, len(structure.sites))

    # per-atom vdW SMIRKS label; atoms covered by no match stay None (untyped)
    label_by_atom: dict[int, str] = {}
    vdw_handler = force_field.get_parameter_handler("vdW")
    for indices, match in vdw_handler.find_matches(openff_topology).items():
        for i in indices:
            label_by_atom[int(i)] = _smirks_label(_match_parameter(match).smirks)
    labels = [label_by_atom.get(i) for i in range(molecule.n_atoms)]
    label_of_global = {atoms[i]: label_by_atom.get(i) for i in range(len(atoms))}

    # per-entry matches from the Bonds/Angles/ProperTorsions/ImproperTorsions
    # handlers, aligned with the derived entries of the representative molecule
    handler_names = {
        "bonds": "Bonds",
        "angles": "Angles",
        "dihedrals": "ProperTorsions",
        "impropers": "ImproperTorsions",
    }
    matches_by_entry: dict[str, list] = {}
    bonded_types: dict[str, list] = {}
    for kind, handler_name in handler_names.items():
        by_key: dict = {}
        with contextlib.suppress(Exception):
            handler = force_field.get_parameter_handler(handler_name)
            for indices, match in handler.find_matches(openff_topology).items():
                key = topology.canonical_key(kind, [atoms[int(i)] for i in indices])
                by_key.setdefault(key, []).append(_match_parameter(match))
        rep_entries = representative_bonded_entries(inference, derived, kind, atoms)
        entry_matches = [
            by_key.get(topology.canonical_key(kind, entry), [])
            for _global_idx, entry in rep_entries
        ]
        matches_by_entry[kind] = entry_matches
        if kind == "dihedrals":
            # multi-term torsions: one label per Fourier term (see
            # _openff_dihedral_labels), mirroring the coeff file
            bonded_types[kind] = [_openff_dihedral_labels(ms) for ms in entry_matches]
        else:
            bonded_types[kind] = [
                (_smirks_label(ms[0].smirks) if ms else None) for ms in entry_matches
            ]

    # proper dihedrals with no matching SMIRNOFF parameter: in strict mode raise
    # here with the quartets named (clearer than the raw Unassigned* error that
    # create_openmm_system would raise); when allow_untyped_dihedrals is set,
    # patch a COPY of the force field with a zero full-wildcard torsion so the
    # unmatched dihedrals get a zero barrier (the OPLS convention) and are
    # reported for the typed structure's 'untyped_dihedrals' extra
    allow_untyped = bool((options or {}).get("allow_untyped_dihedrals", False))
    untyped_records = []
    for (_g, entry), ms in zip(
        representative_bonded_entries(inference, derived, "dihedrals", atoms),
        matches_by_entry["dihedrals"],
    ):
        if not ms:
            desc = "-".join(
                f"{a}({label_of_global.get(a) or '?'})" for a in entry
            )
            untyped_records.append({"atoms": [int(a) for a in entry], "description": desc})
    system_ff = force_field
    if untyped_records:
        if not allow_untyped:
            described = "; ".join(r["description"] for r in untyped_records)
            raise TypingError(
                f"force field {ff_name!r} (smirnoff) could not parameterize "
                f"{len(untyped_records)} proper dihedral(s) of the representative "
                f"molecule (atoms {atoms}): {described}; the force field defines no "
                "torsion for these atom-type combinations — allow_untyped_dihedrals=True "
                "treats them as zero (the OPLS convention), or try 'charmm36' / "
                "'opls-aa' instead"
            )
        import copy

        from openff.toolkit.typing.engines.smirnoff.parameters import ProperTorsionType
        from openff.units import unit

        system_ff = copy.deepcopy(force_field)  # never mutate the lru-cached FF
        zero_torsion = ProperTorsionType(
            smirks="[*:1]~[*:2]~[*:3]~[*:4]",
            id="untyped-zero",
            periodicity=[1, 2, 3, 4],
            phase=[0 * unit.radian] * 4,
            k=[0 * unit.kilojoule_per_mole] * 4,
        )
        system_ff.get_parameter_handler("ProperTorsions").add_parameter(
            parameter=zero_torsion, allow_duplicate_smirks=True
        )

    try:
        system = system_ff.create_openmm_system(openff_topology)
    except Exception as exc:
        raise TypingError(
            f"force field {ff_name!r} (smirnoff) could not build the OpenMM system for the "
            f"representative molecule (atoms {atoms}): {exc}; SMIRNOFF "
            "assigns partial charges via am1bcc, which needs AmberTools (antechamber) on "
            "PATH — install it (`conda install -c conda-forge ambertools`) or use a "
            "charge-in-file force field ('opls-aa', 'amber19', 'charmm36', ...) or "
            "'gaff2-bcc' instead"
        ) from exc
    charges = np.zeros(molecule.n_atoms, dtype=np.float64)
    for force in system.getForces():
        if force.__class__.__name__ == "NonbondedForce":
            for i in range(force.getNumParticles()):
                charge, _sigma, _epsilon = force.getParticleParameters(i)
                charges[i] = charge / charge.unit  # elementary charges

    # coeff file: label-keyed * Coeffs sections built from the SMIRNOFF parameters
    # (same SMIRKS labels as bonded_types), in LAMMPS real units
    coeff_file = b""
    with contextlib.suppress(Exception):
        sections = _coeff_sections_from_openff(
            force_field, openff_topology, matches_by_entry
        )
        if sections:
            coeff_file = render_coeff_file(sections)
    return ForceFieldResult(
        np.asarray(labels, dtype=object),
        charges,
        _serialize_force_field(force_field),
        "",  # pair style falls back to _default_pair_style(ff_name)
        coeff_file=coeff_file,
        bonded_types=bonded_types,
        untyped_dihedrals=untyped_records or None,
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
    gaff_version: str = "gaff2",
    charge_method: str = "bcc",
) -> ForceFieldResult:
    """GAFF2 WITH per-molecule charges via AmberTools (lazy; needs ``antechamber`` and
    ``parmchk2`` on PATH — install AmberTools via conda; parmed optional, for coeffs).

    Pipeline: RDKit molecule from the bonds array (3D coords from the unwrapped
    representative) -> PDB -> ``antechamber -at gaff2 -c <charge_method>`` -> mol2 with
    GAFF types + AM1-BCC/RESP charges -> ``parmchk2`` -> frcmod -> parmed LAMMPS export ->
    coeff sections. This is the canonical GAFF charge model (AmberTools is what GAFF was
    parameterized with), hence preferred over the OpenFF route for GAFF.
    """
    import shutil
    import subprocess
    import tempfile

    antechamber = shutil.which("antechamber")
    parmchk2 = shutil.which("parmchk2")
    if not antechamber or not parmchk2:
        raise TypingError(
            "force field 'gaff2-bcc'/'gaff2-resp' requires AmberTools on PATH "
            "(antechamber, parmchk2); install via `conda install -c conda-forge "
            "ambertools`. For a charge-in-file force field that needs no AmberTools "
            "use 'opls-aa', 'charmm36', 'amber19', ... instead."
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
        # coeff file: label-keyed * Coeffs sections from the parmed AMBER parameters,
        # best effort (parmed optional; parmed 4.x ships no LAMMPS writer, so the
        # sections are built directly from the typed structure)
        coeff_file = b""
        with contextlib.suppress(Exception):
            import parmed

            struct = parmed.load_file(mol2_path)
            struct.load_parameters(parmed.load_file(frcmod_path))
            pair_lj = [
                (
                    float(getattr(atom, "charge", 0.0) or 0.0),
                    float(atom.atom_type.sigma),
                    float(atom.atom_type.epsilon),
                )
                for atom in struct.atoms
            ]
            derived = topology.derive_topology(inference.bonds, len(structure.sites))
            real_terms = _typed_terms_by_entry(struct, inference, derived, atoms)
            sections = _coeff_sections_from_typed(
                struct, pair_lj, real_terms, dihedral_14_weight=0.0
            )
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


def _backend_openmm(structure, atoms, inference, ff_spec: str) -> ForceFieldResult:
    """Template-based OpenMM XML force fields typed DIRECTLY with ``openmm.app.ForceField``
    (lazy import; ``[typing]`` extra). No Foyer, no AmberTools: the XML files carry the
    charges.

    ``ff_spec`` is a comma-separated list of XML files given as ``openmm-data:<rel>``
    (openmm's app-data dir: amber14/amber19 proteins, charmm36(+2024), water models),
    ``ommff:<rel>`` (the openmmforcefields package: lipids, GAFF, ...) or plain paths
    (see :func:`_resolve_ff_files`). The representative molecule is built as a parmed
    Structure (bonds + derived angles/dihedrals/impropers); openmm matches residue
    templates by graph, so atom/residue names are not required (CGenFF's ``UNK``
    template in ``charmm36`` matches arbitrary small molecules by graph alone).

    Per-atom labels are the matched template atom-type names and charges come from the
    typed structure (via ``parmed.openmm.load_topology`` on the created System). The
    coeff file carries label-keyed ``* Coeffs`` sections (LAMMPS real units) built
    from the System's forces (:func:`_lj_per_particle` for LJ, the typed parmed
    terms for bonded) via :func:`_coeff_sections_from_typed`; the XML files remain
    the potential node's provenance attribute.
    """
    try:
        from openmm import app
        import parmed.openmm
    except ImportError as exc:
        raise TypingError(
            f"force field {ff_spec!r} (openmm) requires the optional 'openmm' and 'parmed' "
            "packages; install the typing extra (`pip install 'aiida-lammps[typing]'`) into "
            "the Python environment of the profile running this calcfunction (the daemon "
            "profile for daemon workers)"
        ) from exc
    parmed_molecule, derived = _representative_parmed(structure, atoms, inference)
    force_field = _load_openmm_force_field(ff_spec)
    # water models with virtual sites (tip4pew, tip5p, opc, ...) need the extra
    # particles added to the topology before matching
    topology_in = parmed_molecule.topology
    with contextlib.suppress(Exception):
        from openmm import unit

        positions_nm = (
            np.asarray(parmed_molecule.coordinates, dtype=np.float64) / 10.0
        ) * unit.nanometer
        modeller = app.Modeller(topology_in, positions_nm)
        modeller.addExtraParticles(force_field)
        topology_in = modeller.topology
    try:
        system = force_field.createSystem(topology_in, ignoreExternalBonds=True)
    except Exception as exc:
        raise TypingError(
            f"force field {ff_spec!r} (openmm) could not type the representative molecule "
            f"(atoms {[int(a) for a in atoms]}): {exc}; the template-based force fields "
            "match whole residues by graph — single small molecules are covered via "
            "charmm36's CGenFF UNK, proteins/lipids/water via amber*/lipid*/water files; "
            "try 'smirnoff', 'opls-aa' or 'gaff2-bcc' for general organic molecules"
        ) from exc
    # condense_atom_types=False: keep distinct openmm types separate (condensing
    # would merge e.g. C1/C2 and drop their different LJ params)
    typed = parmed.openmm.load_topology(topology_in, system, condense_atom_types=False)
    # virtual sites are appended after the real atoms: keep only the real ones
    n_real = len(parmed_molecule.atoms)
    labels = [
        None if atom.atom_type is None else str(atom.atom_type.name)
        for atom in typed.atoms[:n_real]
    ]
    charges = np.asarray(
        [float(getattr(atom, "charge", 0.0) or 0.0) for atom in typed.atoms[:n_real]],
        dtype=np.float64,
    )
    # coeff file: label-keyed * Coeffs sections from the openmm System (LAMMPS real
    # units); LJ from the System forces (CHARMM keeps it in a CustomNonbondedForce),
    # bonded terms from the typed parmed structure (real derived entries only)
    coeff_file = b""
    with contextlib.suppress(Exception):
        pair_lj = _lj_per_particle(system, topology_in.getNumAtoms())[:n_real]
        real_terms = _typed_terms_by_entry(typed, inference, derived, atoms)
        # CHARMM XMLs carry lj14scale=coulomb14scale=1.0 (1-4 re-added by the
        # dihedral style at full weight); amber/lipid/water XMLs scale 1-4
        # (0.5/0.8333) -> handled by special_bonds in the pair style instead
        w14 = 1.0 if "charmm" in ff_spec.lower() else 0.0
        sections = _coeff_sections_from_typed(
            typed, pair_lj, real_terms, dihedral_14_weight=w14
        )
        if sections:
            coeff_file = render_coeff_file(sections)
    bonded_types = _parmed_bonded_types(typed, inference, derived, atoms)
    # provenance: the concatenated XML files the ForceField was built from
    potential_file = b"\n".join(
        open(path, "rb").read()
        for path in _resolve_ff_files(ff_spec)
        if not path.startswith(("http://", "https://"))
    )
    return ForceFieldResult(
        np.asarray(labels, dtype=object),
        charges,
        potential_file,
        "",  # pair style falls back to _default_pair_style(ff_name)
        coeff_file=coeff_file,
        bonded_types=bonded_types,
    )


def _make_openff_backend(ff_name: str) -> ForceFieldBackend:
    def backend(structure, atoms, inference, options=None):
        return _backend_openff_smirnoff(
            structure, atoms, inference, ff_name=ff_name, options=options
        )

    return backend


def _make_foyer_backend(ff_spec: str) -> ForceFieldBackend:
    def backend(structure, atoms, inference):
        return _backend_foyer(structure, atoms, inference, ff_spec=ff_spec)

    return backend


def _make_openmm_backend(ff_spec: str) -> ForceFieldBackend:
    def backend(structure, atoms, inference):
        return _backend_openmm(structure, atoms, inference, ff_spec=ff_spec)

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


#: engine kind -> backend factory for a spec string (shared by the bundled registry
#: and "ff1+ff2" combination resolution)
_BACKEND_MAKERS: dict[str, Callable[[str], ForceFieldBackend]] = {
    "openmm": _make_openmm_backend,
    "openff": _make_openff_backend,
    "foyer": _make_foyer_backend,
}


def _register_bundled(name: str, kind: str, spec: str) -> None:
    """Register a bundled force field and record its :class:`ForceFieldSpec` so the
    name is also combinable via the ``"ff1+ff2"`` syntax."""
    register_force_field(name, _BACKEND_MAKERS[kind](spec))
    _FORCE_FIELD_SPECS[name] = ForceFieldSpec(kind=kind, spec=spec)


# --- bundled force-field registry -------------------------------------------------
# STATIC registry: every supported force field is registered under a fixed name —
# there is no free-form 'prefix:<spec>' syntax (use register_force_field for custom
# ones). Names resolve to backend factories; the parameter files themselves are parsed
# lazily on first use (see _load_openff_force_field / _load_foyer_force_field /
# _load_openmm_force_field) and cached in-process. Versioned offxml names depend on the
# installed openff-forcefields package; 'openmm-data:'/'ommff:' specs on the installed
# openmm / openmmforcefields packages. Using a name whose files are absent raises a
# clear error at typing time.

# OPLS-AA via Foyer (SMARTS-based OpenMM XML) — the default force field.
_register_bundled("opls-aa", "foyer", "oplsaa")
_register_bundled("oplsaa", "foyer", "oplsaa")

# SMIRNOFF offxml via the OpenFF toolkit. 'smirnoff'/'sage' = latest stable Sage-line
# offxml, 'parsley' = openff-1.3.0; versioned 'openff-<v>' names for the others.
_register_bundled("smirnoff", "openff", DEFAULT_OPENFF_FORCE_FIELD)
_register_bundled("sage", "openff", DEFAULT_OPENFF_FORCE_FIELD)
for _v in ("2.3.0", "2.2.1", "2.2.0", "2.1.0", "2.0.0"):
    _register_bundled(f"openff-{_v}", "openff", f"openff-{_v}")
# Parsley is OpenFF 1.3.0; openff-1.5.1 is not shipped by openff-forcefields
_register_bundled("parsley", "openff", "openff-1.3.0")
_register_bundled("openff-1.3.0", "openff", "openff-1.3.0")

# Template-based OpenMM XMLs typed DIRECTLY with openmm.app.ForceField (charges are
# in the XML files; no AmberTools). Proteins, nucleic acids and small molecules
# (charmm36 bundles CGenFF's UNK, which matches arbitrary small molecules by graph),
# lipids, and standalone water models.
_register_bundled(
    "amber19",
    "openmm",
    "openmm-data:amber19/protein.ff19SB.xml,openmm-data:amber19/tip3p.xml",
)
_register_bundled(
    "amber14",
    "openmm",
    "openmm-data:amber14/protein.ff14SB.xml,openmm-data:amber14/tip3p.xml",
)
_register_bundled(
    "charmm36", "openmm", "openmm-data:charmm36.xml,openmm-data:charmm36/water.xml"
)
_register_bundled(
    "charmm36-2024",
    "openmm",
    "openmm-data:charmm36_2024.xml,openmm-data:charmm36_2024/water.xml",
)
_register_bundled(
    "lipid21", "openmm", "ommff:amber/lipid21.xml,openmm-data:amber19/tip3p.xml"
)
_register_bundled(
    "lipid17", "openmm", "ommff:amber/lipid17.xml,openmm-data:amber14/tip3p.xml"
)
# standalone 3-point water models (4/5-point models like tip4pew/tip5p/opc are NOT
# registered: their charge sits on a virtual site, which plain LAMMPS pair styles
# cannot represent)
for _w in ("tip3p", "spce"):
    _register_bundled(_w, "openmm", f"openmm-data:{_w}.xml")

# pre-combined "organic FF + water model" force fields (openmm XMLs designed to
# combine: amber protein files pair with any openmm 3-point water model; the 1-4
# scale conflict between the XMLs is normalized in _normalize_14_scales). Note:
# OPLS-AA + water is NOT offered — foyer's bundled oplsaa.xml is GROMACS
# class-based (no SMARTS) and cannot merge with openmm template water XMLs; use
# openff (bundles water) or amber for solvated organics, or register a custom
# combo via register_force_field. Combining via "+" with an explicit standalone water
# model (e.g. "amber19+spce") drops the bundled water XML, so exactly one water
# model is loaded (see _combined_spec).
_register_bundled(
    "amber19-spce",
    "openmm",
    "openmm-data:amber19/protein.ff19SB.xml,openmm-data:spce.xml",
)
_register_bundled(
    "amber14-spce",
    "openmm",
    "openmm-data:amber14/protein.ff14SB.xml,openmm-data:spce.xml",
)
# NOTE: amoeba2013/eef1/absinth in openmm's data dir are polarizable or implicit-solvent
# FFs with no plain-LJ LAMMPS equivalent — deliberately NOT registered. Legacy AMBER
# (amber03/10/99sb/99sbildn) and UFF/Dreiding are NOT registered: superseded by
# ff19SB/ff14SB, and their XMLs no longer ship with openmm 8.x.

# GAFF2 with real charges via AmberTools antechamber (the canonical GAFF charge model —
# more reliable for GAFF than the OpenFF route, which itself needs AmberTools for
# am1bcc). The bare openmmforcefields GAFF XMLs carry no templates and are NOT
# registered. GAFF2 is not combinable via "+" (no bundled XML spec).
register_force_field("gaff2-bcc", _make_gaff_bcc_backend("gaff2", "bcc"))
register_force_field("gaff2-resp", _make_gaff_bcc_backend("gaff2", "resp"))
