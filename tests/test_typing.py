"""Tests for :mod:`aiida_lammps.typing`: the ``lammps.typing`` calcfunction.

Seams under test (public behavior only, never internals):

- the calcfunction call itself (inputs, outputs, raised errors), with the
  force-field backend stubbed through the public ``FORCE_FIELD_BACKENDS``
  registry, so CI needs neither Foyer nor OpenFF;
- the grouped-typing behavior: one backend call per similarity category and
  identical per-atom results broadcast to all members of a category;
- the skip-if-``typing``-present passthrough;
- the output arrays (names, shapes, dtypes, values), the ``lammps_type`` kind
  properties and the emitted ``LammpsPotentialData``.

Bonds are always supplied explicitly as a ``bonds`` named array.
"""

from aiida import orm
import numpy as np
import pytest

from aiida_lammps import topology
from aiida_lammps import typing as typing_mod
from aiida_lammps.data.potential import LammpsPotentialData
from aiida_lammps.typing import (
    FORCE_FIELD_BACKENDS,
    TypingError,
    extract_coeff_sections,
    lammps_typing,
    render_coeff_file,
)

CELL10 = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]


# ---------------------------------------------------------------------------
# structure builders (same conventions as tests/test_topology.py)
# ---------------------------------------------------------------------------


def make_structure(atoms, bonds=None, extra_arrays=None):
    """Build an unstored StructureData. `atoms` is a list of (position, symbol)."""
    structure = orm.StructureData(cell=CELL10, pbc=[True, True, True])
    for position, symbol in atoms:
        structure.append_atom(position=position, symbols=symbol)
    if bonds is not None:
        structure.set_array("bonds", np.asarray(bonds, dtype=np.int64))
    for name, array in (extra_arrays or {}).items():
        structure.set_array(name, np.asarray(array))
    return structure


def water_atoms(offset):
    ox, oy, oz = offset
    return [
        ([ox, oy, oz], "O"),
        ([ox + 0.96, oy, oz], "H"),
        ([ox - 0.24, oy + 0.93, oz], "H"),
    ]


def water_bonds(base):
    return [[base, base + 1], [base, base + 2]]


def ethanol_atoms(offset):
    """One ethanol molecule (9 atoms): C-C-O-H plus 5 H."""
    ox, oy, oz = offset
    return [
        ([ox, oy, oz], "C"),
        ([ox + 1.5, oy, oz], "C"),
        ([ox + 2.2, oy + 1.2, oz], "O"),
        ([ox + 3.2, oy + 1.2, oz], "H"),
        ([ox - 0.4, oy + 0.9, oz], "H"),
        ([ox - 0.4, oy - 0.5, oz + 0.8], "H"),
        ([ox - 0.4, oy - 0.5, oz - 0.8], "H"),
        ([ox + 1.9, oy + 0.9, oz + 0.8], "H"),
        ([ox + 1.9, oy - 0.5, oz], "H"),
    ]


def ethanol_bonds(base):
    return [
        [base, base + 1],
        [base + 1, base + 2],
        [base + 2, base + 3],
        [base, base + 4],
        [base, base + 5],
        [base, base + 6],
        [base + 1, base + 7],
        [base + 1, base + 8],
    ]


def chain_atoms(n, offset):
    """A linear chain of n carbon atoms translated by `offset`."""
    ox, oy, oz = offset
    return [([ox + 1.5 * k, oy, oz], "C") for k in range(n)]


def chain_bonds(n, base):
    return [[base + k, base + k + 1] for k in range(n - 1)]


def element(structure, i):
    return structure.get_kind(structure.sites[int(i)].kind_name).symbols[0]


def chain_box(n_chains, n):
    """A box of `n_chains` identical n-carbon chains; returns (atoms, bonds)."""
    atoms, bonds = [], []
    for c in range(n_chains):
        base = c * n
        atoms += chain_atoms(n, [1.0 + 3.0 * c, 1.0, 1.0])
        bonds += chain_bonds(n, base)
    return atoms, bonds


# ---------------------------------------------------------------------------
# stub force-field backend
# ---------------------------------------------------------------------------


class StubBackend:
    """A stand-in force-field backend for the public registry.

    Records every call (the representative atom list) and returns, per
    representative atom at local position ``r``, the label
    ``"<element><r>"`` (or None for local positions in `untyped`), charges
    ``0.1 * (r + 1)`` and a fixed potential file.
    """

    def __init__(
        self,
        untyped=(),
        potential_file=b"# stub force field\n",
        pair_style="lj/cut/coul/long",
        coeff_file=b"",
        bonded_types=None,
        untyped_dihedrals=None,
    ):
        self.calls = []
        self.untyped = set(untyped)
        self.potential_file = potential_file
        self.pair_style = pair_style
        self.coeff_file = coeff_file
        self.bonded_types = bonded_types
        self.untyped_dihedrals = untyped_dihedrals

    def __call__(self, structure, atoms, inference):
        atoms = [int(a) for a in atoms]
        self.calls.append(atoms)
        labels = [
            None if r in self.untyped else f"{element(structure, atoms[r])}{r}"
            for r in range(len(atoms))
        ]
        charges = [0.1 * (r + 1) for r in range(len(atoms))]
        return {
            "atom_types": labels,
            "charges": charges,
            "potential_file": self.potential_file,
            "pair_style": self.pair_style,
            "coeff_file": self.coeff_file,
            "bonded_types": self.bonded_types,
            "untyped_dihedrals": self.untyped_dihedrals,
        }


@pytest.fixture
def stub_backend(monkeypatch):
    """Register a StubBackend under the default force field 'opls-aa'."""
    backend = StubBackend()
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", backend)
    return backend


# ---------------------------------------------------------------------------
# grouped typing: one backend call per similarity category, broadcast results
# ---------------------------------------------------------------------------


def test_identical_chains_typed_once_and_broadcast(aiida_profile, stub_backend):
    atoms, bonds = chain_box(n_chains=3, n=4)
    structure = make_structure(atoms, bonds=bonds)

    result = lammps_typing(structure=structure)

    # one similarity category -> exactly one backend call, on the representative
    assert len(stub_backend.calls) == 1
    assert stub_backend.calls[0] == [0, 1, 2, 3]

    typed = result["structure"]
    typing = typed.get_array("typing")
    charges = typed.get_array("charges")
    assert typing.shape == (12,)
    assert charges.shape == (12,)
    # all three identical chains received identical typing and charges
    rows = typing.reshape(3, 4)
    charge_rows = charges.reshape(3, 4)
    for row, charge_row in zip(rows, charge_rows):
        assert row.tolist() == rows[0].tolist()
        assert charge_row.tolist() == charge_rows[0].tolist()
    # molecule ids inferred and carried on the output
    assert typed.get_array("molecule_ids").tolist() == [1] * 4 + [2] * 4 + [3] * 4


def test_mixed_box_calls_backend_once_per_category(aiida_profile, stub_backend):
    atoms = water_atoms([1.0, 1.0, 1.0]) + ethanol_atoms([5.0, 5.0, 5.0])
    bonds = water_bonds(0) + ethanol_bonds(3)
    structure = make_structure(atoms, bonds=bonds)

    result = lammps_typing(structure=structure, force_field=orm.Str("opls-aa"))

    # water and ethanol are two similarity categories -> two calls
    assert len(stub_backend.calls) == 2
    assert sorted(stub_backend.calls[0]) == [0, 1, 2]
    assert sorted(stub_backend.calls[1]) == list(range(3, 12))

    typing = result["structure"].get_array("typing")
    # type ids are assigned 1..K in order of first appearance over the atoms
    assert typing[:3].tolist() == [1, 2, 3]
    assert typing[3:].tolist() == list(range(4, 13))


def test_typing_with_water_model_skips_ff_for_water(aiida_profile, stub_backend):
    """water_model: water categories are typed from the bundled water model and the
    force-field backend is only called for the non-water categories."""
    atoms = water_atoms([1.0, 1.0, 1.0]) + ethanol_atoms([5.0, 5.0, 5.0])
    bonds = water_bonds(0) + ethanol_bonds(3)
    structure = make_structure(atoms, bonds=bonds)

    result = lammps_typing(
        structure=structure, force_field=orm.Str("opls-aa"), water_model=orm.Str("tip3p")
    )

    # the backend saw only the ethanol category
    assert len(stub_backend.calls) == 1
    assert sorted(stub_backend.calls[0]) == list(range(3, 12))

    typed = result["structure"]
    labels = [
        typed.get_kind(typed.sites[i].kind_name).properties["lammps_type"]
        for i in range(12)
    ]
    assert labels[:3] == ["tip3p_O", "tip3p_H", "tip3p_H"]
    charges = typed.get_array("charges")
    assert np.allclose(charges[:3], [-0.834, 0.417, 0.417])
    # ethanol atoms still typed by the (stub) force field
    assert labels[3] == "C0"
    assert typed.get_array("molecule_ids").tolist() == [1] * 3 + [2] * 9


def test_typing_pure_water_box_needs_no_backend(aiida_profile, stub_backend):
    """A water-only box with water_model never calls the force-field backend."""
    atoms = water_atoms([1.0, 1.0, 1.0]) + water_atoms([5.0, 5.0, 5.0])
    bonds = water_bonds(0) + water_bonds(3)
    structure = make_structure(atoms, bonds=bonds)

    result = lammps_typing(
        structure=structure, force_field=orm.Str("opls-aa"), water_model=orm.Str("spce")
    )

    assert stub_backend.calls == []
    typed = result["structure"]
    labels = [
        typed.get_kind(typed.sites[i].kind_name).properties["lammps_type"]
        for i in range(6)
    ]
    assert labels == ["spce_O", "spce_H", "spce_H"] * 2
    assert np.allclose(
        typed.get_array("charges"), [-0.8476, 0.4238, 0.4238] * 2
    )


def test_typing_unknown_water_model_raises(aiida_profile, stub_backend):
    structure = make_structure(water_atoms([1.0, 1.0, 1.0]), bonds=water_bonds(0))
    with pytest.raises(TypingError, match="unknown water model 'tip4p'"):
        lammps_typing(
            structure=structure,
            force_field=orm.Str("opls-aa"),
            water_model=orm.Str("tip4p"),
        )


def test_default_force_field_is_opls_aa(aiida_profile, stub_backend):
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)

    lammps_typing(structure=structure)  # no force_field argument

    assert len(stub_backend.calls) == 1


def test_custom_backend_registered_by_name(aiida_profile, monkeypatch):
    backend = StubBackend(potential_file=b"# my ff\n", pair_style="lj/cut")
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "my-ff", backend)
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)

    result = lammps_typing(structure=structure, force_field=orm.Str("my-ff"))

    assert len(backend.calls) == 1
    assert result["potential"].read_bytes() == b"# my ff\n"
    assert result["potential"].pair_style == "lj/cut"


# ---------------------------------------------------------------------------
# skip-if-typed passthrough
# ---------------------------------------------------------------------------


def test_already_typed_structure_passes_through_untouched(aiida_profile, stub_backend):
    structure = make_structure(
        water_atoms([1.0, 1.0, 1.0]),
        bonds=water_bonds(0),
        extra_arrays={"typing": np.array([7, 8, 9], dtype=np.int64)},
    )

    result = lammps_typing(structure=structure)

    # presence of a 'typing' array prevents typing: no backend call, no potential
    assert stub_backend.calls == []
    assert set(result.keys()) == {"structure"}
    out = result["structure"]
    # a new node (the input node itself cannot be re-emitted as an output)
    assert out.pk != structure.pk
    # ... carrying the user-supplied typing unchanged
    assert out.get_array("typing").tolist() == [7, 8, 9]
    assert out.get_array("bonds").tolist() == water_bonds(0)
    # the input was not mutated either
    assert structure.get_array("typing").tolist() == [7, 8, 9]


# ---------------------------------------------------------------------------
# output structure: arrays, dtypes, kinds; potential node
# ---------------------------------------------------------------------------


def test_output_arrays_kinds_and_potential(aiida_profile, stub_backend):
    structure = make_structure(
        ethanol_atoms([2.0, 2.0, 2.0]),
        bonds=ethanol_bonds(0),
        extra_arrays={"bond_types": np.ones(8, dtype=np.float64)},
    )

    result = lammps_typing(structure=structure)

    typed = result["structure"]
    # input was not mutated: it never gained a typing array
    assert "typing" not in structure.get_arraynames()
    assert typed.pk != structure.pk

    # per-atom arrays with the right shapes and dtypes
    typing = typed.get_array("typing")
    charges = typed.get_array("charges")
    molecule_ids = typed.get_array("molecule_ids")
    assert typing.shape == (9,) and typing.dtype.kind == "i"
    assert charges.shape == (9,) and charges.dtype.kind == "f"
    assert molecule_ids.shape == (9,) and molecule_ids.dtype.kind == "i"
    assert molecule_ids.tolist() == [1] * 9
    assert np.allclose(charges, [0.1 * (r + 1) for r in range(9)])
    # topology arrays are carried over
    assert typed.get_array("bonds").tolist() == ethanol_bonds(0)
    assert np.allclose(typed.get_array("bond_types"), np.ones(8))

    # kinds rebuilt with lammps_type = FF label string, potential_symbol = element
    ethanol_elements = ["C", "C", "O", "H", "H", "H", "H", "H", "H"]
    for i, site in enumerate(typed.sites):
        properties = typed.get_kind(site.kind_name).properties
        assert properties["lammps_type"] == f"{ethanol_elements[i]}{i}"
        assert properties["potential_symbol"] == ethanol_elements[i]
    # one kind per distinct (element, FF type): 9 atoms -> 9 distinct labels here
    assert len(typed.kinds) == 9

    # the force-field file is emitted as a potential node
    potential = result["potential"]
    assert isinstance(potential, LammpsPotentialData)
    assert potential.read_bytes() == b"# stub force field\n"
    assert potential.pair_style == "lj/cut/coul/long"
    assert set(potential.species) == {"C", "O", "H"}


# ---------------------------------------------------------------------------
# error paths
# ---------------------------------------------------------------------------


def test_untyped_atoms_error_names_atoms_and_suggests_alternative(
    aiida_profile, monkeypatch
):
    backend = StubBackend(untyped={2})
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", backend)
    atoms, bonds = chain_box(n_chains=2, n=4)
    structure = make_structure(atoms, bonds=bonds)

    with pytest.raises(TypingError) as excinfo:
        lammps_typing(structure=structure)

    message = str(excinfo.value)
    # the untyped atoms are named (global index + element) in every member molecule
    assert "2 (C)" in message
    assert "6 (C)" in message
    # and the alternative force field is suggested
    assert "smirnoff" in message


def test_untyped_atoms_with_smirnoff_suggest_opls_aa(aiida_profile, monkeypatch):
    backend = StubBackend(untyped={0})
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "smirnoff", backend)
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)

    with pytest.raises(TypingError) as excinfo:
        lammps_typing(structure=structure, force_field=orm.Str("smirnoff"))

    assert "0 (C)" in str(excinfo.value)
    assert "opls-aa" in str(excinfo.value)


def test_unknown_force_field_lists_available(aiida_profile):
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)

    with pytest.raises(TypingError, match="bogus"):
        lammps_typing(structure=structure, force_field=orm.Str("bogus"))
    try:
        lammps_typing(structure=structure, force_field=orm.Str("bogus"))
    except TypingError as exc:
        assert "opls-aa" in str(exc)


def test_missing_bonds_array_raises(aiida_profile, stub_backend):
    structure = make_structure(water_atoms([1.0, 1.0, 1.0]))  # no bonds array

    with pytest.raises(TypingError, match="bonds"):
        lammps_typing(structure=structure)
    assert stub_backend.calls == []


# ---------------------------------------------------------------------------
# bundled backends without optional dependencies
# ---------------------------------------------------------------------------


def test_removed_and_free_form_names_are_rejected(aiida_profile):
    """The registry is static: legacy/charge-free FF names and the old free-form
    'prefix:<spec>' syntax are all unknown now."""
    from aiida_lammps.typing import get_force_field_backend

    for name in (
        "trappe",
        "espaloma",
        "uff",
        "dreiding",
        "charmm36m",
        "amber03",
        "amber10",
        "amber99sb",
        "amber99sbildn",
        "smirnoff99frosst",
        "gaff",
        "gaff2",
        "gaff-bcc",
        "smirnoff-2.2.1",
        "smirnoff:openff-2.2.0",
        "openff-1.5.1",
        "openff:openff-1.5.1",
        "foyer:oplsaa",
        "foyer:ommff:gaff-2.4.xml",
        "espaloma:latest",
    ):
        assert name not in FORCE_FIELD_BACKENDS, name
        with pytest.raises(TypingError, match="unknown force field"):
            get_force_field_backend(name)


def test_missing_typing_extra_raises_actionable_error(aiida_profile):
    """Without foyer installed, the default 'opls-aa' backend names the extra."""
    try:
        import foyer  # noqa: F401

        pytest.skip("foyer is installed; the missing-extra path cannot be tested")
    except ImportError:
        pass
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)

    with pytest.raises(TypingError, match="foyer"):
        lammps_typing(structure=structure)


# ---------------------------------------------------------------------------
# optional integration test, gated behind the [typing] extra (needs foyer)
# ---------------------------------------------------------------------------


def test_foyer_oplsaa_ethanol_integration(aiida_profile):
    """Ethanol through the real Foyer OPLS-AA backend (skipped without foyer)."""
    pytest.importorskip("foyer")
    structure = make_structure(ethanol_atoms([2.0, 2.0, 2.0]), bonds=ethanol_bonds(0))

    result = lammps_typing(structure=structure)  # default force field: opls-aa

    typed = result["structure"]
    typing = typed.get_array("typing")
    charges = typed.get_array("charges")
    assert typing.shape == (9,) and typing.dtype.kind == "i"
    assert charges.shape == (9,)
    # OPLS-AA charges are conservative
    assert abs(float(charges.sum())) < 1e-6
    assert isinstance(result["potential"], LammpsPotentialData)
    # the coeff file carries R-B torsions converted to charmm-style Fourier terms
    # (weight 0.0: OPLS 1-4 scaling 0.5/0.5 is applied via special_bonds instead)
    from aiida_lammps.typing import extract_coeff_sections

    sections = extract_coeff_sections(result["potential"].read_bytes().decode())
    assert sections["Dihedral Coeffs"], "OPLS R-B torsions must be exported"
    assert all(line.split()[-1] == "0" for line in sections["Dihedral Coeffs"])
    assert (
        sections["Pair Coeffs"] and sections["Bond Coeffs"] and sections["Angle Coeffs"]
    )


def test_openmm_charmm36_ethanol_integration(aiida_profile):
    """Ethanol through the OpenMM-direct backend: charmm36 bundles CGenFF, whose UNK
    template matches arbitrary small molecules by graph (charges from the XML)."""
    pytest.importorskip("openmm")
    pytest.importorskip("parmed")
    structure = make_structure(ethanol_atoms([2.0, 2.0, 2.0]), bonds=ethanol_bonds(0))

    result = lammps_typing(structure=structure, force_field=orm.Str("charmm36"))

    typed = result["structure"]
    charges = typed.get_array("charges")
    assert charges.shape == (9,)
    assert abs(float(charges.sum())) < 1e-6  # CGenFF charges are conservative
    labels = {
        typed.get_kind(s.kind_name).properties["lammps_type"] for s in typed.sites
    }
    assert all(labels) and all(isinstance(l, str) for l in labels)
    assert result["potential"].pair_style == "lj/charmm/coul/long"


def test_openmm_tip3p_water_integration(aiida_profile):
    """A water molecule through the standalone tip3p water model (charges in the XML)."""
    pytest.importorskip("openmm")
    pytest.importorskip("parmed")
    structure = make_structure(water_atoms([2.0, 2.0, 2.0]), bonds=water_bonds(0))

    result = lammps_typing(structure=structure, force_field=orm.Str("tip3p"))

    charges = result["structure"].get_array("charges")
    assert np.allclose(charges, [-0.834, 0.417, 0.417], atol=1e-3)


def test_openmm_untypable_molecule_raises_typing_error(aiida_profile):
    """amber19 has no template matching ethanol -> a clean TypingError, not a raw error."""
    pytest.importorskip("openmm")
    pytest.importorskip("parmed")
    structure = make_structure(ethanol_atoms([2.0, 2.0, 2.0]), bonds=ethanol_bonds(0))

    with pytest.raises(TypingError, match="could not type"):
        lammps_typing(structure=structure, force_field=orm.Str("amber19"))


def test_openff_smirnoff_ethanol_integration(aiida_profile):
    """Ethanol through the real OpenFF SMIRNOFF backend (default openff-2.3.0).
    Skipped without the toolkit, or when the toolkit cannot assign am1bcc charges
    (toolkit < 0.19 needs AmberTools on PATH for that)."""
    pytest.importorskip("openff.toolkit")
    pytest.importorskip("rdkit")
    structure = make_structure(ethanol_atoms([2.0, 2.0, 2.0]), bonds=ethanol_bonds(0))

    try:
        result = lammps_typing(structure=structure, force_field=orm.Str("smirnoff"))
    except TypingError as exc:
        if "am1bcc" in str(exc) or "AmberTools" in str(exc):
            pytest.skip(
                "this openff-toolkit cannot assign am1bcc charges without AmberTools"
            )
        raise

    typed = result["structure"]
    charges = typed.get_array("charges")
    assert charges.shape == (9,)
    assert abs(float(charges.sum())) < 1e-6  # am1bcc charges are conservative
    labels = {
        typed.get_kind(s.kind_name).properties["lammps_type"] for s in typed.sites
    }
    assert all(labels) and all(l.startswith("[") for l in labels)  # SMIRKS labels
    assert result["potential"].pair_style == "lj/cut/coul/long"
    # the coeff file carries SMIRKS-labeled sections (labels are sanitized:
    # whitespace removed, '#' -> 'at', since coeff files are whitespace-tokenized
    # and '#' starts a comment); multi-term torsions get per-term ~N labels with
    # 1-4 weight 0 (OpenFF scales 1-4 via special_bonds amber)
    from aiida_lammps.typing import extract_coeff_sections

    sections = extract_coeff_sections(result["potential"].read_bytes().decode())
    assert sections["Pair Coeffs"] and sections["Bond Coeffs"]
    assert sections["Angle Coeffs"] and sections["Dihedral Coeffs"]
    assert all(
        " " not in ln.split()[0] and "#" not in ln.split()[0]
        for ln in sections["Pair Coeffs"]
    )
    assert all(ln.split()[-1] == "0" for ln in sections["Dihedral Coeffs"])


# ---------------------------------------------------------------------------
# coeff-section extraction (pure-Python LAMMPS data-file parser) and the
# coeff file emitted on the potential node
# ---------------------------------------------------------------------------

SAMPLE_LAMMPS_DATA = """\
# hand-written sample resembling an openff-interchange / parmed LAMMPS export

9 atoms
3 atom types
8 bonds
1 bond types
13 angles
2 angle types

0.0 10.0000000000 xlo xhi
0.0 10.0000000000 ylo yhi
0.0 10.0000000000 zlo zhi

Masses

1 12.0110000000
2 15.9990000000
3 1.0079400000

Pair Coeffs # lj/cut/coul/long

1 0.086 3.17 # CT
2 0.050 3.60 # OH
3 0.030 0.88 # HC

PairIJ Coeffs # lj/cut/coul/long

1 1 0.086 3.17

Bond Coeffs # harmonic

1 340.0 1.09

Angle Coeffs

1 55.0 109.5
2 40.0 107.8

Dihedral Coeffs # opls

Improper Coeffs

Atoms # full

1 1 1 -0.7 0.0 0.0 0.0

Bonds

1 1 1 2
"""


def test_extract_coeff_sections_hand_written_sample():
    sections = extract_coeff_sections(SAMPLE_LAMMPS_DATA)
    assert sections["Pair Coeffs"] == [
        "1 0.086 3.17",
        "2 0.050 3.60",
        "3 0.030 0.88",
    ]
    assert sections["PairIJ Coeffs"] == ["1 1 0.086 3.17"]
    assert sections["Bond Coeffs"] == ["1 340.0 1.09"]
    assert sections["Angle Coeffs"] == ["1 55.0 109.5", "2 40.0 107.8"]
    # empty coeff sections are dropped; non-coeff sections are ignored
    assert "Dihedral Coeffs" not in sections
    assert "Improper Coeffs" not in sections
    assert "Atoms" not in sections and "Bonds" not in sections
    assert "Masses" not in sections


def test_extract_coeff_sections_ignores_counts_box_and_labels():
    text = (
        "5 atoms\n2 atom types\n\n"
        "0.0 10.0 xlo xhi\n0.0 10.0 ylo yhi\n0.0 10.0 zlo zhi\n\n"
        "Pair Coeffs\n\nCT 0.1 1.0\nHC 0.2 1.1\n"
    )
    # type-label entries (alphanumeric first token) are entries, not headers
    assert extract_coeff_sections(text) == {"Pair Coeffs": ["CT 0.1 1.0", "HC 0.2 1.1"]}


def test_render_coeff_file_round_trip():
    sections = extract_coeff_sections(SAMPLE_LAMMPS_DATA)
    coeff_bytes = render_coeff_file(sections)
    text = coeff_bytes.decode()
    assert "Pair Coeffs" in text and "Bond Coeffs" in text
    # canonical data-file order: Pair, PairIJ, Bond, Angle
    assert text.index("Pair Coeffs") < text.index("PairIJ Coeffs")
    assert text.index("PairIJ Coeffs") < text.index("Bond Coeffs")
    assert text.index("Bond Coeffs") < text.index("Angle Coeffs")
    # round-trips through the extractor unchanged
    assert extract_coeff_sections(text) == sections


def _bonded_stub(structure, atoms, inference, coeff_file):
    """A stub backend that also returns per-entry bonded labels + a coeff file.

    Bond/angle/dihedral/improper labels are ``"<kind>-<entry local index>"`` so
    the back-mapped global ids are easy to assert.
    """
    from aiida_lammps import topology as _topology

    atoms = [int(a) for a in atoms]
    derived = _topology.derive_topology(inference.bonds, len(structure.sites))
    bonded = {}
    for kind in _topology.TOPOLOGY_KINDS:
        rep = typing_mod.representative_bonded_entries(inference, derived, kind, atoms)
        bonded[kind] = [f"{kind}-{r}" for r, (_gi, _entry) in enumerate(rep)]
    return StubBackend(
        potential_file=b"<ForceField offxml>stub</ForceField>\n",
        coeff_file=coeff_file,
        bonded_types=bonded,
    )


def test_coeff_file_is_potential_content_and_xml_is_provenance(
    aiida_profile, monkeypatch
):
    coeff = b"# coeff file\n\nPair Coeffs\n\n1 0.1 1.0\n\nBond Coeffs\n\n1 340.0 1.09\n"
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)
    backend = StubBackend(potential_file=b"<ff>x</ff>\n", coeff_file=coeff)
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", backend)

    result = lammps_typing(structure=structure)

    potential = result["potential"]
    # the coeff file is the node content (the pair_coeff/bond_coeff target) ...
    assert potential.read_bytes() == coeff
    assert potential.filename == "opls-aa.coeffs.dat"
    # ... and the serialized FF is kept as a separate provenance attribute
    assert potential.base.attributes.get("force_field_source") == "<ff>x</ff>\n"
    assert potential.model_family == "forcefield"


def test_no_coeff_file_keeps_ff_file_as_content(aiida_profile, stub_backend):
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)

    result = lammps_typing(structure=structure)

    potential = result["potential"]
    assert potential.read_bytes() == b"# stub force field\n"
    assert potential.filename == "opls-aa.ff"
    assert "force_field_source" not in potential.base.attributes.all


def test_bonded_types_backmapped_and_one_based(aiida_profile, monkeypatch):
    """Two identical ethanol molecules -> one backend call; the per-entry FF
    labels are back-mapped through the isomorphism to both molecules and the
    type ids are 1-based in order of first appearance over the entries."""
    from aiida_lammps import topology as _topology

    atoms = ethanol_atoms([1.0, 1.0, 1.0]) + ethanol_atoms([5.0, 5.0, 5.0])
    bonds = ethanol_bonds(0) + ethanol_bonds(9)
    structure = make_structure(atoms, bonds=bonds)
    coeff = b"# c\n\nPair Coeffs\n\n1 0.1 1.0\n"

    # rebuild the stub per call (it needs the representative atoms); wrap it
    def factory(structure, atoms, inference):
        return _bonded_stub(structure, atoms, inference, coeff)(
            structure, atoms, inference
        )

    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", factory)

    result = lammps_typing(structure=structure)
    typed = result["structure"]

    # derived topology arrays are set on the output
    derived = _topology.derive_topology(np.asarray(bonds, dtype=np.int64), 18)
    assert typed.get_array("angles").tolist() == derived.angles.tolist()
    assert typed.get_array("dihedrals").tolist() == derived.dihedrals.tolist()
    assert typed.get_array("impropers").tolist() == derived.impropers.tolist()

    # type arrays: 1-based ids, identical for both (isomorphic) molecules
    for kind in _topology.TOPOLOGY_KINDS:
        type_array = typed.get_array(_topology.TOPOLOGY_TYPE_ARRAYS[kind])
        entries = (
            derived.angles
            if kind == "angles"
            else (
                derived.dihedrals
                if kind == "dihedrals"
                else (derived.impropers if kind == "impropers" else np.asarray(bonds))
            )
        )
        n = len(entries) // 2  # two identical molecules
        first, second = type_array[:n].tolist(), type_array[n:].tolist()
        assert first == second  # broadcast through the isomorphism
        assert min(first) == 1 and max(first) == len(set(first))
        assert sorted(set(first)) == list(range(1, len(set(first)) + 1))
    # labels recorded on the potential node, keyed by kind and 1-based id
    btl = result["potential"].base.attributes.get("bonded_type_labels")
    assert set(btl) == set(_topology.TOPOLOGY_KINDS)
    assert btl["bonds"]["1"].startswith("bonds-")
    assert result["potential"].read_bytes() == coeff


def test_bonded_types_default_to_one_without_backend_labels(
    aiida_profile, stub_backend
):
    """Backend provides no bonded_types -> all *_types arrays default to 1."""
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)

    result = lammps_typing(structure=structure)
    typed = result["structure"]

    from aiida_lammps import topology as _topology

    derived = _topology.derive_topology(np.asarray(bonds, dtype=np.int64), 4)
    assert typed.get_array("angles").tolist() == derived.angles.tolist()
    for kind in _topology.TOPOLOGY_KINDS:
        entries = {
            "bonds": np.asarray(bonds),
            "angles": derived.angles,
            "dihedrals": derived.dihedrals,
            "impropers": derived.impropers,
        }[kind]
        assert typed.get_array(_topology.TOPOLOGY_TYPE_ARRAYS[kind]).tolist() == [
            1
        ] * len(entries)


def test_user_supplied_bond_types_kept_when_backend_has_no_bonded_labels(
    aiida_profile, stub_backend
):
    structure = make_structure(
        water_atoms([1.0, 1.0, 1.0]),
        bonds=water_bonds(0),
        extra_arrays={"bond_types": np.array([2, 2])},
    )

    result = lammps_typing(structure=structure)

    assert result["structure"].get_array("bond_types").tolist() == [2, 2]
    # angle types still default to 1
    assert result["structure"].get_array("angle_types").tolist() == [1]


def test_bonded_types_wrong_length_raises(aiida_profile, monkeypatch):
    backend = StubBackend(bonded_types={"bonds": ["only-one-label"]})
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", backend)
    atoms, bonds = chain_box(1, 4)  # 3 bonds in the representative
    structure = make_structure(atoms, bonds=bonds)

    with pytest.raises(TypingError, match="bond"):
        lammps_typing(structure=structure)


def test_bonded_types_unknown_kind_raises(aiida_profile, monkeypatch):
    backend = StubBackend(bonded_types={"bogus": [1, 2, 3]})
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", backend)
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)

    with pytest.raises(TypingError, match="bogus"):
        lammps_typing(structure=structure)


def test_typed_output_kind_properties_and_labels_section(aiida_profile, stub_backend):
    """Contract: lammps_type = FF label string (writer type key + Atom Type Labels),
    potential_symbol = element (species check passes on the typing output)."""
    from aiida_lammps.data.potential import check_species
    from aiida_lammps.parsers.utils import generate_lammps_structure

    structure = make_structure(ethanol_atoms([0.0, 0.0, 0.0]), bonds=ethanol_bonds(0))
    result = lammps_typing(structure=structure)  # default 'opls-aa' -> stub
    typed = result["structure"]
    potential = result["potential"]
    for site in typed.sites:
        props = typed.get_kind(site.kind_name).properties
        assert isinstance(props["lammps_type"], str)
        assert props["potential_symbol"] in ("C", "H", "O")
    check_species(potential, typed)  # must not raise: potential_symbol is the element
    content, _ = generate_lammps_structure(typed, "full")
    assert "Atom Type Labels" in content
    # the labels section precedes Masses (LAMMPS read_data requirement)
    assert content.index("Atom Type Labels") < content.index("Masses")
    section = content.split("Atom Type Labels\n\n")[1].split("\n\n")[0]
    pairs = [ln.split() for ln in section.splitlines() if ln.strip()]
    # no bare int ids as labels: every label is a real FF label (element+coordination)
    for type_id, label in pairs:
        assert label[0] in ("C", "H", "O"), f"label {label!r} is not an FF label"


def test_force_field_name_resolution_registered_names_only():
    from aiida_lammps.typing import get_force_field_backend

    for name in (
        "opls-aa",
        "oplsaa",
        "smirnoff",
        "sage",
        "parsley",
        "openff-2.3.0",
        "amber19",
        "amber14",
        "charmm36",
        "charmm36-2024",
        "lipid21",
        "tip3p",
        "gaff2-bcc",
        "gaff2-resp",
    ):
        assert callable(get_force_field_backend(name)), name
    with pytest.raises(TypingError, match="unknown force field"):
        get_force_field_backend("no-such-ff")


def test_force_field_combination_plus_syntax():
    """``"ff1+ff2"`` combines same-engine bundled force fields; mixed engines and
    unknown parts are rejected. Pre-registered water combos exist."""
    from aiida_lammps.typing import FORCE_FIELD_BACKENDS, get_force_field_backend

    assert "amber19-spce" in FORCE_FIELD_BACKENDS
    assert "amber14-spce" in FORCE_FIELD_BACKENDS
    # resolves and caches a combined backend
    backend = get_force_field_backend("amber19+spce")
    assert callable(backend)
    assert "amber19+spce" not in FORCE_FIELD_BACKENDS  # public registry stays static
    with pytest.raises(TypingError, match="different engine kinds"):
        get_force_field_backend("amber19+oplsaa")
    with pytest.raises(TypingError, match="unknown force field"):
        get_force_field_backend("amber19+nosuchff")


def test_combination_error_messages_name_the_part():
    """The combination error names the offending part, and registered-but-not-
    combinable names (gaff2-*) get their own message instead of 'unknown'."""
    from aiida_lammps.typing import get_force_field_backend

    with pytest.raises(TypingError, match=r"unknown force field part\(s\) \['nosuchff'\]"):
        get_force_field_backend("amber19+nosuchff")
    with pytest.raises(TypingError, match=r"\['gaff2-bcc'\] are registered but not combinable"):
        get_force_field_backend("gaff2-bcc+spce")


def test_combined_spec_loads_exactly_one_water_model():
    """An explicit standalone water model replaces the water XML bundled in another
    part ('amber19+spce' must not load tip3p.xml AND spce.xml); duplicate files are
    deduplicated."""
    from aiida_lammps.typing import TypingError, _combined_spec

    assert _combined_spec(["amber19", "spce"]) == (
        "openmm-data:amber19/protein.ff19SB.xml,openmm-data:spce.xml"
    )
    assert _combined_spec(["spce", "amber19"]) == (
        "openmm-data:spce.xml,openmm-data:amber19/protein.ff19SB.xml"
    )
    assert _combined_spec(["amber19", "lipid21"]) == (
        "openmm-data:amber19/protein.ff19SB.xml,"
        "openmm-data:amber19/tip3p.xml,"
        "ommff:amber/lipid21.xml"
    )
    with pytest.raises(TypingError, match="multiple water models"):
        _combined_spec(["tip3p", "spce"])


def test_normalize_14_scales_water_first_keeps_protein_scales(tmp_path):
    """Regression: the reference tag must never be a water model's 0.0/0.0 — a
    water-first combination must not rewrite the protein's 1-4 scales to zero."""
    from aiida_lammps.typing import _normalize_14_scales

    def _xml(coulomb, lj):
        return (
            f'<ForceField><NonbondedForce coulomb14scale="{coulomb}" lj14scale="{lj}">'
            "</NonbondedForce></ForceField>\n"
        )

    water = tmp_path / "water.xml"
    water.write_text(_xml("0.0", "0.0"))
    protein = tmp_path / "protein.xml"
    protein.write_text(_xml("0.5", "0.5"))

    for files in ([str(water), str(protein)], [str(protein), str(water)]):
        out = _normalize_14_scales(files)
        # the protein file itself is never rewritten, in either order
        assert str(protein) in out
        # every output tag carries the protein's non-zero 0.5/0.5 scales
        for path in out:
            with open(path, encoding="utf8") as handle:
                text = handle.read()
            assert 'coulomb14scale="0.5"' in text, path
            assert 'lj14scale="0.5"' in text, path


def test_resolve_ff_files_plain_parts_passthrough():
    from aiida_lammps.typing import _resolve_ff_files

    assert _resolve_ff_files("a.xml, b.xml ,http://x/y.xml") == [
        "a.xml",
        "b.xml",
        "http://x/y.xml",
    ]


def test_backends_are_lazy_engines_imported_only_on_use(monkeypatch):
    """Resolving a backend must not import the engine packages or parse parameter files."""
    import sys

    from aiida_lammps.typing import get_force_field_backend

    for name in ("smirnoff", "amber19", "opls-aa"):
        get_force_field_backend(name)
    assert "foyer" not in sys.modules
    assert "openmm" not in sys.modules
    assert not any(m.startswith("openff") for m in sys.modules)

    # block the engines: calling the resolved backend must raise a clear TypingError
    monkeypatch.setitem(sys.modules, "openff.toolkit", None)
    monkeypatch.setitem(sys.modules, "foyer", None)
    monkeypatch.setitem(sys.modules, "openmm", None)
    structure = make_structure(ethanol_atoms([0.0, 0.0, 0.0]), bonds=ethanol_bonds(0))
    inference = topology.infer_molecules(structure)
    atoms = list(range(len(structure.sites)))
    with pytest.raises(TypingError, match="openff-toolkit"):
        get_force_field_backend("smirnoff")(structure, atoms, inference)
    with pytest.raises(TypingError, match="foyer"):
        get_force_field_backend("opls-aa")(structure, atoms, inference)
    with pytest.raises(TypingError, match="openmm"):
        get_force_field_backend("amber19")(structure, atoms, inference)


def test_bundled_force_field_registry_static_and_lazy():
    """The bundled registry lists the concrete FF names; registering/resolving them
    must not import any engine package or parse parameter files."""
    import sys

    from aiida_lammps.typing import FORCE_FIELD_BACKENDS, get_force_field_backend

    expected = {
        "opls-aa",
        "oplsaa",
        "smirnoff",
        "sage",
        "parsley",
        "openff-2.3.0",
        "openff-2.2.1",
        "openff-2.2.0",
        "openff-2.1.0",
        "openff-2.0.0",
        "openff-1.3.0",
        "amber19",
        "amber14",
        "charmm36",
        "charmm36-2024",
        "lipid17",
        "lipid21",
        "tip3p",
        "spce",
        "amber19-spce",
        "amber14-spce",
        "gaff2-bcc",
        "gaff2-resp",
    }
    assert expected == set(FORCE_FIELD_BACKENDS)
    for name in expected:
        assert callable(get_force_field_backend(name))
    assert "foyer" not in sys.modules
    assert "openmm" not in sys.modules
    assert not any(m.startswith("openff") for m in sys.modules)


def test_default_pair_style_is_family_aware():
    from aiida_lammps.typing import _default_pair_style

    # every registered FF is charge-bearing -> lj/cut/coul/long ...
    for name in (
        "opls-aa",
        "smirnoff",
        "sage",
        "openff-2.3.0",
        "amber19",
        "amber14",
        "lipid21",
        "tip3p",
        "spce",
        "gaff2-bcc",
        "gaff2-resp",
    ):
        assert _default_pair_style(name) == "lj/cut/coul/long", name
    # ... except the CHARMM family
    assert _default_pair_style("charmm36") == "lj/charmm/coul/long"
    assert _default_pair_style("charmm36-2024") == "lj/charmm/coul/long"


def test_make_potential_uses_family_default_pair_style():
    from aiida_lammps.typing import _make_potential

    structure = make_structure(ethanol_atoms([0.0, 0.0, 0.0]), bonds=ethanol_bonds(0))
    # backend reports no pair style -> family default by ff name
    node = _make_potential("amber19", b"# ff\n", "", structure, {"1": "CT"})
    assert node.pair_style == "lj/cut/coul/long"
    node = _make_potential("charmm36", b"# ff\n", "", structure, {"1": "C"})
    assert node.pair_style == "lj/charmm/coul/long"
    node = _make_potential("openff-2.3.0", b"# ff\n", "", structure, {"1": "[H]"})
    assert node.pair_style == "lj/cut/coul/long"
    # a backend-reported pair style always wins
    node = _make_potential(
        "amber19", b"# ff\n", "lj/charmm/coul/long", structure, {"1": "CT"}
    )
    assert node.pair_style == "lj/charmm/coul/long"


def test_gaff_bcc_requires_ambertools(monkeypatch):
    """gaff2-bcc raises a clear TypingError when antechamber/parmchk2 are not on PATH."""
    import shutil
    import sys

    from aiida_lammps.typing import get_force_field_backend

    monkeypatch.setattr(shutil, "which", lambda name: None)
    structure = make_structure(ethanol_atoms([0.0, 0.0, 0.0]), bonds=ethanol_bonds(0))
    inference = topology.infer_molecules(structure)
    backend = get_force_field_backend("gaff2-bcc")
    with pytest.raises(TypingError, match="AmberTools"):
        backend(structure, list(range(len(structure.sites))), inference)
    assert "parmed" not in sys.modules


# ---------------------------------------------------------------------------
# coeff-section exporter (pure duck-typed, no engine needed)
# ---------------------------------------------------------------------------


class _StubType:
    def __init__(self, name=None, **params):
        self.name = name
        for k, v in params.items():
            setattr(self, k, v)


class _StubAtom:
    def __init__(self, label, charge=0.0):
        self.atom_type = _StubType(name=label)
        self.charge = charge


class _StubTerm:
    def __init__(self, atoms, ptype, improper=False):
        self._atoms = atoms
        self.type = ptype
        self.improper = improper

    @property
    def atoms(self):
        return self._atoms


def _stub_typed():
    """A duck-typed 'typed parmed structure': 2 C + 1 O + 1 H ethanol-like."""
    from types import SimpleNamespace

    atoms = [_StubAtom("CT"), _StubAtom("CT"), _StubAtom("OH"), _StubAtom("HC")]
    c1, c2, o, h = atoms
    typed = SimpleNamespace()
    typed.atoms = atoms
    typed.bonds = [
        _StubTerm([c1, c2], _StubType(k=340.0, req=1.09)),
        _StubTerm([c2, o], _StubType(k=553.0, req=0.945)),
        _StubTerm([o, h], _StubType(k=553.0, req=0.9572)),
    ]
    typed.angles = [
        _StubTerm([c1, c2, o], _StubType(k=50.0, theteq=109.5)),
        _StubTerm([c2, o, h], _StubType(k=55.0, theteq=108.5)),
    ]
    typed.dihedrals = [
        _StubTerm(
            [c1, c2, o, h],
            [_StubType(phi_k=0.156, per=3, phase=0.0)] * 3,
            improper=False,
        ),
        _StubTerm(
            [h, o, c2, c1], _StubType(phi_k=0.18, per=3, phase=0.0), improper=False
        ),
    ]
    typed.impropers = [
        _StubTerm(
            [c2, o, c1, h], _StubType(phi_k=1.1, per=2, phase=180.0), improper=True
        ),
    ]
    pair_lj = [
        (0.0, 3.5, 0.066),
        (0.0, 3.5, 0.066),
        (0.0, 3.12, 0.17),
        (0.0, 2.5, 0.03),
    ]
    return typed, pair_lj


def test_coeff_sections_from_typed_stub():
    """The exporter emits label-keyed coeff sections in LAMMPS real units:
    Pair Coeffs per atom type, Bond/Angle harmonic entries, Dihedral charmm
    entries (deduped), Improper cvff entries."""
    from aiida_lammps.typing import _coeff_sections_from_typed

    typed, pair_lj = _stub_typed()
    sections = _coeff_sections_from_typed(typed, pair_lj)

    assert sections["Pair Coeffs"] == [
        "CT 0.066 3.5",
        "HC 0.03 2.5",
        "OH 0.17 3.12",
    ]
    assert sections["Bond Coeffs"] == [
        "CT-CT 340 1.09",
        "CT-OH 553 0.945",
        "OH-HC 553 0.9572",
    ]
    assert sections["Angle Coeffs"] == [
        "CT-CT-OH 50 109.5",
        "CT-OH-HC 55 108.5",
    ]
    # multi-term dihedrals: one coeff line per Fourier term with per-term labels
    # (<base>, <base>~2, ...); weight 1.0 on the first term only, so the 1-4
    # nonbonded is counted exactly once per quartet
    assert sections["Dihedral Coeffs"] == [
        "CT-CT-OH-HC 0.156 3 0 1",
        "CT-CT-OH-HC~2 0.156 3 0 0",
        "CT-CT-OH-HC~3 0.156 3 0 0",
        "HC-OH-CT-CT 0.18 3 0 1",
    ]
    # periodic improper with phase 180 deg -> cvff d = -1
    assert sections["Improper Coeffs"] == ["CT-OH-CT-HC 1.1 -1 2"]

    # round-trips through the standalone parser/renderer
    from aiida_lammps.typing import extract_coeff_sections, render_coeff_file

    text = render_coeff_file(sections).decode()
    assert extract_coeff_sections(text) == sections


def test_coeff_file_on_potential_node_and_expansion(aiida_profile, stub_backend):
    """A backend-emitted coeff file becomes the potential node content, and the
    calc-side expander rewrites ``pair_coeff * * potential.dat ...`` into inline
    id-keyed commands (remapped through the structure's lammps_type labels)."""
    from aiida_lammps.validation.renderer import expand_potential_coeff_commands

    coeff = render_coeff_file(
        {
            "Pair Coeffs": ["C0 0.086 3.17", "C1 0.03 2.5"],
            "Bond Coeffs": ["b0 268 1.529"],
        }
    )
    backend = StubBackend(coeff_file=coeff, bonded_types={"bonds": ["b0", "b0", "b0"]})
    import aiida_lammps.typing as tmod

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(tmod.FORCE_FIELD_BACKENDS, "opls-aa", backend)
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)
    result = lammps_typing(structure=structure)
    potential = result["potential"]
    assert potential.read_bytes() == coeff  # coeff file is the node content

    # the stub's per-atom labels are f"{element}{r}" -> C0..C3 for the 4-carbon chain
    commands = [
        {"command": "pair_coeff", "args": ["*", "*", "potential.dat", "C"]},
    ]
    # bonded label for the single bond kind: set on the node like _typing_impl does
    btl = potential.base.attributes.get("bonded_type_labels")
    expanded = expand_potential_coeff_commands(
        commands, potential, result["structure"], "potential.dat"
    )
    pair_entries = [e for e in expanded if e["command"] == "pair_coeff"]
    assert len(pair_entries) == 2  # one inline pair_coeff per Pair Coeffs entry
    assert all(len(e["args"]) == 4 for e in pair_entries)  # i i eps sigma
    # ids are the structure.dat type ids of the labels (first-appearance order)
    from aiida_lammps.parsers.utils import lammps_type_label_to_id_map

    id_of = lammps_type_label_to_id_map(result["structure"], list(potential.species))
    assert pair_entries[0]["args"][:2] == [str(id_of["C0"])] * 2
    assert pair_entries[1]["args"][:2] == [str(id_of["C1"])] * 2
    bond_entries = [e for e in expanded if e["command"] == "bond_coeff"]
    assert len(bond_entries) == 1
    bond_label_to_id = {label: int(tid) for tid, label in btl["bonds"].items()}
    assert bond_entries[0]["args"][0] == str(bond_label_to_id["b0"])
    # bond_style harmonic auto-injected before the first coeff command
    first_coeff = next(
        i for i, e in enumerate(expanded) if e["command"].endswith("_coeff")
    )
    assert expanded[first_coeff - 1] == {"command": "bond_style", "args": ["harmonic"]}
    monkeypatch.undo()


def test_expand_potential_coeff_commands_autoinserts_pair_coeff(
    aiida_profile, stub_backend
):
    """A coeff-file potential with Pair Coeffs but NO coeff command referencing
    potential.dat gets a ``pair_coeff * * potential.dat <species>`` placeholder
    auto-inserted before the first action command and expanded inline (the
    auto-typing workchain flow never writes a referencing command itself)."""
    from aiida_lammps.validation.renderer import expand_potential_coeff_commands

    coeff = render_coeff_file(
        {"Pair Coeffs": ["C0 0.086 3.17"]}
    )  # label exists on the chain
    backend = StubBackend(coeff_file=coeff)
    import aiida_lammps.typing as tmod

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(tmod.FORCE_FIELD_BACKENDS, "opls-aa", backend)
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)
    result = lammps_typing(structure=structure)
    commands = [{"command": "run", "args": ["0"]}]
    expanded = expand_potential_coeff_commands(
        commands, result["potential"], result["structure"], "potential.dat"
    )
    pair_entries = [e for e in expanded if e["command"] == "pair_coeff"]
    assert len(pair_entries) == 1  # the single Pair Coeffs entry, expanded inline
    assert pair_entries[0]["args"][2:] == ["0.086", "3.17"]
    # expanded in place before the run command (after read_data in the calc)
    assert expanded[-1] == {"command": "run", "args": ["0"]}
    # an existing user pair_coeff referencing the file is kept as-is (expanded in place)
    commands2 = [
        {"command": "pair_coeff", "args": ["*", "*", "potential.dat", "C"]},
        {"command": "run", "args": ["0"]},
    ]
    expanded2 = expand_potential_coeff_commands(
        commands2, result["potential"], result["structure"], "potential.dat"
    )
    cmds2 = [e["command"] for e in expanded2]
    assert cmds2.count("pair_coeff") == 1  # user reference expanded in place, no duplicate
    assert cmds2.index("pair_coeff") < cmds2.index("run")
    monkeypatch.undo()


def test_expand_potential_coeff_commands_requires_pair_coeffs(
    aiida_profile, stub_backend
):
    """A coeff-file potential whose sections carry NO Pair Coeffs and no
    pair_coeff command referencing potential.dat is still a hard error (the run
    would have unset pair coeffs)."""
    from aiida.common.exceptions import InputValidationError

    from aiida_lammps.validation.renderer import expand_potential_coeff_commands

    coeff = render_coeff_file({"Bond Coeffs": ["b0 268 1.529"]})
    backend = StubBackend(coeff_file=coeff, bonded_types={"bonds": ["b0", "b0", "b0"]})
    import aiida_lammps.typing as tmod

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(tmod.FORCE_FIELD_BACKENDS, "opls-aa", backend)
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)
    result = lammps_typing(structure=structure)
    with pytest.raises(InputValidationError, match="potential.dat"):
        expand_potential_coeff_commands(
            [{"command": "run", "args": ["0"]}],
            result["potential"],
            result["structure"],
            "potential.dat",
        )
    monkeypatch.undo()


def _fake_coeff_potential(coeff_text, bonded_labels, pair_style="lj/charmm/coul/long"):
    """A minimal stand-in for a typing-emitted coeff-file potential node."""
    from types import SimpleNamespace

    from aiida_lammps.typing import KEY_BONDED_TYPE_LABELS

    pot = SimpleNamespace(
        species=["C"],  # element symbols, as on a typing-produced potential
        pair_style=pair_style,
        base=SimpleNamespace(attributes={KEY_BONDED_TYPE_LABELS: bonded_labels}),
    )
    pot.read_bytes = lambda: coeff_text  # render_coeff_file returns bytes
    return pot


def _typed_two_atom_structure():
    kind = orm.Kind(
        symbols="C",
        name="C",
        properties={"lammps_type": "C0", "potential_symbol": "C"},
    )
    structure = orm.StructureData(cell=CELL10, pbc=[True, True, True])
    structure.append_kind(kind)
    structure.append_atom(position=[1, 1, 1], kind=kind)
    structure.append_atom(position=[2, 1, 1], kind=kind)
    structure.set_array("bonds", np.asarray([[0, 1]], dtype=np.int64))
    return structure


def test_expand_charmm_arity_reconciles_styles_and_special_bonds(aiida_profile):
    """Coeff-file arity drives the style commands: 5-token dihedral lines carry a
    1-4 weight (charmm form) -> special_bonds charmm; 5-arg angle lines ->
    angle_style charmm (rewriting a preset-injected harmonic, padding 3-arg
    angle_coeff lines to 5); 3-token improper lines -> improper_style harmonic."""
    from aiida_lammps.validation.renderer import expand_potential_coeff_commands

    coeff = render_coeff_file(
        {
            "Pair Coeffs": ["C0 0.086 3.17"],
            "Bond Coeffs": ["b0 268 1.529"],
            # mixed arity: 3-arg (water-style) + 5-arg charmm line
            "Angle Coeffs": ["a0 55 104.52", "a1 60 109.5 2.0 1.0"],
            "Dihedral Coeffs": ["d0 1.13 1 0 1"],
            "Improper Coeffs": ["i0 50 0"],
        }
    )
    bonded_labels = {
        "bonds": {"1": "b0"},
        "angles": {"1": "a0", "2": "a1"},
        "dihedrals": {"1": "d0"},
        "impropers": {"1": "i0"},
    }
    potential = _fake_coeff_potential(coeff, bonded_labels)
    structure = _typed_two_atom_structure()
    commands = [
        {"command": "pair_style", "args": ["lj/charmm/coul/long", "8.0", "10.0"]},
        {"command": "angle_style", "args": ["harmonic"]},  # preset-injected
        {"command": "special_bonds", "args": ["amber"]},  # preset default
        {"command": "pair_coeff", "args": ["*", "*", "potential.dat", "C"]},
        {"command": "run", "args": ["0"]},
    ]
    expanded = expand_potential_coeff_commands(
        commands, potential, structure, "potential.dat"
    )
    by_cmd: dict[str, list] = {}
    for e in expanded:
        by_cmd.setdefault(e["command"], []).append(e)
    # preset-injected harmonic angle_style rewritten to charmm (5-arg angle lines)
    assert by_cmd["angle_style"][0]["args"] == ["charmm"]
    # 3-token improper coeffs -> harmonic improper style
    assert by_cmd["improper_style"][0]["args"] == ["harmonic"]
    imp = by_cmd["improper_coeff"]
    assert len(imp) == 1 and len(imp[0]["args"]) == 3  # type K chi0
    # weighted (5-token) dihedral lines -> special_bonds charmm (1-4 weight 0)
    assert by_cmd["special_bonds"][0]["args"] == ["charmm"]
    # angle_coeff lines: the 5-arg one kept, the 3-arg one padded to 5 (UB 0 0)
    angle_coeffs = by_cmd["angle_coeff"]
    assert len(angle_coeffs) == 2
    assert sorted(len(e["args"]) for e in angle_coeffs) == [5, 5]
    padded = next(e for e in angle_coeffs if e["args"][-2:] == ["0", "0"])
    assert padded["args"][1:3] == ["55", "104.52"]


def test_expand_weighted_dihedral_rejects_non_charmm_pair_style(aiida_profile):
    """dihedral_style charmm needs the lj14 tables of a lj/charmm/* pair style;
    a lj/cut pair style with weighted dihedral coeffs is a validation error."""
    from aiida.common.exceptions import InputValidationError

    from aiida_lammps.validation.renderer import expand_potential_coeff_commands

    coeff = render_coeff_file(
        {
            "Pair Coeffs": ["C0 0.086 3.17"],
            "Dihedral Coeffs": ["d0 1.13 1 0 1"],
        }
    )
    potential = _fake_coeff_potential(
        coeff, {"dihedrals": {"1": "d0"}}, pair_style="lj/cut/coul/long"
    )
    structure = _typed_two_atom_structure()
    commands = [
        {"command": "pair_style", "args": ["lj/cut/coul/long", "10.0"]},
        {"command": "pair_coeff", "args": ["*", "*", "potential.dat", "C"]},
        {"command": "run", "args": ["0"]},
    ]
    with pytest.raises(InputValidationError, match="lj/charmm"):
        expand_potential_coeff_commands(commands, potential, structure, "potential.dat")


def test_expand_zero_weight_dihedral_allows_non_charmm_pair_style(aiida_profile):
    """5-token dihedral coeff lines with ALL-ZERO 1-4 weights (the OPLS/AMBER
    convention: 1-4 nonbonded is handled via special_bonds, e.g. 'lj 0 0 0.5')
    do NOT require a lj/charmm pair style — LAMMPS only demands lj/charmm when a
    weight is non-zero. The preset's special_bonds must be kept, not rewritten
    to charmm."""
    from aiida_lammps.validation.renderer import expand_potential_coeff_commands

    coeff = render_coeff_file(
        {
            "Pair Coeffs": ["C0 0.086 3.17"],
            "Dihedral Coeffs": ["d0 1.13 1 0 0.0", "d0 0.2 2 180 0.0"],
        }
    )
    potential = _fake_coeff_potential(
        coeff, {"dihedrals": {"1": "d0"}}, pair_style="lj/cut/coul/long"
    )
    structure = _typed_two_atom_structure()
    commands = [
        {"command": "pair_style", "args": ["lj/cut/coul/long", "12", "12"]},
        {"command": "special_bonds", "args": ["lj", "0", "0", "0.5", "coul", "0", "0", "0.5"]},
        {"command": "pair_coeff", "args": ["*", "*", "potential.dat", "C"]},
        {"command": "run", "args": ["0"]},
    ]
    expanded = expand_potential_coeff_commands(commands, potential, structure, "potential.dat")
    by_cmd = {}
    for e in expanded:
        by_cmd.setdefault(e["command"], []).append(e)
    # dihedral_style charmm still set (5-token coeff form), but no error, and the
    # OPLS special_bonds is preserved (NOT overwritten with charmm)
    assert by_cmd["dihedral_style"][0]["args"] == ["charmm"]
    assert by_cmd["special_bonds"][0]["args"] == ["lj", "0", "0", "0.5", "coul", "0", "0", "0.5"]
    assert by_cmd["pair_style"][0]["args"] == ["lj/cut/coul/long", "12", "12"]


def test_avoid_double_integration_excludes_rigid_groups():
    from aiida_lammps.validation.renderer import avoid_double_integration

    commands = [
        {"command": "fix", "args": ["aiida_rigid", "aiida_water", "rigid", "molecule"]},
        {"command": "fix", "args": ["aiida_md", "all", "nve"]},
        {"command": "run", "args": ["10"]},
    ]
    out = avoid_double_integration(commands)
    fix_md = next(e for e in out if e["command"] == "fix" and e["args"][0] == "aiida_md")
    assert fix_md["args"][1] == "aiida_mobile"
    grp = next(e for e in out if e["command"] == "group")
    assert grp["args"] == ["aiida_mobile", "subtract", "all", "aiida_water"]
    # the rigid fix itself is untouched
    fix_rigid = next(
        e for e in out if e["command"] == "fix" and e["args"][0] == "aiida_rigid"
    )
    assert fix_rigid["args"][1] == "aiida_water"
    # no rigid fix -> unchanged
    plain = [{"command": "fix", "args": ["aiida_md", "all", "nve"]}]
    assert avoid_double_integration(plain) == plain


def test_avoid_double_integration_merges_nvt_into_rigid_nvt_all_rigid():
    # rigid/CG default: rigid fix on `all` + nvt on `all` -> the thermostat must
    # move onto the rigid bodies (rigid/nvt); aiida_mobile would be empty, so
    # no empty-group fix is emitted (that combination froze the whole run)
    from aiida_lammps.validation.renderer import avoid_double_integration

    commands = [
        {"command": "fix", "args": ["aiida_rigid", "all", "rigid", "molecule"]},
        {"command": "fix", "args": ["aiida_md", "all", "nvt", "temp", "300.0", "300.0", "0.5"]},
        {"command": "run", "args": ["200"]},
    ]
    out = avoid_double_integration(commands)
    fix_rigid = next(e for e in out if e["command"] == "fix" and e["args"][0] == "aiida_rigid")
    assert fix_rigid["args"] == [
        "aiida_rigid", "all", "rigid/nvt", "molecule", "temp", "300.0", "300.0", "0.5",
    ]
    # no mobile group/fix at all when the rigid groups are `all`
    assert not any(e["command"] == "group" for e in out)
    assert not any(e["command"] == "fix" and e["args"][0] == "aiida_md" for e in out)
    assert any(e["command"] == "run" for e in out)


def test_avoid_double_integration_merges_nvt_partial_rigid_keeps_mobile():
    # partial rigidity: rigid bodies get rigid/nvt, mobile atoms keep the nvt fix
    from aiida_lammps.validation.renderer import avoid_double_integration

    commands = [
        {"command": "fix", "args": ["aiida_rigid", "aiida_water", "rigid", "molecule"]},
        {"command": "fix", "args": ["aiida_md", "all", "nvt", "temp", "300.0", "300.0", "0.5"]},
    ]
    out = avoid_double_integration(commands)
    fix_rigid = next(e for e in out if e["command"] == "fix" and e["args"][0] == "aiida_rigid")
    assert fix_rigid["args"][:3] == ["aiida_rigid", "aiida_water", "rigid/nvt"]
    assert fix_rigid["args"][3:] == ["molecule", "temp", "300.0", "300.0", "0.5"]
    fix_md = next(e for e in out if e["command"] == "fix" and e["args"][0] == "aiida_md")
    assert fix_md["args"][1] == "aiida_mobile"
    grp = next(e for e in out if e["command"] == "group")
    assert grp["args"] == ["aiida_mobile", "subtract", "all", "aiida_water"]


def test_avoid_double_integration_merges_npt_into_rigid_npt():
    from aiida_lammps.validation.renderer import avoid_double_integration

    commands = [
        {"command": "fix", "args": ["aiida_rigid", "all", "rigid", "molecule"]},
        {"command": "fix", "args": ["aiida_md", "all", "npt", "temp", "300.0", "300.0", "0.5",
                                    "iso", "1.0", "1.0", "0.5"]},
    ]
    out = avoid_double_integration(commands)
    fix_rigid = next(e for e in out if e["command"] == "fix" and e["args"][0] == "aiida_rigid")
    assert fix_rigid["args"] == [
        "aiida_rigid", "all", "rigid/npt", "molecule",
        "temp", "300.0", "300.0", "0.5", "iso", "1.0", "1.0", "0.5",
    ]


def test_move_labelmap_after_read():
    from aiida_lammps.validation.renderer import move_labelmap_after_read

    commands = [
        {"command": "units", "args": ["real"]},
        {"command": "labelmap", "args": ["atom", "1", "CT"]},
        {"command": "read_data", "args": ["structure.dat"]},
        {"command": "run", "args": ["0"]},
    ]
    out = move_labelmap_after_read(commands)
    assert [e["command"] for e in out] == [
        "units",
        "read_data",
        "labelmap",
        "run",
    ]


# ---------------------------------------------------------------------------
# untyped proper dihedrals: strict by default, allow_untyped_dihedrals drops
# them from the typed topology (a missing torsion term is zero by the OPLS
# convention) and records them on the typed structure's 'untyped_dihedrals' extra
# ---------------------------------------------------------------------------


def test_untyped_dihedrals_strict_raises_with_hint(aiida_profile, monkeypatch):
    """A backend-reported untyped dihedral aborts typing in strict mode, naming
    the quartet and the allow_untyped_dihedrals escape hatch."""
    backend = StubBackend(
        untyped_dihedrals=[{"atoms": [0, 1, 2, 3], "description": "0(C0)-1(C1)-2(C2)-3(C3)"}]
    )
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", backend)
    atoms, bonds = chain_box(1, 4)  # butane backbone: one proper dihedral 0-1-2-3
    structure = make_structure(atoms, bonds=bonds)

    with pytest.raises(TypingError) as excinfo:
        lammps_typing(structure=structure)

    message = str(excinfo.value)
    assert "proper dihedral" in message
    assert "0(C0)-1(C1)-2(C2)-3(C3)" in message
    assert "allow_untyped_dihedrals" in message


def test_untyped_dihedrals_allowed_drops_entries_and_records_extra(
    aiida_profile, monkeypatch
):
    """With allow_untyped_dihedrals=True the untyped dihedral entries are removed
    from the typed structure (so the LAMMPS data file carries no coeff-less
    dihedral type) and reported on the 'untyped_dihedrals' extra."""
    backend = StubBackend(
        untyped_dihedrals=[{"atoms": [0, 1, 2, 3], "description": "0(C0)-1(C1)-2(C2)-3(C3)"}]
    )
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", backend)
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)

    result = lammps_typing(structure=structure, allow_untyped_dihedrals=orm.Bool(True))

    typed = result["structure"]
    # the single derived dihedral 0-1-2-3 was dropped
    assert typed.get_array("dihedrals").shape == (0, 4)
    # bonds/angles survive
    assert typed.get_array("bonds").shape == (3, 2)
    assert typed.get_array("angles").shape == (2, 3)
    untyped = typed.get_extra("untyped_dihedrals")
    assert len(untyped) == 1
    assert "0(C0)-1(C1)-2(C2)-3(C3)" in untyped[0]


def test_untyped_dihedrals_allowed_drops_pair_swapped_quartet(aiida_profile, monkeypatch):
    """Backends may report the quartet with an end pair internally swapped
    (e.g. foyer's sorted-pairs key); the drop must still match the derived
    entry (here the dihedral is 3-2-1-0, reported as 0-1-2-3 swapped)."""
    backend = StubBackend(
        untyped_dihedrals=[{"atoms": [1, 0, 2, 3], "description": "1(C1)-0(C0)-2(C2)-3(C3)"}]
    )
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", backend)
    atoms, bonds = chain_box(1, 4)  # butane backbone: one proper dihedral 0-1-2-3
    structure = make_structure(atoms, bonds=bonds)

    result = lammps_typing(structure=structure, allow_untyped_dihedrals=orm.Bool(True))

    typed = result["structure"]
    assert typed.get_array("dihedrals").shape == (0, 4)
    assert len(typed.get_extra("untyped_dihedrals")) == 1


MINI_FF_XML = """<ForceField>
  <AtomTypes>
    <Type name="C" class="C" element="C" mass="12.011" def="[C]"/>
  </AtomTypes>
  <HarmonicBondForce>
    <Bond class1="C" class2="C" length="0.154" k="300.0"/>
  </HarmonicBondForce>
  <HarmonicAngleForce>
    <Angle class1="C" class2="C" class3="C" angle="1.9" k="50.0"/>
  </HarmonicAngleForce>
  <NonbondedForce coulomb14scale="0.5" lj14scale="0.5">
    <Atom type="C" charge="0.0" sigma="0.34" epsilon="0.36"/>
  </NonbondedForce>
</ForceField>
"""


def test_foyer_untyped_dihedral_strict_then_allowed_integration(
    aiida_profile, monkeypatch, tmp_path
):
    """Real Foyer backend with a minimal XML that defines bonds/angles but NO
    torsion: the butane dihedral is untyped — strict raises, allowed drops it."""
    pytest.importorskip("foyer")
    xml = tmp_path / "mini.xml"
    xml.write_text(MINI_FF_XML)
    monkeypatch.setitem(
        FORCE_FIELD_BACKENDS, "opls-aa", typing_mod._make_foyer_backend(str(xml))
    )
    atoms, bonds = chain_box(1, 4)
    structure = make_structure(atoms, bonds=bonds)

    with pytest.raises(TypingError, match="allow_untyped_dihedrals"):
        lammps_typing(structure=structure)

    result = lammps_typing(structure=structure, allow_untyped_dihedrals=orm.Bool(True))
    typed = result["structure"]
    assert typed.get_array("dihedrals").shape == (0, 4)
    assert len(typed.get_extra("untyped_dihedrals")) == 1


# ---------------------------------------------------------------------------
# coeff-coverage regression: label-bearing types must always get a coeff line
# ---------------------------------------------------------------------------


def test_zero_rb_torsion_gets_zero_coeff_line():
    """An all-zero Ryckaert-Bellemans torsion type still owns its dihedral type
    label in the data file — the coeff file must carry a zero line for it,
    otherwise LAMMPS aborts with "All dihedral coeffs are not set"."""
    from types import SimpleNamespace as NS

    from aiida_lammps.typing import _coeff_sections_from_typed

    def atom(i, tname):
        return NS(idx=i, atom_type=NS(name=tname))

    rb_type = NS(c0=0.0, c1=0.0, c2=0.0, c3=0.0, c4=0.0, c5=0.0, smirks=None, name=None, id=None)
    term = NS(atoms=[atom(0, "C"), atom(1, "C"), atom(2, "C"), atom(3, "C")], type=rb_type)
    typed = NS(
        atoms=[atom(i, "C") for i in range(4)],
        bonds=[],
        angles=[],
        dihedrals=[],
        rb_torsions=[term],
        impropers=[],
    )
    sections = _coeff_sections_from_typed(typed, [(0.0, 3.0, 0.1)] * 4, dihedral_14_weight=0.0)
    # n and d are integers: dihedral_style charmm rejects '0.0' ("Expected
    # integer parameter instead of '0.0'")
    assert sections["Dihedral Coeffs"] == ["C-C-C-C 0 1 0 0"]


def test_all_untyped_improper_kind_dropped_from_typed_structure(aiida_profile, monkeypatch):
    """A bonded kind that a backend reported but left entirely untyped (OPLS
    defines no impropers) must not appear in the typed structure at all — the
    data-file writer would otherwise emit a section of default type-1 entries
    with no coeffs ("All improper coeffs are not set")."""
    backend = StubBackend(
        bonded_types={
            "bonds": ["b0", "b1", "b2"],
            "angles": ["a0", "a1", "a2"],
            "dihedrals": [],
            "impropers": [None],  # provided but untyped -> kind dropped
        }
    )
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", backend)
    # branched 4-atom molecule: 3 bonds, 3 angles, 1 improper, no dihedrals
    atoms = [([0, 0, 0], "C"), ([1, 0, 0], "C"), ([0, 1, 0], "C"), ([0, 0, 1], "C")]
    bonds = [[0, 1], [0, 2], [0, 3]]
    structure = make_structure(atoms, bonds=bonds)

    typed = lammps_typing(structure=structure)["structure"]

    imp = typed.get_array("impropers") if "impropers" in typed.get_arraynames() else None
    assert imp is None or len(imp) == 0
    assert typed.get_array("bonds").shape == (3, 2)
    assert typed.get_array("angles").shape == (3, 3)


def test_typing_writes_bond_orders_separate_from_bond_types(aiida_profile, stub_backend):
    """The typed structure carries ``bond_orders`` (chemical order) IN ADDITION to
    ``bond_types`` (LAMMPS bond-type ids for the data-file Bonds section)."""
    structure = make_structure(
        water_atoms([1.0, 1.0, 1.0]),
        bonds=water_bonds(0),
        extra_arrays={
            "bond_types": np.array([7, 8]),        # LAMMPS btype ids on an already-typed input
            "bond_orders": np.array([1.0, 1.0]),   # chemical orders
        },
    )
    result = lammps_typing(structure=structure)
    typed = result["structure"]
    assert typed.get_array("bond_types").tolist() == [7, 8]
    assert "bond_orders" in typed.get_arraynames()
    assert np.allclose(typed.get_array("bond_orders"), [1.0, 1.0])
