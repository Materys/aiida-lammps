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

from aiida_lammps.data.potential import LammpsPotentialData
from aiida_lammps.typing import (
    FORCE_FIELD_BACKENDS,
    TypingError,
    lammps_typing,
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
    ):
        self.calls = []
        self.untyped = set(untyped)
        self.potential_file = potential_file
        self.pair_style = pair_style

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

    # kinds rebuilt with lammps_type (matching the typing array) and the FF label
    ethanol_elements = ["C", "C", "O", "H", "H", "H", "H", "H", "H"]
    for i, site in enumerate(typed.sites):
        properties = typed.get_kind(site.kind_name).properties
        assert properties["lammps_type"] == int(typing[i])
        assert properties["potential_symbol"] == f"{ethanol_elements[i]}{i}"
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


def test_trappe_backend_united_atom_zero_charges(aiida_profile):
    """The bundled 'trappe' backend needs no optional package: q = 0, UA labels."""
    atoms, bonds = chain_box(n_chains=2, n=4)
    structure = make_structure(atoms, bonds=bonds)

    result = lammps_typing(structure=structure, force_field=orm.Str("trappe"))

    typed = result["structure"]
    charges = typed.get_array("charges")
    assert np.allclose(charges, 0.0)  # united-atom TraPPE: q = 0
    # chain ends (1 bond) and inner atoms (2 bonds) get distinct UA labels
    labels = {
        int(t): typed.get_kind(site.kind_name).properties["potential_symbol"]
        for site, t in zip(typed.sites, typed.get_array("typing"))
    }
    assert sorted(set(labels.values())) == ["C1", "C2"]
    assert result["potential"].pair_style == "lj/cut"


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
