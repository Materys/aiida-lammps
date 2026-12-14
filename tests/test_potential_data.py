"""Tests for the v2 LammpsPotentialData: scan at creation, gating, species check."""

import io
import os

from aiida.common.exceptions import ValidationError
import pytest

from aiida_lammps.data.potential import (
    LammpsPotentialData,
    check_species,
    kind_potential_symbol,
    rescan_and_gate,
)

FIXTURES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tools",
    "potcheck",
    "tests",
    "fixtures",
)
BENIGN = os.path.join(FIXTURES, "benign.pkl")
MALICIOUS = os.path.join(FIXTURES, "malicious_posix_system.pkl")


def test_from_file_text_potential(aiida_profile):
    node = LammpsPotentialData.from_file(
        io.BytesIO(b"# ace-like\nelements: [Al]\n"),
        pair_style="pace",
        species=["Al"],
        filename="p.yace",
    )
    assert node.pair_style == "pace"
    assert node.species == ["Al"]
    assert node.scan_verdict == "allow"
    assert not node.is_mlip


def test_from_file_malicious_denied_at_creation(aiida_profile):
    with pytest.raises(ValidationError, match="denied"):
        LammpsPotentialData.from_file(
            MALICIOUS, pair_style="mliap unified", filename="evil.pth"
        )


def test_from_file_benign_mlip(aiida_profile):
    node = LammpsPotentialData.from_file(BENIGN, filename="model.pth")
    assert node.scan_verdict == "allow"
    assert node.is_mlip
    assert node.model_family == "torchscript"


def test_rescan_gating(aiida_profile):
    node = LammpsPotentialData.from_file(BENIGN, filename="model.pth")
    # MLIP without the flag -> refused
    with pytest.raises(ValidationError, match="allow_unsafe_potentials"):
        rescan_and_gate(node, allow_unsafe_potentials=False)
    # with the flag -> ok
    report = rescan_and_gate(node, allow_unsafe_potentials=True)
    assert report["verdict"] == "allow"


def test_forged_verdict_attribute_rescan_rejects(aiida_profile):
    """A forged scan_verdict=allow attribute must not bypass the calc-time re-scan."""
    # store a malicious file but forge the attribute
    with open(MALICIOUS, "rb") as handle:
        data = handle.read()
    # from_file would raise; build the node directly and forge the attribute
    node = LammpsPotentialData(io.BytesIO(data), filename="forged.pth")
    node.base.attributes.set("scan_verdict", "allow")
    node.base.attributes.set("pair_style", "mliap unified")
    node.base.attributes.set("species", [])
    node.base.attributes.set("model_family", "mace")
    with pytest.raises(ValidationError, match="deny"):
        rescan_and_gate(node, allow_unsafe_potentials=True)


def test_species_check(aiida_profile, structure_al):
    good = LammpsPotentialData.from_file(
        io.BytesIO(b"species: Al\n"),
        pair_style="lj/cut",
        species=["Al"],
        filename="p.txt",
    )
    check_species(good, structure_al)  # no error
    bad = LammpsPotentialData.from_file(
        io.BytesIO(b"species: Fe\n"),
        pair_style="lj/cut",
        species=["Fe"],
        filename="p2.txt",
    )
    with pytest.raises(ValidationError, match="not in the potential"):
        check_species(bad, structure_al)


def test_kind_properties_degrade_on_upstream(aiida_profile, structure_al):
    """kind.properties exists on the fork; getattr default {} on upstream 2.7.x."""
    kind = structure_al.kinds[0]
    props = getattr(kind, "properties", {})
    assert props == {}  # upstream aiida-core 2.7.0 in this env
    assert kind_potential_symbol(kind) == "Al"

    # simulate fork behaviour
    class FakeKind:
        symbols = ("X",)
        properties = {"potential_symbol": "Al"}  # noqa: RUF012

    assert kind_potential_symbol(FakeKind()) == "Al"


def test_data_only_potential_needs_no_flag(aiida_profile):
    node = LammpsPotentialData.from_file(
        io.BytesIO(b"%YAML 1.0\nelements: [Al]\n"), pair_style="pace", filename="p.yace"
    )
    report = rescan_and_gate(node, allow_unsafe_potentials=False)
    assert report["verdict"] == "allow"
