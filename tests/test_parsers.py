"""Parser tests: exit codes 309/400/401-402, trajectory output, write_data structure."""

import os

from aiida import orm
from aiida.common.links import LinkType
import pytest

from aiida_lammps.data.binary_trajectory import LammpsBinaryTrajectory
from aiida_lammps.parsers.base import LammpsBaseParser

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

DUMP_CMD = {
    "command": "dump",
    "args": [
        "d1",
        "all",
        "custom",
        "5",
        "traj.bin",
        "id",
        "type",
        "x",
        "y",
        "z",
        "vx",
        "vy",
        "vz",
    ],
}


def _make_calc_node(aiida_profile, aiida_localhost, fixture_dir, commands):
    node = orm.CalcJobNode(
        computer=aiida_localhost, process_type="aiida.calculations:lammps.base"
    )
    node.set_option("scheduler_stdout", "_scheduler-stdout.txt")
    node.set_option("scheduler_stderr", "_scheduler-stderr.txt")
    parameters = orm.Dict({"commands": commands})
    parameters.store()
    node.add_incoming(
        parameters, link_type=LinkType.INPUT_CALC, link_label="parameters"
    )
    node.store()
    retrieved = orm.FolderData()
    for fname in os.listdir(fixture_dir):
        retrieved.base.repository.put_object_from_file(
            os.path.join(fixture_dir, fname), fname
        )
    retrieved.store()
    retrieved.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")
    node.store()
    return node


def _run_parser(node):
    """Run the parser; returns (exit_code_or_None, outputs_dict)."""
    parser = LammpsBaseParser(node)
    result = parser.parse()
    return result, parser._outputs


def test_parse_ok_binary_trajectory(aiida_profile, aiida_localhost):
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "atom_style", "args": ["atomic"]},
        {"command": "boundary", "args": ["p", "p", "p"]},
        {"command": "read_data", "args": ["structure.dat"]},
        {"command": "pair_style", "args": ["lj/cut", "2.5"]},
        {"command": "pair_coeff", "args": ["*", "*", "0.1", "1.0"]},
        DUMP_CMD,
        {"command": "run", "args": ["20"]},
    ]
    node = _make_calc_node(
        aiida_profile, aiida_localhost, os.path.join(FIXTURES, "ok"), commands
    )
    result, outputs = _run_parser(node)
    assert result is None
    assert "results" in outputs
    assert "trajectories.d1" in outputs
    traj = outputs["trajectories.d1"]
    assert isinstance(traj, LammpsBinaryTrajectory)
    assert traj.number_steps == 5
    assert traj.time_steps == [0, 5, 10, 15, 20]
    assert traj.field_names == ["id", "type", "x", "y", "z", "vx", "vy", "vz"]
    step = traj.get_step(-1)
    assert step["timestep"] == 20
    assert step["natoms"] == 4
    assert "time_dependent_computes" in outputs


def test_parse_run_error_309_with_partial_results(aiida_profile, aiida_localhost):
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "run", "args": ["10"]},
        DUMP_CMD,
    ]
    node = _make_calc_node(
        aiida_profile, aiida_localhost, os.path.join(FIXTURES, "error"), commands
    )
    result, outputs = _run_parser(node)
    assert result.status == 309
    # partial results attached
    assert "results" in outputs
    errors = outputs["results"].get_dict()["compute_variables"]["errors"]
    assert errors and "Unknown command" in errors[0]["message"]


def test_parse_walltime_400(aiida_profile, aiida_localhost):
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "run", "args": ["10"]},
        DUMP_CMD,
    ]
    node = _make_calc_node(
        aiida_profile, aiida_localhost, os.path.join(FIXTURES, "walltime"), commands
    )
    result, outputs = _run_parser(node)
    assert result.status == 400
    assert "trajectories.d1" in outputs  # partial trajectory still attached


def test_parse_minimize_not_converged_402(aiida_profile, aiida_localhost):
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "minimize", "args": ["1.0e-6", "1.0e-6", "100", "200"]},
    ]
    node = _make_calc_node(
        aiida_profile, aiida_localhost, os.path.join(FIXTURES, "minimize_nc"), commands
    )
    result, _outputs = _run_parser(node)
    assert result.status == 402


def test_write_data_structure_reuses_kinds_with_properties(
    aiida_profile, aiida_localhost
):
    """write_data output must reuse the input Kind objects (incl. properties on the fork)."""
    from aiida_lammps.parsers.utils import parse_lammps_data_file

    # build an input structure whose kind carries properties (fork) or not (upstream)
    structure = orm.StructureData(cell=[[4.05, 0, 0], [0, 4.05, 0], [0, 0, 4.05]])
    try:
        kind = orm.Kind(symbols="Al", name="Al", properties={"potential_symbol": "Al"})
    except (TypeError, ValueError):
        # upstream aiida-core 2.7.x has no Kind.properties
        kind = orm.Kind(symbols="Al", name="Al")
    structure.append_kind(kind)
    structure.append_atom(position=[0, 0, 0], kind=kind)
    structure.store()

    data_file = """# final structure

1 atoms
1 atom types

0.0 4.05 xlo xhi
0.0 4.05 ylo yhi
0.0 4.05 zlo zhi

Masses

1 26.9815385

Atoms

1 1 0.1 0.2 0.3
"""
    out = parse_lammps_data_file(data_file, structure)
    assert len(out.sites) == 1
    out_kind = out.kinds[0]
    assert out_kind.name == "Al"
    # properties survive on the fork; on upstream they are simply absent
    assert getattr(out_kind, "properties", {}) == getattr(kind, "properties", {})
    assert list(out.sites[0].position) == [0.1, 0.2, 0.3]


def test_write_data_parse_image_flags_and_box_origin(aiida_profile, aiida_localhost):
    """Modern write_data appends image flags and may not be origin-aligned.

    Regression test for the meta-convergence loop: after `fix box/relax` the
    box bounds are shifted (e.g. xlo=0.025...) and atom lines carry trailing
    integer image flags -- these must not be mistaken for coordinates.
    """
    from aiida_lammps.parsers.utils import parse_lammps_data_file

    structure = orm.StructureData(cell=[[1.6, 0, 0], [0, 1.6, 0], [0, 0, 1.6]])
    structure.append_atom(position=[0, 0, 0], symbols="Al")
    structure.store()

    data_file = """LAMMPS data file via write_data, version 13 Nov 2026, timestep = 9, units = lj

4 atoms
1 atom types

0.02519308952366599 1.5748069104763343 xlo xhi
0.02519308952366599 1.5748069104763343 ylo yhi
0.02519308952366599 1.5748069104763343 zlo zhi
0 0 0 xy xz yz

Masses

1 1

Atoms # atomic

1 1 0.02519308952366599 0.02519308952366599 0.02519308952366599 0 0 0
2 1 0.02519308952366599 0.7999999999999998 0.7999999999999998 0 0 0
3 1 0.7999999999999998 0.02519308952366599 0.7999999999999998 1 0 0
4 1 0.7999999999999998 0.7999999999999998 0.02519308952366599 0 0 0
"""
    out = parse_lammps_data_file(data_file, structure)
    cell = out.cell
    assert round(float(cell[0][0]), 6) == 1.549614
    positions = [list(site.position) for site in out.sites]
    # image flags are not coordinates; positions are shifted by the box origin
    assert positions[0] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    assert positions[1] == pytest.approx([0.0, 0.77481, 0.77481], abs=1e-4)
    assert positions[2] == pytest.approx([0.77481, 0.0, 0.77481], abs=1e-4)
    assert positions[3] == pytest.approx([0.77481, 0.77481, 0.0], abs=1e-4)


def test_parse_missing_output_304(aiida_profile, aiida_localhost):
    node = orm.CalcJobNode(
        computer=aiida_localhost, process_type="aiida.calculations:lammps.base"
    )
    node.set_option("scheduler_stdout", "_scheduler-stdout.txt")
    node.set_option("scheduler_stderr", "_scheduler-stderr.txt")
    parameters = orm.Dict({"commands": [{"command": "run", "args": ["10"]}]})
    parameters.store()
    node.add_incoming(
        parameters, link_type=LinkType.INPUT_CALC, link_label="parameters"
    )
    node.store()
    retrieved = orm.FolderData()
    retrieved.store()
    retrieved.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")
    node.store()
    result, _outputs = _run_parser(node)
    assert result.status == 304


DATA_FILE = """LAMMPS data file via write_data

4 atoms
1 atom types

0.0 4.05 xlo xhi
0.0 4.05 ylo yhi
0.0 4.05 zlo zhi
0 0 0 xy xz yz

Masses

1 26.9815385

Atoms # atomic

1 1 0.0 0.0 0.0 0 0 0
2 1 0.0 2.025 2.025 0 0 0
3 1 2.025 0.0 2.025 0 0 0
4 1 2.025 2.025 0.0 0 0 0
"""

TEXT_DUMP = """ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
4
ITEM: BOX BOUNDS xy xz yz
0 4.05
0 4.05
0 4.05
ITEM: ATOMS id type x y z
1 1 0.0 0.0 0.0
2 1 0.0 2.025 2.025
3 1 2.025 0.0 2.025
4 1 2.025 2.025 0.0
"""


def test_parser_collects_all_generated_files_as_dynamic_outputs(
    aiida_profile, aiida_localhost, tmp_path
):
    """All dumps / write_data / write_restart files become dynamic outputs."""
    import shutil

    fixture_dir = tmp_path / "retrieved"
    fixture_dir.mkdir()
    for fname in os.listdir(os.path.join(FIXTURES, "ok")):
        shutil.copy(os.path.join(FIXTURES, "ok", fname), fixture_dir / fname)
    # a second binary dump + a text dump
    shutil.copy(fixture_dir / "traj.bin", fixture_dir / "traj2.bin")
    (fixture_dir / "traj.txt").write_text(TEXT_DUMP)
    # two write_data files + two restart files
    (fixture_dir / "final1.dat").write_text(DATA_FILE)
    (fixture_dir / "final2.dat").write_text(DATA_FILE)
    (fixture_dir / "r1.restart").write_bytes(b"restart-bytes-1")
    (fixture_dir / "r2.restart").write_bytes(b"restart-bytes-2")

    commands = [
        {
            "command": "dump",
            "args": [
                "d1",
                "all",
                "custom",
                "5",
                "traj.bin",
                "id",
                "type",
                "x",
                "y",
                "z",
            ],
        },
        {
            "command": "dump",
            "args": [
                "d2",
                "all",
                "custom",
                "10",
                "traj2.bin",
                "id",
                "type",
                "x",
                "y",
                "z",
            ],
        },
        {
            "command": "dump",
            "args": [
                "d3",
                "all",
                "custom",
                "5",
                "traj.txt",
                "id",
                "type",
                "x",
                "y",
                "z",
            ],
        },
        {"command": "write_data", "args": ["final1.dat"]},
        {"command": "write_data", "args": ["final2.dat"]},
        {"command": "write_restart", "args": ["r1.restart"]},
        {"command": "write_restart", "args": ["r2.restart"]},
        {"command": "run", "args": ["20"]},
    ]
    node = _make_calc_node(aiida_profile, aiida_localhost, str(fixture_dir), commands)
    result, outputs = _run_parser(node)
    assert result is None or getattr(result, "status", 0) == 0

    # dynamic namespaces: every generated file is an output (flat dotted labels)
    from aiida_lammps.data.trajectory import LammpsTrajectory

    assert isinstance(outputs["trajectories.d1"], LammpsBinaryTrajectory)
    assert isinstance(outputs["trajectories.d2"], LammpsBinaryTrajectory)
    assert isinstance(outputs["trajectories.d3"], LammpsTrajectory)
    assert isinstance(outputs["structures.final1_dat"], orm.StructureData)
    assert isinstance(outputs["structures.final2_dat"], orm.StructureData)
    assert len(outputs["structures.final1_dat"].sites) == 4
    assert len(outputs["structures.final2_dat"].sites) == 4
    assert isinstance(outputs["restartfiles.r1_restart"], orm.SinglefileData)
    assert isinstance(outputs["restartfiles.r2_restart"], orm.SinglefileData)

    # namespaces are the only outputs now (no duplicate singular nodes)
    assert "trajectory" not in outputs
    assert "structure" not in outputs
    assert "restartfile" not in outputs


# ---------------------------------------------------------------------------
# ticket 02: structure.dat writer/reader for atom_style molecular / full
# ---------------------------------------------------------------------------


def _kind(symbols, name, properties=None):
    """Kind carrying fork ``properties`` when the aiida-core fork is in use."""
    try:
        return orm.Kind(symbols=symbols, name=name, properties=properties or {})
    except (TypeError, ValueError):
        # upstream aiida-core 2.7.x has no Kind.properties
        return orm.Kind(symbols=symbols, name=name)


def _append_site(structure, kind_name, position):
    """Append a site bound to an existing kind (no kind deduplication)."""
    from aiida.orm.nodes.data.structure import Site

    structure.append_site(Site(kind_name=kind_name, position=position))


def _typed_molecule():
    """4-atom chain C-C-H-H carrying charges / molecule_ids / topology arrays.

    C1/C2 share the potential symbol 'C' (H1/H2 share 'H'), so potential-symbol
    numbering must collapse them into one atom type each.
    """
    import numpy as np

    structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    kinds = {
        "C1": _kind("C", "C1", {"potential_symbol": "C"}),
        "C2": _kind("C", "C2", {"potential_symbol": "C"}),
        "H1": _kind("H", "H1", {"potential_symbol": "H"}),
        "H2": _kind("H", "H2", {"potential_symbol": "H"}),
    }
    for kind in kinds.values():
        structure.append_kind(kind)
    positions = [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [3.0, 1.0, 1.0], [4.0, 1.0, 1.0]]
    for name, pos in zip(kinds, positions):
        _append_site(structure, name, pos)
    structure.set_array("charges", np.array([0.4, -0.4, 0.1, -0.1]))
    structure.set_array("molecule_ids", np.array([5, 5, 5, 5]))
    structure.set_array("bonds", np.array([[0, 1], [1, 2], [2, 3]]))
    structure.set_array("bond_types", np.array([1, 2, 1]))
    structure.set_array("angles", np.array([[0, 1, 2], [1, 2, 3]]))
    structure.set_array("angle_types", np.array([1, 2]))
    structure.set_array("dihedrals", np.array([[0, 1, 2, 3]]))
    structure.set_array("dihedral_types", np.array([1]))
    structure.set_array("impropers", np.array([[1, 0, 2, 3]]))
    structure.set_array("improper_types", np.array([2]))
    return structure


def _atom_lines(content, header="Atoms"):
    """The atom lines of a data-file section with the given header."""
    assert f"{header}\n\n" in content, content
    block = content.split(f"{header}\n\n", 1)[1]
    # the block ends at the first blank line (or end of file)
    return block.split("\n\n")[0].splitlines()


def _section_lines(content, title):
    assert f"\n{title}\n\n" in content, content
    return content.split(f"\n{title}\n\n", 1)[1].split("\n\n")[0].splitlines()


EXPECTED_FULL_DAT = (
    """# generated by aiida_lammps

4 atoms
2 atom types
3 bonds
2 bond types
2 angles
2 angle types
1 dihedrals
1 dihedral types
1 impropers
2 improper types

0.0        10.0000000000 xlo xhi
0.0        10.0000000000 ylo yhi
0.0        10.0000000000 zlo zhi
        0.0000000000         0.0000000000         0.0000000000 xy xz yz

Masses

"""
    # mass lines end with a trailing space; build them via concatenation so no
    # source line carries trailing whitespace while the expected bytes are unchanged
    "1 "
    + format(12.0107, "20.10f")
    + " \n"
    + "2 "
    + format(1.00794, "20.10f")
    + " \n"
    + """
Atoms # full

1 5 1 0.4         1.0000000000         1.0000000000         1.0000000000
2 5 1 -0.4         2.0000000000         1.0000000000         1.0000000000
3 5 2 0.1         3.0000000000         1.0000000000         1.0000000000
4 5 2 -0.1         4.0000000000         1.0000000000         1.0000000000

Bonds

1 1 1 2
2 2 2 3
3 1 3 4

Angles

1 1 1 2 3
2 2 2 3 4

Dihedrals

1 1 1 2 3 4

Impropers

1 2 2 1 3 4
"""
)


def test_full_atom_style_golden_structure_dat():
    """Golden structure.dat for a small molecule with a bonds array under atom_style full."""
    from aiida_lammps.parsers.utils import generate_lammps_structure

    content, _ = generate_lammps_structure(_typed_molecule(), "full")
    assert content == EXPECTED_FULL_DAT


def test_full_atom_style_renders_all_fields_and_sections():
    from aiida_lammps.parsers.utils import generate_lammps_structure

    content, _ = generate_lammps_structure(_typed_molecule(), "full")
    # header counts (only for the sections actually present)
    assert "4 atoms\n" in content
    assert "2 atom types\n" in content  # C and H only (potential-symbol dedup)
    assert "3 bonds\n2 bond types\n" in content
    assert "2 angles\n2 angle types\n" in content
    assert "1 dihedrals\n1 dihedral types\n" in content
    assert "1 impropers\n2 improper types\n" in content
    # no extra/bond/per/atom headroom is ever emitted
    assert "extra" not in content
    # Masses
    assert "\nMasses\n\n" in content
    # Atoms section carries the style comment and id molecule type q x y z
    assert "\nAtoms # full\n\n" in content
    lines = _atom_lines(content, "Atoms # full")
    assert len(lines) == 4
    first = lines[0].split()
    assert first[0] == "1"  # atom id
    assert first[1] == "5"  # molecule id
    assert first[2] == "1"  # atom type (C)
    assert float(first[3]) == 0.4  # charge
    assert len(first) == 7  # id molecule type q x y z
    # C sites -> type 1, H sites -> type 2
    assert [int(line.split()[2]) for line in lines] == [1, 1, 2, 2]
    assert [int(line.split()[1]) for line in lines] == [5, 5, 5, 5]
    # topology sections (1-based atom ids, in array order)
    assert _section_lines(content, "Bonds") == ["1 1 1 2", "2 2 2 3", "3 1 3 4"]
    assert _section_lines(content, "Angles") == ["1 1 1 2 3", "2 2 2 3 4"]
    assert _section_lines(content, "Dihedrals") == ["1 1 1 2 3 4"]
    assert _section_lines(content, "Impropers") == ["1 2 2 1 3 4"]


def test_molecular_atom_style_has_molecule_column_but_no_charge():
    from aiida_lammps.parsers.utils import generate_lammps_structure

    content, _ = generate_lammps_structure(_typed_molecule(), "molecular")
    assert "\nAtoms # molecular\n\n" in content
    lines = _atom_lines(content, "Atoms # molecular")
    first = lines[0].split()
    assert len(first) == 6  # id molecule type x y z (no q)
    assert first[1] == "5" and first[2] == "1"
    # bond-capable style: topology sections are rendered
    assert "3 bonds\n2 bond types\n" in content
    assert _section_lines(content, "Bonds") == ["1 1 1 2", "2 2 2 3", "3 1 3 4"]


def test_charge_style_never_emits_topology_or_molecule_columns():
    from aiida_lammps.parsers.utils import generate_lammps_structure

    content, _ = generate_lammps_structure(_typed_molecule(), "charge")
    assert "Bonds" not in content
    assert "bonds\n" not in content
    assert "Atoms #" not in content  # legacy header, byte-identical layout
    lines = _atom_lines(content, "Atoms")
    first = lines[0].split()
    assert len(first) == 6  # id type q x y z (no molecule column)
    assert first[1] == "1"  # type
    assert float(first[2]) == 0.4  # q from the charges array
    # positions unchanged layout
    assert len(lines) == 4


def test_atomic_style_ignores_arrays_entirely():
    from aiida_lammps.parsers.utils import generate_lammps_structure

    typed = _typed_molecule()
    # same kinds/positions but without any arrays
    plain = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    for kind in typed.kinds:
        plain.append_kind(kind)
    for site in typed.sites:
        _append_site(plain, site.kind_name, list(site.position))
    content_typed, _ = generate_lammps_structure(typed, "atomic")
    content_plain, _ = generate_lammps_structure(plain, "atomic")
    # arrays must not influence atomic output at all
    assert content_typed == content_plain
    assert "Bonds" not in content_typed
    lines = _atom_lines(content_typed, "Atoms")
    assert len(lines[0].split()) == 5  # id type x y z


def test_unsupported_atom_style_raises():
    from aiida_lammps.parsers.utils import generate_lammps_structure

    with pytest.raises(ValueError, match="atom_style"):
        generate_lammps_structure(_typed_molecule(), "sphere")


def test_image_flags_emitted_for_molecular_styles_only():
    """Image flags (nx ny nz) are emitted only for molecular-capable styles
    (molecular/full); atomic/charge output stays byte-identical to the legacy
    writer even for atoms outside the box."""
    from aiida_lammps.parsers.utils import (
        generate_lammps_structure,
        parse_lammps_data_file,
    )

    def _structure_with_out_of_box_atom():
        structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
        kind = _kind("C", "C")
        structure.append_kind(kind)
        _append_site(structure, "C", [-0.5, 10.5, 2.0])
        return structure

    # molecular-capable styles: the out-of-box atom gets image flags -1 1 0
    for style in ("molecular", "full"):
        content, _ = generate_lammps_structure(_structure_with_out_of_box_atom(), style)
        header = f"Atoms # {style}"
        line = _atom_lines(content, header)[0]
        assert line.split()[-3:] == ["-1", "1", "0"]
    # atomic/charge: no image flags, the Atoms line has the legacy field count
    for style in ("atomic", "charge"):
        content, _ = generate_lammps_structure(_structure_with_out_of_box_atom(), style)
        line = _atom_lines(content, "Atoms")[0]
        n_fields = 6 if style == "charge" else 5
        assert len(line.split()) == n_fields
        assert line.split()[-3:] != ["-1", "1", "0"]
    # atoms inside the box get no image flags (byte-identical legacy layout)
    structure2 = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    kind = _kind("C", "C")
    structure2.append_kind(kind)
    _append_site(structure2, "C", [1.0, 1.0, 1.0])
    content2, _ = generate_lammps_structure(structure2, "atomic")
    assert len(_atom_lines(content2, "Atoms")[0].split()) == 5
    # round-trip: the flags are not mistaken for coordinates
    content = generate_lammps_structure(_structure_with_out_of_box_atom(), "full")[0]
    structure = _structure_with_out_of_box_atom()
    out = parse_lammps_data_file(content, structure)
    assert list(out.sites[0].position) == pytest.approx([-0.5, 10.5, 2.0], abs=1e-9)


def test_atomic_out_of_box_atom_matches_legacy_golden():
    """Regression: an atomic structure with an out-of-box atom renders WITHOUT
    image flags and matches the legacy (pre-image-flags) golden bytes."""
    from aiida_lammps.parsers.utils import generate_lammps_structure

    structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    kind = _kind("C", "C")
    structure.append_kind(kind)
    _append_site(structure, "C", [-0.5, 10.5, 2.0])
    content, _ = generate_lammps_structure(structure, "atomic")
    expected = (
        "# generated by aiida_lammps\n"
        "\n"
        "1 atoms\n"
        "1 atom types\n"
        "\n"
        "0.0        10.0000000000 xlo xhi\n"
        "0.0        10.0000000000 ylo yhi\n"
        "0.0        10.0000000000 zlo zhi\n"
        "        0.0000000000         0.0000000000         0.0000000000 xy xz yz\n"
        "\n"
        "Masses\n"
        "\n"
        "1 " + format(12.0107, "20.10f") + " \n" + "\n"
        "Atoms\n"
        "\n" + "1 1 " + f"{-0.5:20.10f} {10.5:20.10f} {2.0:20.10f}" + "\n"
    )
    assert content == expected


def test_atom_type_numbering_follows_potential_symbol_order():
    from aiida_lammps.parsers.utils import generate_lammps_structure

    # two kinds sharing potential symbol 'C' collapse into a single atom type
    structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    k1 = _kind("C", "C1", {"potential_symbol": "C"})
    k2 = _kind("C", "C2", {"potential_symbol": "C"})
    structure.append_kind(k1)
    structure.append_kind(k2)
    _append_site(structure, "C1", [0, 0, 0])
    _append_site(structure, "C2", [1, 0, 0])
    content, _ = generate_lammps_structure(structure, "atomic")
    assert "2 atoms\n1 atom types\n" in content
    assert [line.split()[1] for line in _atom_lines(content, "Atoms")] == ["1", "1"]

    # without potential symbols the legacy first-appearance kind order applies
    structure2 = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    k1 = _kind("C", "C1")
    k2 = _kind("C", "C2")
    structure2.append_kind(k1)
    structure2.append_kind(k2)
    _append_site(structure2, "C1", [0, 0, 0])
    _append_site(structure2, "C2", [1, 0, 0])
    content2, _ = generate_lammps_structure(structure2, "atomic")
    assert "2 atoms\n2 atom types\n" in content2


def test_molecular_without_arrays_emits_zero_molecule_ids_and_no_sections():
    import numpy as np

    from aiida_lammps.parsers.utils import (
        generate_lammps_structure,
        parse_lammps_data_file,
    )

    structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    kind = _kind("C", "C")
    structure.append_kind(kind)
    _append_site(structure, "C", [1.0, 1.0, 1.0])
    _append_site(structure, "C", [2.0, 1.0, 1.0])
    content, _ = generate_lammps_structure(structure, "molecular")
    assert "bonds\n" not in content
    assert "Bonds" not in content
    lines = _atom_lines(content, "Atoms # molecular")
    assert [line.split()[1] for line in lines] == [
        "0",
        "0",
    ]  # molecule ids default to 0
    out = parse_lammps_data_file(content, structure)
    np.testing.assert_array_equal(out.get_array("molecule_ids"), [0, 0])
    assert "bonds" not in out.get_arraynames()
    assert "charges" not in out.get_arraynames()


FULL_DATA_FILE = """LAMMPS data file via write_data, version 13 Nov 2026, timestep = 0, units = real, atom_style full

4 atoms
2 atom types
3 bonds
2 bond types
2 angles
2 angle types
1 dihedrals
1 dihedral types
1 impropers
2 improper types

0.0 10.0 xlo xhi
0.0 10.0 ylo yhi
0.0 10.0 zlo zhi
0 0 0 xy xz yz

Masses

1 12.011
2 1.008

Atoms # full

1 5 1 0.4 1.0 1.0 1.0
2 5 1 -0.4 2.0 1.0 1.0 0 0 0
3 5 2 0.1 3.0 1.0 1.0 1 0 0
4 5 2 -0.1 4.0 1.0 1.0

Bonds

1 1 1 2
2 2 2 3
3 1 3 4

Angles

1 1 1 2 3
2 2 2 3 4

Dihedrals

1 1 1 2 3 4

Impropers

1 2 2 1 3 4
"""


def test_parse_full_style_data_file_into_typed_structure():
    """A write_data output of a full-style run parses into a typed StructureData."""
    import numpy as np

    from aiida_lammps.parsers.utils import parse_lammps_data_file

    out = parse_lammps_data_file(FULL_DATA_FILE)
    assert len(out.sites) == 4
    # placeholder kinds from the type ids (raw runs have no structure input)
    assert [kind.name for kind in out.kinds] == ["kind1", "kind2"]
    np.testing.assert_allclose(out.get_array("charges"), [0.4, -0.4, 0.1, -0.1])
    np.testing.assert_array_equal(out.get_array("molecule_ids"), [5, 5, 5, 5])
    np.testing.assert_array_equal(out.get_array("bonds"), [[0, 1], [1, 2], [2, 3]])
    np.testing.assert_array_equal(out.get_array("bond_types"), [1, 2, 1])
    np.testing.assert_array_equal(out.get_array("angles"), [[0, 1, 2], [1, 2, 3]])
    np.testing.assert_array_equal(out.get_array("angle_types"), [1, 2])
    np.testing.assert_array_equal(out.get_array("dihedrals"), [[0, 1, 2, 3]])
    np.testing.assert_array_equal(out.get_array("dihedral_types"), [1])
    np.testing.assert_array_equal(out.get_array("impropers"), [[1, 0, 2, 3]])
    np.testing.assert_array_equal(out.get_array("improper_types"), [2])
    # image flags (trailing ints) are not mistaken for coordinates; for
    # molecular styles they are applied (unwrapped = x + flag * L), so
    # atom 3 (x=3.0, flag 1) unwraps to 13.0
    positions = [list(site.position) for site in out.sites]
    assert positions[0] == pytest.approx([1.0, 1.0, 1.0])
    assert positions[1] == pytest.approx([2.0, 1.0, 1.0])
    assert positions[2] == pytest.approx([13.0, 1.0, 1.0])
    assert positions[3] == pytest.approx([4.0, 1.0, 1.0])


def test_write_data_unwraps_molecules_across_boundary(aiida_profile):
    """Molecules straddling a periodic boundary get consistent image flags.

    Without molecule-aware unwrapping, a bond across the box face leaves the
    two atoms ~L apart in the data file and LAMMPS warns "Inconsistent image
    flags" (and fix rigid/SHAKE would misbehave). The writer must emit image
    flags on ALL Atoms lines (read_data requires a uniform token count) and
    the parser must re-apply them, so bonded geometry round-trips exactly.
    """
    import numpy as np

    from aiida_lammps.parsers.utils import (
        generate_lammps_structure,
        parse_lammps_data_file,
    )

    structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    structure.append_atom(position=[9.8, 5, 5], symbols="C")
    structure.append_atom(position=[0.2, 5, 5], symbols="C")  # bonded across x face
    structure.set_array("bonds", np.array([[0, 1]]))
    structure.set_array("bond_types", np.array([1]))
    structure.set_array("molecule_ids", np.array([1, 1]))
    structure.set_array("charges", np.array([0.0, 0.0]))

    content, _ = generate_lammps_structure(structure, "full")
    atom_lines = [
        ln
        for ln in content.splitlines()
        if ln and ln[0].isdigit() and len(ln.split()) == 10
    ]
    assert len(atom_lines) == 2  # both lines carry image flags (uniform format)
    assert atom_lines[0].split()[-3:] == ["0", "0", "0"]
    assert atom_lines[1].split()[-3:] == ["1", "0", "0"]  # unwrapped to x=10.2

    out = parse_lammps_data_file(content, structure)
    pos = np.array([site.position for site in out.sites])
    # bond length is 0.4 A after round-trip, not 9.6 A
    assert np.linalg.norm(pos[0] - pos[1]) == pytest.approx(0.4, abs=1e-6)


def test_write_data_skips_empty_topology_sections(aiida_profile):
    """A linear molecule (e.g. CO2) has no dihedrals/impropers: the empty arrays
    must NOT produce a section header -- LAMMPS read_data rejects a section
    whose header count is 0 ("Invalid data file section: Dihedrals")."""
    import numpy as np

    from aiida_lammps.parsers.utils import generate_lammps_structure

    structure = orm.StructureData(cell=[[12.0, 0, 0], [0, 12.0, 0], [0, 0, 12.0]])
    structure.append_atom(position=[6, 6, 5.0], symbols="O")
    structure.append_atom(position=[6, 6, 6.16], symbols="C")
    structure.append_atom(position=[6, 6, 7.32], symbols="O")
    structure.set_array("bonds", np.array([[0, 1], [1, 2]]))
    structure.set_array("bond_types", np.array([1, 1]))
    structure.set_array("angles", np.array([[0, 1, 2]]))
    structure.set_array("angle_types", np.array([1]))
    structure.set_array("dihedrals", np.empty((0, 4), dtype=np.int64))
    structure.set_array("dihedral_types", np.empty((0,), dtype=np.int64))
    structure.set_array("impropers", np.empty((0, 4), dtype=np.int64))
    structure.set_array("improper_types", np.empty((0,), dtype=np.int64))
    structure.set_array("molecule_ids", np.array([1, 1, 1]))
    structure.set_array("charges", np.array([-0.33, 0.66, -0.33]))

    content, _ = generate_lammps_structure(structure, "full")
    assert "0 dihedrals" not in content
    assert "0 impropers" not in content
    assert "\nDihedrals" not in content
    assert "\nImpropers" not in content
    assert "2 bonds" in content and "\nBonds" in content
    assert "1 angles" in content and "\nAngles" in content


def test_round_trip_full_preserves_typed_arrays():
    """parse(write(x)) with atom_style full preserves charges, molecule ids, topology."""
    import numpy as np

    from aiida_lammps.parsers.utils import (
        generate_lammps_structure,
        parse_lammps_data_file,
    )

    structure = _typed_molecule()
    content, _ = generate_lammps_structure(structure, "full")
    out = parse_lammps_data_file(content, structure)
    assert sorted(out.get_arraynames()) == sorted(
        [
            "charges",
            "molecule_ids",
            "bonds",
            "bond_types",
            "angles",
            "angle_types",
            "dihedrals",
            "dihedral_types",
            "impropers",
            "improper_types",
        ]
    )
    np.testing.assert_allclose(out.get_array("charges"), [0.4, -0.4, 0.1, -0.1])
    np.testing.assert_array_equal(out.get_array("molecule_ids"), [5, 5, 5, 5])
    np.testing.assert_array_equal(out.get_array("bonds"), [[0, 1], [1, 2], [2, 3]])
    np.testing.assert_array_equal(out.get_array("bond_types"), [1, 2, 1])
    np.testing.assert_array_equal(out.get_array("angles"), [[0, 1, 2], [1, 2, 3]])
    np.testing.assert_array_equal(out.get_array("angle_types"), [1, 2])
    np.testing.assert_array_equal(out.get_array("dihedrals"), [[0, 1, 2, 3]])
    np.testing.assert_array_equal(out.get_array("dihedral_types"), [1])
    np.testing.assert_array_equal(out.get_array("impropers"), [[1, 0, 2, 3]])
    np.testing.assert_array_equal(out.get_array("improper_types"), [2])
    # kinds are reused from the input structure (incl. properties on the fork)
    assert {kind.name for kind in out.kinds} == {"C1", "C2", "H1", "H2"}
    assert getattr(out.kinds[0], "properties", {}) == getattr(
        structure.kinds[0], "properties", {}
    )
    # positions survive the 10-decimal rendering
    for site_out, site_in in zip(out.sites, structure.sites):
        assert list(site_out.position) == pytest.approx(
            list(site_in.position), abs=1e-9
        )
    assert np.allclose(np.array(out.cell), np.array(structure.cell), atol=1e-9)


EXPECTED_ATOMIC_DAT = "# generated by aiida_lammps\n\n4 atoms\n1 atom types\n\n0.0         4.0500000000 xlo xhi\n0.0         4.0500000000 ylo yhi\n0.0         4.0500000000 zlo zhi\n        0.0000000000         0.0000000000         0.0000000000 xy xz yz\n\nMasses\n\n1        26.9815380000 \n\nAtoms\n\n1 1         0.0000000000         0.0000000000         0.0000000000\n2 1         0.0000000000         2.0250000000         2.0250000000\n3 1         2.0250000000         0.0000000000         2.0250000000\n4 1         2.0250000000         2.0250000000         0.0000000000\n"

EXPECTED_CHARGE_DAT = "# generated by aiida_lammps\n\n4 atoms\n1 atom types\n\n0.0         4.0500000000 xlo xhi\n0.0         4.0500000000 ylo yhi\n0.0         4.0500000000 zlo zhi\n        0.0000000000         0.0000000000         0.0000000000 xy xz yz\n\nMasses\n\n1        26.9815380000 \n\nAtoms\n\n1 1 0.5         0.0000000000         0.0000000000         0.0000000000\n2 1 0.5         0.0000000000         2.0250000000         2.0250000000\n3 1 0.5         2.0250000000         0.0000000000         2.0250000000\n4 1 0.5         2.0250000000         2.0250000000         0.0000000000\n"


def test_atomic_and_charge_output_byte_identical_golden(structure_al):
    """The legacy atomic/charge rendering is pinned byte-for-byte."""
    from aiida_lammps.parsers.utils import generate_lammps_structure

    atomic_txt, _ = generate_lammps_structure(structure_al, "atomic")
    assert atomic_txt == EXPECTED_ATOMIC_DAT
    charge_txt, _ = generate_lammps_structure(
        structure_al, "charge", charge_dict={"Al": 0.5}
    )
    assert charge_txt == EXPECTED_CHARGE_DAT


def test_charge_column_falls_back_to_kind_charge_property():
    """No 'charges' array -> the q column falls back to the kind's 'charge'
    property per site, before charge_dict, then 0.0."""
    from aiida_lammps.parsers.utils import generate_lammps_structure

    structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    kind_o = _kind("O", "O", properties={"charge": -0.8})
    kind_h = _kind("H", "H")  # no 'charge' property -> charge_dict / 0.0
    structure.append_kind(kind_o)
    structure.append_kind(kind_h)
    _append_site(structure, "O", [0.0, 0.0, 0.0])
    _append_site(structure, "H", [1.0, 0.0, 0.0])
    _append_site(structure, "H", [0.0, 1.0, 0.0])

    # kind property wins over charge_dict; charge_dict applies to the untyped kind
    content, _ = generate_lammps_structure(
        structure, "charge", charge_dict={"H": 0.4, "O": 9.9}
    )
    charges = [float(line.split()[2]) for line in _atom_lines(content)]
    assert charges == [-0.8, 0.4, 0.4]

    # without charge_dict either: property, then 0.0
    content, _ = generate_lammps_structure(structure, "charge")
    charges = [float(line.split()[2]) for line in _atom_lines(content)]
    assert charges == [-0.8, 0.0, 0.0]


def test_type_order_assigns_atom_type_ids_by_potential_species():
    """With ``type_order`` (the potential's species), atom-type ids follow that
    order even when the site order differs, so ``pair_coeff * * <file> <species>``
    aligns with the numbering."""
    from aiida_lammps.parsers.utils import (
        atom_type_id_map,
        generate_lammps_structure,
    )

    # sites: H first, then O -- but the potential lists O first
    structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    kind_h = _kind("H", "H", properties={"potential_symbol": "H"})
    kind_o = _kind("O", "O", properties={"potential_symbol": "O"})
    structure.append_kind(kind_h)
    structure.append_kind(kind_o)
    _append_site(structure, "H", [0.0, 0.0, 0.0])
    _append_site(structure, "O", [1.0, 0.0, 0.0])

    # default: first-appearance order (H=1, O=2)
    assert atom_type_id_map(structure) == {"H": 1, "O": 2}
    content, _ = generate_lammps_structure(structure, "atomic")
    atom_lines = _atom_lines(content)
    assert [int(line.split()[1]) for line in atom_lines] == [1, 2]

    # type_order=["O", "H"] (the ffield species order): O=1, H=2
    assert atom_type_id_map(structure, type_order=["O", "H"]) == {"O": 1, "H": 2}
    content, _ = generate_lammps_structure(structure, "atomic", type_order=["O", "H"])
    atom_lines = _atom_lines(content)
    # site 0 is H -> type 2, site 1 is O -> type 1
    assert [int(line.split()[1]) for line in atom_lines] == [2, 1]
    # the Masses section (sorted by type key) carries the swapped ids:
    # the H line is id 2, the O line is id 1
    masses = {
        line.split()[0]: float(line.split()[1])
        for line in _section_lines(content, "Masses")
    }
    assert masses == {"1": pytest.approx(15.9994), "2": pytest.approx(1.00794)}


def test_atom_type_labels_section_emitted_when_all_kinds_typed():
    import numpy as np

    from aiida_lammps.parsers.utils import generate_lammps_structure

    structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    kind_h = orm.Kind(symbols="H", name="H", properties={"lammps_type": "opls_145"})
    kind_c = orm.Kind(symbols="C", name="C", properties={"lammps_type": "opls_135"})
    structure.append_kind(kind_h)
    structure.append_kind(kind_c)
    structure.append_atom(position=[1.0, 1.0, 1.0], kind=kind_h)
    structure.append_atom(position=[2.0, 1.0, 1.0], kind=kind_c)
    structure.set_array("bonds", np.array([[0, 1]], dtype=int))
    content, _ = generate_lammps_structure(structure, "full")
    assert "Atom Type Labels" in content
    # type ids follow first-appearance order of the potential-symbol keys (H then C)
    assert "1 opls_145" in content
    assert "2 opls_135" in content


def test_atom_type_labels_section_omitted_without_lammps_type():
    from aiida_lammps.parsers.utils import generate_lammps_structure

    structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    structure.append_atom(position=[1.0, 1.0, 1.0], symbols="H")
    content, _ = generate_lammps_structure(structure, "atomic")
    assert "Atom Type Labels" not in content


def test_structure_bond_orders_prefers_bond_orders_over_bond_types():
    """On a typed structure ``bond_types`` holds LAMMPS bond-type ids, NOT chemical
    orders — the sidecar order map must read ``bond_orders`` when present and only
    fall back to ``bond_types`` on legacy structures."""
    from types import SimpleNamespace

    import numpy as np

    from aiida_lammps.parsers.base import LammpsBaseParser

    structure = _typed_molecule()
    parser = SimpleNamespace(node=SimpleNamespace(inputs=SimpleNamespace(structure=structure)))
    # legacy: order from bond_types
    assert LammpsBaseParser._structure_bond_orders(parser) == {(0, 1): 1, (1, 2): 2, (2, 3): 1}
    # typed structure: bond_types = LAMMPS btype ids (e.g. 7, 8, 9), bond_orders = chemical order
    structure.set_array("bond_types", np.array([7, 8, 9]))
    structure.set_array("bond_orders", np.array([1, 1, 3], dtype=np.float64))
    assert LammpsBaseParser._structure_bond_orders(parser) == {(0, 1): 1, (1, 2): 1, (2, 3): 3}
