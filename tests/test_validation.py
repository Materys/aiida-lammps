"""Tests for the v2 validation pipeline: schema, denylist, sanitization, renderer."""

from aiida.common.exceptions import InputValidationError, ValidationError
import pytest

from aiida_lammps.validation import (
    available_schema_versions,
    default_schema_version,
    ensure_default_dump,
    ensure_read_data,
    filter_cmdline_params,
    load_schema,
    output_filenames,
    primary_dump,
    render_input_in,
    rewrite_for_restart,
    sanitize_filename,
    validate_command_list,
    validate_parameters,
)
from aiida_lammps.validation.denylist import DENYLIST, find_denylist_hit

SCHEMA = load_schema(default_schema_version())


def _cmd(command, *args):
    return {"command": command, "args": [str(a) for a in args]}


# ---------------------------------------------------------------- schema


def test_bundled_schema_exists_and_validates_sample():
    assert available_schema_versions()
    commands = validate_command_list(
        [
            _cmd("units", "metal"),
            _cmd("atom_style", "atomic"),
            _cmd("read_data", "structure.dat"),
            _cmd("pair_style", "lj/cut", "2.5"),
            _cmd("run", "100"),
        ],
        SCHEMA,
    )
    assert commands[0]["command"] == "units"


def test_unknown_command_rejected():
    with pytest.raises(InputValidationError, match="unknown LAMMPS command"):
        validate_command_list([_cmd("bogus_command_here", "foo")], SCHEMA)


def test_arity_enforced():
    with pytest.raises(InputValidationError, match="too few arguments"):
        validate_command_list([_cmd("units")], SCHEMA)
    with pytest.raises(InputValidationError, match="too many arguments"):
        validate_command_list([_cmd("units", "metal", "extra")], SCHEMA)


def test_enum_enforced():
    with pytest.raises(InputValidationError, match="must be one of"):
        validate_command_list([_cmd("units", "femtoseconds")], SCHEMA)


def test_unknown_pair_style_rejected():
    with pytest.raises(InputValidationError, match="unknown pair_style style"):
        validate_command_list([_cmd("pair_style", "not_a_style", "1.0")], SCHEMA)


def test_npair_styles_not_accepted_as_pair_styles():
    """Regression: the scraper macro regex must not match NPairStyle( as PairStyle(.

    Neighbor-list styles (half/..., full/..., skip, copy, trim) are not valid
    pair_style arguments and must be rejected.
    """
    for bad in ("skip", "copy", "trim", "half/bin/newton", "full/nsq"):
        with pytest.raises(InputValidationError, match="unknown pair_style style"):
            validate_command_list([_cmd("pair_style", bad, "1.0")], SCHEMA)
    # real pair styles still accepted
    validate_command_list([_cmd("pair_style", "lj/cut", "2.5")], SCHEMA)


def test_schema_version_precedence_and_unknown():
    params = {"schema_version": "13Nov2026", "commands": [_cmd("units", "metal")]}
    version, _commands = validate_parameters(params, settings={})
    assert version == "lammps-13Nov2026"
    # settings takes precedence
    version2, _ = validate_parameters(
        params, settings={"schema_version": "lammps-13Nov2026"}
    )
    assert version2 == version
    with pytest.raises(InputValidationError, match="Unknown schema_version"):
        validate_parameters(
            {"commands": [_cmd("units", "metal")]},
            settings={"schema_version": "lammps-1900"},
        )


def test_commands_must_be_list_of_dicts():
    with pytest.raises(InputValidationError):
        validate_command_list("run 100", SCHEMA)
    with pytest.raises(InputValidationError):
        validate_command_list([{"args": ["100"]}], SCHEMA)


# ---------------------------------------------------------------- denylist


@pytest.mark.parametrize("entry", DENYLIST, ids=lambda e: f"{e.kind}:{e.value}")
def test_denylisted_entry_rejected_by_default(entry):
    if entry.kind == "command":
        commands = [_cmd(entry.value, "x")]
    elif entry.kind == "fix_style":
        commands = [_cmd("fix", "f1", "all", entry.value)]
    elif entry.kind == "pair_style":
        commands = [_cmd("pair_style", entry.value, "1.0")]
    elif entry.kind == "dump_format":
        commands = [_cmd("dump", "d1", "all", entry.value, "100", "out.movie")]
    elif entry.kind == "variable_style":
        commands = [_cmd("variable", "x", entry.value, "foo")]
    with pytest.raises(InputValidationError, match="denylisted"):
        validate_command_list(commands, SCHEMA)


@pytest.mark.parametrize("entry", DENYLIST, ids=lambda e: f"{e.kind}:{e.value}")
def test_denylisted_entry_allowed_with_flag(entry):
    if entry.kind == "command":
        commands = [_cmd(entry.value, "x")]
    elif entry.kind == "fix_style":
        commands = [_cmd("fix", "f1", "all", entry.value)]
    elif entry.kind == "pair_style":
        commands = [_cmd("pair_style", entry.value, "1.0")]
    elif entry.kind == "dump_format":
        commands = [_cmd("dump", "d1", "all", entry.value, "100", "out.movie")]
    elif entry.kind == "variable_style":
        commands = [_cmd("variable", "x", entry.value, "foo")]
    validate_command_list(commands, SCHEMA, allow_unsafe_commands=True)


def test_mliap_requires_potentials_flag():
    commands = [_cmd("pair_style", "mliap", "unified", "model.pth")]
    with pytest.raises(InputValidationError, match="allow_unsafe_potentials"):
        validate_command_list(commands, SCHEMA)
    validate_command_list(commands, SCHEMA, allow_unsafe_potentials=True)


def test_find_denylist_hit_none_for_safe():
    assert find_denylist_hit("run", ["100"]) is None
    assert find_denylist_hit("pair_style", ["lj/cut", "2.5"]) is None


# ---------------------------------------------------------------- CWE-78 sanitization


CWE78_PAYLOADS = [
    'x";id > pwned.txt;".gz',
    "x$(id > pwned.txt).gz",
    "x`id > pwned.txt`.gz",
    "x|id.gz",
    "x;id.gz",
    "x&id.gz",
    "x$(id).gz",
    "../etc/passwd",
    "x%00.gz",
]


@pytest.mark.parametrize("payload", CWE78_PAYLOADS)
def test_cwe78_payloads_rejected_in_filename_args(payload):
    with pytest.raises(ValidationError):
        sanitize_filename(payload, context="dump file")
    # as a dump filename arg it must be rejected pre-render
    with pytest.raises(ValidationError):
        validate_command_list(
            [_cmd("dump", "d1", "all", "custom", "100", payload, "id", "x", "y", "z")],
            SCHEMA,
        )


def test_filename_looks_like_heuristic():
    from aiida_lammps.validation.sanitize import looks_like_filename

    assert looks_like_filename("traj.bin")
    assert looks_like_filename("out/sub/file.gz")
    assert not looks_like_filename("2.5")
    assert not looks_like_filename("atom")
    # style names contain '/', so they look path-like but pass sanitization
    assert looks_like_filename("lj/cut")
    assert sanitize_filename("lj/cut") == "lj/cut"


def test_cmdline_filter():
    assert filter_cmdline_params(
        ["-in", "evil.in", "-mdi", "x", "-pk", "y", "-log", "none"]
    ) == [
        "-log",
        "none",
    ]
    assert filter_cmdline_params(["-in=evil.in", "-var", "t", "300"]) == [
        "-var",
        "t",
        "300",
    ]


# ---------------------------------------------------------------- renderer


def test_render_input_in_golden():
    commands = validate_command_list(
        [
            _cmd("units", "metal"),
            _cmd("atom_style", "atomic"),
            _cmd("read_data", "structure.dat"),
            _cmd("pair_style", "lj/cut", "2.5"),
            _cmd("pair_coeff", "*", "*", "0.1", "1.0"),
            _cmd("run", "100"),
        ],
        SCHEMA,
    )
    rendered = render_input_in(commands)
    assert rendered == (
        "units metal\n"
        "atom_style atomic\n"
        "read_data structure.dat\n"
        "pair_style lj/cut 2.5\n"
        "pair_coeff * * 0.1 1.0\n"
        "run 100\n"
    )


def test_render_quotes_args_with_spaces_and_rejects_quotes():
    commands = [{"command": "print", "args": ["hello world"]}]
    assert render_input_in(commands) == 'print "hello world"\n'
    with pytest.raises(ValidationError):
        render_input_in([{"command": "print", "args": ['a"b']}])


def test_ensure_read_data_and_default_dump():
    commands = [_cmd("units", "metal")]
    commands = ensure_read_data(commands)
    # read_data is inserted after the setup prefix (units/atom_style/...)
    assert commands[1] == {"command": "read_data", "args": ["structure.dat"]}
    assert commands[0]["command"] == "units"
    # no read_data inserted when read_restart is present
    commands_rr = [_cmd("units", "metal"), _cmd("read_restart", "lammps.restart")]
    assert ensure_read_data(commands_rr) == commands_rr
    commands = ensure_default_dump([*commands, _cmd("run", "100")], dump_every=50)
    dump = commands[-2]  # inserted before the run command
    assert dump["command"] == "dump"
    assert dump["args"][4] == "aiida_trajectory.bin"
    assert dump["args"][3] == "50"
    assert commands[-1]["command"] == "run"
    # does not add a second dump if one exists
    commands2 = ensure_default_dump([_cmd("dump", "d1", "all", "atom", "10", "t.bin")])
    assert len([c for c in commands2 if c["command"] == "dump"]) == 1


def test_ensure_bonds_dump_injected_for_bond_capable_and_reaxff_only():
    from aiida_lammps.validation.renderer import ensure_bonds_dump

    def bonds_cmds(cmds):
        return [c for c in cmds if c["args"] and c["args"][0] == "aiida_bonds" or
                (c["command"] == "compute" and "aiida_bonds" in c["args"])]

    # molecular/full atom styles get the sidecar, before the first action command
    for style in ("molecular", "full"):
        cmds = ensure_bonds_dump(
            [_cmd("atom_style", style), _cmd("run", "100")], dump_every=50
        )
        compute = next(c for c in cmds if c["command"] == "compute")
        dump = next(c for c in cmds if c["command"] == "dump")
        assert compute["args"] == ["aiida_bonds", "all", "property/local", "batom1", "batom2", "btype"]
        assert dump["args"][:5] == ["aiida_bonds", "all", "local", "50", "aiida_bonds.txt"]
        assert cmds.index(dump) < next(i for i, c in enumerate(cmds) if c["command"] == "run")

    # reaxff under atom_style charge has NO classic bond list (atom->bond_atom
    # is null), so compute property/local cannot read it — fix reaxff/bonds is
    # injected instead (it dumps the live reaxff bond list incl. bond orders)
    cmds = ensure_bonds_dump(
        [_cmd("atom_style", "charge"), _cmd("pair_style", "reaxff", "cfile"), _cmd("run", "0")],
        dump_every=50,
    )
    fix = next(c for c in cmds if c["command"] == "fix")
    assert fix["args"] == ["aiida_reaxff_bonds", "all", "reaxff/bonds", "50", "aiida_reaxff_bonds.txt"]
    assert not any(c["command"] == "compute" for c in cmds)
    assert cmds.index(fix) < next(i for i, c in enumerate(cmds) if c["command"] == "run")
    # not duplicated when the user already has a reaxff/bonds fix
    cmds2 = ensure_bonds_dump(
        [_cmd("atom_style", "charge"), _cmd("pair_style", "reaxff", "cfile"),
         _cmd("fix", "mine", "all", "reaxff/bonds", "10", "mybonds.txt"), _cmd("run", "0")]
    )
    assert len([c for c in cmds2 if c["command"] == "fix"]) == 1

    # atomic / mlip runs have no bond list -> no sidecar
    for cmds in (
        [_cmd("atom_style", "atomic"), _cmd("run", "100")],
        [_cmd("atom_style", "atomic"), _cmd("pair_style", "mliap", "model"), _cmd("run", "100")],
        [_cmd("run", "100")],
    ):
        assert ensure_bonds_dump(cmds) == cmds

    # not duplicated when the user already dumps the bonds file
    cmds = ensure_bonds_dump(
        [_cmd("atom_style", "full"), _cmd("dump", "aiida_bonds", "all", "local", "10", "aiida_bonds.txt", "c_x[*]")]
    )
    assert len([c for c in cmds if c["command"] == "dump"]) == 1


def test_restart_rewrite():
    commands = [
        _cmd("units", "metal"),
        _cmd("read_data", "structure.dat"),
        _cmd("run", "100"),
    ]
    rewritten = rewrite_for_restart(commands, "lammps.restart")
    assert rewritten[1] == {"command": "read_restart", "args": ["lammps.restart"]}
    assert {"command": "reset_timestep", "args": ["0"]} in rewritten


def test_output_filenames_and_primary_dump():
    commands = [
        _cmd("dump", "d1", "all", "custom", "10", "first.bin", "id", "x"),
        _cmd("dump", "d2", "all", "atom", "10", "second.txt"),
        _cmd("write_data", "final.dat"),
        _cmd("write_restart", "lammps.restart"),
        _cmd("log", "mylog.txt"),
    ]
    files = output_filenames(commands)
    assert files == [
        "first.bin",
        "second.txt",
        "final.dat",
        "lammps.restart",
        "mylog.txt",
    ]
    primary = primary_dump(commands)
    assert primary["args"][4] == "first.bin"  # last .bin preferred
    # without .bin, the last dump wins
    primary2 = primary_dump(
        [
            _cmd("dump", "d1", "all", "atom", "10", "a.txt"),
            _cmd("dump", "d2", "all", "atom", "10", "b.txt"),
        ]
    )
    assert primary2["args"][4] == "b.txt"


def test_dump_every_from_commands():
    from aiida_lammps.validation.renderer import dump_every_from_commands

    # no dump command -> None (caller falls back to the default rate)
    assert dump_every_from_commands([_cmd("run", "100")]) is None
    # the primary dump's every-arg (args[3]) is returned
    commands = [
        _cmd("dump", "d1", "all", "atom", "10", "a.txt"),
        _cmd("dump", "aiida_traj", "all", "custom", "250", "traj.bin", "id", "x"),
    ]
    assert dump_every_from_commands(commands) == 250
    # non-integer / non-positive every-args -> None
    assert dump_every_from_commands([_cmd("dump", "d", "all", "atom", "x", "a.txt")]) is None
    assert dump_every_from_commands([_cmd("dump", "d", "all", "atom", "0", "a.txt")]) is None
    assert dump_every_from_commands([_cmd("dump", "d", "all", "atom")]) is None
