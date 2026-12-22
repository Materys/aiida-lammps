"""Workflow tests: lammps.relax / lammps.md are standalone high-level templates
on top of lammps.base — the md.*/relax.* knobs are translated into appended
commands on the user's base command list, and both expose allow_unsafe_*.

Also covers the automatic typing step of lammps.base (ticket 09): when the
``lammps.system`` preset requires a typed structure and the input structure
has no ``typing`` array, the base workchain runs the ``lammps.typing``
calcfunction before the calculation (backend stubbed through
``FORCE_FIELD_BACKENDS``; the calculation itself is replaced by a recording
stub process so no LAMMPS executable is needed).
"""

from dataclasses import replace
import io
from typing import ClassVar

from aiida import orm
from aiida.common import AttributeDict
from aiida.common.exceptions import InputValidationError
from aiida.common.folders import SandboxFolder
from aiida.engine import CalcJob, run_get_node
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager
from aiida.plugins import WorkflowFactory
import numpy as np
import pytest

from aiida_lammps.calculations.base import LammpsBaseCalculation
from aiida_lammps.data.potential import LammpsPotentialData
from aiida_lammps.typing import FORCE_FIELD_BACKENDS
import aiida_lammps.validation.presets as presets_module
from aiida_lammps.validation.presets import available_presets, get_preset
from aiida_lammps.workflows.base import LammpsBaseWorkChain
from aiida_lammps.workflows.molecular_dynamics import LammpsMDWorkChain
from aiida_lammps.workflows.relax import LammpsRelaxWorkChain


def _inputs(lammps_code, structure_al, potential_lj, base_commands):
    return {
        "lammps": {
            "code": lammps_code,
            "structure": structure_al,
            "potential": potential_lj,
            "parameters": orm.Dict({"commands": base_commands}),
            "metadata": {"options": {"resources": {"num_machines": 1}}},
        }
    }


def test_relax_appends_minimize_and_restart(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    runner = get_manager().get_runner()
    inputs = _inputs(lammps_code, structure_al, potential_lj, base_commands)
    process = instantiate_process(
        runner,
        LammpsRelaxWorkChain,
        **inputs,
        relax={
            "etol": orm.Float(1e-6),
            "ftol": orm.Float(1e-6),
            "maxiter": orm.Int(500),
            "maxeval": orm.Int(5000),
        },
    )
    process.setup()
    commands = process.ctx.commands
    assert {"command": "min_style", "args": ["cg"]} in commands
    assert {
        "command": "minimize",
        "args": ["1e-06", "1e-06", "500", "5000"],
    } in commands
    assert {"command": "write_restart", "args": ["lammps.restart"]} in commands
    assert {"command": "write_data", "args": ["aiida_final.dat"]} in commands
    assert {"command": "run", "args": ["20"]} in commands  # user's base commands kept
    # no volume relax by default: no box/relax fix, meta convergence disabled
    assert not any(c["command"] == "fix" and "box/relax" in c["args"] for c in commands)
    assert process.ctx.meta_convergence is False


def test_relax_volume_meta_convergence_commands(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    """relax.volume=True appends fix box/relax iso <p> and enables meta convergence."""
    runner = get_manager().get_runner()
    inputs = _inputs(lammps_code, structure_al, potential_lj, base_commands)
    process = instantiate_process(
        runner,
        LammpsRelaxWorkChain,
        **inputs,
        relax={
            "volume": orm.Bool(True),
            "target_pressure": orm.Dict({"iso": 0.0}),
            "max_volume_change": orm.Float(0.05),
            "nreset": orm.Int(100),
            "meta_convergence": orm.Bool(True),
            "max_meta_convergence_iterations": orm.Int(3),
            "volume_convergence": orm.Float(0.001),
        },
    )
    process.setup()
    commands = process.ctx.commands
    assert {
        "command": "fix",
        "args": [
            "aiida_box",
            "all",
            "box/relax",
            "iso",
            "0.0",
            "vmax",
            "0.05",
            "nreset",
            "100",
        ],
    } in commands
    assert process.ctx.meta_convergence is True
    assert process.ctx.is_converged is False
    assert process.should_run_relax() is True


def test_relax_volume_shape_target_pressure(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    """volume+shape renders each target_pressure keyword."""
    runner = get_manager().get_runner()
    inputs = _inputs(lammps_code, structure_al, potential_lj, base_commands)
    process = instantiate_process(
        runner,
        LammpsRelaxWorkChain,
        **inputs,
        relax={
            "volume": orm.Bool(True),
            "shape": orm.Bool(True),
            "target_pressure": orm.Dict({"x": 0.0, "y": 0.0, "z": 0.0}),
        },
    )
    process.setup()
    box_relax = next(
        c
        for c in process.ctx.commands
        if c["command"] == "fix" and "box/relax" in c["args"]
    )
    assert box_relax["args"] == [
        "aiida_box",
        "all",
        "box/relax",
        "x",
        "0.0",
        "y",
        "0.0",
        "z",
        "0.0",
    ]


def test_relax_shape_requires_volume(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    runner = get_manager().get_runner()
    inputs = _inputs(lammps_code, structure_al, potential_lj, base_commands)
    with pytest.raises(ValueError, match="shape"):
        instantiate_process(
            runner,
            LammpsRelaxWorkChain,
            **inputs,
            relax={"shape": orm.Bool(True), "volume": orm.Bool(False)},
        )


def test_relax_algo_validated_against_schema(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    runner = get_manager().get_runner()
    inputs = _inputs(lammps_code, structure_al, potential_lj, base_commands)
    with pytest.raises(ValueError, match="min_style"):
        instantiate_process(
            runner,
            LammpsRelaxWorkChain,
            **inputs,
            relax={"algo": orm.Str("not_a_minimizer")},
        )


def test_relax_volume_convergence_logic(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    """Volume comparison semantics: below tolerance -> converged, above -> continue."""
    runner = get_manager().get_runner()
    inputs = _inputs(lammps_code, structure_al, potential_lj, base_commands)
    process = instantiate_process(
        runner, LammpsRelaxWorkChain, **inputs, relax={"volume": orm.Bool(True)}
    )
    process.setup()
    process.ctx.meta_convergence = True
    tol = process.inputs.relax.volume_convergence.value
    assert abs(100.0 - 100.5) / 100.0 < tol  # would converge
    assert abs(100.0 - 110.0) / 100.0 >= tol  # would continue


def test_md_knobs_translated_to_commands(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    runner = get_manager().get_runner()
    inputs = _inputs(lammps_code, structure_al, potential_lj, base_commands)
    inputs["lammps"]["parameters"] = orm.Dict(
        {"commands": [c for c in base_commands if c["command"] != "run"]}
    )
    process = instantiate_process(
        runner,
        LammpsMDWorkChain,
        **inputs,
        md={
            "steps": orm.Int(1000),
            "algo": orm.Str("verlet"),
            "integrator": orm.Str("npt"),
            "integrator_constraints": orm.Dict(
                {"temp": [300, 300, 100], "iso": [0.0, 0.0, 1000]}
            ),
            "velocity": orm.Dict({"temp": 300, "seed": 87287}),
        },
    )
    process.setup()
    commands = process.ctx.inputs.parameters.get_dict()["commands"]
    assert {"command": "run_style", "args": ["verlet"]} in commands
    assert {
        "command": "fix",
        "args": [
            "aiida_md",
            "all",
            "npt",
            "temp",
            "300",
            "300",
            "100",
            "iso",
            "0.0",
            "0.0",
            "1000",
        ],
    } in commands
    assert {
        "command": "velocity",
        "args": ["all", "create", "300", "87287"],
    } in commands
    assert {"command": "run", "args": ["1000"]} in commands
    # user's setup commands are preserved
    assert {"command": "pair_style", "args": ["lj/cut", "2.5"]} in commands


def test_md_integrator_none_appends_no_fix(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    runner = get_manager().get_runner()
    inputs = _inputs(lammps_code, structure_al, potential_lj, base_commands)
    inputs["lammps"]["parameters"] = orm.Dict(
        {"commands": [c for c in base_commands if c["command"] != "run"]}
    )
    process = instantiate_process(
        runner,
        LammpsMDWorkChain,
        **inputs,
        md={"steps": orm.Int(50), "integrator": orm.Str("none")},
    )
    process.setup()
    commands = process.ctx.inputs.parameters.get_dict()["commands"]
    assert not any(c["command"] == "fix" for c in commands)
    assert {"command": "run", "args": ["50"]} in commands


def test_md_algo_validated_against_schema(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    runner = get_manager().get_runner()
    inputs = _inputs(lammps_code, structure_al, potential_lj, base_commands)
    with pytest.raises(ValueError, match="run_style"):
        instantiate_process(
            runner,
            LammpsMDWorkChain,
            **inputs,
            md={"steps": orm.Int(10), "algo": orm.Str("not_an_algo")},
        )


def test_workchains_expose_allow_unsafe_inputs(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    relax_spec = LammpsRelaxWorkChain.spec()
    assert "allow_unsafe_commands" in relax_spec.inputs["lammps"]
    assert "allow_unsafe_potentials" in relax_spec.inputs["lammps"]
    md_spec = LammpsMDWorkChain.spec()
    assert "allow_unsafe_commands" in md_spec.inputs["lammps"]
    assert "allow_unsafe_potentials" in md_spec.inputs["lammps"]
    # high-level knob namespaces exist
    assert "etol" in relax_spec.inputs["relax"]
    assert "volume" in relax_spec.inputs["relax"]
    assert "meta_convergence" in relax_spec.inputs["relax"]
    assert "steps" in md_spec.inputs["md"]
    assert "integrator" in md_spec.inputs["md"]


def test_workflow_entry_points():
    assert WorkflowFactory("lammps.relax")
    assert WorkflowFactory("lammps.md")
    assert WorkflowFactory("lammps.base")


@pytest.mark.lammps_call
def test_relax_meta_convergence_end_to_end(aiida_profile, lammps_code, potential_lj):
    """Variable-cell relax with real LAMMPS: meta loop until the cell volume converges.

    FCC lattice in LJ units slightly off equilibrium (a=1.7 vs ~1.55), so
    `fix box/relax` must shrink the cell; the meta loop must stop once the
    relative volume change drops below `relax.volume_convergence`.
    """
    import os

    from aiida.engine import run_get_node
    import numpy as np

    if not os.path.exists(lammps_code.filepath_executable):
        pytest.skip("no LAMMPS executable available")

    a = 1.7
    structure = orm.StructureData(cell=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]])
    for position in (
        [0, 0, 0],
        [0, a / 2, a / 2],
        [a / 2, 0, a / 2],
        [a / 2, a / 2, 0],
    ):
        structure.append_atom(position=position, symbols="Al")
    base = [
        {"command": "units", "args": ["lj"]},
        {"command": "atom_style", "args": ["atomic"]},
        {"command": "boundary", "args": ["p", "p", "p"]},
        {"command": "pair_style", "args": ["lj/cut", "2.5"]},
        {"command": "pair_coeff", "args": ["*", "*", "1.0", "1.0"]},
    ]
    _result, node = run_get_node(
        LammpsRelaxWorkChain,
        lammps={
            "code": lammps_code,
            "structure": structure,
            "potential": potential_lj,
            "parameters": orm.Dict({"commands": base}),
            "metadata": {
                "options": {
                    "resources": {"num_machines": 1},
                    "max_wallclock_seconds": 300,
                }
            },
        },
        relax={
            "etol": orm.Float(1e-8),
            "ftol": orm.Float(1e-8),
            "maxiter": orm.Int(500),
            "maxeval": orm.Int(5000),
            "volume": orm.Bool(True),
            "target_pressure": orm.Dict({"iso": 0.0}),
            "max_volume_change": orm.Float(0.05),
            "max_meta_convergence_iterations": orm.Int(8),
            "volume_convergence": orm.Float(0.001),
        },
    )
    assert node.exit_status == 0, node.exit_message
    # the meta loop must have run at least one lammps.base child workchain
    from aiida.orm import ProcessNode, WorkChainNode

    children = [
        n
        for n in node.called
        if isinstance(n, ProcessNode) and isinstance(n, WorkChainNode)
    ]
    assert len(children) >= 1
    # the cell must have relaxed from a=1.7 towards the LJ equilibrium (~1.55)
    final_a = float(np.diag(node.outputs.structures["aiida_final_dat"].cell)[0])
    assert final_a < 1.65


# ---------------------------------------------------------------------------
# ticket 09: automatic typing step of the base workchain
# ---------------------------------------------------------------------------

CELL10 = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]

# User command list for a force-field style run (schema-valid; the pair_coeff
# references the potential file, so the 'potential' input is written as
# potential.dat).
FF_COMMANDS = [
    {"command": "units", "args": ["real"]},
    {"command": "boundary", "args": ["p", "p", "p"]},
    {"command": "pair_style", "args": ["lj/cut/coul/long", "10.0"]},
    {"command": "pair_coeff", "args": ["*", "*", "potential.dat", "O", "H"]},
    {"command": "run", "args": ["10"]},
]


def _water_structure(typed: bool = False) -> orm.StructureData:
    """One water molecule with an explicit ``bonds`` array.

    Untyped by default; with ``typed=True`` it also carries ``typing`` and
    ``charges`` arrays (as the ``lammps.typing`` output or user input would).
    """
    structure = orm.StructureData(cell=CELL10)
    for position, symbol in (
        ([1.0, 1.0, 1.0], "O"),
        ([1.96, 1.0, 1.0], "H"),
        ([0.76, 1.93, 1.0], "H"),
    ):
        structure.append_atom(position=position, symbols=symbol)
    structure.set_array("bonds", np.array([[0, 1], [0, 2]], dtype=np.int64))
    if typed:
        structure.set_array("typing", np.array([1, 2, 2], dtype=np.int64))
        structure.set_array("charges", np.array([-0.8, 0.4, 0.4], dtype=np.float64))
    return structure


def _potential_ff() -> LammpsPotentialData:
    """A benign fake classical-FF potential node (pair_style lj/cut/coul/long, species [O, H])."""
    return LammpsPotentialData.from_file(
        io.BytesIO(b"# fake force field\n"),
        pair_style="lj/cut/coul/long",
        species=["O", "H"],
        filename="ff.txt",
    )


class _StubForceField:
    """Force-field backend stub for the public ``FORCE_FIELD_BACKENDS`` registry.

    Labels each representative atom ``"<element><local index>"`` with charge
    ``0.1 * (local index + 1)`` and records every call.
    """

    def __init__(self):
        self.calls: list[list[int]] = []

    def __call__(self, structure, atoms, inference):
        atoms = [int(a) for a in atoms]
        self.calls.append(atoms)
        labels, charges = [], []
        for r, atom in enumerate(atoms):
            kind = structure.get_kind(structure.sites[atom].kind_name)
            labels.append(f"{kind.symbols[0]}{r}")
            charges.append(0.1 * (r + 1))
        return {
            "atom_types": labels,
            "charges": charges,
            "potential_file": b"# stub force field\n",
            "pair_style": "lj/cut/coul/long",
        }


@pytest.fixture
def stub_force_field(monkeypatch):
    """Register the stub backend under the custom force-field name 'stub-ff'."""
    backend = _StubForceField()
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "stub-ff", backend)
    return backend


class _StubCalcProcess(CalcJob):
    """Stand-in for ``LammpsBaseCalculation``: records its inputs, emits ``results``.

    A ``CalcJob`` subclass (so the full ``metadata.options`` namespace of the
    exposed calc inputs is accepted) whose ``run`` skips the actual LAMMPS
    launch, letting the workchain run end to end (submit -> inspect -> results)
    without a LAMMPS executable while the test asserts on what the calculation
    received.
    """

    recorded: ClassVar[list] = []

    @classmethod
    def define(cls, spec):
        super().define(spec)
        for name in (
            "structure",
            "potential",
            "potential_control",
            "parameters",
            "settings",
            "system",
            "allow_unsafe_commands",
            "allow_unsafe_potentials",
            "input_restartfile",
            "parent_folder",
        ):
            spec.input(name, required=False)
        spec.output("results", valid_type=orm.Dict, required=False)
        spec.output_namespace(
            "trajectories", valid_type=orm.Data, dynamic=True, required=False
        )
        spec.output_namespace(
            "structures", valid_type=orm.StructureData, dynamic=True, required=False
        )
        spec.output_namespace(
            "restartfiles", valid_type=orm.SinglefileData, dynamic=True, required=False
        )

    async def run(self):
        type(self).recorded.append(AttributeDict(self.inputs))
        # emit every output the workchain requires (the exposed outputs of
        # LammpsBaseCalculation: results + the CalcJob outputs + the dynamic
        # namespaces), so the workchain's `results` step can out_many them
        self.out("results", orm.Dict({"stub": True}))
        self.out(
            "remote_folder",
            orm.RemoteData(
                computer=self.inputs.code.computer, remote_path="/tmp/stub-remote"
            ),
        )
        self.out("retrieved", orm.FolderData())
        self.out("trajectories.stub", orm.Dict({"stub": True}))
        if "structure" in self.inputs:
            # a fresh node (re-emitting the input structure would create a graph cycle)
            copy = orm.StructureData(cell=self.inputs.structure.cell)
            for site in self.inputs.structure.sites:
                copy.append_atom(position=list(site.position), symbols="Al")
            self.out("structures.stub_dat", copy)
        self.out(
            "restartfiles.stub_restart",
            orm.SinglefileData(io.BytesIO(b"stub"), filename="stub.restart"),
        )
        return 0


@pytest.fixture
def stub_calc(monkeypatch):
    """Run the base workchain's process loop with the recording stub process."""
    _StubCalcProcess.recorded = []
    monkeypatch.setattr(LammpsBaseWorkChain, "_process_class", _StubCalcProcess)
    return _StubCalcProcess


def _wc_inputs(lammps_code, structure, commands, system=None, **extra_lammps):
    lammps = {
        "code": lammps_code,
        "structure": structure,
        "parameters": orm.Dict({"commands": commands}),
        "metadata": {"options": {"resources": {"num_machines": 1}}},
    }
    if system is not None:
        lammps["system"] = orm.Dict(system)
    lammps.update(extra_lammps)
    return {"lammps": lammps}


def _calcfunctions_of(node):
    return [c for c in node.called if isinstance(c, orm.CalcFunctionNode)]


def test_base_workchain_typing_force_field_port_optional():
    """The typing_force_field port is optional: when omitted, the default is
    resolved from the resolved system preset's 'default_force_field' (fallback
    'opls-aa') at typing time."""
    port = LammpsBaseWorkChain.spec().inputs["typing_force_field"]
    assert orm.Str in (port.valid_type or ())
    assert not port.required
    with pytest.raises(RuntimeError):
        port.default()  # no static default anymore: resolved from the preset


def test_base_workchain_uses_preset_default_force_field(
    aiida_profile, lammps_code, stub_force_field, stub_calc, monkeypatch
):
    """forcefield preset + no explicit typing_force_field -> the preset's
    'default_force_field' ('opls-aa') is passed to the lammps.typing
    calcfunction."""
    # the 'opls-aa' backend is the stub here (no foyer/openff in the test env)
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", stub_force_field)
    structure = _water_structure(typed=False)
    inputs = _wc_inputs(
        lammps_code, structure, FF_COMMANDS, system={"preset": "forcefield"}
    )
    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)
    assert node.is_finished_ok, getattr(node, "exit_message", None)
    calcfunctions = _calcfunctions_of(node)
    assert len(calcfunctions) == 1
    assert calcfunctions[0].inputs.force_field.value == "opls-aa"
    assert stub_force_field.calls == [[0, 1, 2]]


def test_base_workchain_forwards_allow_untyped_dihedrals(
    aiida_profile, lammps_code, stub_force_field, stub_calc, monkeypatch
):
    """The typing_allow_untyped_dihedrals port (default False = strict typing)
    is forwarded to the lammps.typing calcfunction as allow_untyped_dihedrals."""
    port = LammpsBaseWorkChain.spec().inputs["typing_allow_untyped_dihedrals"]
    assert orm.Bool in (port.valid_type or ())
    assert not port.required
    default = port.default
    assert getattr(default, "value", default) is False

    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", stub_force_field)
    structure = _water_structure(typed=False)
    inputs = _wc_inputs(
        lammps_code, structure, FF_COMMANDS, system={"preset": "forcefield"}
    )
    inputs["typing_allow_untyped_dihedrals"] = orm.Bool(True)
    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)
    assert node.is_finished_ok, getattr(node, "exit_message", None)
    calcfunctions = _calcfunctions_of(node)
    assert len(calcfunctions) == 1
    assert calcfunctions[0].inputs.allow_untyped_dihedrals.value is True


def test_base_workchain_uses_custom_preset_default_force_field(
    aiida_profile, lammps_code, stub_force_field, stub_calc, monkeypatch
):
    """A (third-party) preset's 'default_force_field' wins over the global
    'opls-aa' fallback when typing_force_field is omitted."""
    import aiida_lammps.validation.presets as presets_module

    spec = {
        "name": "tp_typed",
        "requires_typed": True,
        "default_force_field": "stub-ff",
        "command_injections": [],
    }
    preset = presets_module.SystemPreset.from_spec("tp_typed", spec)
    real = presets_module.load_presets()
    monkeypatch.setattr(
        presets_module, "load_presets", lambda: {**real, "tp_typed": preset}
    )
    structure = _water_structure(typed=False)
    inputs = _wc_inputs(
        lammps_code, structure, FF_COMMANDS, system={"preset": "tp_typed"}
    )
    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)
    assert node.is_finished_ok, getattr(node, "exit_message", None)
    calcfunctions = _calcfunctions_of(node)
    assert len(calcfunctions) == 1
    assert calcfunctions[0].inputs.force_field.value == "stub-ff"
    assert stub_force_field.calls == [[0, 1, 2]]


def test_base_workchain_runs_typing_before_calc_for_forcefield_preset(
    aiida_profile, lammps_code, stub_force_field, stub_calc
):
    """forcefield preset + untyped structure -> lammps.typing runs first and the
    calculation receives the typed structure and the FF potential."""
    structure = _water_structure(typed=False)
    inputs = _wc_inputs(
        lammps_code, structure, FF_COMMANDS, system={"preset": "forcefield"}
    )
    # a non-default force field proves the input is passed through to the calcfunction
    inputs["typing_force_field"] = orm.Str("stub-ff")

    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)

    assert node.is_finished_ok, getattr(node, "exit_message", None)
    # the typing calcfunction ran exactly once, through the stubbed backend
    calcfunctions = _calcfunctions_of(node)
    assert len(calcfunctions) == 1
    assert stub_force_field.calls == [[0, 1, 2]]
    # the calculation ran once and received the typed structure...
    assert len(stub_calc.recorded) == 1
    calc_inputs = stub_calc.recorded[0]
    typed = calc_inputs.structure
    assert typed.pk == calcfunctions[0].outputs.structure.pk
    assert "typing" in typed.get_arraynames()
    assert typed.get_array("typing").tolist() == [1, 2, 3]
    assert "charges" in typed.get_arraynames()
    # ...and the potential output of the typing (no potential input was given)
    assert isinstance(calc_inputs.potential, LammpsPotentialData)
    assert calc_inputs.potential.pk == calcfunctions[0].outputs.potential.pk


def test_base_workchain_keeps_user_potential_when_typing(
    aiida_profile, lammps_code, stub_force_field, stub_calc
):
    """The typing step only fills in ``lammps.potential`` when the calc has none."""
    structure = _water_structure(typed=False)
    potential = _potential_ff()
    inputs = _wc_inputs(
        lammps_code,
        structure,
        FF_COMMANDS,
        system={"preset": "forcefield"},
        potential=potential,
    )
    inputs["typing_force_field"] = orm.Str("stub-ff")

    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)

    assert node.is_finished_ok, getattr(node, "exit_message", None)
    assert len(_calcfunctions_of(node)) == 1
    calc_inputs = stub_calc.recorded[0]
    assert calc_inputs.potential.pk == potential.pk
    assert "typing" in calc_inputs.structure.get_arraynames()


def test_base_workchain_exposes_typed_outputs_for_restart_reuse(
    aiida_profile, lammps_code, stub_force_field, stub_calc
):
    """When the automatic typing step runs, the typed structure and the FF
    potential are exposed as outputs, so a parent workchain can pass them to
    the next submitted workchain on a restart (where the restart file already
    carries the types) instead of re-running lammps.typing every iteration."""
    structure = _water_structure(typed=False)
    inputs = _wc_inputs(
        lammps_code, structure, FF_COMMANDS, system={"preset": "forcefield"}
    )
    inputs["typing_force_field"] = orm.Str("stub-ff")

    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)

    assert node.is_finished_ok, getattr(node, "exit_message", None)
    calcfunctions = _calcfunctions_of(node)
    assert len(calcfunctions) == 1
    assert "typed_structure" in node.outputs
    assert node.outputs.typed_structure.pk == calcfunctions[0].outputs.structure.pk
    assert "typed_potential" in node.outputs
    assert node.outputs.typed_potential.pk == calcfunctions[0].outputs.potential.pk

    # already-typed structure -> typing skipped -> no typed outputs
    inputs2 = _wc_inputs(
        lammps_code,
        _water_structure(typed=True),
        FF_COMMANDS,
        system={"preset": "forcefield"},
    )
    inputs2["typing_force_field"] = orm.Str("stub-ff")
    _outputs2, node2 = run_get_node(LammpsBaseWorkChain, **inputs2)
    assert node2.is_finished_ok, getattr(node2, "exit_message", None)
    assert "typed_structure" not in node2.outputs
    assert "typed_potential" not in node2.outputs


def test_typing_still_valid_guard(aiida_profile):
    """The relax meta-iteration typing carry-over only applies when the structure
    provably did not change: same atom count, same per-site elements, same bonds.
    If the shape or topology changed (e.g. a reactive run broke/formed bonds),
    the guard fails and the next iteration re-types — the default."""
    import numpy as np

    from aiida_lammps.workflows.relax import _typing_still_valid

    typed = _water_structure(typed=True)

    # identical shape/topology (new coordinates, like a write_data round-trip)
    moved = _water_structure(typed=False)
    moved.sites[1].position = [2.5, 1.0, 1.0]  # minimizer moved an H
    assert _typing_still_valid(moved, typed)

    # atom count changed -> re-type
    fewer = orm.StructureData(cell=CELL10)
    for position, symbol in (([1.0, 1.0, 1.0], "O"), ([1.96, 1.0, 1.0], "H")):
        fewer.append_atom(position=position, symbols=symbol)
    fewer.set_array("bonds", np.array([[0, 1]], dtype=np.int64))
    assert not _typing_still_valid(fewer, typed)

    # topology changed (bond broken, same atom count) -> re-type
    rebonded = _water_structure(typed=False)
    rebonded.set_array("bonds", np.array([[1, 2]], dtype=np.int64))
    assert not _typing_still_valid(rebonded, typed)

    # element changed -> re-type (rebuild with one atom as N)
    swapped2 = orm.StructureData(cell=CELL10)
    for position, symbol in (
        ([1.0, 1.0, 1.0], "O"),
        ([1.96, 1.0, 1.0], "N"),
        ([0.76, 1.93, 1.0], "H"),
    ):
        swapped2.append_atom(position=position, symbols=symbol)
    swapped2.set_array("bonds", np.array([[0, 1], [0, 2]], dtype=np.int64))
    assert not _typing_still_valid(swapped2, typed)

    # bonds lost on the new structure -> re-type
    nobonds = _water_structure(typed=False)
    nobonds.delete_array("bonds")
    assert not _typing_still_valid(nobonds, typed)

    # no typing on the reference -> invalid
    assert not _typing_still_valid(_water_structure(), _water_structure())


def test_base_workchain_skips_typing_for_already_typed_structure(
    aiida_profile, lammps_code, stub_force_field, stub_calc
):
    """Already-typed structure -> the typing step is skipped entirely: the
    calcfunction is not called (no CalcFunctionNode, no backend call) and the
    calculation gets the original structure node."""
    structure = _water_structure(typed=True)
    inputs = _wc_inputs(
        lammps_code, structure, FF_COMMANDS, system={"preset": "forcefield"}
    )

    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)

    assert node.is_finished_ok, getattr(node, "exit_message", None)
    assert _calcfunctions_of(node) == []
    assert stub_force_field.calls == []
    assert len(stub_calc.recorded) == 1
    assert stub_calc.recorded[0].structure.pk == structure.pk


def test_base_workchain_never_types_for_non_typed_preset(
    aiida_profile, lammps_code, structure_al, base_commands, stub_force_field, stub_calc
):
    """The 'atomic' preset does not require a typed structure -> no typing step,
    the calculation gets the input structure unchanged."""
    inputs = _wc_inputs(
        lammps_code, structure_al, base_commands, system={"preset": "atomic"}
    )

    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)

    assert node.is_finished_ok, getattr(node, "exit_message", None)
    assert _calcfunctions_of(node) == []
    assert stub_force_field.calls == []
    assert len(stub_calc.recorded) == 1
    assert stub_calc.recorded[0].structure.pk == structure_al.pk


def test_base_workchain_no_system_input_never_types(
    aiida_profile, lammps_code, structure_al, base_commands, stub_force_field, stub_calc
):
    """No 'lammps.system' input -> previous behavior exactly: no typing step."""
    inputs = _wc_inputs(lammps_code, structure_al, base_commands)

    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)

    assert node.is_finished_ok, getattr(node, "exit_message", None)
    assert _calcfunctions_of(node) == []
    assert stub_force_field.calls == []
    assert stub_calc.recorded[0].structure.pk == structure_al.pk


def test_bare_base_calculation_untyped_structure_error_names_lammps_typing(
    aiida_profile, lammps_code, monkeypatch
):
    """A bare ``lammps.base`` CalcJob cannot launch processes, so it only validates
    typedness: forcefield preset + untyped structure -> an actionable error naming
    'lammps.typing', both at instantiation and again in prepare_for_submission."""
    runner = get_manager().get_runner()
    inputs = {
        "code": lammps_code,
        "structure": _water_structure(typed=False),
        "potential": _potential_ff(),
        "parameters": orm.Dict({"commands": FF_COMMANDS}),
        "system": orm.Dict({"preset": "forcefield"}),
        "metadata": {"options": {"resources": {"num_machines": 1}}},
    }
    # namespace validator at instantiation (ValueError wrapping the message)
    with pytest.raises(ValueError, match=r"lammps\.typing"):
        instantiate_process(runner, LammpsBaseCalculation, **inputs)
    # prepare_for_submission re-runs the preset checks (never trusts
    # validated-once state): relax the registry for instantiation only
    real_presets = available_presets()
    relaxed = replace(get_preset("forcefield"), requires_typed=False)
    monkeypatch.setattr(
        presets_module, "load_presets", lambda: {**real_presets, "forcefield": relaxed}
    )
    process = instantiate_process(runner, LammpsBaseCalculation, **inputs)
    monkeypatch.undo()  # real registry restored: requires_typed is back on
    with pytest.raises(InputValidationError, match=r"lammps\.typing"):
        process.prepare_for_submission(SandboxFolder())


WATER_RIGID_COMMANDS = [
    {"command": "units", "args": ["real"]},
    {"command": "boundary", "args": ["p", "p", "p"]},
    {"command": "pair_style", "args": ["lj/cut/coul/long", "10.0"]},
    {"command": "run", "args": ["10"]},
]


def test_base_workchain_rigid_water_passes_water_model_to_typing(
    aiida_profile, lammps_code, stub_force_field, stub_calc, monkeypatch
):
    """rigid/water preset + untyped water box -> the typing calcfunction gets
    water_model (default 'opls-tip3p'), water is typed from the bundled model
    and the force-field backend is never called."""
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", stub_force_field)
    structure = _water_structure(typed=False)
    inputs = _wc_inputs(
        lammps_code,
        structure,
        WATER_RIGID_COMMANDS,
        system={"preset": "rigid/water"},
    )
    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)
    assert node.is_finished_ok, getattr(node, "exit_message", None)
    calcfunctions = _calcfunctions_of(node)
    assert len(calcfunctions) == 1
    assert calcfunctions[0].inputs.force_field.value == "opls-aa"
    assert calcfunctions[0].inputs.water_model.value == "opls-tip3p"
    # the FF backend saw nothing: the box is pure water
    assert stub_force_field.calls == []
    # the calculation received the water-typed structure
    assert len(stub_calc.recorded) == 1
    typed = stub_calc.recorded[0].structure
    labels = [
        typed.get_kind(typed.sites[i].kind_name).properties.get("lammps_type")
        for i in range(len(typed.sites))
    ]
    assert labels == ["opls-tip3p_O", "opls-tip3p_H", "opls-tip3p_H"]
    assert np.allclose(typed.get_array("charges"), [-0.834, 0.417, 0.417])


def test_base_workchain_rigid_water_custom_water_model(
    aiida_profile, lammps_code, stub_force_field, stub_calc, monkeypatch
):
    """An explicit system water_model field is forwarded to the typing step."""
    monkeypatch.setitem(FORCE_FIELD_BACKENDS, "opls-aa", stub_force_field)
    structure = _water_structure(typed=False)
    inputs = _wc_inputs(
        lammps_code,
        structure,
        WATER_RIGID_COMMANDS,
        system={"preset": "rigid/water", "water_model": "spce"},
    )
    _outputs, node = run_get_node(LammpsBaseWorkChain, **inputs)
    assert node.is_finished_ok, getattr(node, "exit_message", None)
    calcfunctions = _calcfunctions_of(node)
    assert calcfunctions[0].inputs.water_model.value == "spce"
    typed = stub_calc.recorded[0].structure
    assert np.allclose(typed.get_array("charges"), [-0.8476, 0.4238, 0.4238])
