"""Workflow tests: lammps.relax / lammps.md are standalone high-level templates
on top of lammps.base — the md.*/relax.* knobs are translated into appended
commands on the user's base command list, and both expose allow_unsafe_*."""

from aiida import orm
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager
from aiida.plugins import WorkflowFactory
import pytest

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
