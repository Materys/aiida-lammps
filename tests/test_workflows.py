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
    commands = process.ctx.inputs.parameters.get_dict()["commands"]
    assert {
        "command": "minimize",
        "args": ["1e-06", "1e-06", "500", "5000"],
    } in commands
    assert {"command": "write_restart", "args": ["lammps.restart"]} in commands
    assert {"command": "run", "args": ["20"]} in commands  # user's base commands kept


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
    assert "steps" in md_spec.inputs["md"]
    assert "integrator" in md_spec.inputs["md"]


def test_workflow_entry_points():
    assert WorkflowFactory("lammps.relax")
    assert WorkflowFactory("lammps.md")
    assert WorkflowFactory("lammps.base")
