"""Workflow tests: lammps.relax / lammps.md build the flat v2 command list and
expose the allow_unsafe_* inputs."""

from aiida import orm
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager
from aiida.plugins import WorkflowFactory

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
        etol=orm.Float(1e-6),
        ftol=orm.Float(1e-6),
        maxiter=orm.Int(500),
        maxeval=orm.Int(5000),
    )
    # run setup manually to inspect the command list
    process.setup()
    commands = process.ctx.inputs.parameters.get_dict()["commands"]
    assert {
        "command": "minimize",
        "args": ["1e-06", "1e-06", "500", "5000"],
    } in commands
    assert {"command": "write_restart", "args": ["lammps.restart"]} in commands
    assert {"command": "run", "args": ["20"]} in commands  # base commands kept


def test_md_appends_run(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    runner = get_manager().get_runner()
    inputs = _inputs(lammps_code, structure_al, potential_lj, base_commands)
    # remove the run command from base to test templating
    inputs["lammps"]["parameters"] = orm.Dict(
        {"commands": [c for c in base_commands if c["command"] != "run"]}
    )
    inputs["lammps"]["metadata"] = {"options": {"resources": {"num_machines": 1}}}
    process = instantiate_process(
        runner, LammpsMDWorkChain, **inputs, run_steps=orm.Int(1000)
    )
    process.setup()
    commands = process.ctx.inputs.parameters.get_dict()["commands"]
    assert {"command": "run", "args": ["1000"]} in commands


def test_workchains_expose_allow_unsafe_inputs(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    relax_spec = LammpsRelaxWorkChain.spec()
    assert "allow_unsafe_commands" in relax_spec.inputs["lammps"]
    assert "allow_unsafe_potentials" in relax_spec.inputs["lammps"]
    md_spec = LammpsMDWorkChain.spec()
    assert "allow_unsafe_commands" in md_spec.inputs["lammps"]
    assert "allow_unsafe_potentials" in md_spec.inputs["lammps"]


def test_workflow_entry_points():
    assert WorkflowFactory("lammps.relax")
    assert WorkflowFactory("lammps.md")
    assert WorkflowFactory("lammps.base")
