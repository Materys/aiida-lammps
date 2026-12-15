"""v2 example: ``lammps.md`` — templated ``run`` appended to the base command list."""

import io

from aiida import orm
from aiida.engine import run_get_node
from aiida.plugins import WorkflowFactory

from aiida_lammps.data.potential import LammpsPotentialData


def generate_structure() -> orm.StructureData:
    cell = [
        [2.848116, 0.0, 0.0],
        [0.0, 2.848116, 0.0],
        [0.0, 0.0, 2.848116],
    ]
    structure = orm.StructureData(cell=cell)
    structure.append_atom(position=(0.0, 0.0, 0.0), symbols="Fe", name="Fe1")
    structure.append_atom(
        position=(1.424058, 1.424058, 1.424058), symbols="Fe", name="Fe2"
    )
    return structure


def main(code: orm.Code) -> orm.WorkChainNode:
    structure = generate_structure()
    potential = LammpsPotentialData.from_file(
        io.BytesIO(b"# lj potential for Fe\nspecies: Fe\n"),
        pair_style="lj/cut",
        species=["Fe"],
        filename="lj_fe.txt",
    )
    base_commands = [
        {"command": "units", "args": ["lj"]},
        {"command": "atom_style", "args": ["atomic"]},
        {"command": "boundary", "args": ["p", "p", "p"]},
        {"command": "mass", "args": ["1", "1.0"]},
        {"command": "pair_style", "args": ["lj/cut", "2.5"]},
        {"command": "pair_coeff", "args": ["*", "*", "1.0", "1.0", "2.5"]},
        {
            "command": "velocity",
            "args": ["all", "create", "1.44", "87287", "loop", "geom"],
        },
        {"command": "fix", "args": ["1", "all", "nve"]},
        {
            "command": "dump",
            "args": [
                "d1",
                "all",
                "custom",
                "10",
                "traj.bin",
                "id",
                "type",
                "x",
                "y",
                "z",
            ],
        },
        # the workchain appends the templated `run <run_steps>`
    ]
    workflow = WorkflowFactory("lammps.md")
    _, node = run_get_node(
        workflow,
        lammps={
            "code": code,
            "structure": structure,
            "potential": potential,
            "parameters": orm.Dict({"commands": base_commands}),
            "metadata": {"options": {"resources": {"num_machines": 1}}},
        },
        md={
            "steps": orm.Int(1000),
            "algo": orm.Str("verlet"),
            "integrator": orm.Str("nve"),
            "integrator_constraints": orm.Dict({}),
            "velocity": orm.Dict({"temp": 1.44, "seed": 87287}),
        },
    )
    return node


if __name__ == "__main__":
    CODE = orm.load_code("lammps@localhost")
    node = main(code=CODE)
    print(f"MD workchain node: {node}")
