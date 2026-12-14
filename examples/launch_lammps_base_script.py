"""v2 example: run ``lammps.base`` with an ordered, schema-validated command list.

Replaces the v1 ``lammps.raw`` script example: the input script is now a
command list (``{command, args}`` dicts) validated against the bundled schema
of the pinned LAMMPS release.
"""

import io

from aiida import orm
from aiida.engine import run_get_node
from aiida.plugins import CalculationFactory

from aiida_lammps.data.potential import LammpsPotentialData


def generate_structure() -> orm.StructureData:
    """BCC iron, 2 atoms."""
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


def main(code: orm.Code) -> orm.CalcJobNode:
    """Run a Lennard-Jones NVE melt via the v2 command-list interface."""
    structure = generate_structure()
    # v2: the factory scans the potential file (potcheck) at creation
    potential = LammpsPotentialData.from_file(
        io.BytesIO(b"# lj potential for Fe\nspecies: Fe\n"),
        pair_style="lj/cut",
        species=["Fe"],
        filename="lj_fe.txt",
    )

    commands = [
        {"command": "units", "args": ["lj"]},
        {"command": "atom_style", "args": ["atomic"]},
        {"command": "boundary", "args": ["p", "p", "p"]},
        # read_data is auto-inserted here (after the setup prefix)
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
        {"command": "run", "args": ["100"]},
    ]

    calculation = CalculationFactory("lammps.base")
    _, node = run_get_node(
        calculation,
        code=code,
        structure=structure,
        potential=potential,
        parameters=orm.Dict({"commands": commands}),
        # optional: pick the schema of your LAMMPS build explicitly
        # settings=orm.Dict({"schema_version": "lammps-13Nov2026"}),
        metadata={"options": {"resources": {"num_machines": 1, "tot_num_mpiprocs": 2}}},
    )
    return node


if __name__ == "__main__":
    CODE = orm.load_code("lammps@localhost")
    submission_node = main(code=CODE)
    print(f"Calculation node: {submission_node}")
    print(f"Trajectory steps: {submission_node.outputs.trajectory.number_steps}")
