"""v2 example: restart ``lammps.base`` from the remote folder of a previous run.

In v2 you pass ``parent_folder=<previous calc's remote_folder>``; the plugin
symlinks/copies the restart file and auto-rewrites the command list
(``read_data`` -> ``read_restart`` + ``reset_timestep 0``).
"""

import io

from aiida import orm
from aiida.engine import run_get_node
from aiida.plugins import CalculationFactory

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


def base_commands() -> list[dict]:
    return [
        {"command": "units", "args": ["lj"]},
        {"command": "atom_style", "args": ["atomic"]},
        {"command": "boundary", "args": ["p", "p", "p"]},
        {"command": "mass", "args": ["1", "1.0"]},
        {"command": "pair_style", "args": ["lj/cut", "2.5"]},
        {"command": "pair_coeff", "args": ["*", "*", "1.0", "1.0", "2.5"]},
        {"command": "fix", "args": ["1", "all", "nve"]},
        {"command": "write_restart", "args": ["lammps.restart"]},
    ]


def main(code: orm.Code) -> orm.CalcJobNode:
    structure = generate_structure()
    potential = LammpsPotentialData.from_file(
        io.BytesIO(b"# lj potential for Fe\nspecies: Fe\n"),
        pair_style="lj/cut",
        species=["Fe"],
        filename="lj_fe.txt",
    )
    calculation = CalculationFactory("lammps.base")
    options = {"resources": {"num_machines": 1}}

    _, node = run_get_node(
        calculation,
        code=code,
        structure=structure,
        potential=potential,
        parameters=orm.Dict(
            {"commands": [*base_commands(), {"command": "run", "args": ["50"]}]}
        ),
        metadata={"options": options},
    )
    print(f"First run: {node} (exit {node.exit_status})")

    # restart from the remote folder of the first run
    _, node_restart = run_get_node(
        calculation,
        code=code,
        structure=structure,
        potential=potential,
        parameters=orm.Dict(
            {"commands": [*base_commands(), {"command": "run", "args": ["100"]}]}
        ),
        parent_folder=node.outputs.remote_folder,
        metadata={"options": options},
    )
    return node_restart


if __name__ == "__main__":
    CODE = orm.load_code("lammps@localhost")
    node = main(code=CODE)
    print(f"Restart-from-remote-folder node: {node}")
