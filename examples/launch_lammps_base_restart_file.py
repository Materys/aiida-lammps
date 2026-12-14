"""v2 example: restart a ``lammps.base`` calculation from a stored restartfile.

In v2 the command list is auto-rewritten on restart (``read_data`` ->
``read_restart <file>`` plus ``reset_timestep 0``), so you only pass the
``input_restartfile`` (or ``parent_folder``) — no parameter editing.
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

    # first run: 50 steps, stores the restartfile
    _, node = run_get_node(
        calculation,
        code=code,
        structure=structure,
        potential=potential,
        parameters=orm.Dict(
            {"commands": [*base_commands(), {"command": "run", "args": ["50"]}]}
        ),
        metadata={"options": {"resources": {"num_machines": 1}}},
    )
    print(f"First run: {node} (exit {node.exit_status})")

    # restart: the plugin rewrites read_data -> read_restart automatically
    _, node_restart = run_get_node(
        calculation,
        code=code,
        structure=structure,
        potential=potential,
        parameters=orm.Dict(
            {"commands": [*base_commands(), {"command": "run", "args": ["100"]}]}
        ),
        input_restartfile=node.outputs.restartfile,
        metadata={"options": {"resources": {"num_machines": 1}}},
    )
    return node_restart


if __name__ == "__main__":
    CODE = orm.load_code("lammps@localhost")
    node = main(code=CODE)
    print(f"Restart calculation node: {node}")
