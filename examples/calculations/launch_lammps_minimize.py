"""v2 example: ``lammps.relax`` — flat on ``lammps.base`` with a command list."""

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
            "command": "displace_atoms",
            "args": ["all", "random", "0.05", "0.05", "0.05", "12345"],
        },
        # the workchain appends `minimize ...` and `write_restart lammps.restart`
    ]
    workflow = WorkflowFactory("lammps.relax")
    _, node = run_get_node(
        workflow,
        lammps={
            "code": code,
            "structure": structure,
            "potential": potential,
            "parameters": orm.Dict({"commands": base_commands}),
            "metadata": {"options": {"resources": {"num_machines": 1}}},
        },
        relax={
            "etol": orm.Float(1.0e-6),
            "ftol": orm.Float(1.0e-6),
            "maxiter": orm.Int(1000),
            "maxeval": orm.Int(10000),
            # optional variable-cell relax (v1 meta-convergence): adds
            # `fix aiida_box all box/relax iso 0.0 vmax 0.05` and loops one
            # lammps.base run per meta iteration until the cell volume
            # converges (relative change < volume_convergence)
            "volume": orm.Bool(True),
            "target_pressure": orm.Dict({"iso": 0.0}),
            "max_volume_change": orm.Float(0.05),
            "max_meta_convergence_iterations": orm.Int(5),
            "volume_convergence": orm.Float(0.01),
        },
    )
    return node


if __name__ == "__main__":
    CODE = orm.load_code("lammps@localhost")
    node = main(code=CODE)
    print(f"Relax workchain node: {node}")
