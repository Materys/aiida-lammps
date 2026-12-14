"""v2 ``lammps.md`` workchain: flat MD template on top of ``lammps.base``.

The user passes the base command list via ``lammps.parameters.commands``
(setup section: units, atom_style, pair_style/pair_coeff, ...); the workchain
appends the templated ``run`` command. Both ``allow_unsafe_*`` inputs are
exposed unchanged through ``lammps.*``.
"""

from __future__ import annotations

from aiida import orm

from aiida_lammps.workflows.base import LammpsBaseWorkChain


class LammpsMDWorkChain(LammpsBaseWorkChain):
    """Molecular dynamics run: templated ``run`` appended to the base commands."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input(
            "run_steps",
            valid_type=orm.Int,
            required=True,
            help="Number of MD timesteps for the templated `run` command",
        )
        spec.input(
            "run_keywords",
            valid_type=orm.Dict,
            required=False,
            help="Optional extra keyword args for the `run` command, e.g. {'upto': True}",
        )

    def setup(self):
        """Append the templated ``run <N>`` command to the base command list."""
        super().setup()
        parameters = self.ctx.inputs.parameters.get_dict()
        commands = [c for c in parameters.get("commands", []) if isinstance(c, dict)]
        if not any(c.get("command") == "run" for c in commands):
            args = [str(self.inputs.run_steps.value)]
            keywords = (
                self.inputs.run_keywords.get_dict()
                if "run_keywords" in self.inputs
                else {}
            )
            for key, value in keywords.items():
                args.append(key)
                if value is not True:
                    args.append(str(value))
            commands.append({"command": "run", "args": args})
        parameters["commands"] = commands
        self.ctx.inputs.parameters = orm.Dict(parameters)
