"""v2 ``lammps.md`` workchain: standalone MD template on ``lammps.base``.

``lammps.base`` stays the low-level building block (ordered command list).
This workchain is the high-level MD block: the user passes the setup part of
the script via ``lammps.parameters.commands`` (units, atom_style, boundary,
pair_style, pair_coeff, dump, ...) and configures the run through the
``md.*`` knobs, which the workchain translates into appended commands:

- ``md.algo``                -> ``run_style <algo>``        (validated against the schema)
- ``md.integrator``          -> ``fix aiida_md all <integrator> <constraints...>``
- ``md.integrator_constraints`` -> keyword/value pairs of that fix, e.g.
  ``{"temp": [300, 300, 100], "iso": [0.0, 0.0, 1000]}`` -> ``temp 300 300 100 iso 0.0 0.0 1000``
- ``md.velocity``            -> ``velocity all create <temp> <seed>``
- ``md.steps``               -> ``run <steps>`` (plus ``md.run_keywords``)

Each command is appended only if the user's command list does not already
contain it. Both ``allow_unsafe_*`` inputs are exposed unchanged via
``lammps.*``.
"""

from __future__ import annotations

from typing import Any

from aiida import orm

from aiida_lammps.calculations.base import RESTART_FILENAME
from aiida_lammps.validation.validator import default_schema_version, load_schema
from aiida_lammps.workflows.base import LammpsBaseWorkChain

# integrators that do not take part in time integration (no fix appended)
NO_INTEGRATOR = "none"


def _fix_constraints_command(
    integrator: str, constraints: dict[str, Any]
) -> dict[str, Any]:
    """Render ``fix aiida_md all <integrator> <keyword values...>``."""
    args = ["aiida_md", "all", integrator]
    for key, values in constraints.items():
        args.append(str(key))
        if isinstance(values, (list, tuple)):
            args.extend(str(v) for v in values)
        else:
            args.append(str(values))
    return {"command": "fix", "args": args}


class LammpsMDWorkChain(LammpsBaseWorkChain):
    """Molecular dynamics: high-level ``md.*`` knobs translated to appended commands."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input(
            "md.steps",
            valid_type=orm.Int,
            required=False,
            default=lambda: orm.Int(1000),
            help="Number of MD timesteps for the appended `run` command",
        )
        spec.input(
            "md.algo",
            valid_type=orm.Str,
            required=False,
            default=lambda: orm.Str("verlet"),
            validator=cls._validate_algo,
            help="Time integrator for `run_style` (validated against the bundled schema), e.g. verlet, respa",
        )
        spec.input(
            "md.integrator",
            valid_type=orm.Str,
            required=False,
            default=lambda: orm.Str(NO_INTEGRATOR),
            validator=cls._validate_integrator,
            help="Time-integration fix style to append (e.g. nve, nvt, npt); 'none' appends no fix",
        )
        spec.input(
            "md.integrator_constraints",
            valid_type=orm.Dict,
            required=False,
            default=lambda: orm.Dict({"temp": [300, 300, 100]}),
            help="Keyword/value pairs for the integrator fix, e.g. {'temp': [300,300,100], 'iso': [0,0,1000]}",
        )
        spec.input(
            "md.velocity",
            valid_type=orm.Dict,
            required=False,
            help="Optional {'temp': T, 'seed': S} -> appends `velocity all create T S`",
        )
        spec.input(
            "md.run_keywords",
            valid_type=orm.Dict,
            required=False,
            help="Optional extra keyword args for the `run` command, e.g. {'upto': True}",
        )

    @classmethod
    def _validate_algo(cls, value, ctx=None) -> str | None:
        if value is None:
            return None
        schema = load_schema(default_schema_version())
        styles = schema["style_families"].get("integrate_style", {}).get("styles", {})
        if value.value not in styles:
            return f"md.algo {value.value!r} is not a known run_style for {schema['schema_version']}"
        return None

    @classmethod
    def _validate_integrator(cls, value, ctx=None) -> str | None:
        if value is None or value.value == NO_INTEGRATOR:
            return None
        schema = load_schema(default_schema_version())
        styles = schema["style_families"].get("fix", {}).get("styles", {})
        if value.value not in styles:
            return f"md.integrator {value.value!r} is not a known fix style for {schema['schema_version']}"
        return None

    def setup(self):
        """Translate the ``md.*`` knobs into appended commands on the base list."""
        super().setup()
        parameters = self.ctx.inputs.parameters.get_dict()
        commands = [c for c in parameters.get("commands", []) if isinstance(c, dict)]
        md = self.inputs.md

        if not any(c.get("command") == "run_style" for c in commands):
            commands.append({"command": "run_style", "args": [md.algo.value]})

        integrator = md.integrator.value
        if integrator != NO_INTEGRATOR and not any(
            c.get("command") == "fix" for c in commands
        ):
            commands.append(
                _fix_constraints_command(
                    integrator, md.integrator_constraints.get_dict()
                )
            )

        if "velocity" in md and not any(
            c.get("command") == "velocity" for c in commands
        ):
            vel = md.velocity.get_dict()
            commands.append(
                {
                    "command": "velocity",
                    "args": [
                        "all",
                        "create",
                        str(vel.get("temp", 300)),
                        str(vel.get("seed", 12345)),
                    ],
                }
            )

        if not any(c.get("command") == "run" for c in commands):
            args = [str(md.steps.value)]
            keywords = md.run_keywords.get_dict() if "run_keywords" in md else {}
            for key, value in keywords.items():
                args.append(key)
                if value is not True:
                    args.append(str(value))
            commands.append({"command": "run", "args": args})

        # write a restart file at the end so the run can be continued (walltime
        # restart via this workchain, or parent_folder/input_restartfile)
        if not any(c.get("command") == "write_restart" for c in commands):
            commands.append({"command": "write_restart", "args": [RESTART_FILENAME]})

        parameters["commands"] = commands
        self.ctx.inputs.parameters = orm.Dict(parameters)
