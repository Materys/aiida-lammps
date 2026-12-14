"""v2 ``lammps.relax`` workchain: flat on top of ``lammps.base``.

Additive interface: the user passes the base command list via
``lammps.parameters.commands``; the workchain appends ``minimize`` and a
``write_restart`` so the convergence loop can resume after a walltime kill.
Both ``allow_unsafe_*`` inputs are exposed unchanged through ``lammps.*``.
"""

from __future__ import annotations

from aiida import orm
from aiida.engine import ProcessHandlerReport, process_handler

from aiida_lammps.calculations.base import RESTART_FILENAME, LammpsBaseCalculation
from aiida_lammps.workflows.base import LammpsBaseWorkChain


class LammpsRelaxWorkChain(LammpsBaseWorkChain):
    """Relaxation (minimization) as a convergence loop over ``lammps.base``."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input(
            "etol",
            valid_type=orm.Float,
            default=lambda: orm.Float(1.0e-6),
            help="Energy tolerance for the minimize command",
        )
        spec.input(
            "ftol",
            valid_type=orm.Float,
            default=lambda: orm.Float(1.0e-6),
            help="Force tolerance for the minimize command",
        )
        spec.input(
            "maxiter",
            valid_type=orm.Int,
            default=lambda: orm.Int(1000),
            help="Maximum number of minimization iterations",
        )
        spec.input(
            "maxeval",
            valid_type=orm.Int,
            default=lambda: orm.Int(10000),
            help="Maximum number of force/energy evaluations",
        )
        spec.exit_code(
            410,
            "ERROR_RELAX_NOT_CONVERGED",
            message="The relaxation did not converge and no restart source was available.",
        )

    def setup(self):
        """Append ``minimize`` + ``write_restart`` to the base command list."""
        super().setup()
        parameters = self.ctx.inputs.parameters.get_dict()
        commands = list(parameters.get("commands", []))
        if not any(
            c.get("command") == "minimize" for c in commands if isinstance(c, dict)
        ):
            commands.append(
                {
                    "command": "minimize",
                    "args": [
                        str(self.inputs.etol.value),
                        str(self.inputs.ftol.value),
                        str(self.inputs.maxiter.value),
                        str(self.inputs.maxeval.value),
                    ],
                }
            )
        if not any(
            c.get("command") == "write_restart" for c in commands if isinstance(c, dict)
        ):
            commands.append({"command": "write_restart", "args": [RESTART_FILENAME]})
        parameters["commands"] = commands
        self.ctx.inputs.parameters = orm.Dict(parameters)

    @process_handler(
        priority=620,
        exit_codes=[
            LammpsBaseCalculation.exit_codes.ERROR_ENERGY_NOT_CONVERGED,  # pylint: disable=no-member
            LammpsBaseCalculation.exit_codes.ERROR_FORCE_NOT_CONVERGED,  # pylint: disable=no-member
        ],
    )
    def handle_minimization_not_converged(self, calculation):
        """Not converged: resume from the restartfile / remote folder / last structure."""
        self.report("Minimization not converged, attempting restart")
        if "restartfile" in calculation.outputs:
            self._restart_from(calculation, "restartfile")
            action = "restarting from the stored restartfile"
        elif self._restartfile_name(calculation) is not None:
            self._restart_from(calculation, "remote_folder")
            action = "restarting from the remote folder of the previous calculation"
        elif "structure" in calculation.outputs:
            self._restart_from(calculation, "structure")
            action = "restarting from the last structure"
        else:
            self.report_error_handled(
                calculation, "no restart source available, aborting..."
            )
            return ProcessHandlerReport(
                True,
                self.exit_codes.ERROR_RELAX_NOT_CONVERGED,  # pylint: disable=no-member
            )
        self.report_error_handled(calculation, action)
        return ProcessHandlerReport(True)
