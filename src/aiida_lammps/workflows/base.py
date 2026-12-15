"""v2 base workchain: run ``lammps.base`` with automated walltime restarts.

The v2 calculation auto-rewrites the command list on restart
(``read_data`` -> ``read_restart``), so the workchain only has to pass the
restart source (``input_restartfile`` or ``parent_folder``).
"""

from __future__ import annotations

from aiida import orm
from aiida.common import AttributeDict, NotExistentAttributeError
from aiida.engine import (
    BaseRestartWorkChain,
    ProcessHandlerReport,
    process_handler,
    while_,
)

from aiida_lammps.calculations.base import LammpsBaseCalculation
from aiida_lammps.parsers.utils import (
    last_write_data_name,
    restartfile_output_for,
    structure_output_for,
)


class LammpsBaseWorkChain(BaseRestartWorkChain):
    """Base workchain for v2 LAMMPS calculations with walltime restart handling."""

    _process_class = LammpsBaseCalculation

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.expose_inputs(LammpsBaseCalculation, namespace="lammps")
        spec.expose_outputs(LammpsBaseCalculation)
        spec.outline(
            cls.setup,
            while_(cls.should_run_process)(
                cls.run_process,
                cls.inspect_process,
            ),
            cls.results,
        )
        spec.exit_code(
            300,
            "ERROR_UNRECOVERABLE_FAILURE",
            message="The calculation failed with an unidentified unrecoverable error.",
        )

    def setup(self):
        """Collect the exposed calc inputs into ``self.ctx.inputs``."""
        super().setup()
        self.ctx.inputs = AttributeDict(
            self.exposed_inputs(LammpsBaseCalculation, "lammps")
        )

    def report_error_handled(self, calculation, action):
        self.report(
            f"{calculation.process_label}<{calculation.pk}> failed "
            f"with exit status {calculation.exit_status}: {calculation.exit_message}"
        )
        self.report(f"Action taken: {action}")

    @staticmethod
    def _restartfile_name(calculation) -> str | None:
        try:
            return (
                calculation.outputs.results.get_dict()
                .get("compute_variables", {})
                .get("restartfile_name")
            )
        except (NotExistentAttributeError, AttributeError):
            return None

    def _last_write_data_name(self, calculation) -> str | None:
        """Filename of the last write_data command of the calculation, if any."""
        try:
            commands = calculation.inputs.parameters.get_dict().get("commands", [])
        except AttributeError:
            return None
        return last_write_data_name(commands)

    def _restart_from(self, calculation, restart_type: str) -> None:
        """Point the next run at the restart source of ``calculation``."""
        inputs = self.ctx.inputs
        if restart_type == "restartfile":
            name = self._restartfile_name(calculation)
            node = restartfile_output_for(name, calculation.outputs) if name else None
            if node is not None:
                inputs.input_restartfile = node
        elif restart_type == "remote_folder":
            latest = self._restartfile_name(calculation)
            if latest is not None:
                if "settings" not in inputs or inputs.settings is None:
                    inputs.settings = orm.Dict({})
                settings = inputs.settings.get_dict()
                settings["previous_restartfile"] = latest
                inputs.settings = orm.Dict(settings)
            inputs.parent_folder = calculation.outputs.remote_folder
        elif restart_type == "structure":
            name = self._last_write_data_name(calculation)
            node = structure_output_for(name, calculation.outputs) if name else None
            if node is not None:
                inputs.structure = node
                inputs.pop("input_restartfile", None)
                inputs.pop("parent_folder", None)

    @process_handler(priority=600)
    def handle_unrecoverable_failure(self, calculation):
        if calculation.is_failed and calculation.exit_status < 400:
            self.report_error_handled(calculation, "unrecoverable error, aborting...")
            return ProcessHandlerReport(
                True,
                self.exit_codes.ERROR_UNRECOVERABLE_FAILURE,  # pylint: disable=no-member
            )
        return None

    @process_handler(
        priority=620,
        exit_codes=[
            LammpsBaseCalculation.exit_codes.ERROR_ENERGY_NOT_CONVERGED,  # pylint: disable=no-member
            LammpsBaseCalculation.exit_codes.ERROR_FORCE_NOT_CONVERGED,  # pylint: disable=no-member
        ],
    )
    def handle_minimization_not_converged(self, calculation):
        """Minimization did not converge: resume from restartfile / remote folder / structure."""
        self.report("Minimization not converged, attempting restart")
        restart_name = self._restartfile_name(calculation)
        restart_node = (
            restartfile_output_for(restart_name, calculation.outputs)
            if restart_name
            else None
        )
        structure_name = self._last_write_data_name(calculation)
        structure_node = (
            structure_output_for(structure_name, calculation.outputs)
            if structure_name
            else None
        )
        if restart_node is not None:
            self._restart_from(calculation, "restartfile")
            action = "restarting from the stored restartfile"
        elif restart_name is not None:
            self._restart_from(calculation, "remote_folder")
            action = "restarting from the remote folder of the previous calculation"
        elif structure_node is not None:
            self._restart_from(calculation, "structure")
            action = "restarting from the last structure"
        else:
            self.report_error_handled(
                calculation, "no restart source available, aborting..."
            )
            return ProcessHandlerReport(
                True,
                self.exit_codes.ERROR_UNRECOVERABLE_FAILURE,  # pylint: disable=no-member
            )
        self.report_error_handled(calculation, action)
        return ProcessHandlerReport(True)

    @process_handler(
        priority=610,
        exit_codes=[LammpsBaseCalculation.exit_codes.ERROR_OUT_OF_WALLTIME],  # pylint: disable=no-member
    )
    def handle_out_of_walltime(self, calculation):
        """Walltime reached: restart from restartfile, else remote folder,
        else last-step structure, else from scratch with more walltime."""
        self.report("Walltime reached, attempting restart")
        if "restartfile" in calculation.outputs:
            self._restart_from(calculation, "restartfile")
            action = "restarting from the stored restartfile"
        elif self._restartfile_name(calculation) is not None:
            self._restart_from(calculation, "remote_folder")
            action = "restarting from the remote folder of the previous calculation"
        elif "trajectory" in calculation.outputs:
            self._restart_from(calculation, "structure")
            action = "restarting from the last step of the trajectory"
        else:
            self._restart_from(calculation, "scratch")
            if "metadata" in self.ctx.inputs:
                options = self.ctx.inputs.metadata.get("options", {})
                if "max_wallclock_seconds" in options:
                    self.ctx.inputs.metadata.options.max_wallclock_seconds = int(
                        options["max_wallclock_seconds"] * 1.5
                    )
            action = "restarting from scratch and increasing the walltime"
        self.report_error_handled(calculation, action)
        return ProcessHandlerReport(True)

    def results(self):
        """Expose the outputs of the last calculation."""
        if self.ctx.children:
            self.out_many(
                self.exposed_outputs(self.ctx.children[-1], LammpsBaseCalculation)
            )
