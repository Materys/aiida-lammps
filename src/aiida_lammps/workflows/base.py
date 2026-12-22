"""v2 base workchain: run ``lammps.base`` with automated walltime restarts.

The v2 calculation auto-rewrites the command list on restart
(``read_data`` -> ``read_restart``), so the workchain only has to pass the
restart source (``input_restartfile`` or ``parent_folder``).

Optional automatic typing step: when the exposed ``lammps.system`` input
resolves to a preset with ``requires_typed`` (e.g. ``forcefield``) and the
exposed ``lammps.structure`` carries no ``typing`` named array, the outline
runs the ``lammps.typing`` calcfunction *before* the calculation and feeds
its outputs into the calculation inputs (``structure`` always, ``potential``
when the calculation has no potential input of its own). An already-typed
structure skips the step entirely. The typed ``structure``/``potential`` are also
exposed as the ``typed_structure``/``typed_potential`` outputs so parent
workchains (thermalizer / relax meta iterations) can pass them to the next
submitted workchain on a restart — where the restart file already carries the
types — instead of re-running the typing step every iteration.
"""

from __future__ import annotations

from aiida import orm
from aiida.common import AttributeDict, NotExistentAttributeError
from aiida.common.exceptions import InputValidationError
from aiida.engine import (
    BaseRestartWorkChain,
    ProcessHandlerReport,
    if_,
    process_handler,
    while_,
)

from aiida_lammps import typing as lammps_typing_module
from aiida_lammps.calculations.base import LammpsBaseCalculation
from aiida_lammps.parsers.utils import (
    last_write_data_name,
    restartfile_output_for,
    structure_output_for,
)
from aiida_lammps.typing import DEFAULT_FORCE_FIELD, TYPING_ARRAY
from aiida_lammps.validation.presets import resolve_system


class LammpsBaseWorkChain(BaseRestartWorkChain):
    """Base workchain for v2 LAMMPS calculations with walltime restart handling."""

    _process_class = LammpsBaseCalculation

    @classmethod
    def define(cls, spec):
        super().define(spec)
        # The calc's namespace-level validator (preset semantics incl. the
        # ``requires_typed`` structure check) is deliberately NOT exposed: the
        # workchain runs the typing step itself, so an untyped input structure
        # must be accepted here and is fixed before the calculation sees it.
        # The calculation re-runs the full validation on submission anyway.
        spec.expose_inputs(
            LammpsBaseCalculation,
            namespace="lammps",
            namespace_options={"validator": None},
        )
        spec.expose_outputs(LammpsBaseCalculation)
        spec.output(
            "typed_structure",
            valid_type=orm.StructureData,
            required=False,
            help="The structure typed by the automatic 'lammps.typing' step (present "
            "only when typing ran). Parent workchains can feed it back as "
            "'lammps.structure' on restart iterations — the restart reads the "
            "restart file, so the structure input is only validated — which "
            "lets the next run skip the typing step instead of re-typing.",
        )
        spec.output(
            "typed_potential",
            valid_type=orm.Data,
            required=False,
            help="The force-field potential produced by the automatic 'lammps.typing' "
            "step (present only when typing ran and the calculation has no "
            "'potential' input of its own); pass it back on restarts together "
            "with 'typed_structure'.",
        )
        spec.input(
            "typing_force_field",
            valid_type=orm.Str,
            required=False,
            help="Force field passed as `force_field` to the 'lammps.typing' "
            "calcfunction when the automatic typing step runs (the resolved "
            "'lammps.system' preset requires a typed structure and the input "
            "structure has no 'typing' array). Optional: when omitted, the "
            "resolved system preset's 'default_force_field' is used (e.g. "
            "'opls-aa' for the 'forcefield' preset), falling back to "
            f"{DEFAULT_FORCE_FIELD!r}",
        )
        spec.input(
            "typing_allow_untyped_dihedrals",
            valid_type=orm.Bool,
            required=False,
            default=orm.Bool(False),
            help="Passed as `allow_untyped_dihedrals` to the 'lammps.typing' "
            "calcfunction. False (default, strict typing): a proper dihedral the "
            "force field defines no torsion for aborts typing with a TypingError "
            "naming the quartets. True: such dihedrals are treated as zero (the "
            "OPLS convention — an untabulated dihedral has no torsional term), "
            "dropped from the typed topology, and reported on the typed "
            "structure's 'untyped_dihedrals' extra. Bonds and angles are always "
            "strict. Only affects backends that can report per-term gaps "
            "(foyer/OPLS-AA, SMIRNOFF); template-based FFs (charmm36, amber*) are "
            "all-or-nothing per residue and GAFF estimates missing terms.",
        )
        spec.outline(
            cls.setup,
            if_(cls.should_type_structure)(cls.run_typing),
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

    def _resolved_system_preset(self):
        """The preset resolved from the exposed ``lammps.system`` input, or None.

        A ``system`` dict that fails to resolve is left to the calculation's
        own input validation (which reports the precise preset error); the
        typing step is simply not triggered for it.
        """
        system = self.ctx.inputs.get("system")
        if system is None:
            return None
        try:
            return resolve_system(system.get_dict())
        except InputValidationError:
            return None

    def should_type_structure(self) -> bool:
        """Whether the automatic typing step must run before the calculation.

        True iff the resolved system preset declares ``requires_typed`` and the
        exposed ``lammps.structure`` carries no ``typing`` named array.
        """
        preset = self._resolved_system_preset()
        if preset is None or not preset.requires_typed:
            return False
        structure = self.ctx.inputs.get("structure")
        if structure is None:
            return False
        return TYPING_ARRAY not in structure.get_arraynames()

    def _typing_force_field(self) -> orm.Str:
        """The force field for the typing step: the explicit
        ``typing_force_field`` input when given, else the resolved system
        preset's ``default_force_field`` (when a preset is given), else the
        global default (``opls-aa``).
        """
        force_field = self.inputs.get("typing_force_field")
        if force_field is not None:
            return force_field
        preset = self._resolved_system_preset()
        if preset is not None and preset.default_force_field:
            return orm.Str(preset.default_force_field)
        return orm.Str(DEFAULT_FORCE_FIELD)

    def run_typing(self):
        """Run the ``lammps.typing`` calcfunction and feed the calc inputs.

        The typed ``structure`` output replaces ``lammps.structure``; the
        ``potential`` output (the force-field file) becomes ``lammps.potential``
        when the calculation has no potential input of its own.
        """
        structure = self.ctx.inputs.structure
        force_field = self._typing_force_field()
        self.report(
            "system preset requires a typed structure: running the "
            f"'lammps.typing' calcfunction with force field {force_field.value!r}"
        )
        kwargs: dict = {}
        preset = self._resolved_system_preset()
        if preset is not None and "water_model" in preset.allowed_fields:
            # water-aware presets (rigid/water): type water from the bundled
            # model, the force field only sees the non-water categories
            system = self.ctx.inputs["system"].get_dict()
            kwargs["water_model"] = orm.Str(
                system.get(
                    "water_model",
                    preset.field_defaults.get("water_model", "opls-tip3p"),
                )
            )
        allow_untyped = self.inputs.get("typing_allow_untyped_dihedrals")
        if allow_untyped is not None:
            kwargs["allow_untyped_dihedrals"] = orm.Bool(bool(allow_untyped.value))
        result = lammps_typing_module.lammps_typing(
            structure=structure, force_field=force_field, **kwargs
        )
        typed_structure = result["structure"]
        try:
            untyped = typed_structure.get_extra("untyped_dihedrals")
        except (NotExistentAttributeError, AttributeError, KeyError):
            untyped = None
        if untyped:
            self.report(
                f"lammps.typing left {len(untyped)} proper dihedral(s) untyped "
                f"(treated as zero, allow_untyped_dihedrals=True): "
                + "; ".join(str(u) for u in untyped)
            )
        self.ctx.inputs.structure = typed_structure
        # expose the typed structure so parent workchains can reuse it on
        # restart iterations instead of re-running the typing step
        self.out("typed_structure", typed_structure)
        potential = result.get("potential")
        if potential is not None and self.ctx.inputs.get("potential") is None:
            self.ctx.inputs.potential = potential
            self.out("typed_potential", potential)
            self.report(
                "passing the lammps.typing 'potential' output as lammps.potential"
            )
        self.ctx.typed_structure = typed_structure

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
