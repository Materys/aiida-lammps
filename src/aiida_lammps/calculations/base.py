"""v2 ``lammps.base`` calculation: schema-driven, single-run, command-list input.

The user provides an ordered command list (``parameters.commands``) validated
against a versioned bundled schema (``settings.schema_version`` takes
precedence over ``parameters.schema_version``). Dangerous commands are
denylisted (opt-out: ``allow_unsafe_commands``), MLIP potentials are gated
(opt-in: ``allow_unsafe_potentials`` + passing scan), and every filename arg
is sanitized against the CWE-78 popen injection. ``lammps.raw`` exists as a gated
escape hatch (see ``calculations/raw.py``).

An optional ``system`` Dict input selects a *system preset* (bundled declarative
presets plus the ``aiida_lammps.system_presets`` entry-point group, see
``validation/presets/``): the preset's fields are validated and its commands are
injected into the setup prefix before command-list validation. Omitting
``system`` keeps the behavior of a plain command-list run exactly.
"""

from __future__ import annotations

from typing import Any, ClassVar

from aiida import orm
from aiida.common import datastructures
from aiida.common.exceptions import InputValidationError, ValidationError
from aiida.engine import CalcJob

from aiida_lammps.data.potential import (
    LammpsPotentialData,
    check_species,
    rescan_and_gate,
)
from aiida_lammps.parsers.utils import atom_type_label_pairs, generate_lammps_structure
from aiida_lammps.validation.presets import (
    augment_commands,
    field_default_context,
    resolve_system,
    validate_preset_inputs,
)
from aiida_lammps.validation.renderer import (
    DEFAULT_DUMP_EVERY,
    DEFAULT_STRUCTURE_FILENAME,
    avoid_double_integration,
    dump_every_from_commands,
    ensure_bonds_dump,
    ensure_default_dump,
    ensure_molecule_groups,
    ensure_read_data,
    expand_potential_coeff_commands,
    move_coeffs_after_styles,
    move_labelmap_after_read,
    move_pair_modify_after_pair_style,
    output_filenames,
    render_input_in,
    rewrite_for_restart,
)
from aiida_lammps.validation.sanitize import filter_cmdline_params
from aiida_lammps.validation.validator import (
    load_schema,
    resolve_schema_version,
    validate_command_list,
)

# Fixed filenames (v1 metadata.options.*_filename inputs are dropped in v2).
INPUT_FILENAME = "input.in"
STRUCTURE_FILENAME = DEFAULT_STRUCTURE_FILENAME
POTENTIAL_FILENAME = "potential.dat"
POTENTIAL_CONTROL_FILENAME = "potential_control.dat"
OUTPUT_FILENAME = "lammps.out"
LOG_FILENAME = "log.lammps"
RESTART_FILENAME = "lammps.restart"
PARENT_RESTART_FILENAME = "input_lammps.restart"


def _system_context_fields(system: dict[str, Any]) -> dict[str, Any]:
    """Flatten scalar/list ``system`` fields into injection context keys ``system_<field>``."""
    context: dict[str, Any] = {}
    for key, value in system.items():
        if key == "preset":
            continue
        if isinstance(value, str | int | float | bool):
            context[f"system_{key}"] = value
        elif isinstance(value, list) and all(
            isinstance(v, str | int | float | bool) for v in value
        ):
            context[f"system_{key}"] = list(value)
    return context


def _base_context(potential: Any = None, structure: Any = None) -> dict[str, Any]:
    """The base injection-context keys, built once and shared by the namespace
    validator (:meth:`LammpsBaseCalculation._validate_inputs`) and
    :meth:`LammpsBaseCalculation._preset_context` (used by
    ``prepare_for_submission``).

    :param potential: the ``potential`` input node, or None when absent.
    :param structure: the ``structure`` input node, or None when absent; when
        given, the ``atom_type_labels`` key is added: ``[id, label]`` pairs for
        the kinds' ``lammps_type`` properties, with ids assigned by the same
        rule the structure writer uses (``type_order`` = the potential's
        species when a potential is given), so ``labelmap atom ...`` aligns
        with the rendered atom-type numbering.
    """
    context: dict[str, Any] = {
        "structure_filename": STRUCTURE_FILENAME,
        "potential_filename": POTENTIAL_FILENAME,
        "control_filename": POTENTIAL_CONTROL_FILENAME,
        "species": list(potential.species) if potential is not None else [],
    }
    if structure is not None:
        type_order = list(potential.species) if potential is not None else None
        context["atom_type_labels"] = atom_type_label_pairs(
            structure, type_order=type_order
        )
    return context


def _apply_context_hook(preset, system, context, structure, potential) -> None:
    """Extend the injection context with the preset's ``context_hook``.

    The hook signature is ``hook(preset, system, structure, potential) -> dict``;
    its keys are added with setdefault semantics, so explicit ``system`` fields
    (flattened to ``system_<field>`` keys by :func:`_system_context_fields`) and
    ``field_defaults`` always win over hook-provided values.
    """
    if preset.context_hook is None:
        return
    for key, value in preset.context_hook(preset, system, structure, potential).items():
        context.setdefault(key, value)


def _check_requires_ports(preset, inputs) -> None:
    """Enforce the preset's declarative ``requires_ports``: every listed input
    port must be present in ``inputs``.

    :raises InputValidationError: naming the first missing port.
    """
    for port in preset.requires_ports:
        if port not in inputs:
            raise InputValidationError(
                f"system preset {preset.name!r} requires the {port!r} input, but it was "
                "not given; pass it or choose a preset that does not need it"
            )


def define_calc_outputs(spec) -> None:
    """Output ports shared by all v2 LAMMPS calculations (base and raw)."""
    spec.output(
        "results",
        valid_type=orm.Dict,
        required=True,
        help="Data extracted from the LAMMPS output file",
    )
    spec.output(
        "time_dependent_computes",
        valid_type=orm.ArrayData,
        required=False,
        help="Time-dependent compute arrays parsed from lammps.out",
    )
    # dynamic namespaces: one entry per generated file of each kind -- the
    # key IS the name/id (dump id / sanitized filename), no duplicate singular
    # outputs (a node can carry only one CREATE link)
    spec.output_namespace(
        "trajectories",
        valid_type=orm.Data,
        dynamic=True,
        help="All dump outputs, keyed by dump id: binary .bin -> "
        "LammpsBinaryTrajectory, text -> LammpsTrajectory",
    )
    spec.output_namespace(
        "structures",
        valid_type=orm.StructureData,
        dynamic=True,
        help="All write_data outputs, keyed by (sanitized) data filename",
    )
    spec.output_namespace(
        "restartfiles",
        valid_type=orm.SinglefileData,
        dynamic=True,
        help="All write_restart/restart outputs, keyed by (sanitized) filename",
    )


def define_calc_exit_codes(spec) -> None:
    """Exit codes shared by all v2 LAMMPS calculations (v1 numbering kept)."""
    spec.exit_code(
        301,
        "ERROR_NO_RETRIEVED_FOLDER",
        message="the retrieved folder data node could not be accessed.",
        invalidates_cache=True,
    )
    spec.exit_code(
        302,
        "ERROR_STDOUT_FILE_MISSING",
        message="the stdout output file was not found",
    )
    spec.exit_code(
        303,
        "ERROR_STDERR_FILE_MISSING",
        message="the stderr output file was not found",
    )
    spec.exit_code(
        304,
        "ERROR_OUTPUT_FILE_MISSING",
        message="the output file is missing, it is possible that LAMMPS never ran",
    )
    spec.exit_code(
        305,
        "ERROR_LOG_FILE_MISSING",
        message="the file with the lammps log was not found",
        invalidates_cache=True,
    )
    spec.exit_code(
        308,
        "ERROR_RESTART_FILE_MISSING",
        message="the file with the restart information was not found",
    )
    spec.exit_code(
        309,
        "ERROR_PARSER_DETECTED_LAMMPS_RUN_ERROR",
        message="The parser detected the lammps error :{error}",
    )
    spec.exit_code(
        400,
        "ERROR_OUT_OF_WALLTIME",
        message="The calculation stopped prematurely because it ran out of walltime.",
    )
    spec.exit_code(
        401,
        "ERROR_ENERGY_NOT_CONVERGED",
        message="The energy tolerance was not reached at minimization.",
    )
    spec.exit_code(
        402,
        "ERROR_FORCE_NOT_CONVERGED",
        message="The force tolerance was not reached at minimization.",
    )
    spec.exit_code(
        1001,
        "ERROR_PARSING_OUTFILE",
        message="error parsing the output file has failed.",
    )


class LammpsBaseCalculation(CalcJob):
    """v2 base LAMMPS calculation driven by an ordered, validated command list."""

    _DEFAULT_VARIABLES: ClassVar[dict[str, str]] = {
        "input_filename": INPUT_FILENAME,
        "structure_filename": STRUCTURE_FILENAME,
        "potential_filename": POTENTIAL_FILENAME,
        "output_filename": OUTPUT_FILENAME,
        "logfile_filename": LOG_FILENAME,
        "restart_filename": RESTART_FILENAME,
        "parser_name": "lammps.base",
    }

    _default_symlink_usage = True

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input(
            "structure",
            valid_type=orm.StructureData,
            help="Structure used in the LAMMPS calculation",
        )
        spec.input(
            "potential",
            valid_type=LammpsPotentialData,
            required=False,
            help="Potential file used in the LAMMPS calculation. Optional: omit it "
            "when the command list uses a built-in pair style with inline "
            "`pair_coeff` parameters (potential.dat is then not written).",
        )
        spec.input(
            "potential_control",
            valid_type=orm.SinglefileData,
            required=False,
            help="Optional second potential-related file, e.g. the ReaxFF control "
            "file for the 'reactive' preset; written as potential_control.dat. "
            "Requires the 'potential' input (the ffield file).",
        )
        spec.input(
            "parameters",
            valid_type=orm.Dict,
            validator=cls._validate_parameters,
            help="Dict holding 'schema_version' (optional) and the ordered 'commands' list",
        )
        spec.input(
            "settings",
            valid_type=orm.Dict,
            required=False,
            validator=cls._validate_settings,
            help="Additional settings: 'schema_version' (takes precedence), "
            "'additional_cmdline_params', 'additional_retrieve_list', 'dump_every'",
        )
        spec.input(
            "system",
            valid_type=orm.Dict,
            required=False,
            validator=cls._validate_system,
            help="Optional system preset, e.g. {'preset': 'atomic'} plus per-preset "
            "fields. The preset is resolved against the preset registry (bundled "
            "presets plus the 'aiida_lammps.system_presets' entry-point group); "
            "unknown presets/fields are rejected and the preset's command "
            "injections are applied before command-list validation. Omitting it "
            "keeps the previous behavior exactly.",
        )
        spec.input(
            "allow_unsafe_commands",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(False),
            help="Permit denylisted LAMMPS commands for this run (default False)",
        )
        spec.input(
            "allow_unsafe_potentials",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(False),
            help="Permit MLIP model files / pair_style mliap for this run, "
            "only together with a passing scan verdict (default False)",
        )
        spec.input(
            "input_restartfile",
            valid_type=orm.SinglefileData,
            required=False,
            help="Input restartfile to continue from (auto-rewrites the command list)",
        )
        spec.input(
            "parent_folder",
            valid_type=orm.RemoteData,
            required=False,
            help="Working directory of a previous calculation to restart from",
        )
        spec.inputs.validator = cls._validate_inputs
        # default to the bundled v2 parser (v1 set this via metadata.options)
        spec.inputs["metadata"]["options"]["parser_name"].default = "lammps.base"

        define_calc_outputs(spec)
        define_calc_exit_codes(spec)

    # ------------------------------------------------------------------ validators

    @classmethod
    def _validate_settings(cls, value, ctx) -> str | None:
        if not value:
            return None
        settings = value.get_dict()
        for key in ("additional_cmdline_params", "additional_retrieve_list"):
            lst = settings.get(key, [])
            if not isinstance(lst, list) or any(not isinstance(e, str) for e in lst):
                return f"Invalid value for `{key}`, should be a list of strings but got: {lst}"
        if "schema_version" in settings and not isinstance(
            settings["schema_version"], str
        ):
            return f"Invalid 'schema_version', should be a string but got: {settings['schema_version']}"
        if "dump_every" in settings and not isinstance(settings["dump_every"], int):
            return f"Invalid 'dump_every', should be an int but got: {settings['dump_every']}"
        if "preflight_run0" in settings and not isinstance(
            settings["preflight_run0"], bool
        ):
            return f"Invalid 'preflight_run0', should be a bool but got: {settings['preflight_run0']}"
        return None

    @classmethod
    def _validate_parameters(cls, value, ctx) -> str | None:
        """Structural validation of the parameters Dict (full pipeline runs at
        namespace-validation and again in prepare_for_submission)."""
        parameters = value.get_dict()
        if "commands" not in parameters:
            return (
                "'parameters' must contain a 'commands' list of {command, args} objects"
            )
        if not isinstance(parameters["commands"], list):
            return "'commands' must be a list"
        if "schema_version" in parameters and not isinstance(
            parameters["schema_version"], str
        ):
            return f"Invalid 'schema_version', should be a string but got: {parameters['schema_version']}"
        return None

    @classmethod
    def _validate_system(cls, value, ctx) -> str | None:
        """Structural check of the optional ``system`` Dict (full preset resolution
        runs in the namespace validator and again in prepare_for_submission)."""
        if not value:
            return None
        system = value.get_dict()
        if not isinstance(system, dict) or "preset" not in system:
            return (
                "'system' must be a dict containing a 'preset' key, "
                "e.g. {'preset': 'atomic'}"
            )
        if not isinstance(system["preset"], str) or not system["preset"]:
            return (
                f"Invalid 'preset' in 'system', should be a non-empty string but "
                f"got: {system['preset']!r}"
            )
        return None

    @classmethod
    def _validate_inputs(cls, value, ctx) -> str | None:
        """Namespace-level validation: system preset + schema + denylist + sanitization + species."""
        if "parameters" not in value:
            return None
        parameters = value["parameters"].get_dict()
        settings = value["settings"].get_dict() if "settings" in value else {}
        allow_unsafe_commands = bool(
            value.get("allow_unsafe_commands", orm.Bool(False)).value
        )
        allow_unsafe_potentials = bool(
            value.get("allow_unsafe_potentials", orm.Bool(False)).value
        )
        # system preset: resolve + field validation + command injection BEFORE
        # command-list validation, so injected commands are schema-checked,
        # denylisted and sanitized like user commands
        system = value["system"].get_dict() if "system" in value else None
        potential = value.get("potential")
        context = _base_context(potential, value.get("structure"))
        if system is not None:
            context.update(_system_context_fields(system))
        try:
            preset = resolve_system(system) if system is not None else None
            if preset is not None:
                _check_requires_ports(preset, value)
                context.update(field_default_context(preset, system))
                _apply_context_hook(
                    preset, system, context, value.get("structure"), potential
                )
            commands = parameters.get("commands")
            if preset is not None:
                commands = augment_commands(commands, preset, context)
        except InputValidationError as exc:
            return str(exc)
        schema_version = resolve_schema_version(parameters, settings)
        schema = load_schema(schema_version)
        try:
            commands = validate_command_list(
                commands,
                schema,
                allow_unsafe_commands=allow_unsafe_commands,
                allow_unsafe_potentials=allow_unsafe_potentials,
            )
        except InputValidationError as exc:
            return str(exc)
        if "potential" in value and "structure" in value:
            try:
                check_species(value["potential"], value["structure"])
            except ValidationError as exc:
                return str(exc)
        if preset is not None:
            try:
                validate_preset_inputs(
                    preset,
                    system,
                    structure=value.get("structure"),
                    potential=value.get("potential"),
                    commands=commands,
                )
            except (InputValidationError, ValidationError) as exc:
                return str(exc)
        has_pair_style = any(e.get("command") == "pair_style" for e in commands)
        if "potential" not in value and not has_pair_style:
            return (
                "No potential specified: pass a 'potential' input (potential "
                "file, referenced e.g. via 'pair_coeff * * potential.dat') or add "
                "a 'pair_style' command (with 'pair_coeff') to parameters.commands"
            )
        return None

    # ------------------------------------------------------------------ preparation

    def _get_commands(self) -> tuple[str, list[dict[str, Any]]]:
        """Validate and normalize the command list; returns (schema_version, commands).

        The optional ``system`` preset is resolved and its command injections are
        applied BEFORE validation (same pipeline as the namespace validator), so
        injected commands are schema-checked, denylisted and sanitized too.
        """
        parameters = self.inputs.parameters.get_dict()
        settings = self.inputs.settings.get_dict() if "settings" in self.inputs else {}
        allow_unsafe_commands = bool(self.inputs.allow_unsafe_commands.value)
        allow_unsafe_potentials = bool(self.inputs.allow_unsafe_potentials.value)
        system = self.inputs.system.get_dict() if "system" in self.inputs else None
        preset = resolve_system(system) if system is not None else None
        commands = parameters.get("commands")
        if preset is not None:
            commands = augment_commands(commands, preset, self._preset_context(preset))
        schema_version = resolve_schema_version(parameters, settings)
        schema = load_schema(schema_version)
        commands = validate_command_list(
            commands,
            schema,
            allow_unsafe_commands=allow_unsafe_commands,
            allow_unsafe_potentials=allow_unsafe_potentials,
        )
        return schema_version, commands

    def _preset_context(self, preset=None) -> dict[str, Any]:
        """Runtime values for ``{placeholder}`` tokens in preset command injections."""
        potential = self.inputs.potential if "potential" in self.inputs else None
        structure = self.inputs.structure if "structure" in self.inputs else None
        context = _base_context(potential, structure)
        if "system" in self.inputs:
            system = self.inputs.system.get_dict()
            context.update(_system_context_fields(system))
            if preset is not None:
                context.update(field_default_context(preset, system))
                _apply_context_hook(preset, system, context, structure, potential)
        return context

    def _atom_style(self, commands: list[dict[str, Any]]) -> str:
        for entry in commands:
            if entry["command"] == "atom_style":
                return entry["args"][0] if entry["args"] else "atomic"
        return "atomic"

    def prepare_for_submission(self, folder):
        """Validate everything, re-scan the potential, and write the input files."""
        settings = self.inputs.settings.get_dict() if "settings" in self.inputs else {}
        _schema_version, commands = self._get_commands()

        # Calc-time re-scan of the potential (stored scan_verdict is never trusted).
        # Optional input: skip entirely when the run uses inline pair_coeff params.
        allow_unsafe_potentials = bool(self.inputs.allow_unsafe_potentials.value)
        has_pair_style = any(e.get("command") == "pair_style" for e in commands)
        if "potential" not in self.inputs and not has_pair_style:
            raise InputValidationError(
                "No potential specified: pass a 'potential' input (potential "
                "file, referenced e.g. via 'pair_coeff * * potential.dat') or add "
                "a 'pair_style' command (with 'pair_coeff') to the command list"
            )
        if "potential_control" in self.inputs and "potential" not in self.inputs:
            raise InputValidationError(
                "'potential_control' was given but no 'potential' input; the control "
                "file only makes sense together with a potential (ffield) file"
            )
        # preset semantic checks re-run at calc time (never trust validated-once state)
        system = self.inputs.system.get_dict() if "system" in self.inputs else None
        if system is not None:
            preset = resolve_system(system)
            _check_requires_ports(preset, self.inputs)
            validate_preset_inputs(
                preset,
                system,
                structure=self.inputs.structure,
                potential=self.inputs.potential if "potential" in self.inputs else None,
                commands=commands,
            )
        if "potential" in self.inputs:
            rescan_and_gate(
                self.inputs.potential, allow_unsafe_potentials=allow_unsafe_potentials
            )
            check_species(self.inputs.potential, self.inputs.structure)
            # a coeff-file potential is auto-referenced by expand_potential_coeff_commands
            # below (pair_coeff placeholder inserted and expanded inline), so only warn
            # when the potential carries no coeff sections and nothing references the file
            from aiida_lammps.typing import extract_coeff_sections

            has_coeff_sections = bool(
                extract_coeff_sections(
                    self.inputs.potential.read_bytes().decode("utf-8", errors="replace")
                )
            )
            if not has_coeff_sections and not any(
                POTENTIAL_FILENAME in e.get("args", []) for e in commands
            ):
                self.logger.warning(
                    "'potential' input given but no command references %r; "
                    "the file is written and scanned but unused by LAMMPS",
                    POTENTIAL_FILENAME,
                )
        else:
            # a command list referencing potential.dat without a potential input is an error
            for entry in commands:
                if POTENTIAL_FILENAME in entry.get("args", []):
                    raise InputValidationError(
                        f"Command '{entry['command']}' references {POTENTIAL_FILENAME!r} "
                        "but no 'potential' input was given; pass a LammpsPotentialData "
                        "or use inline pair_coeff parameters"
                    )

        # restart handling: auto-rewrite the command list
        local_copy_list: list = []
        remote_copy_list: list = []
        remote_symlink_list: list = []
        restart_filename: str | None = None
        if "input_restartfile" in self.inputs:
            restart_filename = RESTART_FILENAME
            local_copy_list.append(
                (
                    self.inputs.input_restartfile.uuid,
                    self.inputs.input_restartfile.filename,
                    RESTART_FILENAME,
                )
            )
        if "parent_folder" in self.inputs:
            symlink = settings.get("parent_folder_symlink", self._default_symlink_usage)
            prev = settings.get("previous_restartfile", RESTART_FILENAME)
            remote_path = f"{self.inputs.parent_folder.get_remote_path()}/{prev}"
            entry = (
                self.inputs.parent_folder.computer.uuid,
                remote_path,
                PARENT_RESTART_FILENAME,
            )
            (remote_symlink_list if symlink else remote_copy_list).append(entry)
            restart_filename = PARENT_RESTART_FILENAME
        if restart_filename is not None:
            commands = rewrite_for_restart(commands, restart_filename)

        # auto-insert read_data and the default binary dump
        commands = ensure_read_data(commands, STRUCTURE_FILENAME)
        # labelmap needs the simulation box, so it must come after the read
        commands = move_labelmap_after_read(commands)
        dump_every = settings.get("dump_every")
        if dump_every is None:
            # keep the bonds sidecar in step with the trajectory dump the
            # command list already carries (e.g. an interface-emitted
            # `dump ... <rate>`), instead of silently using the default rate
            dump_every = dump_every_from_commands(commands) or DEFAULT_DUMP_EVERY
        commands = ensure_default_dump(commands, dump_every=dump_every)
        # per-frame bond topology sidecar (parsed into the trajectory node)
        commands = ensure_bonds_dump(commands, dump_every=dump_every)
        # optional 1-atom pre-flight run (off by default)
        if settings.get("preflight_run0", False):
            commands.append({"command": "run", "args": ["0"]})

        # write structure file; for molecular-style atom styles, molecule IDs are
        # inferred from the 'bonds' array when the structure does not carry them
        atom_style = self._atom_style(commands)
        array_overrides: dict[str, Any] = {}
        if atom_style in ("molecular", "full"):
            if "molecule_ids" in set(self.inputs.structure.get_arraynames()):
                molecule_ids = self.inputs.structure.get_array("molecule_ids")
            else:
                from aiida_lammps.topology import infer_molecules

                molecule_ids = infer_molecules(self.inputs.structure).molecule_ids
                array_overrides["molecule_ids"] = molecule_ids
            # one 'group aiida_mol_<id> molecule <id>' per distinct molecule ID,
            # right after read_data (group ... molecule resolves against the
            # molecule IDs in the data file), so preset fields like the rigid/CG
            # 'constraints' can target whole molecules by name
            commands = ensure_molecule_groups(commands, molecule_ids)
        # a typing-emitted coeff file on the potential node is expanded into inline
        # coeff commands (lj/* and harmonic/charmm/cvff styles take numeric args,
        # not files); labels are remapped to the data file's type ids below
        if "potential" in self.inputs:
            commands = expand_potential_coeff_commands(
                commands,
                self.inputs.potential,
                self.inputs.structure,
                POTENTIAL_FILENAME,
            )
        # LAMMPS requires pair_modify after pair_style and every *_coeff after its
        # *_style; preset injections land in the setup prefix, a user pair_style may
        # sit later
        commands = move_pair_modify_after_pair_style(commands)
        commands = move_coeffs_after_styles(commands)
        # a rigid fix (rigid/water preset) must not share atoms with the MD fix
        commands = avoid_double_integration(commands)
        # atom-type ids follow the potential's species order when a potential is
        # given, so pair_coeff * * <file> <species> aligns with the numbering
        type_order = (
            list(self.inputs.potential.species) if "potential" in self.inputs else None
        )
        structure_content, _ = generate_lammps_structure(
            self.inputs.structure,
            atom_style,
            array_overrides=array_overrides,
            type_order=type_order,
        )
        with folder.open(STRUCTURE_FILENAME, "w") as handle:
            handle.write(structure_content)

        # write the potential file (only when a potential was given)
        if "potential" in self.inputs:
            with folder.open(POTENTIAL_FILENAME, "wb") as handle:
                handle.write(self.inputs.potential.read_bytes())
        if "potential_control" in self.inputs:
            with folder.open(POTENTIAL_CONTROL_FILENAME, "wb") as handle:
                handle.write(self.inputs.potential_control.read_bytes())

        # write the rendered input script
        with folder.open(INPUT_FILENAME, "w") as handle:
            handle.write(render_input_in(commands))

        # command line: -in is always set by the plugin; user extras are filtered
        cmdline_params = ["-in", INPUT_FILENAME]
        cmdline_params += filter_cmdline_params(
            settings.get("additional_cmdline_params", [])
        )

        codeinfo = datastructures.CodeInfo()
        codeinfo.cmdline_params = cmdline_params
        codeinfo.code_uuid = self.inputs.code.uuid
        codeinfo.stdout_name = OUTPUT_FILENAME

        retrieve_list = [OUTPUT_FILENAME, LOG_FILENAME, *output_filenames(commands)]
        retrieve_list += settings.get("additional_retrieve_list", [])

        calcinfo = datastructures.CalcInfo()
        calcinfo.local_copy_list = local_copy_list
        calcinfo.remote_copy_list = remote_copy_list
        calcinfo.remote_symlink_list = remote_symlink_list
        calcinfo.retrieve_list = list(dict.fromkeys(retrieve_list))
        calcinfo.codes_info = [codeinfo]
        return calcinfo
