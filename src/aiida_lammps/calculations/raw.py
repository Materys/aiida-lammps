"""v2 ``lammps.raw`` calculation: verbatim input script, gated escape hatch.

Unlike ``lammps.base`` the script is *not* schema-validated -- that is its
purpose (exotic/new commands, full control). It is still guarded:

- every script line is checked against the command/style denylist
  (opt-out: ``allow_unsafe_commands``);
- every file in the ``files`` namespace is scanned with potcheck
  (``deny`` is absolute; MLIP files additionally require
  ``allow_unsafe_potentials``);
- filename-looking args in the script and all ``filenames`` values are
  sanitized against the CWE-78 popen injection;
- ``additional_cmdline_params`` are filtered for ``-mdi``/``-in``/``-pk``.

Outputs, exit codes and the parser are shared with ``lammps.base``; the parser
derives the command list from the retrieved ``input.in`` when the node has no
``parameters`` input.
"""

from __future__ import annotations

from aiida import orm
from aiida.common import datastructures
from aiida.common.exceptions import InputValidationError
from aiida.engine import CalcJob

from aiida_lammps import potcheck
from aiida_lammps.calculations.base import (
    INPUT_FILENAME,
    LOG_FILENAME,
    OUTPUT_FILENAME,
    define_calc_exit_codes,
    define_calc_outputs,
)
from aiida_lammps.data.potential import TempBytesWriter
from aiida_lammps.parsers.utils import script_to_commands
from aiida_lammps.validation.denylist import find_denylist_hit
from aiida_lammps.validation.renderer import output_filenames
from aiida_lammps.validation.sanitize import (
    FORBIDDEN_FILENAME_CHARS,
    filter_cmdline_params,
    sanitize_filename,
)


class LammpsRawCalculation(CalcJob):
    """v2 raw LAMMPS calculation: run a verbatim input script, denylist-gated."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input(
            "script",
            valid_type=orm.SinglefileData,
            help="Complete LAMMPS input script, written verbatim as input.in. "
            "Not schema-validated, but scanned against the denylist and "
            "filename-sanitized (see allow_unsafe_commands).",
        )
        spec.input_namespace(
            "files",
            valid_type=orm.SinglefileData,
            required=False,
            help="Optional extra files written to the working directory "
            "(e.g. structure.dat, potential files); each is potcheck-scanned.",
        )
        spec.input(
            "filenames",
            valid_type=orm.Dict,
            required=False,
            validator=cls._validate_filenames,
            help="Optional mapping of files-namespace keys to the filename they "
            "are written as in the working directory.",
        )
        spec.input(
            "settings",
            valid_type=orm.Dict,
            required=False,
            validator=cls._validate_settings,
            help="Additional settings: 'additional_cmdline_params' (filtered), "
            "'additional_retrieve_list'.",
        )
        spec.input(
            "allow_unsafe_commands",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(False),
            help="Permit denylisted LAMMPS commands in the raw script (default False)",
        )
        spec.input(
            "allow_unsafe_potentials",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(False),
            help="Permit MLIP model files among 'files', only together with a "
            "passing potcheck scan verdict (default False)",
        )
        spec.inputs["metadata"]["options"]["parser_name"].default = "lammps.base"
        spec.inputs.validator = cls._validate_inputs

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
        for key in ("schema_version", "dump_every", "preflight_run0"):
            if key in settings:
                return f"'{key}' is not a valid setting for lammps.raw (it belongs to lammps.base)"
        return None

    @classmethod
    def _validate_filenames(cls, value, ctx) -> str | None:
        if not value:
            return None
        mapping = value.get_dict()
        if not isinstance(mapping, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()
        ):
            return "'filenames' must map strings (files keys) to strings (target filenames)"
        for key, target in mapping.items():
            try:
                sanitize_filename(target, context="'filenames' value")
            except InputValidationError as exc:
                return f"Invalid 'filenames' entry for {key!r}: {exc}"
        return None

    @classmethod
    def _validate_inputs(cls, value, ctx) -> str | None:
        if "filenames" in value and "files" in value:
            files_keys = set(value["files"].keys())
            for key in value["filenames"].get_dict():
                if key not in files_keys:
                    return (
                        f"'filenames' key {key!r} has no matching entry "
                        "in the 'files' namespace"
                    )
        return None

    # ------------------------------------------------------------------ preparation

    def prepare_for_submission(self, folder):
        """Gate the script and files, then write the run directory verbatim."""
        settings = self.inputs.settings.get_dict() if "settings" in self.inputs else {}
        allow_unsafe_commands = bool(self.inputs.allow_unsafe_commands.value)
        allow_unsafe_potentials = bool(self.inputs.allow_unsafe_potentials.value)

        with self.inputs.script.open(mode="rb") as handle:
            data = handle.read()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InputValidationError(
                f"The raw script {self.inputs.script.filename!r} is not valid UTF-8 text"
            ) from exc
        commands = script_to_commands(text)

        # denylist scan of every script line (same opt-out as lammps.base)
        for entry in commands:
            hit = find_denylist_hit(entry["command"], entry["args"])
            if hit is not None and not allow_unsafe_commands:
                raise InputValidationError(
                    f"Denylisted command in raw script: {entry['command']} "
                    f"{' '.join(entry['args'])} ({hit.reason}) "
                    "-- set allow_unsafe_commands=True to override"
                )
            # CWE-78: sanitize filename-looking args of every line. Raw scripts
            # have no schema filename positions, so use a looser heuristic than
            # the validator: any arg containing a path/extension char AND a
            # forbidden shell metacharacter must pass sanitize_filename.
            for pos, arg in enumerate(entry["args"]):
                if ("/" in arg or "\\" in arg or "." in arg) and any(
                    c in FORBIDDEN_FILENAME_CHARS for c in arg
                ):
                    sanitize_filename(
                        arg, context=f"raw script '{entry['command']}' argument {pos}"
                    )

        # write the script verbatim
        with folder.open(INPUT_FILENAME, "wb") as handle:
            handle.write(data)

        # write extra files under sanitized target names; potcheck-scan each
        filenames = (
            self.inputs.filenames.get_dict() if "filenames" in self.inputs else {}
        )
        local_copy_list: list = []
        for key, node in self.inputs.get("files", {}).items():
            target = sanitize_filename(
                filenames.get(key, node.filename), context=f"files[{key!r}]"
            )
            with node.open(mode="rb") as handle:
                file_bytes = handle.read()
            with TempBytesWriter(file_bytes) as path:
                potcheck.scan_and_gate(
                    path, allow_unsafe_potentials=allow_unsafe_potentials
                )
            local_copy_list.append((node.uuid, node.filename, target))

        # command line: -in is always set by the plugin; user extras are filtered
        cmdline_params = ["-in", INPUT_FILENAME]
        cmdline_params += filter_cmdline_params(
            settings.get("additional_cmdline_params", [])
        )

        codeinfo = datastructures.CodeInfo()
        codeinfo.cmdline_params = cmdline_params
        codeinfo.code_uuid = self.inputs.code.uuid
        codeinfo.stdout_name = OUTPUT_FILENAME

        retrieve_list = [
            OUTPUT_FILENAME,
            LOG_FILENAME,
            INPUT_FILENAME,
            *output_filenames(commands),
        ]
        retrieve_list += settings.get("additional_retrieve_list", [])

        calcinfo = datastructures.CalcInfo()
        calcinfo.local_copy_list = local_copy_list
        calcinfo.retrieve_list = list(dict.fromkeys(retrieve_list))
        calcinfo.codes_info = [codeinfo]
        return calcinfo
