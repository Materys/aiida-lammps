"""v2 base parser for ``lammps.base`` calculations.

Generic ``lammps.out`` parser plus producer-driven outputs:

- binary trajectory ALWAYS by default (the default dump template emits
  ``.bin``); a legacy zip trajectory only for an explicit non-``.bin`` dump
- multiple ``dump`` commands: the primary one is the LAST in the command list
  (preferring the last ``.bin`` dump); it becomes the ``trajectory`` output,
  the rest stay in ``retrieved``
- ``write_data`` in the list -> final ``StructureData`` parsed from the
  written data file, reusing the input kinds (incl. ``properties`` on the
  aiida-core fork)
- restart file -> ``restartfile`` output
- exit codes inherited from v1 (309 run error with partial results attached,
  400 walltime, 401/402 minimize non-convergence)
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

from aiida import orm
from aiida.common import exceptions
from aiida.parsers.parser import Parser
import numpy as np

from aiida_lammps.data.binary_trajectory import LammpsBinaryTrajectory
from aiida_lammps.data.trajectory import LammpsTrajectory
from aiida_lammps.parsers.parse_raw import parse_outputfile
from aiida_lammps.parsers.utils import (
    link_key,
    parse_lammps_data_file,
    script_to_commands,
)
from aiida_lammps.validation.renderer import find_dump_commands, primary_dump

OUTPUT_FILENAME = "lammps.out"
LOG_FILENAME = "log.lammps"
RESTART_FILENAME = "lammps.restart"
INPUT_FILENAME = "input.in"


class LammpsBaseParser(Parser):
    """Parser for v2 ``lammps.base`` calculations."""

    def parse(self, **kwargs):
        # pylint: disable=too-many-return-statements, too-many-branches, too-many-locals
        try:
            out_folder = self.retrieved
        except exceptions.NotExistent:
            return self.exit_codes.ERROR_NO_RETRIEVED_FOLDER

        list_of_files = out_folder.base.repository.list_object_names()
        if OUTPUT_FILENAME not in list_of_files:
            return self.exit_codes.ERROR_OUTPUT_FILE_MISSING

        parsed_data = parse_outputfile(
            file_contents=self.node.outputs.retrieved.base.repository.get_object_content(
                OUTPUT_FILENAME
            )
        )
        if parsed_data is None:
            return self.exit_codes.ERROR_PARSING_OUTFILE

        global_data = parsed_data["global"]
        arrays = parsed_data["time_dependent"]
        results: dict[str, Any] = {"compute_variables": global_data}

        _end_file_found = "total_wall_time" in global_data
        if _end_file_found:
            try:
                parsed_time = time.strptime(global_data["total_wall_time"], "%H:%M:%S")
            except ValueError:
                pass
            else:
                global_data["total_wall_time_seconds"] = (
                    parsed_time.tm_hour * 3600
                    + parsed_time.tm_min * 60
                    + parsed_time.tm_sec
                )

        for entry in global_data.get("warnings", []):
            self.logger.warning(f"LAMMPS emitted the warning {entry}")

        # time-dependent computes
        if arrays:
            time_dependent_computes = orm.ArrayData()
            for key, value in arrays.items():
                _data = [val if val is not None else np.nan for val in value]
                time_dependent_computes.set_array(key, np.array(_data))
            self.out("time_dependent_computes", time_dependent_computes)

        # trajectory from the dump commands in the input command list
        commands = self._input_commands()
        self._parse_trajectory(commands, list_of_files)

        # restart files: ALL write_restart/restart outputs -> restartfiles.<name>;
        # singular `restartfile` keeps the first one (backward compatible)
        restart_names = [
            e["args"][0]
            for e in commands
            if e["command"] in ("write_restart", "restart") and e["args"]
        ]
        singular_restart_done = False
        for name in restart_names:
            if name not in list_of_files:
                continue
            with self.node.outputs.retrieved.base.repository.open(
                name, mode="rb"
            ) as handle:
                self.out(
                    f"restartfiles.{link_key(name)}",
                    orm.SinglefileData(handle, filename=name),
                )
            if not singular_restart_done:
                with self.node.outputs.retrieved.base.repository.open(
                    name, mode="rb"
                ) as handle:
                    self.out("restartfile", orm.SinglefileData(handle, filename=name))
                results["compute_variables"]["restartfile_name"] = name
                singular_restart_done = True

        # write_data -> structures: ALL write_data outputs -> structures.<name>;
        # singular `structure` keeps the last one (backward compatible)
        write_data_names = [
            e["args"][0] for e in commands if e["command"] == "write_data" and e["args"]
        ]
        last_write_data = write_data_names[-1] if write_data_names else None
        for name in write_data_names:
            if name not in list_of_files:
                continue
            content = self.node.outputs.retrieved.base.repository.get_object_content(
                name
            )
            # raw calculations have no structure input: placeholder kinds are used
            ref_structure = (
                self.node.inputs.structure if "structure" in self.node.inputs else None
            )
            structure = parse_lammps_data_file(content, ref_structure)
            self.out(f"structures.{link_key(name)}", structure)
            if name == last_write_data:
                # separate node object: a node can carry only one CREATE link
                self.out("structure", parse_lammps_data_file(content, ref_structure))

        # expose results (always, even on mid-script failure -> partial results)
        self.out("results", orm.Dict(results))

        # stdout / stderr presence
        if self.node.get_option("scheduler_stdout") not in list_of_files:
            return self.exit_codes.ERROR_STDOUT_FILE_MISSING
        if self.node.get_option("scheduler_stderr") not in list_of_files:
            return self.exit_codes.ERROR_STDERR_FILE_MISSING

        # LAMMPS run error: hard error with the partial results already attached
        if global_data.get("errors"):
            for entry in global_data["errors"]:
                self.logger.error(f"LAMMPS emitted the error {entry}")
            return self.exit_codes.ERROR_PARSER_DETECTED_LAMMPS_RUN_ERROR.format(
                error=global_data["errors"][0].get("message", "unknown")
            )

        # walltime kill
        if not _end_file_found:
            return self.exit_codes.ERROR_OUT_OF_WALLTIME

        # minimize convergence
        minimize_cmds = [e for e in commands if e["command"] == "minimize"]
        if minimize_cmds:
            conv = self._check_convergence(minimize_cmds[-1], global_data)
            if conv is not None:
                return conv

        return None

    # ------------------------------------------------------------------ helpers

    def _input_commands(self) -> list[dict[str, Any]]:
        if "parameters" in self.node.inputs:
            return self.node.inputs.parameters.get_dict().get("commands", [])
        if "script" in self.node.inputs:
            # lammps.raw: derive the command list from the retrieved input.in
            # (the raw calc adds it to the retrieve list)
            try:
                content = (
                    self.node.outputs.retrieved.base.repository.get_object_content(
                        INPUT_FILENAME
                    )
                )
            except (exceptions.NotExistent, KeyError, OSError):
                return []
            if isinstance(content, bytes):
                content = content.decode("utf-8", errors="replace")
            return script_to_commands(content)
        return []

    def _trajectory_node(self, filename: str, field_names: list[str]):
        """Build a trajectory node from a retrieved dump file."""
        if filename.endswith(".bin"):
            with self.node.outputs.retrieved.base.repository.open(
                filename, mode="rb"
            ) as handle:
                return LammpsBinaryTrajectory(
                    handle, filename=filename, field_names=field_names
                )
        with self.node.outputs.retrieved.base.repository.open(filename) as handle:
            return LammpsTrajectory(handle, aliases={})

    def _parse_trajectory(
        self, commands: list[dict[str, Any]], list_of_files: list[str]
    ) -> None:
        """Attach ALL dump outputs to ``trajectories.<dump_id>``; the singular
        ``trajectory`` output keeps the primary one (last dump, preferring .bin)."""
        primary = primary_dump(commands)
        primary_filename = (
            primary["args"][4]
            if primary is not None and len(primary["args"]) >= 5
            else None
        )
        for dump in find_dump_commands(commands):
            if len(dump["args"]) < 5:
                continue
            dump_id, filename = dump["args"][0], dump["args"][4]
            if filename not in list_of_files:
                continue
            field_names = dump["args"][5:]
            # NB: a node can only carry one CREATE link, so the primary dump is
            # parsed twice: once for the namespace entry, once for `trajectory`
            self.out(
                f"trajectories.{link_key(dump_id)}",
                self._trajectory_node(filename, field_names),
            )
            if filename == primary_filename:
                trajectory = self._trajectory_node(filename, field_names)
                self.out("trajectory", trajectory)
                # legacy convenience: last-step structure for text trajectories
                if isinstance(trajectory, LammpsTrajectory):
                    with contextlib.suppress(Exception):
                        self.out("structure", trajectory.get_step_structure(-1))

    def _check_convergence(
        self, minimize_cmd: dict[str, Any], global_data: dict[str, Any]
    ):
        """Return an exit code if minimization did not converge, else None."""
        args = minimize_cmd["args"]
        _input_etol = float(args[0]) if len(args) > 0 else None
        _input_ftol = float(args[1]) if len(args) > 1 else None
        minimization = global_data.get("minimization", {})
        _etol = minimization.get("energy_relative_difference")
        _ftol = minimization.get("force_two_norm")
        _stop = (minimization.get("stop_criterion") or "").lower()
        if (
            _stop == "force tolerance"
            and _ftol is not None
            and _input_ftol is not None
            and _ftol > _input_ftol
        ):
            return self.exit_codes.ERROR_FORCE_NOT_CONVERGED
        if (
            _stop == "energy tolerance"
            and _etol is not None
            and _input_etol is not None
            and _etol > _input_etol
        ):
            return self.exit_codes.ERROR_ENERGY_NOT_CONVERGED
        return None
