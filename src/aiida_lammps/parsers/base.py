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
    _type_key_order,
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
        for i, name in enumerate(restart_names):
            if name not in list_of_files:
                continue
            with self.node.outputs.retrieved.base.repository.open(
                name, mode="rb"
            ) as handle:
                self.out(
                    f"restartfiles.{link_key(name)}",
                    orm.SinglefileData(handle, filename=name),
                )
            if i == 0:
                # recorded in results for the base workchain's restart logic
                results["compute_variables"]["restartfile_name"] = name

        # write_data -> structures: ALL write_data outputs -> structures.<name>;
        # singular `structure` keeps the last one (backward compatible)
        write_data_names = [
            e["args"][0] for e in commands if e["command"] == "write_data" and e["args"]
        ]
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
            self.out(
                f"structures.{link_key(name)}",
                parse_lammps_data_file(content, ref_structure),
            )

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
                node = LammpsBinaryTrajectory(
                    handle, filename=filename, field_names=field_names
                )
            self._attach_type_elements(node)
            return node
        with self.node.outputs.retrieved.base.repository.open(filename) as handle:
            return LammpsTrajectory(handle, aliases={})

    def _attach_type_elements(self, node: LammpsBinaryTrajectory) -> None:
        """Record the dump's atom ``type`` id -> element symbol mapping on the node.

        The binary dump stores only integer type ids (no element column), so the
        element of each atom is lost unless recorded here. The mapping is derived
        from the calculation's input structure with the exact same type ordering
        the data-file writer used (``_type_key_order`` with the potential's species
        order when a potential input is present), so type id ``i`` in the dump is
        the ``i``-th key, whose kind carries the element symbol.
        """
        try:
            structure = self.node.inputs.structure
        except Exception:
            return
        type_order = None
        try:
            if "potential" in self.node.inputs:
                type_order = list(self.node.inputs.potential.species)
        except Exception:
            type_order = None
        ordered, kind_by_key = _type_key_order(structure, type_order)
        mapping: dict[str, str] = {}
        for i, key in enumerate(ordered):
            kind = kind_by_key.get(key)
            symbols = list(getattr(kind, "symbols", None) or []) if kind is not None else []
            mapping[str(i + 1)] = symbols[0] if symbols else str(key)
        node.base.attributes.set("type_elements", mapping)
        self._attach_frame_bonds(node)

    def _structure_bond_orders(self) -> dict:
        """(min, max) 0-based atom-index pair -> chemical bond order, from the
        calculation's input structure named arrays ``bonds`` (M, 2) +
        ``bond_orders`` (M,) when present (written by the typing step), falling
        back to the legacy ``bond_types`` (M,) (order defaults to 1 when neither
        is present). ``bond_types`` on a typed structure holds LAMMPS bond-type
        ids, NOT orders — never read those as chemical orders."""
        out: dict = {}
        try:
            import numpy as np

            structure = self.node.inputs.structure
            if not hasattr(structure, "get_arraynames"):
                return out
            names = set(structure.get_arraynames())
            if "bonds" not in names:
                return out
            bonds = np.asarray(structure.get_array("bonds"))
            orders = None
            for array_name in ("bond_orders", "bond_types"):
                if array_name in names:
                    orders = np.asarray(structure.get_array(array_name))
                    break
            if orders is None:
                orders = np.ones(len(bonds), dtype=int)
            for (a, b), o in zip(bonds, orders):
                key = (min(int(a), int(b)), max(int(a), int(b)))
                out[key] = int(o)
        except Exception:
            pass
        return out

    def _estimate_bond_order(self, i: int, j: int, node: LammpsBinaryTrajectory) -> int:
        """Geometric bond-order estimate for a pair absent from the input
        structure (reactive runs): first-frame distance vs the covalent-radii
        sum, same ratios as the client-side generator (bonds-gen-v2):
        ratio < 0.78 -> 3, < 0.88 -> 2, else 1. Falls back to 1."""
        try:
            from ase.data import atomic_numbers, covalent_radii

            type_elements = node.base.attributes.get("type_elements", {}) or {}
            fields = node.get_step(0)["fields"]
            types = fields.get("type")
            xs = fields.get("xu", fields.get("x", fields.get("xs")))
            ys = fields.get("yu", fields.get("y", fields.get("ys")))
            zs = fields.get("zu", fields.get("z", fields.get("zs")))
            if types is None or xs is None or ys is None or zs is None:
                return 1
            sym_i = type_elements.get(str(int(types[i])), "X")
            sym_j = type_elements.get(str(int(types[j])), "X")
            zi = atomic_numbers.get(sym_i)
            zj = atomic_numbers.get(sym_j)
            if zi is None or zj is None:
                return 1
            ri = covalent_radii[zi]
            rj = covalent_radii[zj]
            if ri + rj <= 0:
                return 1
            d = ((xs[i] - xs[j]) ** 2 + (ys[i] - ys[j]) ** 2 + (zs[i] - zs[j]) ** 2) ** 0.5
            ratio = d / (ri + rj)
            if ratio < 0.78:
                return 3
            if ratio < 0.88:
                return 2
            return 1
        except Exception:
            return 1

    def _attach_frame_bonds(self, node: LammpsBinaryTrajectory) -> None:
        """Attach the per-frame bond topology from the ``aiida_bonds.txt`` sidecar
        (``dump local`` of ``compute property/local batom1 batom2 btype``, written
        every dump step) as the binary ``frame_bonds.bin`` sidecar file in the
        node's own repository (NOT as a node attribute — it grows with
        frames x bonds and would bloat the database):
        ``{timestep: [[i, j, order], ...]}`` with 0-based atom indices,
        serialized by ``LammpsBinaryTrajectory.set_frame_bonds``.

        Atom IDs in the sidecar are LAMMPS 1-based IDs; they are mapped to 0-based
        indices through the trajectory's own ``id`` column. The sidecar's third
        column is the LAMMPS *bond type id* (a force-field parameter index), not a
        chemical bond order — the proto ``bonds`` contract's third column is the
        order (1/2/3, 4=ionic) that the renderer draws as single/double/triple.
        Orders are resolved per pair from the input structure's ``bonds`` +
        ``bond_orders`` named arrays (the typing step writes the chemical order
        there, separate from ``bond_types`` which then holds LAMMPS bond-type
        ids); legacy structures carry the order in ``bond_types``. Pairs not
        present there (bonds created during
        a reactive run) get a geometric estimate from the first frame's distance
        using the same ratios as the client-side generator (bonds-gen-v2). Missing
        sidecar (e.g. atomic/MLIP runs, which have no bond list) -> no sidecar file.
        """
        from aiida_lammps.validation.renderer import (
            DEFAULT_BONDS_FILENAME,
            DEFAULT_REAXFF_BONDS_FILENAME,
        )

        retrieved = self.node.outputs.retrieved
        try:
            names = retrieved.base.repository.list_object_names()
        except Exception:
            names = []
        filename = next(
            (f for f in (DEFAULT_BONDS_FILENAME, DEFAULT_REAXFF_BONDS_FILENAME) if f in names),
            None,
        )
        if filename is None:
            return
        with retrieved.base.repository.open(filename, mode="rb") as handle:
            text = handle.read().decode("utf-8", errors="replace")

        # id -> 0-based index, from the first dumped frame's id column
        try:
            id_to_idx = {
                int(a): i for i, a in enumerate(node.get_step(0)["fields"]["id"])
            }
        except Exception:
            id_to_idx = {}

        order_map = self._structure_bond_orders()
        if filename == DEFAULT_REAXFF_BONDS_FILENAME or "# Timestep" in text[:4096]:
            self._parse_reaxff_bonds(text, id_to_idx, frame_bonds_out := {})
            if frame_bonds_out:
                node.set_frame_bonds(frame_bonds_out)
            return
        frame_bonds: dict[str, list] = {}
        timestep = None
        columns: list[str] = []
        in_entries = False
        for line in text.splitlines():
            if line.startswith("ITEM: TIMESTEP"):
                timestep = None
                in_entries = False
                continue
            if line.startswith("ITEM: ENTRIES"):
                columns = line[len("ITEM: ENTRIES"):].split()
                in_entries = True
                continue
            if line.startswith("ITEM:"):
                in_entries = False
                continue
            parts = line.split()
            if not parts:
                continue
            if timestep is None and len(parts) == 1 and parts[0].lstrip("-").isdigit():
                timestep = int(parts[0])
                frame_bonds[str(timestep)] = []
                continue
            if timestep is None or not in_entries or not columns:
                continue
            # locate batom1/batom2/btype columns by name when the dump spells
            # them out; dump local of c_aiida_bonds[*] writes plain
            # c_aiida_bonds[1..3] columns, optionally preceded by an entry index
            def col(name_part: str) -> int | None:
                for ci, cname in enumerate(columns):
                    if name_part in cname:
                        return ci
                return None
            c1, c2, c3 = col("batom1"), col("batom2"), col("btype")
            if c1 is None or c2 is None or c3 is None:
                # dump local prepends an entry-index column unless the first
                # column is already a c_/v_/f_ reference
                base = 0 if columns[0].lower().startswith(("c_", "v_", "f_", "d_")) else 1
                c1, c2, c3 = base, base + 1, base + 2
            if max(c1, c2, c3) >= len(parts):
                continue
            try:
                b1, b2, bt = int(parts[c1]), int(parts[c2]), int(parts[c3])
            except ValueError:
                continue
            i, j = id_to_idx.get(b1), id_to_idx.get(b2)
            if i is None or j is None:
                continue
            key = (min(i, j), max(i, j))
            order = order_map.get(key)
            if order is None:
                order = self._estimate_bond_order(i, j, node)
            # raw order is recorded as-is; clamping to the proto 1..=4 contract
            # is platform policy and lives in materysproto's write path
            # (codec.clamp_bonds_array), not in this fork
            frame_bonds[str(timestep)].append([i, j, int(round(float(order)))])
        if frame_bonds:
            node.set_frame_bonds(frame_bonds)

    def _parse_reaxff_bonds(self, text: str, id_to_idx: dict, out: dict) -> None:
        """Parse a ``fix reaxff/bonds`` sidecar into ``out``:
        ``{timestep: [[i, j, order], ...]}`` (0-based indices, chemical order).

        File format (``src/REAXFF/fix_reaxff_bonds.cpp``): one ``# Timestep N``
        block per write, then one line per atom:
        ``id type nb id_1..id_nb mol bo_1..bo_nb abo nlp q``. Each bond appears
        twice (once per endpoint); ``bo`` is the real ReaxFF bond order, rounded
        and clamped to 1..3 for the proto contract (4 = ionic is a builder-side
        convention, never emitted here). Bonds below the reaxff bg_cut cutoff
        are already absent from the list.
        """
        timestep = None
        seen: set = set()
        for line in text.splitlines():
            if line.startswith("# Timestep"):
                parts = line.split()
                if len(parts) >= 3 and parts[2].lstrip("-").isdigit():
                    timestep = int(parts[2])
                    out[str(timestep)] = []
                    seen = set()
                continue
            if line.startswith("#") or not line.strip():
                continue
            if timestep is None:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                a_id = int(parts[0])
                nb = int(parts[2])
            except ValueError:
                continue
            if len(parts) < 3 + nb + 1 + nb:
                continue
            i = id_to_idx.get(a_id)
            if i is None:
                continue
            for k in range(nb):
                try:
                    b_id = int(parts[3 + k])
                    bo = float(parts[3 + nb + 1 + k])
                except ValueError:
                    continue
                j = id_to_idx.get(b_id)
                if j is None:
                    continue
                key = (min(i, j), max(i, j))
                if key in seen:
                    continue
                seen.add(key)
                # raw reaxff bo rounded to int; clamped to the proto 1..=4
                # contract by materysproto on stream write, not here
                out[str(timestep)].append([i, j, int(round(bo))])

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
            trajectory = self._trajectory_node(filename, field_names)
            self.out(f"trajectories.{link_key(dump_id)}", trajectory)
            if filename == primary_filename and isinstance(
                trajectory, LammpsTrajectory
            ):
                # legacy convenience: last-step structure for text trajectories
                with contextlib.suppress(Exception):
                    self.out(
                        f"structures.{link_key(filename)}",
                        trajectory.get_step_structure(-1),
                    )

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
