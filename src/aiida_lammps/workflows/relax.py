"""v2 ``lammps.relax`` workchain: standalone relaxation template on ``lammps.base``.

``lammps.base`` stays the low-level building block (ordered command list).
This workchain is the high-level relax block, ported from v1 including the
**meta-convergence** (variable-cell) loop:

- the user passes the setup part of the script via ``lammps.parameters.commands``
  (units, atom_style, pair_style, pair_coeff, dump, displace_atoms, ...);
- the ``relax.*`` knobs are translated into appended commands:
  ``min_style <algo>``, ``minimize <etol> <ftol> <maxiter> <maxeval>``,
  ``write_restart lammps.restart``, ``write_data aiida_final.dat``, and — for
  variable-cell relax — ``fix aiida_box all box/relax <pressure keywords...>``
  (plus ``fix aiida_setforce all setforce 0 0 0`` when ``relax.positions`` is
  False);
- each meta iteration submits a ``LammpsBaseWorkChain`` (which handles walltime /
  non-convergence restarts internally); after each iteration the cell volume
  of the relaxed structure is compared to the previous one and the loop stops
  when the relative difference is below ``relax.volume_convergence`` (or
  after ``relax.max_meta_convergence_iterations``).

Both ``allow_unsafe_*`` inputs are exposed unchanged via ``lammps.*``.
"""

from __future__ import annotations

from aiida import orm
from aiida.common import AttributeDict
from aiida.engine import ToContext, WorkChain, append_, while_
import numpy as np

from aiida_lammps.calculations.base import RESTART_FILENAME
from aiida_lammps.parsers.utils import (
    last_write_data_name,
    structure_output_for,
)
from aiida_lammps.validation.validator import default_schema_version, load_schema
from aiida_lammps.workflows.base import LammpsBaseWorkChain

FINAL_DATA_FILENAME = "aiida_final.dat"


def _typing_still_valid(structure, typed) -> bool:
    """Whether the ``typing`` array of ``typed`` is still valid for ``structure``.

    Typing depends on the per-atom elements and the connectivity, so carrying it
    over is only allowed when all of these are unchanged: same site count, same
    per-site symbols in order, same ``bonds`` array (presence and content).
    Anything else — atoms added/removed, or bonds broken/formed by a reactive run —
    must re-type, which stays the default.
    """
    if structure is None or typed is None or not hasattr(structure, "get_arraynames"):
        return False
    if "typing" not in typed.get_arraynames():
        return False
    if len(structure.sites) != len(typed.sites):
        return False
    names = set(structure.get_arraynames())
    typed_names = set(typed.get_arraynames())
    if ("bonds" in names) != ("bonds" in typed_names):
        return False
    if "bonds" in names and not np.array_equal(
        np.asarray(structure.get_array("bonds")), np.asarray(typed.get_array("bonds"))
    ):
        return False

    def symbols(s):
        return [tuple(s.get_kind(site.kind_name).symbols) for site in s.sites]

    return symbols(structure) == symbols(typed)


def _render_box_relax(
    volume: bool, shape: bool, target_pressure: dict, max_volume_change, nreset
) -> dict:
    """Render the ``fix aiida_box all box/relax ...`` command from the knobs."""
    args = ["aiida_box", "all", "box/relax"]
    if volume and not shape:
        # volume only: iso <p> with p = last target pressure value
        args += ["iso", str(list(target_pressure.values())[-1])]
    elif volume and shape:
        for key, value in target_pressure.items():
            args += [str(key), str(value)]
    if max_volume_change is not None:
        args += ["vmax", str(max_volume_change)]
    if nreset is not None:
        args += ["nreset", str(nreset)]
    return {"command": "fix", "args": args}


class LammpsRelaxWorkChain(WorkChain):
    """Relaxation with optional variable-cell meta-convergence, on ``lammps.base``."""

    _base_workchain_class = LammpsBaseWorkChain

    @classmethod
    def define(cls, spec):
        super().define(spec)
        # LammpsBaseWorkChain ports are already namespaced "lammps.*" — expose as-is
        spec.expose_inputs(LammpsBaseWorkChain)
        spec.expose_outputs(LammpsBaseWorkChain)
        # high-level relax knobs
        spec.input(
            "relax.etol",
            valid_type=orm.Float,
            default=lambda: orm.Float(1.0e-6),
            help="Energy tolerance for the appended `minimize` command",
        )
        spec.input(
            "relax.ftol",
            valid_type=orm.Float,
            default=lambda: orm.Float(1.0e-6),
            help="Force tolerance for the appended `minimize` command",
        )
        spec.input(
            "relax.maxiter",
            valid_type=orm.Int,
            default=lambda: orm.Int(1000),
            help="Maximum number of minimization iterations per meta iteration",
        )
        spec.input(
            "relax.maxeval",
            valid_type=orm.Int,
            default=lambda: orm.Int(10000),
            help="Maximum number of force/energy evaluations per meta iteration",
        )
        spec.input(
            "relax.algo",
            valid_type=orm.Str,
            default=lambda: orm.Str("cg"),
            validator=cls._validate_algo,
            help="Minimizer style for the appended `min_style` command (e.g. cg, sd, fire)",
        )
        spec.input(
            "relax.positions",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(True),
            help="If False, append `fix aiida_setforce all setforce 0.0 0.0 0.0` (freeze atoms)",
        )
        spec.input(
            "relax.volume",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(False),
            help="Allow the cell volume to change (variable-cell relax via `fix box/relax`)",
        )
        spec.input(
            "relax.shape",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(False),
            help="Also relax the cell shape (requires relax.volume)",
        )
        spec.input(
            "relax.target_pressure",
            valid_type=orm.Dict,
            default=lambda: orm.Dict({"iso": 0.0}),
            help="Target pressure keywords for `fix box/relax`, e.g. {'iso': 0.0} or "
            "{'x': 0.0, 'y': 0.0, 'z': 0.0, 'xy': 0.0, 'xz': 0.0, 'yz': 0.0}",
        )
        spec.input(
            "relax.max_volume_change",
            valid_type=orm.Float,
            required=False,
            help="Maximum allowed relative volume change per iteration (`vmax`)",
        )
        spec.input(
            "relax.nreset",
            valid_type=orm.Int,
            required=False,
            help="Reset the reference cell every this many minimizer iterations (`nreset`)",
        )
        spec.input(
            "relax.meta_convergence",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(True),
            help="If True (and relax.volume), loop meta iterations until the relative "
            "cell-volume change is below relax.volume_convergence",
        )
        spec.input(
            "relax.max_meta_convergence_iterations",
            valid_type=orm.Int,
            default=lambda: orm.Int(5),
            help="Maximum number of variable-cell meta-convergence iterations",
        )
        spec.input(
            "relax.volume_convergence",
            valid_type=orm.Float,
            default=lambda: orm.Float(0.01),
            help="Relative volume-difference threshold between consecutive meta iterations",
        )
        spec.inputs.validator = cls._validate_inputs
        spec.outline(
            cls.setup,
            while_(cls.should_run_relax)(
                cls.run_relax,
                cls.inspect_relax,
            ),
            cls.results,
        )
        spec.exit_code(
            300,
            "ERROR_UNRECOVERABLE_FAILURE",
            message="The calculation failed with an unidentified unrecoverable error.",
        )
        spec.exit_code(
            410,
            "ERROR_RELAX_NOT_CONVERGED",
            message="The relaxation did not converge within the meta-convergence iterations.",
        )
        spec.exit_code(
            411,
            "ERROR_SUB_PROCESS_FAILED",
            message="An underlying base workchain failed, was excepted or killed.",
        )

    # ------------------------------------------------------------------ validation

    @classmethod
    def _validate_algo(cls, value, ctx=None):
        if value is None:
            return None
        schema = load_schema(default_schema_version())
        styles = schema["style_families"].get("minimize_style", {}).get("styles", {})
        if value.value not in styles:
            return f"relax.algo {value.value!r} is not a known min_style for {schema['schema_version']}"
        return None

    @classmethod
    def _validate_inputs(cls, value, ctx=None):
        relax = value.get("relax", {})
        if (
            relax.get("volume", orm.Bool(False)).value
            and "target_pressure" not in relax
        ):
            return "relax.target_pressure is required when relax.volume is True"
        if (
            relax.get("shape", orm.Bool(False)).value
            and not relax.get("volume", orm.Bool(False)).value
        ):
            return "relax.shape requires relax.volume (one cannot vary only the shape without the volume)"
        return None

    # ------------------------------------------------------------------ outline steps

    def setup(self):
        """Translate the relax.* knobs into the command list appended to the base commands."""
        parameters = dict(self.inputs.lammps.parameters.get_dict())
        commands = [c for c in parameters.get("commands", []) if isinstance(c, dict)]
        relax = self.inputs.relax

        # drop user-supplied minimize / box/relax / setforce — the knobs own them
        commands = [
            c
            for c in commands
            if not (
                c["command"] == "minimize"
                or (
                    c["command"] == "fix"
                    and len(c["args"]) >= 3
                    and c["args"][2] in ("box/relax", "setforce")
                )
            )
        ]

        if not any(c["command"] == "min_style" for c in commands):
            commands.append({"command": "min_style", "args": [relax.algo.value]})

        if relax.volume.value:
            commands.append(
                _render_box_relax(
                    relax.volume.value,
                    relax.shape.value,
                    relax.target_pressure.get_dict(),
                    relax.get("max_volume_change").value
                    if "max_volume_change" in relax
                    else None,
                    relax.get("nreset").value if "nreset" in relax else None,
                )
            )
        if not relax.positions.value:
            commands.append(
                {
                    "command": "fix",
                    "args": ["aiida_setforce", "all", "setforce", "0.0", "0.0", "0.0"],
                }
            )

        commands.append(
            {
                "command": "minimize",
                "args": [
                    str(relax.etol.value),
                    str(relax.ftol.value),
                    str(relax.maxiter.value),
                    str(relax.maxeval.value),
                ],
            }
        )
        commands.append({"command": "write_restart", "args": [RESTART_FILENAME]})
        if not any(c["command"] == "write_data" for c in commands):
            commands.append({"command": "write_data", "args": [FINAL_DATA_FILENAME]})

        parameters["commands"] = commands
        self.ctx.commands = commands
        self.ctx.parameters = parameters
        self.ctx.current_structure = self.inputs.lammps.structure
        self.ctx.current_cell_volume = None
        self.ctx.iteration = 0
        self.ctx.is_converged = False
        self.ctx.meta_convergence = relax.meta_convergence.value
        if self.ctx.meta_convergence and not relax.volume.value:
            self.report(
                "The volume of the cell cannot change. Turning the meta convergence off"
            )
            self.ctx.meta_convergence = False

    def should_run_relax(self):
        """Run while not converged and within the meta-iteration budget."""
        return (
            not self.ctx.is_converged
            and self.ctx.iteration
            < self.inputs.relax.max_meta_convergence_iterations.value
        )

    def _carry_typed_structure(self, structure):
        """Return ``structure`` carrying a ``typing`` array when a previous meta
        iteration produced one that is still valid for it.

        Attaching the previous typing lets the next ``LammpsBaseWorkChain`` skip
        the ``lammps.typing`` step instead of re-typing on every meta iteration.
        The carry-over only happens when the structure provably did not change
        shape or topology (see :func:`_typing_still_valid`); otherwise the
        structure is returned unchanged and the next run re-types — the default,
        always-correct behavior.
        """
        if not hasattr(structure, "get_arraynames"):
            return structure
        if "typing" in structure.get_arraynames():
            return structure
        typed = self.ctx.get("typed_structure")
        if not _typing_still_valid(structure, typed):
            return structure
        carried = structure.clone()
        carried.set_array("typing", np.array(typed.get_array("typing")))
        return carried

    def run_relax(self):
        """Submit one ``LammpsBaseWorkChain`` for the current structure."""
        self.ctx.iteration += 1
        inputs = AttributeDict(self.exposed_inputs(LammpsBaseWorkChain))
        inputs.lammps.structure = self._carry_typed_structure(
            self.ctx.current_structure
        )
        typed_potential = self.ctx.get("typed_potential")
        if inputs.lammps.get("potential") is None and typed_potential is not None:
            # reuse the force-field file the first meta iteration's typing step
            # produced, so later iterations skip typing and still validate
            inputs.lammps.potential = typed_potential
        parameters = dict(self.ctx.parameters)
        parameters["commands"] = self.ctx.commands
        inputs.lammps.parameters = orm.Dict(parameters)
        inputs.lammps.metadata.call_link_label = f"iteration_{self.ctx.iteration:02d}"
        workchain = self.submit(self._base_workchain_class, **inputs)
        self.report(
            f"Launching {self._base_workchain_class.__name__}<{workchain.pk}> (meta iteration {self.ctx.iteration})"
        )
        return ToContext(workchains=append_(workchain))

    def inspect_relax(self):
        """Compare the cell volume of the relaxed structure against the previous iteration."""
        workchain = self.ctx.workchains[-1]
        if workchain.is_excepted or workchain.is_killed:
            self.report(
                f"The underlying workchain<{workchain.pk}> was excepted or killed"
            )
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED  # pylint: disable=no-member
        if workchain.is_failed:
            self.report(
                f"The underlying workchain<{workchain.pk}> failed with exit status {workchain.exit_status}"
            )
        # remember the typing outputs of this meta iteration so the next one can
        # skip the lammps.typing step (see run_relax)
        if "typed_structure" in workchain.outputs:
            self.ctx.typed_structure = workchain.outputs.typed_structure
        if "typed_potential" in workchain.outputs:
            self.ctx.typed_potential = workchain.outputs.typed_potential
        write_data_name = last_write_data_name(self.ctx.commands)
        structure = (
            structure_output_for(write_data_name, workchain.outputs)
            if write_data_name
            else None
        )
        if structure is None:
            self.report(
                f"The underlying workchain<{workchain.pk}> did not produce a structure output"
            )
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED  # pylint: disable=no-member

        prev_cell_volume = self.ctx.current_cell_volume
        curr_cell_volume = structure.get_cell_volume()
        self.ctx.current_structure = structure
        self.report(
            f"After meta iteration {self.ctx.iteration} the cell volume is {curr_cell_volume:.4e}"
        )

        if not prev_cell_volume:
            # first iteration: just record the volume; if meta convergence is off we are done
            self.ctx.current_cell_volume = curr_cell_volume
            if not self.ctx.meta_convergence:
                self.ctx.is_converged = True
            return

        volume_tolerance = self.inputs.relax.volume_convergence.value
        volume_relative_difference = (
            abs(prev_cell_volume - curr_cell_volume) / prev_cell_volume
        )
        if volume_relative_difference < volume_tolerance:
            self.ctx.is_converged = True
            self.report(
                f"Relative volume difference {volume_relative_difference:.4e} < tolerance {volume_tolerance:.4e}: converged"
            )
        else:
            self.report(
                f"Relative volume difference {volume_relative_difference:.4e} >= tolerance {volume_tolerance:.4e}: continuing"
            )
        self.ctx.current_cell_volume = curr_cell_volume
        return None

    def results(self):
        """Expose the outputs of the last base workchain."""
        if self.ctx.is_converged:
            self.report(
                f"Workchain completed after {self.ctx.iteration} meta iteration(s)"
            )
        else:
            self.report("Maximum number of meta-convergence iterations exceeded")
        final = self.ctx.workchains[-1]
        self.out_many(self.exposed_outputs(final, LammpsBaseWorkChain))
