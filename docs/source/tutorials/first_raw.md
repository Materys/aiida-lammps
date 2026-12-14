# The `lammps.raw` calculation has been removed in v2

aiida-lammps v2 is a breaking change: the `lammps.raw` calculation (raw input
script) has been **evicted**. Write the input as an ordered command list for
`lammps.base` instead — see the [v2 migration guide](../topics/migration_v2.md)
for a full conversion example.
