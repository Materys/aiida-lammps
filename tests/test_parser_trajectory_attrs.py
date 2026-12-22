"""Tests for the trajectory-node metadata attached at parse time:

- ``type_elements``: dump atom ``type`` id -> element char, from the calc input
  structure using the writer's ordering (potential species order when present);
- ``frame_bonds.bin`` sidecar: per-frame bond topology parsed from the
  ``aiida_bonds.txt`` sidecar (``dump local`` of ``compute property/local
  batom1 batom2 btype``), stored as a binary attached file in the node's
  repository (not as an attribute), with LAMMPS 1-based atom IDs mapped to
  0-based indices via the dump's id column.
"""

from types import SimpleNamespace as NS

from aiida import orm

from aiida_lammps.parsers.base import LammpsBaseParser


def _kind(name, symbols):
    return orm.Kind(name=name, symbols=symbols)


def _structure_with_kinds(with_bonds=False):
    import numpy as np

    s = orm.StructureData(cell=[[10, 0, 0], [0, 10, 0], [0, 0, 10]])
    k_h = _kind("H", ("H",))
    k_c = _kind("C", ("C",))
    s.append_kind(k_h)
    s.append_kind(k_c)
    s.append_atom(position=[0, 0, 0], symbols="H")
    s.append_atom(position=[1, 0, 0], symbols="C")
    s.append_atom(position=[2, 0, 0], symbols="H")
    if with_bonds:
        # H0-C1 single, C1-H2 double
        s.set_array("bonds", np.array([[0, 1], [1, 2]], dtype=np.int64))
        s.set_array("bond_types", np.array([1, 2], dtype=np.int64))
    return s


class _Repo:
    def __init__(self, files):
        self._files = files

    def list_object_names(self):
        return list(self._files)

    def open(self, name, mode="r"):
        import io

        return io.BytesIO(self._files[name]) if "b" in mode else io.StringIO(
            self._files[name].decode()
        )


class _Retrieved:
    def __init__(self, files):
        self.base = NS(repository=_Repo(files))


class _Attrs(dict):
    def set(self, k, v):
        self[k] = v


class _FakeTrajNode:
    """Stand-in for LammpsBinaryTrajectory carrying a real in-memory repository,
    so the parser's set_frame_bonds writes the binary sidecar like the real node."""

    def __init__(self, ids, fields=None):
        from aiida_lammps.data.binary_trajectory import FRAME_BONDS_FILENAME

        self._bonds_filename = FRAME_BONDS_FILENAME
        self.base = NS(attributes=_Attrs(), repository=_Repo({}))
        self._ids = ids
        self._fields = fields or {}

    def get_step(self, i):
        return {"fields": {"id": self._ids, **self._fields}}

    # sidecar API used by the parser (mirrors LammpsBinaryTrajectory)
    def set_frame_bonds(self, frame_bonds):
        from aiida_lammps.data.binary_trajectory import serialize_frame_bonds

        self.base.repository._files[self._bonds_filename] = serialize_frame_bonds(frame_bonds)
        self.base.attributes.set("frame_bonds_file", self._bonds_filename)

    @property
    def has_frame_bonds(self):
        return (
            self._bonds_filename in self.base.repository.list_object_names()
            or "frame_bonds" in self.base.attributes
        )

    def get_frame_bonds(self):
        from aiida_lammps.data.binary_trajectory import parse_frame_bonds

        data = self.base.repository._files.get(self._bonds_filename)
        if data is not None:
            return parse_frame_bonds(data)
        legacy = self.base.attributes.get("frame_bonds", None)
        return dict(legacy) if isinstance(legacy, dict) else {}


class _Inputs(dict):
    def __getattr__(self, k):
        return self[k]


class _Parser(LammpsBaseParser):
    def __init__(self, structure, retrieved):
        self._node = NS(
            inputs=_Inputs(structure=structure),
            outputs=NS(retrieved=retrieved),
        )


def test_attach_type_elements_uses_structure_order():
    parser = _Parser(_structure_with_kinds(), _Retrieved({}))
    node = NS(base=NS(attributes=_Attrs()))
    parser._attach_type_elements(node)
    # first-appearance order over sites: H=1, C=2
    assert node.base.attributes["type_elements"] == {"1": "H", "2": "C"}


BONDS_TXT = b"""ITEM: TIMESTEP
600
ITEM: NUMBER OF ENTRIES
2
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ENTRIES index c_aiida_bonds[1] c_aiida_bonds[2] c_aiida_bonds[3]
1 1 2 1
2 2 3 1
ITEM: TIMESTEP
700
ITEM: NUMBER OF ENTRIES
1
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ENTRIES index c_aiida_bonds[1] c_aiida_bonds[2] c_aiida_bonds[3]
1 1 3 2
"""


def test_attach_frame_bonds_parses_per_timestep_and_maps_ids():
    # structure carries bond orders: H0-C1 -> 1, C1-H2 -> 2
    parser = _Parser(_structure_with_kinds(with_bonds=True), _Retrieved({"aiida_bonds.txt": BONDS_TXT}))
    # dump id column is 1-based LAMMPS ids [1, 2, 3] -> indices 0, 1, 2
    node = _FakeTrajNode(ids=[1, 2, 3])
    parser._attach_frame_bonds(node)
    fb = node.get_frame_bonds()
    # the sidecar's 3rd column is the LAMMPS bond TYPE id, not the order: the
    # order comes from the input structure (0-1 -> 1, 1-2 -> 2); the 0-2 pair is
    # absent there (reactive-created) -> geometric fallback -> 1 (no positions
    # in the fake step fields)
    assert fb == {"600": [[0, 1, 1], [1, 2, 2]], "700": [[0, 2, 1]]}


def test_attach_frame_bonds_order_geometric_estimate_for_new_pairs():
    import numpy as np

    # no structure bonds -> all pairs estimated from frame-0 distances:
    # C0-C1 at 1.20 A: cov(C)+cov(C) = 1.52, ratio 0.79 -> order 2
    parser = _Parser(_structure_with_kinds(), _Retrieved({"aiida_bonds.txt": BONDS_TXT}))
    node = _FakeTrajNode(
        ids=[1, 2, 3],
        fields={
            "type": [1, 1, 1],
            "x": [0.0, 1.20, 5.0],
            "y": [0.0, 0.0, 0.0],
            "z": [0.0, 0.0, 0.0],
        },
    )
    node.base.attributes["type_elements"] = {"1": "C"}
    parser._attach_frame_bonds(node)
    fb = node.get_frame_bonds()
    # 0-1 at ratio 0.79 -> 2; 1-2 far apart -> 1; 0-2 far apart -> 1
    assert fb == {"600": [[0, 1, 2], [1, 2, 1]], "700": [[0, 2, 1]]}


def test_attach_frame_bonds_no_entry_index_column():
    # real `dump local ... c_aiida_bonds[*]` output: ENTRIES lists only the
    # compute columns (no leading index), rows are "<batom1> <batom2> <btype>"
    txt = b"""ITEM: TIMESTEP
0
ITEM: NUMBER OF ENTRIES
2
ITEM: BOX BOUNDS xy xz yz pp pp pp
0.0 39.0 0.0
0.0 39.0 0.0
0.0 39.0 0.0
ITEM: ENTRIES c_aiida_bonds[1] c_aiida_bonds[2] c_aiida_bonds[3]
1 2 1
2 3 2
ITEM: TIMESTEP
100
ITEM: NUMBER OF ENTRIES
1
ITEM: BOX BOUNDS xy xz yz pp pp pp
0.0 39.0 0.0
0.0 39.0 0.0
0.0 39.0 0.0
ITEM: ENTRIES c_aiida_bonds[1] c_aiida_bonds[2] c_aiida_bonds[3]
1 3 1
"""
    parser = _Parser(_structure_with_kinds(), _Retrieved({"aiida_bonds.txt": txt}))
    node = _FakeTrajNode(ids=[1, 2, 3])
    parser._attach_frame_bonds(node)
    fb = node.get_frame_bonds()
    # no structure bonds and no positions in the fake step -> order defaults to 1
    # (btype is NOT the order)
    assert fb == {"0": [[0, 1, 1], [1, 2, 1]], "100": [[0, 2, 1]]}


def test_attach_frame_bonds_absent_without_sidecar():
    parser = _Parser(_structure_with_kinds(), _Retrieved({}))
    node = _FakeTrajNode(ids=[1, 2, 3])
    parser._attach_frame_bonds(node)
    assert not node.has_frame_bonds
    assert node.get_frame_bonds() == {}


REAXFF_BONDS_TXT = b"""# Timestep 0
#
# Number of particles 3
#
# Max number of bonds per atom 4 with coarse bond order cutoff 0.300
# Particle connection table and bond orders
# id type nb id_1...id_nb mol bo_1...bo_nb abo nlp q
 1 1 2 2 3 1 1.012 1.995 0.010 0.000 -0.120
 2 1 1 1 1 1.005 0.008 0.000 -0.050
 3 1 1 1 1 2.001 0.009 0.000 0.170
#
# Timestep 100
#
# Number of particles 3
#
# Particle connection table and bond orders
# id type nb id_1...id_nb mol bo_1...bo_nb abo nlp q
 1 1 1 3 1 0.998 0.010 0.000 -0.120
 2 1 0 1 0.000 0.000 -0.050
 3 1 1 1 1 1.002 0.009 0.000 0.170
#
"""


def test_attach_frame_bonds_reaxff_format_with_real_orders():
    from aiida_lammps.validation.renderer import DEFAULT_REAXFF_BONDS_FILENAME

    parser = _Parser(_structure_with_kinds(), _Retrieved({DEFAULT_REAXFF_BONDS_FILENAME: REAXFF_BONDS_TXT}))
    node = _FakeTrajNode(ids=[1, 2, 3])
    parser._attach_frame_bonds(node)
    fb = node.get_frame_bonds()
    # bo 1.012 -> order 1, bo 1.995 -> order 2; each bond appears once per
    # endpoint in the file and must be de-duplicated (atom 3's line repeats the
    # 1-3 bond with bo 2.001 — the first occurrence wins)
    # ts 100: atom 2 lost its bond (nb=0), atom 1<->3 remains (order 1)
    assert fb == {"0": [[0, 1, 1], [0, 2, 2]], "100": [[0, 2, 1]]}


def test_attach_frame_bonds_order_clamped_to_contract():
    import numpy as np

    # structure whose bond_types carries FF type ids (foreign data file) — the
    # fork records the raw value (21); clamping to the proto 1..=4 contract is
    # platform policy and lives in materysproto (codec.clamp_bonds_array),
    # applied when the stream is written — not in this fork
    s = _structure_with_kinds()
    s.set_array("bonds", np.array([[0, 1]], dtype=np.int64))
    s.set_array("bond_types", np.array([21], dtype=np.float64))
    txt = b"""ITEM: TIMESTEP
0
ITEM: NUMBER OF ENTRIES
1
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ENTRIES c_aiida_bonds[1] c_aiida_bonds[2] c_aiida_bonds[3]
1 2 7
"""
    parser = _Parser(s, _Retrieved({"aiida_bonds.txt": txt}))
    node = _FakeTrajNode(ids=[1, 2, 3])
    parser._attach_frame_bonds(node)
    fb = node.get_frame_bonds()
    assert fb == {"0": [[0, 1, 21]]}  # raw passthrough; btype 7 ignored; platform clamps on write
