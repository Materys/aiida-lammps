#!/usr/bin/env python3
"""Generate the potcheck test fixtures (benign + malicious torchscript zips).

The malicious fixture imports ``posix.system`` in its data.pkl; the scan must
report ``deny`` and the payload must never be executed (the scanner is
scan-only). Run: ``python tests/make_fixtures.py``.
"""

import os
import struct
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "fixtures")


def pickle_global(module: str, name: str) -> bytes:
    out = bytearray([0x80, 4])  # PROTO 4
    out += b"c" + module.encode() + b"\n" + name.encode() + b"\n"
    out += b"."  # STOP
    return bytes(out)


def write_model(path: str, pkl: bytes) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("data.pkl", pkl)
        zf.writestr("data/0", struct.pack("<4d", 1.0, 2.0, 3.0, 4.0))


def main() -> None:
    os.makedirs(FIXTURES, exist_ok=True)
    write_model(
        os.path.join(FIXTURES, "benign.pkl"),
        pickle_global("torch._utils", "_rebuild_tensor_v2"),
    )
    write_model(
        os.path.join(FIXTURES, "malicious_posix_system.pkl"),
        pickle_global("posix", "system"),
    )
    write_model(
        os.path.join(FIXTURES, "malicious_os_system.pkl"),
        pickle_global("os", "system"),
    )
    print("fixtures written to", FIXTURES)


if __name__ == "__main__":
    main()
