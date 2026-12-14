#!/bin/sh
# Build the potcheck native binary (shipped with the plugin) and the wasm module.
set -e
cd "$(dirname "$0")"
cargo build --release
cargo build --release --target wasm32-unknown-unknown
mkdir -p ../../src/aiida_lammps/potcheck/bin
cp target/release/potcheck ../../src/aiida_lammps/potcheck/bin/potcheck
chmod +x ../../src/aiida_lammps/potcheck/bin/potcheck
echo "built: native -> src/aiida_lammps/potcheck/bin/potcheck, wasm -> target/wasm32-unknown-unknown/release/potcheck.wasm"
