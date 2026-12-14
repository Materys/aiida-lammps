//! Host CLI: `potcheck <file>` prints the JSON scan report to stdout.
//! Scan-only: the file is never executed, only parsed. Not compiled to wasm.
use std::io::Read;

fn main() {
    let path = std::env::args().nth(1).expect("usage: potcheck <file>");
    let mut bytes = Vec::new();
    std::fs::File::open(&path)
        .unwrap_or_else(|e| panic!("cannot open {path}: {e}"))
        .read_to_end(&mut bytes)
        .unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    println!("{}", potcheck::scan_potential(&bytes));
}
