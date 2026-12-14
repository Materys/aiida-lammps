//! Format detection + report. Handles torchscript zips (data.pkl scan + storages),
//! safetensors (JSON header, pure data), and plain-text potentials (ACE/SNAP/EAM...).
//! Also auto-detects `pair_style` / `species` / `model_family` for the report.

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::pickle::{import_allowed, scan_pickle};
use crate::zip::read_zip;

#[derive(Debug, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Format { TorchscriptZip, Safetensors, Text, Unknown }

#[derive(Debug, Serialize)]
pub struct TensorInfo { pub name: String, pub dtype: String, pub shape: Vec<u64>, pub storage: String, pub storage_bytes: usize }

#[derive(Debug, Serialize)]
pub struct Report {
    pub format: Format,
    pub size_bytes: usize,
    pub sha256: String,
    pub pickle_protocol: Option<u8>,
    pub globals: Vec<(String, String)>,
    pub dangerous_globals: Vec<(String, String)>,
    pub persistent_ids: usize,
    pub tensors: Vec<TensorInfo>,
    pub text_lines: Option<usize>,
    pub verdict: String, // "allow" | "deny"
    pub reason: String,
    // auto-detected fields (best effort; the platform may override)
    pub pair_style: Option<String>,
    pub species: Vec<String>,
    pub model_family: Option<String>,
}

pub fn analyze(bytes: &[u8]) -> Report {
    let mut r = analyze_inner(bytes);
    fill_auto(&mut r, bytes);
    r
}

fn analyze_inner(bytes: &[u8]) -> Report {
    let sha256 = hex(Sha256::digest(bytes));
    let base = Report {
        format: Format::Unknown, size_bytes: bytes.len(), sha256,
        pickle_protocol: None, globals: vec![], dangerous_globals: vec![],
        persistent_ids: 0, tensors: vec![], text_lines: None,
        verdict: "deny".into(), reason: String::new(),
        pair_style: None, species: vec![], model_family: None,
    };
    // safetensors: 8-byte LE header length + JSON header
    if bytes.len() > 8 {
        let n = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if n < bytes.len() - 8 && n < 100_000_000 {
            if let Ok(hdr) = serde_json::from_slice::<serde_json::Value>(&bytes[8..8 + n]) {
                if hdr.get("__metadata__").is_some() || hdr.as_object().map(|o| o.values().any(|v| v.get("dtype").is_some())).unwrap_or(false) {
                    return safetensors_report(base, bytes, n, hdr);
                }
            }
        }
    }
    // zip (torchscript): must contain data.pkl
    if bytes.starts_with(b"PK") {
        match read_zip(bytes) {
            Err(e) => return finish(base, &format!("zip parse error: {e}")),
            Ok(entries) => {
                if entries.iter().any(|e| e.name == "data.pkl") {
                    return torchscript_report(base, entries);
                }
                return finish(base, "zip without data.pkl (not a torchscript model)");
            }
        }
    }
    // plain text?
    if let Ok(txt) = std::str::from_utf8(bytes) {
        if txt.chars().take(4096).all(|c| !c.is_control() || c == '\n' || c == '\t' || c == '\r') {
            let mut r = base; r.format = Format::Text; r.text_lines = Some(txt.lines().count());
            r.verdict = "allow".into(); r.reason = "plain-text potential (parse with safe YAML/text parser)".into();
            return r;
        }
    }
    finish(base, "unknown binary format: refuse unless trusted")
}

fn torchscript_report(mut base: Report, entries: Vec<crate::zip::ZipEntry>) -> Report {
    base.format = Format::TorchscriptZip;
    // best-effort family detection from entry names and pickle globals
    let names = entries.iter().map(|e| e.name.to_lowercase()).collect::<Vec<_>>().join(" ");
    let globals_str = base.globals.iter().map(|(m, n)| format!("{m}.{n}")).collect::<Vec<_>>().join(" ").to_lowercase();
    let hay = format!("{names} {globals_str}");
    if hay.contains("mace") { base.model_family = Some("mace".into()); }
    else if hay.contains("nequip") || hay.contains("nequIP".to_lowercase().as_str()) { base.model_family = Some("nequip".into()); }
    else if hay.contains("sevennet") { base.model_family = Some("sevennet".into()); }
    else if hay.contains("torch") { base.model_family = Some("torchscript".into()); }
    // config/metadata json inside the zip may name elements
    for e in &entries {
        if e.name.ends_with("config.json") || e.name.ends_with("metadata.json") || e.name.ends_with("args.json") {
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&e.data) {
                base.species = extract_species_json(&v);
                if base.model_family.is_none() {
                    if let Some(mt) = v.get("model_type").and_then(|x| x.as_str()).or(v.get("foundation_model").and_then(|x| x.as_str())) {
                        let mt = mt.to_lowercase();
                        if mt.contains("mace") { base.model_family = Some("mace".into()); }
                        else if mt.contains("nequip") { base.model_family = Some("nequip".into()); }
                        else if mt.contains("sevennet") { base.model_family = Some("sevennet".into()); }
                    }
                }
            }
        }
    }
    let pkl = entries.iter().find(|e| e.name == "data.pkl").unwrap();
    match scan_pickle(&pkl.data) {
        Err(e) => return finish(base, &format!("pickle scan refused: {e}")),
        Ok(scan) => {
            base.pickle_protocol = Some(scan.protocol);
            base.globals = scan.globals.clone();
            base.persistent_ids = scan.persistent_ids.len();
            base.dangerous_globals = scan.dangerous();
            for e in &entries {
                if e.name.starts_with("data/") && e.name != "data.pkl" {
                    base.tensors.push(TensorInfo {
                        name: e.name.clone(), dtype: "raw-storage".into(),
                        shape: vec![], storage: e.name.clone(), storage_bytes: e.data.len(),
                    });
                }
            }
            if !base.dangerous_globals.is_empty() {
                base.verdict = "deny".into();
                base.reason = format!("pickle imports outside allowlist: {:?}", base.dangerous_globals);
            } else if !scan.stopped {
                base.verdict = "deny".into(); base.reason = "pickle stream did not terminate cleanly".into();
            } else {
                base.verdict = "allow".into();
                base.reason = "torchscript scanned: all pickle imports within allowlist".into();
            }
            base
        }
    }
}

fn safetensors_report(mut base: Report, bytes: &[u8], n: usize, hdr: serde_json::Value) -> Report {
    base.format = Format::Safetensors;
    base.model_family = Some("safetensors".into());
    let data_len = bytes.len() - 8 - n;
    if let Some(obj) = hdr.as_object() {
        for (name, v) in obj {
            if name == "__metadata__" {
                base.species = extract_species_json(v);
                if let Some(mt) = v.get("model_type").and_then(|x| x.as_str()) {
                    let mt = mt.to_lowercase();
                    if mt.contains("mace") { base.model_family = Some("mace".into()); }
                    else if mt.contains("nequip") { base.model_family = Some("nequip".into()); }
                    else if mt.contains("sevennet") { base.model_family = Some("sevennet".into()); }
                }
                continue;
            }
            let dtype = v.get("dtype").and_then(|d| d.as_str()).unwrap_or("?").to_string();
            let shape = v.get("shape").and_then(|s| s.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
            let offs = v.get("data_offsets").and_then(|o| o.as_array()).and_then(|a| a[0].as_u64()).unwrap_or(0) as usize;
            let end = v.get("data_offsets").and_then(|o| o.as_array()).and_then(|a| a[1].as_u64()).unwrap_or(0) as usize;
            if end > data_len || offs > end { return finish(base, "safetensors offsets out of bounds"); }
            base.tensors.push(TensorInfo { name: name.clone(), dtype, shape, storage: "inline".into(), storage_bytes: end - offs });
        }
    }
    base.verdict = "allow".into();
    base.reason = "safetensors: pure-data format, header parsed without evaluation".into();
    base
}

fn finish(mut base: Report, reason: &str) -> Report {
    base.verdict = "deny".into();
    base.reason = reason.into();
    base
}

/// Post-process: fill pair_style / species / model_family heuristics.
fn fill_auto(r: &mut Report, bytes: &[u8]) {
    match r.format {
        Format::Text => {
            if let Ok(txt) = std::str::from_utf8(bytes) {
                let low = txt.to_lowercase();
                if r.species.is_empty() {
                    r.species = parse_species_text(txt);
                }
                if low.contains("%yaml") || low.contains("ace") && low.contains("potential") || r.species.len() > 0 && low.contains("elements") {
                    if r.model_family.is_none() { r.model_family = Some("ace".into()); }
                }
                if low.contains("snap") && r.model_family.is_none() { r.model_family = Some("snap".into()); }
                if low.contains("eam") && r.model_family.is_none() { r.model_family = Some("eam".into()); }
            }
        }
        Format::TorchscriptZip => {
            if r.model_family.is_none() { r.model_family = Some("torchscript".into()); }
            if r.species.is_empty() {
                if let Ok(entries) = read_zip(bytes) {
                    for e in &entries {
                        if e.name.ends_with(".json") {
                            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&e.data) {
                                r.species = extract_species_json(&v);
                                if !r.species.is_empty() { break; }
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    // family -> default pair_style mapping
    r.pair_style = Some(match r.model_family.as_deref() {
        Some("mace") | Some("nequip") | Some("sevennet") | Some("torchscript") => "mliap unified".to_string(),
        Some("ace") => "pace".to_string(),
        Some("snap") => "snap".to_string(),
        Some("eam") => "eam/fs".to_string(),
        _ => return, // unknown family: leave pair_style unset
    });
}

/// Extract species from a JSON value: look for "elements" / "species" / "atom_types".
fn extract_species_json(v: &serde_json::Value) -> Vec<String> {
    for key in ["elements", "species", "atom_types", "chemical_symbols"] {
        if let Some(arr) = v.get(key).and_then(|x| x.as_array()) {
            let out: Vec<String> = arr.iter().filter_map(|x| x.as_str()).filter(|s| is_element_symbol(s)).map(|s| s.to_string()).collect();
            if !out.is_empty() { return out; }
        }
    }
    vec![]
}

/// Parse species from text potential headers, e.g. ``elements: [Fe, Ni]`` or ``species Fe Ni``.
fn parse_species_text(txt: &str) -> Vec<String> {
    for line in txt.lines().take(200) {
        let low = line.to_lowercase();
        if low.contains("elements") || low.contains("species") {
            // bracketed list
            if let Some(start) = line.find('[') {
                if let Some(end) = line.rfind(']') {
                    let inner = &line[start + 1..end];
                    let out: Vec<String> = inner.split(',').map(|s| s.trim().trim_matches('"').trim_matches('\'')).filter(|s| is_element_symbol(s)).map(|s| s.to_string()).collect();
                    if !out.is_empty() { return out; }
                }
            }
            // key: value tokens
            let after = line.split([':', '=']).nth(1).unwrap_or("");
            let out: Vec<String> = after.split_whitespace().map(|s| s.trim_matches(|c: char| !c.is_alphanumeric())).filter(|s| is_element_symbol(s)).map(|s| s.to_string()).collect();
            if !out.is_empty() { return out; }
        }
    }
    vec![]
}

fn is_element_symbol(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_uppercase() => {}
        _ => return false,
    }
    match chars.next() {
        None => true,
        Some(c) if c.is_ascii_lowercase() => chars.next().is_none(),
        _ => false,
    }
}

fn hex(d: impl AsRef<[u8]>) -> String { d.as_ref().iter().map(|b| format!("{b:02x}")).collect() }

// keep import_allowed referenced for docs/tests
#[allow(dead_code)]
pub fn _unused(m: &str, n: &str) -> bool { import_allowed(m, n) }

#[cfg(test)]
mod auto_tests {
    use super::*;

    #[test]
    fn auto_fields_text_ace() {
        let txt = "%YAML 1.0\n---\nelements: [Fe, Ni]\npotential: ace\n";
        let r = analyze(txt.as_bytes());
        assert_eq!(r.model_family.as_deref(), Some("ace"));
        assert_eq!(r.species, vec!["Fe".to_string(), "Ni".to_string()]);
        assert_eq!(r.pair_style.as_deref(), Some("pace"));
        assert_eq!(r.verdict, "allow");
    }

    #[test]
    fn auto_fields_torchscript_family() {
        let mut v = vec![0x80, 4];
        v.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n.");
        let zip = crate::zip::write_zip_stored(&[("data.pkl", &v), ("mace_model.json", br#"{"elements":["Al"],"model_type":"mace"}"#)]);
        let r = analyze(&zip);
        assert_eq!(r.verdict, "allow");
        assert_eq!(r.model_family.as_deref(), Some("mace"));
        assert_eq!(r.species, vec!["Al".to_string()]);
        assert_eq!(r.pair_style.as_deref(), Some("mliap unified"));
    }
}
