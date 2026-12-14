//! potcheck: safe (scan-only) inspection of ML potential model files.
//! Compiles to wasm32-unknown-unknown: no fs, no process, no network — bytes in, JSON out.

pub mod model;
pub mod pickle;
pub mod zip;

/// Core API (host + wasm): analyze a model file, get a JSON report.
pub fn scan_potential(bytes: &[u8]) -> String {
    serde_json::to_string(&model::analyze(bytes)).unwrap_or_else(|_| "{\"verdict\":\"deny\",\"reason\":\"serialize error\"}".into())
}

// ---- wasm ABI (wasm32-unknown-unknown): alloc/scan/free with length-prefixed buffers ----
#[cfg(target_arch = "wasm32")]
mod wasm_abi {
    use super::scan_potential;
    use std::alloc::{alloc, dealloc, Layout};

    fn layout(len: usize) -> Layout { Layout::array::<u8>(len).unwrap() }

    #[no_mangle]
    pub extern "C" fn potcheck_alloc(len: usize) -> *mut u8 {
        unsafe { alloc(layout(len)) }
    }

    /// Scan `len` bytes at `ptr`; writes JSON report pointer/length/capacity
    /// (report buffer must be freed with potcheck_free(ptr, len, cap)).
    #[no_mangle]
    pub extern "C" fn potcheck_scan(ptr: *const u8, len: usize, out_len: *mut usize, out_cap: *mut usize) -> *mut u8 {
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
        let report = scan_potential(bytes);
        let v = report.into_bytes();
        let (p, l, c) = v.into_raw_parts();
        unsafe { *out_len = l; *out_cap = c };
        p
    }

    #[no_mangle]
    pub extern "C" fn potcheck_free(ptr: *mut u8, len: usize, cap: usize) {
        unsafe { dealloc(ptr, Layout::array::<u8>(cap).unwrap()) };
        let _ = len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pickle_global(module: &str, name: &str) -> Vec<u8> {
        let mut v = vec![0x80, 4]; // PROTO 4
        v.extend_from_slice(&[b'c']);
        v.extend_from_slice(module.as_bytes()); v.push(b'\n');
        v.extend_from_slice(name.as_bytes()); v.push(b'\n');
        v.push(b'.'); // STOP
        v
    }

    #[test]
    fn benign_torch_global_allowed() {
        let pkl = pickle_global("torch._utils", "_rebuild_tensor_v2");
        let zip = zip::write_zip_stored(&[("data.pkl", &pkl), ("data/0", &[1u8, 2, 3, 4])]);
        let r = model::analyze(&zip);
        assert_eq!(r.format, model::Format::TorchscriptZip);
        assert_eq!(r.verdict, "allow");
        assert_eq!(r.tensors.len(), 1);
    }

    #[test]
    fn malicious_os_system_denied() {
        let pkl = pickle_global("os", "system");
        let zip = zip::write_zip_stored(&[("data.pkl", &pkl)]);
        let r = model::analyze(&zip);
        assert_eq!(r.verdict, "deny");
        assert!(r.dangerous_globals.contains(&("os".into(), "system".into())));
    }

    #[test]
    fn unknown_opcode_refused() {
        let pkl = vec![0x80, 4, 0xAB, b'.']; // unknown opcode
        assert!(pickle::scan_pickle(&pkl).is_err());
    }

    #[test]
    fn plain_text_potential_allowed() {
        let r = model::analyze(b"# ACE potential\nspecies Fe\n");
        assert_eq!(r.format, model::Format::Text);
        assert_eq!(r.verdict, "allow");
    }

    #[test]
    fn safetensors_allowed() {
        let hdr = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut f = (hdr.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(hdr);
        f.extend_from_slice(&[0u8; 8]);
        let r = model::analyze(&f);
        assert_eq!(r.format, model::Format::Safetensors);
        assert_eq!(r.verdict, "allow");
        assert_eq!(r.tensors[0].storage_bytes, 8);
    }

    #[test]
    fn garbage_denied() {
        let r = model::analyze(&[0u8, 159, 146, 150, 1, 2, 3]);
        assert_eq!(r.verdict, "deny");
    }
}
