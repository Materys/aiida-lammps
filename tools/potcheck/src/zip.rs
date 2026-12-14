//! Minimal ZIP reader (stored + deflate), pure Rust, wasm-compatible.
//! No std::fs / std::process — operates on in-memory bytes only.

use miniz_oxide::inflate::decompress_to_vec;

pub struct ZipEntry {
    pub name: String,
    pub method: u16,
    pub data: Vec<u8>,
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn u16le(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o + 1]]) }
fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o+1], b[o+2], b[o+3]]) }

pub fn read_zip(bytes: &[u8]) -> Result<Vec<ZipEntry>, String> {
    // find End Of Central Directory (scan backwards)
    let sig_eocd = 0x06054b50u32;
    let mut eocd = None;
    for i in (0..=bytes.len().saturating_sub(22)).rev() {
        if u32le(bytes, i) == sig_eocd { eocd = Some(i); break; }
    }
    let eocd = eocd.ok_or("no EOCD: not a zip")?;
    let count = u16le(bytes, eocd + 10) as usize;
    let mut off = u32le(bytes, eocd + 16) as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if u32le(bytes, off) != 0x02014b50 { return Err("bad central header".into()); }
        let method = u16le(bytes, off + 10);
        let csize = u32le(bytes, off + 20) as usize;
        let name_len = u16le(bytes, off + 28) as usize;
        let extra_len = u16le(bytes, off + 30) as usize;
        let comment_len = u16le(bytes, off + 32) as usize;
        let local_off = u32le(bytes, off + 42) as usize;
        let name = String::from_utf8_lossy(&bytes[off + 46..off + 46 + name_len]).into_owned();
        off += 46 + name_len + extra_len + comment_len;
        // local header
        if u32le(bytes, local_off) != 0x04034b50 { return Err("bad local header".into()); }
        let lname = u16le(bytes, local_off + 26) as usize;
        let lextra = u16le(bytes, local_off + 28) as usize;
        let data_off = local_off + 30 + lname + lextra;
        let raw = &bytes[data_off..data_off + csize];
        let data = match method {
            0 => raw.to_vec(),
            8 => decompress_to_vec(raw).map_err(|e| format!("inflate failed for {name}: {e}"))?,
            m => return Err(format!("unsupported zip method {m} for {name}")),
        };
        out.push(ZipEntry { name, method, data });
    }
    Ok(out)
}

/// Test helper: write a stored (method 0) zip in memory.
pub fn write_zip_stored(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in entries {
        let crc = crc32(data);
        let local_off = out.len() as u32;
        out.extend_from_slice(&0x04034b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method stored
        out.extend_from_slice(&0u16.to_le_bytes()); out.extend_from_slice(&0u16.to_le_bytes()); // time/date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
        central.extend_from_slice(&0x02014b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&local_off.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let cd_off = out.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x06054b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}
