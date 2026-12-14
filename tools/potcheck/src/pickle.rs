//! Scan-only pickle parser. NEVER evaluates opcodes — it walks the byte stream,
//! records every GLOBAL / STACK_GLOBAL / INST import, and refuses unknown opcodes.
//! Pure Rust, no_std-friendly, wasm-compatible.

#[derive(Debug, Clone, PartialEq)]
pub enum Item { Str(String), Other, Mark }

#[derive(Debug, Default)]
pub struct Scan {
    pub protocol: u8,
    pub globals: Vec<(String, String)>, // (module, name)
    pub persistent_ids: Vec<String>,
    pub stopped: bool,
}

/// Allowlist for imports seen in legitimate torch/numpy pickles.
pub fn import_allowed(module: &str, name: &str) -> bool {
    let pref = ["torch.", "numpy.", "collections.", "_codecs."];
    if pref.iter().any(|p| module.starts_with(p)) { return true; }
    matches!(
        (module, name),
        ("copy_reg", "_reconstructor") | ("builtins", "object") | ("builtins", "set")
            | ("builtins", "complex") | ("builtins", "bytearray") | ("builtins", "slice")
    )
}

impl Scan {
    pub fn dangerous(&self) -> Vec<(String, String)> {
        self.globals.iter().filter(|(m, n)| !import_allowed(m, n)).cloned().collect()
    }
}

fn read_line(b: &[u8], pos: &mut usize) -> Result<String, String> {
    let start = *pos;
    while *pos < b.len() && b[*pos] != b'\n' { *pos += 1; }
    if *pos >= b.len() { return Err("unterminated line in pickle".into()); }
    let s = String::from_utf8_lossy(&b[start..*pos]).trim_end_matches('\r').to_owned();
    *pos += 1;
    Ok(s)
}

pub fn scan_pickle(b: &[u8]) -> Result<Scan, String> {
    let mut s = Scan::default();
    let mut stack: Vec<Item> = Vec::new();
    let mut memo: Vec<Option<Item>> = Vec::new();
    let mut pos = 0usize;
    while pos < b.len() {
        let op = b[pos]; pos += 1;
        match op {
            0x80 => { if pos >= b.len() { return Err("truncated PROTO".into()); } s.protocol = b[pos]; pos += 1; }
            0x95 => { pos += 8; } // FRAME
            b'.' => { s.stopped = true; break; }
            b'(' => stack.push(Item::Mark),
            b'0' => { stack.pop(); }
            b'1' => { while stack.last() != Some(&Item::Mark) { stack.pop(); } stack.pop(); }
            b'2' => { if let Some(x) = stack.last().cloned() { stack.push(x); } }
            b'N' => stack.push(Item::Other),
            0x88 => stack.push(Item::Other), // NEWTRUE
            0x89 => stack.push(Item::Other), // NEWFALSE
            b'F' => { read_line(b, &mut pos)?; stack.push(Item::Other); }
            b'G' => { pos += 8; stack.push(Item::Other); } // BINFLOAT
            b'I' | b'L' => { read_line(b, &mut pos)?; stack.push(Item::Other); }
            b'J' => { pos += 4; stack.push(Item::Other); }
            b'K' => { pos += 1; stack.push(Item::Other); }
            b'M' => { pos += 2; stack.push(Item::Other); }
            0x8a => { if pos >= b.len() { return Err("trunc LONG1".into()); } let n = b[pos] as usize; pos += 1 + n; stack.push(Item::Other); }
            0x8b => { if pos + 4 > b.len() { return Err("trunc LONG4".into()); } let n = u32::from_le_bytes([b[pos],b[pos+1],b[pos+2],b[pos+3]]) as usize; pos += 4 + n; stack.push(Item::Other); }
            b'S' => { let v = read_line(b, &mut pos)?; stack.push(Item::Str(v)); }
            b'T' => { let n = u32le(b, pos)? as usize; pos += 4; stack.push(Item::Str(strn(b, &mut pos, n)?)); }
            b'U' => { let n = *b.get(pos).ok_or("trunc SHORT_BINSTRING")? as usize; pos += 1; stack.push(Item::Str(strn(b, &mut pos, n)?)); }
            b'X' => { let n = u32le(b, pos)? as usize; pos += 4; stack.push(Item::Str(strn(b, &mut pos, n)?)); }
            0x8c => { let n = *b.get(pos).ok_or("trunc SHORT_BINUNICODE")? as usize; pos += 1; stack.push(Item::Str(strn(b, &mut pos, n)?)); }
            b'B' => { let n = u32le(b, pos)? as usize; pos += 4; pos += n as usize; stack.push(Item::Other); } // BINBYTES
            b'C' => { let n = *b.get(pos).ok_or("trunc SHORT_BINBYTES")? as usize; pos += 1 + n; stack.push(Item::Other); }
            0x96 => { let n = u64le(b, pos)? as usize; pos += 8 + n; stack.push(Item::Other); } // BYTEARRAY8
            b']' => stack.push(Item::Other), // EMPTY_LIST
            b'}' => stack.push(Item::Other), // EMPTY_DICT
            b')' => stack.push(Item::Other), // EMPTY_TUPLE
            0x8f => stack.push(Item::Other), // EMPTY_SET
            b'a' => { stack.pop(); } // APPEND
            b'e' | b'u' | b's' => { while stack.last() != Some(&Item::Mark) { stack.pop(); } stack.pop(); } // APPENDS/SETITEMS
            b'l' | b'd' => { while stack.last() != Some(&Item::Mark) { stack.pop(); } stack.pop(); stack.push(Item::Other); }
            b't' => { while stack.last() != Some(&Item::Mark) { stack.pop(); } stack.pop(); stack.push(Item::Other); }
            0x85 => { stack.pop(); stack.push(Item::Other); }
            0x86 => { stack.pop(); stack.pop(); stack.push(Item::Other); }
            0x87 => { stack.pop(); stack.pop(); stack.pop(); stack.push(Item::Other); }
            0x91 => { while stack.last() != Some(&Item::Mark) { stack.pop(); } stack.pop(); stack.push(Item::Other); } // FROZENSET
            0x90 => { while stack.last() != Some(&Item::Mark) { stack.pop(); } stack.pop(); } // ADDITEMS
            b'R' => { stack.pop(); stack.pop(); stack.push(Item::Other); } // REDUCE
            b'b' => { stack.pop(); } // BUILD
            0x81 | 0x92 => { stack.pop(); stack.pop(); stack.push(Item::Other); } // NEWOBJ(_EX)
            b'c' | b'i' => { let m = read_line(b, &mut pos)?; let n = read_line(b, &mut pos)?; s.globals.push((m, n)); stack.push(Item::Other); } // GLOBAL/INST
            0x93 => { // STACK_GLOBAL: pop name, module
                let name = match stack.pop() { Some(Item::Str(x)) => x, _ => return Err("STACK_GLOBAL: name not a string".into()) };
                let module = match stack.pop() { Some(Item::Str(x)) => x, _ => return Err("STACK_GLOBAL: module not a string".into()) };
                s.globals.push((module, name)); stack.push(Item::Other);
            }
            0x94 => { if let Some(x) = stack.last().cloned() { memo.push(Some(x)); } } // MEMOIZE
            b'p' => { read_line(b, &mut pos)?; memo.push(stack.last().cloned()); } // PUT
            b'q' => { pos += 1; if let Some(x) = stack.last().cloned() { while memo.len() <= pos { memo.push(None); } memo[pos] = Some(x); } }
            b'r' => { pos += 4; }
            b'g' => { let v = read_line(b, &mut pos)?; let idx: usize = v.parse().map_err(|_| "bad GET".to_string())?; stack.push(memo.get(idx).cloned().flatten().unwrap_or(Item::Other)); }
            b'h' => { let i = *b.get(pos).ok_or("trunc BINGET")? as usize; pos += 1; stack.push(memo.get(i).cloned().flatten().unwrap_or(Item::Other)); }
            b'j' => { let i = u32le(b, pos)? as usize; pos += 4; stack.push(memo.get(i).cloned().flatten().unwrap_or(Item::Other)); }
            b'P' => { let v = read_line(b, &mut pos)?; s.persistent_ids.push(v); }
            b'Q' => { stack.pop(); s.persistent_ids.push("<bin>".into()); stack.push(Item::Other); } // BINPERSID
            0x82 => { pos += 1; } 0x83 => { pos += 2; } 0x84 => { pos += 4; } // EXT1/2/4
            0x97 | 0x98 => return Err("out-of-band buffer opcode: refuse".into()),
            other => return Err(format!("unknown pickle opcode 0x{other:02x} at {pos}: refuse file")),
        }
        if pos > b.len() { return Err("truncated pickle".into()); }
    }
    Ok(s)
}

fn u32le(b: &[u8], pos: usize) -> Result<u32, String> {
    if pos + 4 > b.len() { return Err("truncated u32".into()); }
    Ok(u32::from_le_bytes([b[pos], b[pos+1], b[pos+2], b[pos+3]]))
}
fn u64le(b: &[u8], pos: usize) -> Result<u64, String> {
    if pos + 8 > b.len() { return Err("truncated u64".into()); }
    Ok(u64::from_le_bytes([b[pos],b[pos+1],b[pos+2],b[pos+3],b[pos+4],b[pos+5],b[pos+6],b[pos+7]]))
}
fn strn(b: &[u8], pos: &mut usize, n: usize) -> Result<String, String> {
    if *pos + n > b.len() { return Err("truncated string".into()); }
    let s = String::from_utf8_lossy(&b[*pos..*pos + n]).into_owned();
    *pos += n;
    Ok(s)
}
