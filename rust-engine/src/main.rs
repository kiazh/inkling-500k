use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

#[derive(Debug, Clone)]
enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array { elem_type: u32, len: u64, values: Vec<MetaValue> },
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    fn render(&self) -> String {
        match self {
            MetaValue::U8(v) => v.to_string(),
            MetaValue::I8(v) => v.to_string(),
            MetaValue::U16(v) => v.to_string(),
            MetaValue::I16(v) => v.to_string(),
            MetaValue::U32(v) => v.to_string(),
            MetaValue::I32(v) => v.to_string(),
            MetaValue::F32(v) => v.to_string(),
            MetaValue::Bool(v) => v.to_string(),
            MetaValue::String(v) => format!("{v:?}"),
            MetaValue::Array { elem_type, len, values } => {
                if values.is_empty() {
                    format!("array(type={elem_type}, len={len})")
                } else {
                    let rendered: Vec<String> = values.iter().map(|v| v.render()).collect();
                    format!("[{}]", rendered.join(", "))
                }
            }
            MetaValue::U64(v) => v.to_string(),
            MetaValue::I64(v) => v.to_string(),
            MetaValue::F64(v) => v.to_string(),
        }
    }
}

#[derive(Debug)]
struct TensorInfo {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    offset: u64,
}

fn err(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64(r)?;
    if len > 64 * 1024 * 1024 {
        return Err(err(format!("string too large: {len}")));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn type_size(t: u32) -> io::Result<u64> {
    Ok(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return Err(err(format!("unsupported metadata type {t}"))),
    })
}

fn skip_array<R: Read + Seek>(r: &mut R, elem_type: u32, len: u64) -> io::Result<()> {
    if len > 100_000_000 {
        return Err(err(format!("array too large: {len}")));
    }
    match elem_type {
        8 => {
            for _ in 0..len {
                let n = read_u64(r)?;
                if n > 64 * 1024 * 1024 {
                    return Err(err(format!("array string too large: {n}")));
                }
                r.seek(SeekFrom::Current(n as i64))?;
            }
        }
        9 => return Err(err("nested metadata arrays are not supported")),
        _ => {
            let sz = type_size(elem_type)?;
            r.seek(SeekFrom::Current((sz * len) as i64))?;
        }
    }
    Ok(())
}

fn read_value<R: Read + Seek>(r: &mut R, t: u32) -> io::Result<MetaValue> {
    Ok(match t {
        0 => MetaValue::U8({
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            b[0]
        }),
        1 => MetaValue::I8({
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            b[0] as i8
        }),
        2 => MetaValue::U16({
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            u16::from_le_bytes(b)
        }),
        3 => MetaValue::I16({
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            i16::from_le_bytes(b)
        }),
        4 => MetaValue::U32(read_u32(r)?),
        5 => MetaValue::I32({
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            i32::from_le_bytes(b)
        }),
        6 => MetaValue::F32({
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            f32::from_le_bytes(b)
        }),
        7 => MetaValue::Bool({
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            b[0] != 0
        }),
        8 => MetaValue::String(read_string(r)?),
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            let mut values = Vec::new();
            if len <= 1024 {
                for _ in 0..len {
                    values.push(read_value(r, elem_type)?);
                }
            } else {
                skip_array(r, elem_type, len)?;
            }
            MetaValue::Array { elem_type, len, values }
        }
        10 => MetaValue::U64(read_u64(r)?),
        11 => MetaValue::I64({
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            i64::from_le_bytes(b)
        }),
        12 => MetaValue::F64({
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            f64::from_le_bytes(b)
        }),
        _ => return Err(err(format!("unknown metadata type {t}"))),
    })
}

fn main() -> io::Result<()> {
    let path = env::args().nth(1).ok_or_else(|| err("usage: gguf-dump <model.gguf>"))?;
    let file = File::open(&path)?;
    let file_len = file.metadata()?.len();
    let mut r = BufReader::with_capacity(1 << 20, file);

    let magic = read_u32(&mut r)?;
    if magic != GGUF_MAGIC {
        return Err(err(format!("bad GGUF magic: {magic:#x}")));
    }
    let version = read_u32(&mut r)?;
    let n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;

    let mut kv: BTreeMap<String, MetaValue> = BTreeMap::new();
    for _ in 0..n_kv {
        let key = read_string(&mut r)?;
        let t = read_u32(&mut r)?;
        let value = read_value(&mut r, t)?;
        kv.insert(key, value);
    }

    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = read_string(&mut r)?;
        let n_dims = read_u32(&mut r)?;
        if n_dims > 8 {
            return Err(err(format!("too many dims: {n_dims}")));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(read_u64(&mut r)?);
        }
        let ggml_type = read_u32(&mut r)?;
        let offset = read_u64(&mut r)?;
        tensors.push(TensorInfo { name, dims, ggml_type, offset });
    }

    println!("file: {path}  bytes={file_len} ({:.2} GiB)", file_len as f64 / (1u64 << 30) as f64);
    println!("gguf version: {version}  tensors: {n_tensors}  metadata: {n_kv}");

    println!("\n-- selected metadata --");
    let interesting = [
        "general.architecture",
        "general.name",
        ".block_count",
        ".context_length",
        ".embedding_length",
        ".feed_forward_length",
        ".attention.head_count",
        ".attention.head_count_kv",
        ".expert_count",
        ".expert_used_count",
        ".rope",
        ".attention.layer_norm",
        ".attention.sliding_window",
    ];
    for (k, v) in &kv {
        if interesting.iter().any(|s| k.contains(s)) {
            println!("{k} = {}", v.render());
        }
    }

    println!("\n-- tensor types --");
    let mut by_type: BTreeMap<u32, usize> = BTreeMap::new();
    for t in &tensors {
        *by_type.entry(t.ggml_type).or_default() += 1;
    }
    for (t, n) in by_type {
        println!("type {t}: {n} tensors");
    }

    if std::env::args().any(|a| a == "--all") {
        for t in &tensors {
            println!("{:<48} dims={:?} type={} off={}", t.name, t.dims, t.ggml_type, t.offset);
        }
        return Ok(());
    }

    println!("\n-- first 30 tensors --");
    for t in tensors.iter().take(30) {
        println!("{:<48} dims={:?} type={} off={}", t.name, t.dims, t.ggml_type, t.offset);
    }
    println!("\n-- last 10 tensors --");
    for t in tensors.iter().rev().take(10).rev() {
        println!("{:<48} dims={:?} type={} off={}", t.name, t.dims, t.ggml_type, t.offset);
    }

    Ok(())
}
