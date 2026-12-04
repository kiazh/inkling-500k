// Shared GGUF reader for the engine bins.
// The original gguf-dump in src/main.rs keeps its own copy so its output stays stable.
#![allow(dead_code)]
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

#[derive(Debug, Clone)]
pub enum MetaValue {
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
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            MetaValue::U8(v) => Some(v as u32),
            MetaValue::U16(v) => Some(v as u32),
            MetaValue::U32(v) => Some(v),
            MetaValue::U64(v) => u32::try_from(v).ok(),
            MetaValue::I32(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            MetaValue::F32(v) => Some(v),
            MetaValue::F64(v) => Some(v as f32),
            MetaValue::I32(v) => Some(v as f32),
            MetaValue::U32(v) => Some(v as f32),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            MetaValue::Bool(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(v) => Some(v),
            _ => None,
        }
    }
    pub fn render(&self) -> String {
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
                    let r: Vec<String> = values.iter().map(|v| v.render()).collect();
                    format!("[{}]", r.join(", "))
                }
            }
            MetaValue::U64(v) => v.to_string(),
            MetaValue::I64(v) => v.to_string(),
            MetaValue::F64(v) => v.to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

impl TensorInfo {
    pub fn ne(&self, i: usize) -> u64 {
        *self.dims.get(i).unwrap_or(&1)
    }
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

pub struct Gguf {
    pub path: std::path::PathBuf,
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    /// Persistent handle for positional reads. Opening the 8.5 GB GGUF on
    /// every token-embedding gather costs 216 us/token (measured, embed-bench);
    /// a retained handle + pread is 5.7 us. Same bytes, same bytes read.
    file: File,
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
                // seek_relative keeps the BufReader buffer; seek(Current) here costs
                // one OS seek per tokenizer string and dominates model open time.
                r.seek_relative(n as i64)?;
            }
        }
        9 => return Err(err("nested metadata arrays are not supported")),
        _ => {
            let sz = type_size(elem_type)?;
            r.seek_relative((sz * len) as i64)?;
        }
    }
    Ok(())
}

fn read_value<R: Read + Seek>(r: &mut R, t: u32) -> io::Result<MetaValue> {
    Ok(match t {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            MetaValue::U8(b[0])
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            MetaValue::I8(b[0] as i8)
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            MetaValue::U16(u16::from_le_bytes(b))
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            MetaValue::I16(i16::from_le_bytes(b))
        }
        4 => MetaValue::U32(read_u32(r)?),
        5 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            MetaValue::I32(i32::from_le_bytes(b))
        }
        6 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            MetaValue::F32(f32::from_le_bytes(b))
        }
        7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            MetaValue::Bool(b[0] != 0)
        }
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
        11 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            MetaValue::I64(i64::from_le_bytes(b))
        }
        12 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            MetaValue::F64(f64::from_le_bytes(b))
        }
        _ => return Err(err(format!("unknown metadata type {t}"))),
    })
}

/// (elements per block, bytes per block) for the types this engine reads.
pub fn type_layout(ggml_type: u32) -> Option<(u64, u64)> {
    Some(match ggml_type {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        8 => (32, 34),    // Q8_0
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        30 => (1, 2),     // BF16
        40 => (64, 36),   // NVFP4 (4 x UE4M3 scales + 32 packed E2M1)
        42 => (64, 18),   // Q2_0
        _ => return None,
    })
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let magic = read_u32(&mut r)?;
        if magic != GGUF_MAGIC {
            return Err(err(format!("bad GGUF magic: {magic:#x}")));
        }
        let version = read_u32(&mut r)?;
        let n_tensors = read_u64(&mut r)?;
        let n_kv = read_u64(&mut r)?;

        let mut metadata: BTreeMap<String, MetaValue> = BTreeMap::new();
        for _ in 0..n_kv {
            let key = read_string(&mut r)?;
            let t = read_u32(&mut r)?;
            let value = read_value(&mut r, t)?;
            metadata.insert(key, value);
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

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .map(|v| v as u64)
            .unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(err(format!("bad alignment {alignment}")));
        }
        let pos = r.stream_position()?;
        let data_offset = (pos + alignment - 1) / alignment * alignment;

        let mut by_name = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            by_name.insert(t.name.clone(), i);
        }
        let file = File::open(&path)?;

        Ok(Self { path, version, alignment, data_offset, metadata, tensors, by_name, file })
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        self.meta(key).and_then(|v| v.as_u32())
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.meta(key).and_then(|v| v.as_f32())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|i| &self.tensors[*i])
    }

    pub fn tensor_required(&self, name: &str) -> io::Result<&TensorInfo> {
        self.tensor(name)
            .ok_or_else(|| err(format!("tensor not found: {name}")))
    }

    pub fn tensor_bytes(&self, t: &TensorInfo) -> io::Result<u64> {
        let n = t.n_elements();
        let (eb, bb) = type_layout(t.ggml_type)
            .ok_or_else(|| err(format!("unknown ggml type {} for {}", t.ggml_type, t.name)))?;
        if n % eb != 0 {
            return Err(err(format!(
                "tensor {} has {n} elements, not a multiple of block {eb}",
                t.name
            )));
        }
        Ok(n / eb * bb)
    }

    pub fn read_range(&self, file_offset: u64, len: u64) -> io::Result<Vec<u8>> {
        let mut buf = vec![0u8; len as usize];
        let mut got = 0usize;
        while got < buf.len() {
            let n = {
                #[cfg(windows)]
                {
                    use std::os::windows::fs::FileExt;
                    self.file.seek_read(&mut buf[got..], file_offset + got as u64)?
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    self.file.read_at(&mut buf[got..], file_offset + got as u64)?
                }
                #[cfg(not(any(windows, unix)))]
                {
                    use std::io::{Seek, SeekFrom};
                    let mut f = &self.file;
                    f.seek(SeekFrom::Start(file_offset + got as u64))?;
                    f.read(&mut buf[got..])?
                }
            };
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
            }
            got += n;
        }
        Ok(buf)
    }

    /// Read the whole tensor payload from the GGUF data section.
    pub fn read_tensor(&self, t: &TensorInfo) -> io::Result<Vec<u8>> {
        let len = self.tensor_bytes(t)?;
        self.read_range(self.data_offset + t.offset, len)
    }

    /// Read `rows` rows starting at `row0` of a row-major (ne0 fastest) tensor.
    pub fn read_rows(&self, t: &TensorInfo, row0: u64, rows: u64) -> io::Result<Vec<u8>> {
        let (eb, bb) = type_layout(t.ggml_type)
            .ok_or_else(|| err(format!("unknown ggml type {}", t.ggml_type)))?;
        let ne0 = t.ne(0);
        if ne0 % eb != 0 {
            return Err(err(format!("row length {ne0} is not a multiple of {eb}")));
        }
        let row_bytes = ne0 / eb * bb;
        if row0 + rows > t.n_elements() / ne0 {
            return Err(err("read_rows out of range"));
        }
        self.read_range(self.data_offset + t.offset + row0 * row_bytes, rows * row_bytes)
    }
}
