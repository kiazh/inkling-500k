// embed-bench: the per-token cost of the token-embedding path on CPU.
// Current path (prefill-chain.rs load_x_ids): Gguf::read_rows(id,1) -> emb_row
// (IQ4_XS dequant) -> rms_norm -> 9216 B upload. This isolates:
//   a) Gguf::read_rows  (File::open + seek + read 1,224 B)
//   b) emb_row (2304 values)
//   c) rms_norm
//   d) raw File::open+seek+read, i.e. the open cost with no gguf wrapper
// CPU only; no GPU.
//
// build: rustc -O -o results/raw/head-audit/embed-bench.exe results/raw/head-audit/embed-bench.rs
#[path = "../../../rust-engine/src/gguf.rs"]
mod gguf;

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 { sign << 31 } else {
            let mut m = man;
            let mut e: i32 = -14;
            while m & 0x400 == 0 { m <<= 1; e -= 1; }
            (sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn emb_row(b: &[u8]) -> Vec<f32> {
    let mut emb = vec![0.0f32; 2304];
    for s in 0..2304 / 256 {
        let b = &b[s * 136..(s + 1) * 136];
        let d = half_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
        let sh = u16::from_le_bytes([b[2], b[3]]);
        for ib in 0..8 {
            let sl = b[4 + ib / 2];
            let ls = (((sl >> (4 * (ib % 2))) & 0xF) as u32) | ((((sh >> (2 * ib)) & 3) as u32) << 4);
            let dl = d * (ls as f64 - 32.0);
            for j in 0..16 {
                let qq = b[8 + ib * 16 + j];
                emb[s * 256 + ib * 32 + j] = (dl * IQ4NL[(qq & 0xF) as usize] as f64) as f32;
                emb[s * 256 + ib * 32 + 16 + j] = (dl * IQ4NL[(qq >> 4) as usize] as f64) as f32;
            }
        }
    }
    emb
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut s = 0.0f64;
    for &v in x { s += (v as f64) * (v as f64); }
    let inv = 1.0 / ((s / x.len() as f64) + eps as f64).sqrt();
    x.iter().zip(w).map(|(&v, &wv)| (v as f64 * inv * wv as f64) as f32).collect()
}

fn pct(v: &mut Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 - 1.0) * p) as usize]
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| r"models\Inkling-2-Mini-UD-IQ2_XXS.gguf".into());
    let g = gguf::Gguf::open(&path).expect("open gguf");
    let t = g.tensor_required("token_embd.weight").expect("token_embd");
    let norm = {
        let b = g.read_tensor(g.tensor_required("token_embd_norm.weight").unwrap()).unwrap();
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>()
    };
    let n = 2000usize;
    let ids: Vec<u32> = (0..n).map(|i| ((i * 7919) % 200058) as u32).collect();
    let row_bytes = 9 * 136usize;

    // a) Gguf::read_rows
    let mut a = Vec::new();
    for &id in &ids {
        let t0 = Instant::now();
        let raw = g.read_rows(t, id as u64, 1).unwrap();
        std::hint::black_box(&raw);
        a.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    // b) dequant
    let raw = g.read_rows(t, 12345, 1).unwrap();
    let mut b = Vec::new();
    for _ in 0..n {
        let t0 = Instant::now();
        let e = emb_row(&raw[..row_bytes]);
        std::hint::black_box(&e);
        b.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    // c) dequant + norm
    let mut c = Vec::new();
    for _ in 0..n {
        let t0 = Instant::now();
        let e = rms_norm(&emb_row(&raw[..row_bytes]), &norm, 1e-6);
        std::hint::black_box(&e);
        c.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    // d) raw open+seek+read 1,224 B (the open is what read_rows pays each call)
    let base = g.data_offset + t.offset;
    let mut d = Vec::new();
    for &id in &ids {
        let t0 = Instant::now();
        let mut f = File::open(&path).unwrap();
        f.seek(SeekFrom::Start(base + id as u64 * 1224)).unwrap();
        let mut buf = [0u8; 1224];
        f.read_exact(&mut buf).unwrap();
        std::hint::black_box(&buf);
        d.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    // e) one open, n positional reads at the real tensor offsets
    let mut f = File::open(&path).unwrap();
    let mut e = Vec::new();
    {
        use std::os::windows::fs::FileExt;
        for &id in &ids {
            let t0 = Instant::now();
            let mut buf = [0u8; 1224];
            f.seek_read(&mut buf, base + id as u64 * 1224).unwrap();
            std::hint::black_box(&buf);
            e.push(t0.elapsed().as_secs_f64() * 1e6);
        }
    }
    // f) one open, n seek+read at the real tensor offsets
    let mut f2 = File::open(&path).unwrap();
    let mut fv = Vec::new();
    for &id in &ids {
        let t0 = Instant::now();
        f2.seek(SeekFrom::Start(base + id as u64 * 1224)).unwrap();
        let mut buf = [0u8; 1224];
        f2.read_exact(&mut buf).unwrap();
        std::hint::black_box(&buf);
        fv.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    // g) the patched Gguf::read_range directly
    let mut gv = Vec::new();
    for &id in &ids {
        let t0 = Instant::now();
        let raw = g.read_range(base + id as u64 * 1224, 1224).unwrap();
        std::hint::black_box(&raw);
        gv.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    println!("embed-bench n={n} row_bytes={row_bytes} (1,224 B = 2304 IQ4_XS values)");
    for (name, v) in [("read_rows(open+seek+read)", &mut a), ("emb_row dequant", &mut b),
                      ("dequant+rms_norm", &mut c), ("raw open+seek+read", &mut d),
                      ("persistent seek_read", &mut e), ("persistent seek+read", &mut fv),
                      ("Gguf::read_range", &mut gv)] {
        let p50 = pct(v, 0.50);
        let p95 = pct(v, 0.95);
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        println!("{name:<26} mean {mean:8.1} us  p50 {p50:8.1}  p95 {p95:8.1}");
    }
    println!("per-token embedding path = read_rows + dequant + norm + 9,216 B upload");
    println!("upload (map_write) is measured in the engine; 9,216 B at PCIe 12.7 GB/s = 0.7 us");
}
