// attn4k-test: online-softmax attention over 4096 q4_0 KV keys, one query.
// Validates the 4K-capable kernel against a CPU reference and measures its
// latency and effective KV bandwidth. K/V are deterministic; the relative-bias
// table is the real blk.0 tensor from the GGUF.

use anyhow::{bail, Result};
use ash::vk;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const ATTN_ONLINE_SPV: &[u8] = include_bytes!("../../shaders/attn_online.spv");
const ATTN_FAST_SPV: &[u8] = include_bytes!("../../shaders/attn_fast.spv");
const ATTN_FAST_COMBINE_SPV: &[u8] = include_bytes!("../../shaders/attn_fast_combine.spv");
const ATTN_FAST_B_SPV: &[u8] = include_bytes!("../../shaders/attn_fast_b.spv");
const ATTN_FAST_SMEM_SPV: &[u8] = include_bytes!("../../shaders/attn_fast_smem.spv");
const ATTN_FAST3_SPV: &[u8] = include_bytes!("../../shaders/attn_fast3.spv");
const REL_BIAS_TABLE_SPV: &[u8] = include_bytes!("../../shaders/rel_bias_table.spv");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FastPush {
    n_keys: u32,
    max_keys: u32,
    n_heads: u32,
    n_kv_heads: u32,
    hd: u32,
    window: u32,
    extent: u32,
    scale: f32,
    query_pos: u32,
    tau: f32,
    chunk_start: u32,
    chunk_keys: u32,
    n_chunks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CombinePush {
    n_chunks: u32,
    n_heads: u32,
    hd: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BiasTablePush {
    n_heads: u32,
    extent: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnPush {
    n_keys: u32,
    max_keys: u32,
    n_heads: u32,
    n_kv_heads: u32,
    hd: u32,
    window: u32,
    extent: u32,
    scale: f32,
    query_pos: u32,
    tau: f32,
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut m = man;
            let mut e: i32 = -14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - e);
        let mut h = (m >> 13) as u16;
        let rem = m & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = ((e as u32) << 10) as u16 | (man >> 13) as u16;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h
}

fn q4_quantize(x: &[f32]) -> Vec<u8> {
    assert!(x.len() % 32 == 0);
    let mut out = vec![0u8; x.len() / 32 * 20];
    for b in 0..x.len() / 32 {
        let mut amax = 0.0f32;
        let mut mx = 0.0f32;
        for j in 0..32 {
            let v = x[b * 32 + j];
            let a = v.abs();
            if amax < a {
                amax = a;
                mx = v;
            }
        }
        let d = mx / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dh = f32_to_half(d).to_le_bytes();
        let dst = &mut out[b * 20..(b + 1) * 20];
        dst[0] = dh[0];
        dst[1] = dh[1];
        for j in 0..16 {
            let q0 = (x[b * 32 + j] * id + 8.5) as i32;
            let q1 = (x[b * 32 + j + 16] * id + 8.5) as i32;
            let q0 = q0.clamp(0, 15) as u8;
            let q1 = q1.clamp(0, 15) as u8;
            dst[2 + j] = q0 | (q1 << 4);
        }
    }
    out
}

fn cache_vec(cache: &[u8], kv: usize, max_keys: usize, key: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 128];
    for blk in 0..4 {
        let b = &cache[((kv * max_keys + key) * 4 + blk) * 20..((kv * max_keys + key) * 4 + blk + 1) * 20];
        let d = half_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..16 {
            let q = b[2 + j];
            out[blk * 32 + j] = d * ((q & 0xf) as i32 - 8) as f32;
            out[blk * 32 + 16 + j] = d * ((q >> 4) as i32 - 8) as f32;
        }
    }
    out
}

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let n_keys: usize = std::env::args()
        .position(|a| a == "--keys")
        .and_then(|i| std::env::args().nth(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let n_heads = 24usize;
    let n_kv = 8usize;
    let hd = 128usize;
    let n_rep = n_heads / n_kv;
    let extent = 1024usize;
    let window: u32 = std::env::args()
        .position(|a| a == "--window")
        .and_then(|i| std::env::args().nth(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let fast = std::env::args().any(|a| a == "--fast");
    let bias_table = std::env::args().any(|a| a == "--bias-table");
    let smem = std::env::args().any(|a| a == "--smem");
    let fast3 = std::env::args().any(|a| a == "--fast3");
    let chunk_keys: usize = std::env::args()
        .position(|a| a == "--chunk")
        .and_then(|i| std::env::args().nth(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let gguf = Gguf::open(&model)?;
    let t = gguf.tensor_required("blk.0.attn_rel_bias.weight")?;
    let rb_raw = gguf.read_tensor(t)?;
    let rel_bias = bytes_to_f32(&rb_raw);
    if rel_bias.len() != 16 * extent {
        bail!("rel bias length {}", rel_bias.len());
    }

    let mut seed = 0x1234_5678_9abc_def0u64;
    let q: Vec<f32> = (0..n_heads * hd).map(|_| rnd(&mut seed)).collect();
    let r: Vec<f32> = (0..n_heads * 16).map(|_| rnd(&mut seed)).collect();
    let sink: Vec<f32> = (0..n_heads).map(|_| rnd(&mut seed) * 2.0).collect();
    let mut kcache = vec![0u8; n_kv * n_keys * 4 * 20];
    let mut vcache = vec![0u8; n_kv * n_keys * 4 * 20];
    let mut buf = vec![0.0f32; hd];
    for kv in 0..n_kv {
        for key in 0..n_keys {
            for v in buf.iter_mut() {
                *v = rnd(&mut seed);
            }
            let q4 = q4_quantize(&buf);
            kcache[((kv * n_keys + key) * 4 * 20)..((kv * n_keys + key + 1) * 4 * 20)]
                .copy_from_slice(&q4);
            for v in buf.iter_mut() {
                *v = rnd(&mut seed);
            }
            let q4 = q4_quantize(&buf);
            vcache[((kv * n_keys + key) * 4 * 20)..((kv * n_keys + key + 1) * 4 * 20)]
                .copy_from_slice(&q4);
        }
    }

    // CPU reference.
    let tau = 1.0f64;
    let mut want = vec![0.0f64; n_heads * hd];
    for h in 0..n_heads {
        let kv = h / n_rep;
        let mut scores: Vec<f64> = Vec::new();
        let mut keys: Vec<usize> = Vec::new();
        for s in 0..n_keys {
            let d = (n_keys - 1) - s;
            if window > 0 && d >= window as usize {
                continue;
            }
            let kvec = cache_vec(&kcache, kv, n_keys, s);
            let mut sc = 0.0f64;
            for c in 0..hd {
                sc += q[h * hd + c] as f64 * kvec[c] as f64;
            }
            sc *= 1.0 / (hd as f64).sqrt();
            let dd = d.min(extent);
            if dd < extent {
                for j in 0..16 {
                    sc += rel_bias[j + 16 * dd] as f64 * r[h * 16 + j] as f64;
                }
            }
            scores.push(sc * tau);
            keys.push(s);
        }
        let m = scores.iter().fold(sink[h] as f64, |a, b| a.max(*b));
        let mut den = (sink[h] as f64 - m).exp();
        for s in &scores { den += (s - m).exp(); }
        for (i, s) in scores.iter().enumerate() {
            let p = (s - m).exp() / den;
            let vvec = cache_vec(&vcache, kv, n_keys, keys[i]);
            for c in 0..hd {
                want[h * hd + c] += p * vvec[c] as f64;
            }
        }
    }

    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let dq = mk((n_heads * hd * 4) as u64)?;
    let dk = mk(kcache.len() as u64)?;
    let dv = mk(vcache.len() as u64)?;
    let dr = mk((n_heads * 16 * 4) as u64)?;
    let drb = mk((16 * extent * 4) as u64)?;
    let dsink = mk((n_heads * 4) as u64)?;
    let dout = mk((n_heads * hd * 4) as u64)?;
    gpu.upload(&dq, &f32_bytes(&q))?;
    gpu.upload(&dk, &kcache)?;
    gpu.upload(&dv, &vcache)?;
    gpu.upload(&dr, &f32_bytes(&r))?;
    gpu.upload(&drb, &f32_bytes(&rel_bias))?;
    gpu.upload(&dsink, &f32_bytes(&sink))?;
    let p = gpu.pipe(ATTN_ONLINE_SPV, 7, 40)?;
    gpu.bind(&p, &[&dq, &dk, &dv, &dr, &drb, &dsink, &dout]);
    let n_chunks = (n_keys + chunk_keys - 1) / chunk_keys;
    let dpart = mk((n_heads * n_chunks * 4 * 130 * 4) as u64)?;
    let p_fast = gpu.pipe(ATTN_FAST_SPV, 6, 52)?;
    let p_comb = gpu.pipe(ATTN_FAST_COMBINE_SPV, 3, 12)?;
    gpu.bind(&p_fast, &[&dq, &dk, &dv, &dr, &drb, &dpart]);
    gpu.bind(&p_comb, &[&dpart, &dsink, &dout]);
    let dbt = mk((n_heads * (extent + 1) * 4) as u64)?;
    let p_bt = gpu.pipe(REL_BIAS_TABLE_SPV, 3, 8)?;
    gpu.bind(&p_bt, &[&drb, &dr, &dbt]);
    let p_fast_b = gpu.pipe(ATTN_FAST_B_SPV, 6, 52)?;
    gpu.bind(&p_fast_b, &[&dq, &dk, &dv, &dr, &dbt, &dpart]);
    let p_fast_smem = gpu.pipe(ATTN_FAST_SMEM_SPV, 6, 52)?;
    gpu.bind(&p_fast_smem, &[&dq, &dk, &dv, &dr, &drb, &dpart]);
    let fpush = FastPush {
        n_keys: n_keys as u32,
        max_keys: n_keys as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv as u32,
        hd: hd as u32,
        window,
        extent: extent as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        query_pos: (n_keys - 1) as u32,
        tau: 1.0,
        chunk_start: 0,
        chunk_keys: chunk_keys as u32,
        n_chunks: n_chunks as u32,
    };
    let cpush = CombinePush { n_chunks: n_chunks as u32, n_heads: n_heads as u32, hd: hd as u32 };
    let push = AttnPush {
        n_keys: n_keys as u32,
        max_keys: n_keys as u32,
        n_heads: n_heads as u32,
        n_kv_heads: n_kv as u32,
        hd: hd as u32,
        window,
        extent: extent as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        query_pos: (n_keys - 1) as u32,
        tau: 1.0,
    };
    let bytes = (kcache.len() + vcache.len()) as f64;
    let mut times = Vec::new();
    let mut got = Vec::new();
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        if fast {
            gpu.run(|cmd| {
                if bias_table {
                    gpu.dispatch(cmd, &p_bt, bytemuck::bytes_of(&BiasTablePush { n_heads: n_heads as u32, extent: extent as u32 }),
                        (((n_heads * (extent + 1) + 63) / 64) as u32, 1, 1));
                    gpu.barrier(cmd);
                    gpu.dispatch(cmd, &p_fast_b, bytemuck::bytes_of(&fpush), ((n_heads * n_chunks) as u32, 1, 1));
                } else if smem {
                    gpu.dispatch(cmd, &p_fast_smem, bytemuck::bytes_of(&fpush), ((n_heads * n_chunks) as u32, 1, 1));
                } else {
                    gpu.dispatch(cmd, &p_fast, bytemuck::bytes_of(&fpush), ((n_heads * n_chunks) as u32, 1, 1));
                }
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p_comb, bytemuck::bytes_of(&cpush), (n_heads as u32, 1, 1));
            })?;
        } else {
            gpu.run(|cmd| {
                gpu.dispatch(cmd, &p, bytemuck::bytes_of(&push), (n_heads as u32, 1, 1));
            })?;
        }
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        got = bytes_to_f32(&gpu.download(&dout, (n_heads * hd * 4) as u64)?);
    }
    let mut max_abs = 0.0f64;
    let mut peak = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        max_abs = max_abs.max((*g as f64 - *w).abs());
        peak = peak.max(w.abs());
    }
    let ms = times.iter().cloned().fold(f64::INFINITY, f64::min);
    println!("== attn4k: keys={n_keys} window={window} heads={n_heads} mode={} chunks={n_chunks} ==",
        if fast { "fast" } else { "online" });
    println!(
        "cpu-vs-gpu max_abs={max_abs:.3e} rel_peak={:.3e}",
        max_abs / peak.max(1e-12)
    );
    println!(
        "gpu {ms:.3} ms (best of 5), KV {:.2} MiB, {:.1} GB/s",
        bytes / (1u64 << 20) as f64,
        bytes / (ms * 1e6)
    );
    if max_abs > 5e-4 {
        bail!("attention mismatch");
    }
    println!("RESULT: PASS");
    Ok(())
}
