// V40 dense 40 B V container core: geometry, table I/O, CPU decode, side blob.
//
// One row per (key, KV head): 48 B at 3 bit, 32 B at 2 bit, head-major, the
// bit-plane layout of docs/v40-container.md.  Per layer:
//
//   vcache  320 * max_keys bytes  (4*48 + 4*32), 16-B aligned per head base
//   v40data 542,784 B             (16 u32 header + 8 * 16960 u32 per head)
//
// Side block per head (u32 index):
//   0     R   8192  f16, row d = eigenvector d of Cov(v) (WHT seeded h+1)
//   8192  lv   512  f16, 128 channels x 8 levels, channel-major; 2-bit heads
//                   use 2 u32 per channel (4 levels) and the rest is zero
//   8704  b     64  f16, 128
//   8768  A   8192  f16, A[d][i]: column d = channel, row i = output dim
//
// The Python fitter scripts/v40_pack.py writes exactly this side content
// (minus R, which is generated from the seed) in its .bin; the loader here
// reorders it into the shader layout.
#![allow(dead_code)]

pub const D: usize = 128;
pub const NKV: usize = 8;
pub const VBITS: [u8; 8] = [3, 3, 2, 3, 3, 2, 2, 2];
pub const SIDE_HDR_U32: usize = 16;
pub const HEAD_U32: usize = 41728; // R 8192 + lv 512 + b 64 + A 8192 + 3 * (b+A) 24768
pub const V40_MAGIC: &[u8; 8] = b"V40F0001";
pub const SIDE_MAGIC: &[u8; 8] = b"V40S0001";

pub fn row_u32(h: usize) -> usize { VBITS[h] as usize * 4 }
pub fn row_bytes(h: usize) -> usize { VBITS[h] as usize * 16 }
pub fn codes_per_key() -> usize { (0..NKV).map(row_bytes).sum() }   // 320 bytes
pub fn side_u32() -> usize { SIDE_HDR_U32 + NKV * HEAD_U32 }
pub fn side_bytes() -> usize { side_u32() * 4 }
pub fn head_base(h: usize) -> usize { SIDE_HDR_U32 + h * HEAD_U32 }
pub fn keycap(max_keys: usize) -> usize { max_keys + 8 }
pub fn vcache_bytes(max_keys: usize) -> usize { codes_per_key() * keycap(max_keys) }
pub fn voff(max_keys: usize, h: usize) -> usize {
    (0..h).map(|g| row_u32(g) * keycap(max_keys)).sum()
}

// --------------------------------------------------------------------- f16
pub fn f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x7F_FFFF;
    if exp == 255 { return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 }; }
    let e = exp - 127 + 15;
    if e >= 31 { return sign | 0x7C00; }
    if e <= 0 {
        if e < -10 { return sign; }
        let m = (man | 0x80_0000) >> (1 - e) as u32;
        let h = (m >> 13) as u16;
        let rem = m & 0x1FFF;
        return sign | if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) { h + 1 } else { h };
    }
    let h = ((e as u32) << 10) as u16 | (man >> 13) as u16;
    let rem = man & 0x1FFF;
    sign | if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) { h + 1 } else { h }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 { s } else {
            let mut e2: i32 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
            s | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 { s | (0xff << 23) | (m << 13) }
    else { s | ((e + 127 - 15) << 23) | (m << 13) };
    f32::from_bits(bits)
}

pub fn f16q(x: f32) -> f32 { f16_to_f32(f16_bits(x)) }

// ------------------------------------------------------------------ WHT basis
/// R = D H D / sqrt(128), symmetric and self-inverse; seed h+1 matches
/// oscar_probe.wht_R / attn-ports::rotate.  Row-major: y[d] = sum_c v[c] R[d][c].
pub fn wht_r(seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x1234_5678);
    let mut s = [1.0f32; D];
    for i in 0..D {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s[i] = if x & 1 == 0 { 1.0 } else { -1.0 };
    }
    let inv = 1.0f32 / (D as f32).sqrt();
    let mut r = vec![0.0f32; D * D];
    for d in 0..D {
        for c in 0..D {
            let h = if ((d & c).count_ones() & 1) == 0 { 1.0 } else { -1.0 };
            r[d * D + c] = s[d] * h * s[c] * inv;
        }
    }
    r
}

// ------------------------------------------------------------------- packing
/// (n,128) codes -> (n, bits*16) bytes, plane k = 4 little-endian u32.
pub fn pack_planes(codes: &[u8], n: usize, bits: usize) -> Vec<u8> {
    let mut out = vec![0u8; n * bits * 16];
    for j in 0..n {
        for k in 0..bits {
            for w in 0..4 {
                let mut acc = 0u32;
                for b in 0..32 {
                    let c = codes[j * D + w * 32 + b] as u32;
                    acc |= ((c >> k) & 1) << b;
                }
                let o = j * bits * 16 + k * 16 + w * 4;
                out[o..o + 4].copy_from_slice(&acc.to_le_bytes());
            }
        }
    }
    out
}

pub fn unpack_planes(rows: &[u8], n: usize, bits: usize) -> Vec<u8> {
    let mut c = vec![0u8; n * D];
    for j in 0..n {
        for k in 0..bits {
            for w in 0..4 {
                let o = j * bits * 16 + k * 16 + w * 4;
                let acc = u32::from_le_bytes(rows[o..o + 4].try_into().unwrap());
                for b in 0..32 {
                    c[j * D + w * 32 + b] |= (((acc >> b) & 1) as u8) << k;
                }
            }
        }
    }
    c
}

// ------------------------------------------------------------------- CPU read
#[derive(Clone)]
pub struct HeadFit {
    pub lv: Vec<f32>,   // 128 * nlev, channel-major
    pub b: Vec<f32>,    // 128
    pub a: Vec<f32>,    // 128 * 128, a[i*128 + d]: row i = out dim, col d = channel
    pub pre: Vec<(Vec<f32>, Vec<f32>)>,   // NPRE replay decoders (b, A)
}
pub const NPRE: usize = 3;

/// One row, the exact arithmetic of attn_fused_reduce_v40.comp in f32:
/// y[i] = b[i] + sum_d A[d][i] * lv[d][code[d]].
pub fn decode_row(fit: &HeadFit, bits: usize, code: &[u8], out: &mut [f32; D]) {
    let nlev = 1usize << bits;
    let mut u = [0.0f32; D];
    for d in 0..D { u[d] = fit.lv[d * nlev + code[d] as usize]; }
    for i in 0..D {
        let mut s = 0.0f32;
        for d in 0..D { s += fit.a[i * D + d] * u[d]; }
        out[i] = fit.b[i] + s;
    }
}

// ---------------------------------------------------------------- file reader
/// Parse a scripts/v40_pack.py .bin: 64 B header, then per head
/// [bits,n,row_bytes,side_bytes][b,A,lv][rows].
pub struct Bin40 {
    pub n_keys: usize,
    pub fits: Vec<HeadFit>,
    pub codes: Vec<Vec<u8>>,   // n_keys * 128 per head
    pub rows: Vec<Vec<u8>>,    // n_keys * row_bytes per head, as stored
}

pub fn load_bin(path: &std::path::Path) -> Result<Bin40, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < 64 || &b[0..8] != b"V40C0001" { return Err("not a V40C0001 file".into()); }
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let n_keys = u(12);
    let nheads = u(16);
    if nheads != NKV { return Err(format!("heads {nheads} != {NKV}")); }
    let offs: Vec<usize> = (0..9).map(|i| u(24 + 4 * i)).collect();
    let mut fits = Vec::new();
    let mut codes = Vec::new();
    let mut rows = Vec::new();
    for h in 0..NKV {
        let o = offs[h];
        let bits = u(o);
        let n = u(o + 4);
        let rowb = u(o + 8);
        let sideb = u(o + 12);
        let nlev = 1usize << bits;
        if bits != VBITS[h] as usize || n != n_keys || rowb != row_bytes(h)
            || sideb != 256 + 32768 + D * nlev * 2 + NPRE * (256 + 32768) {
            return Err(format!("head {h}: geometry mismatch"));
        }
        let mut fit = HeadFit { lv: vec![0.0; D * nlev], b: vec![0.0; D], a: vec![0.0; D * D], pre: Vec::new() };
        let s = o + 16;
        for i in 0..D { fit.b[i] = f16_to_f32(u16::from_le_bytes(b[s + 2 * i..s + 2 * i + 2].try_into().unwrap())); }
        let sa = s + 256;
        for i in 0..D * D { fit.a[i] = f16_to_f32(u16::from_le_bytes(b[sa + 2 * i..sa + 2 * i + 2].try_into().unwrap())); }
        let sl = sa + 32768;
        for i in 0..D * nlev { fit.lv[i] = f16_to_f32(u16::from_le_bytes(b[sl + 2 * i..sl + 2 * i + 2].try_into().unwrap())); }
        // replay decoders, same order the append kernel uses
        let mut pre = Vec::new();
        for k in 0..NPRE {
            let o2 = sl + 2 * D * nlev + k * (256 + 2 * D * D);
            let mut pb = vec![0.0f32; D];
            let mut pa = vec![0.0f32; D * D];
            for i in 0..D { pb[i] = f16_to_f32(u16::from_le_bytes(b[o2 + 2 * i..o2 + 2 * i + 2].try_into().unwrap())); }
            for i in 0..D * D { pa[i] = f16_to_f32(u16::from_le_bytes(b[o2 + 256 + 2 * i..o2 + 256 + 2 * i + 2].try_into().unwrap())); }
            pre.push((pb, pa));
        }
        fit.pre = pre;
        let r = s + sideb;
        rows.push(b[r..r + n * rowb].to_vec());
        codes.push(unpack_planes(&b[r..r + n * rowb], n, bits));
        fits.push(fit);
    }
    Ok(Bin40 { n_keys, fits, codes, rows })
}

// ------------------------------------------------------------- side blob build
pub fn hex32(w: u32, out: &mut Vec<u8>) { out.extend_from_slice(&w.to_le_bytes()); }
pub fn hex16(v: f32, out: &mut Vec<u8>) { out.extend_from_slice(&f16_bits(v).to_le_bytes()); }

/// Build the 542,784 B per-layer side buffer the two shaders bind, for a cache
/// of `max_keys` rows.  `fits` must be the 8 calibrated heads.
pub fn build_side(fits: &[HeadFit], max_keys: usize) -> Vec<u8> {
    assert_eq!(fits.len(), NKV);
    let mut out = Vec::with_capacity(side_bytes());
    for h in 0..NKV { hex32(voff(max_keys, h) as u32, &mut out); }   // words 0..7  voff
    for h in 0..NKV { hex32(row_u32(h) as u32, &mut out); }          // words 8..15 stride
    assert_eq!(out.len(), SIDE_HDR_U32 * 4);
    for h in 0..NKV {
        let bits = VBITS[h] as usize;
        let nlev = 1usize << bits;
        let r = wht_r(h as u64 + 1);
        for v in &r { hex16(*v, &mut out); }                       // R   8192 u32
        let lv_u32 = 4 * D;                                        // always 512
        let lv0 = out.len();
        for d in 0..D { for k in 0..nlev { hex16(fits[h].lv[d * nlev + k], &mut out); } }
        out.resize(lv0 + lv_u32 * 4, 0);                           // zero pad 2-bit
        for i in 0..D { hex16(fits[h].b[i], &mut out); }            // b     64 u32
        for i in 0..D * D { hex16(fits[h].a[i], &mut out); }         // A   8192 u32
        for k in 0..NPRE {
            let (pb, pa) = &fits[h].pre[k];
            for i in 0..D { hex16(pb[i], &mut out); }
            for i in 0..D * D { hex16(pa[i], &mut out); }
        }
        assert_eq!(out.len(), (head_base(h) + HEAD_U32) * 4);
    }
    assert_eq!(out.len(), side_bytes());
    out
}
