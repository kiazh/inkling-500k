// v40-test: CPU gate for the dense 40 B V container, engine-side.
//
//   cargo run --release --bin v40-test -- results/raw/v40/v40r3-16k-l5.bin \
//        results/raw/kv16-16k/dump/l5_v.bin
//
// Decodes every row from the container bytes with v40_core::decode_row (the
// same arithmetic as attn_fused_reduce_v40.comp) and prints the per-head
// relative row error, which must reproduce scripts/v40_pack.py's "recon"
// column (12.690 / 14.474 / 27.147 / 15.469 / 14.398 / 28.190 / 28.546 /
// 23.708 for the 3-round fit).  Also checks the pack/unpack round trip.
#[path = "v40_core.rs"]
mod v40;

use std::path::PathBuf;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let bin = PathBuf::from(args.next().unwrap_or_else(|| "results/raw/v40/v40r3-16k-l5.bin".into()));
    let vf32 = PathBuf::from(args.next().unwrap_or_else(|| "results/raw/kv16-16k/dump/l5_v.bin".into()));

    let b = v40::load_bin(&bin)?; let (n, fits, codes) = (b.n_keys, &b.fits, &b.codes);
    println!("{}: {} keys, {} heads, {} B side, {} B rows",
        bin.display(), n, fits.len(), v40::side_bytes(), v40::codes_per_key() * n);
    for h in 0..v40::NKV {
        if v40::unpack_planes(&v40::pack_planes(&codes[h], n, v40::VBITS[h] as usize), n, v40::VBITS[h] as usize) != codes[h] {
            return Err(format!("head {h}: plane round trip"));
        }
    }
    println!("bit-plane round trip: 8/8 heads exact");

    // f16 V dump: (keys, 8, 128) little-endian f16, head-major inside a key.
    let raw = std::fs::read(&vf32).map_err(|e| format!("{}: {e}", vf32.display()))?;
    let nkv_t = raw.len() / (v40::NKV * v40::D * 2);
    if nkv_t < n { return Err(format!("V has {nkv_t} keys, container {n}")); }
    let rd = |j: usize, h: usize, d: usize| -> f32 {
        let o = (j * v40::NKV + h) * v40::D * 2 + d * 2;
        v40::f16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]))
    };
    let mut worst = 0.0f64;
    for h in 0..v40::NKV {
        let bits = v40::VBITS[h] as usize;
        let mut acc = 0.0f64;
        let mut y = [0.0f32; v40::D];
        for j in 0..n {
            v40::decode_row(&fits[h], bits, &codes[h][j * v40::D..j * v40::D + v40::D], &mut y);
            let mut e = 0.0f64;
            for d in 0..v40::D {
                let t = rd(j, h, d) as f64;
                e += (y[d] as f64 - t) * (y[d] as f64 - t);
            }
            acc += e.sqrt() / (v40::D as f64).sqrt();
        }
        let m = 100.0 * acc / n as f64;
        worst = worst.max(m);
        println!("  kv{h} {}-bit  recon {m:7.3}%  (python 3-round fit, same recipe)", bits);
    }
    println!("worst head {worst:.3}%  (docs/v40-container.md section 5: 12.690..28.546)");

    let mk = 500_000usize;
    println!("\n500K geometry: vcache {} B/layer ({:.3} MB), side {} B ({:.1} KB), keycap {}",
        v40::vcache_bytes(mk), v40::vcache_bytes(mk) as f64 / 1e6,
        v40::side_bytes(), v40::side_bytes() as f64 / 1e3, v40::keycap(mk));
    println!("  voff[8] = {:?}", (0..v40::NKV).map(|h| v40::voff(mk, h)).collect::<Vec<_>>());
    println!("  row_u32[8] = {:?}  (48/32 B rows)",
        (0..v40::NKV).map(v40::row_u32).collect::<Vec<_>>());
    Ok(())
}
