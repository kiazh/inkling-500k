// v3-convert: build the 48 B V container from an existing q4 checkpoint.
//
// IMPORTANT, measured: a post-hoc conversion can only approximate the q4 V that
// is already in the checkpoint.  On the 16K dump this arm measures
// mean 9.9564% / p99 23.035 / worst 43.964 vs the q4 joint 8.1395 / 21.374 /
// 42.990 -- a quality regression.  The 7.042 arm needs the *pre-quantisation*
// f32 V at write time (see the v3 append kernel); the side data fitted here can
// still be used as the calibration for such a run.
//
// Usage:
//   v3-convert --dir results/raw/prefill-chain --tag c30 --keys 16384
//              [--slots 0,1,...,23] [--out same-dir]
//
// Reads kv48-<tag>-sNN.bin (header + K + V + optional history), writes
// kv48-<tag>-sNN.v3 (header + side blob + 48 B V rows).

#[path = "../v3_core.rs"]
mod v3;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use v3::*;

const HIST_BYTES: usize = (3 * 1024 * 4) * 2 + (3 * 2304 * 4) * 2; // 79,872

fn read_ckpt_payload(path: &Path) -> Vec<u8> {
    let all = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    if all.len() < 32 || &all[0..8] != b"INKP48\0\0" {
        panic!("{}: bad part header", path.display());
    }
    let total = u64::from_le_bytes(all[8..16].try_into().unwrap()) as usize;
    assert_eq!(all.len() - 32, total, "{}: payload size", path.display());
    all[32..].to_vec()
}

/// q4_0 row (80 B: 4 x [d:f16][16 qs][2 pad]) -> 128 f32, natural dim order.
fn deq_row(row: &[u8], out: &mut [f32]) {
    for b in 0..4 {
        let o = b * 20;
        let d = f16_to_f32(u16::from_le_bytes([row[o], row[o + 1]]));
        for j in 0..16 {
            let byte = row[o + 2 + j];
            out[b * 32 + j] = d * ((byte & 15) as i32 - 8) as f32;
            out[b * 32 + j + 16] = d * ((byte >> 4) as i32 - 8) as f32;
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut dir = PathBuf::from("../results/raw/prefill-chain");
    let mut tag = "c30".to_string();
    let mut out_dir: Option<PathBuf> = None;
    let mut keys_limit = 0usize;
    let mut from_f32 = false;
    let mut slots: Vec<usize> = (0..24).collect();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dir" => dir = PathBuf::from(args.next().unwrap()),
            "--tag" => tag = args.next().unwrap(),
            "--out" => out_dir = Some(PathBuf::from(args.next().unwrap())),
            "--keys" => keys_limit = args.next().unwrap().parse().unwrap(),
            "--from-f32" => from_f32 = true,
            "--slots" => {
                slots = args.next().unwrap().split(',')
                    .filter_map(|s| s.trim().parse().ok()).collect();
            }
            other => panic!("unknown arg {other}"),
        }
    }
    let out_dir = out_dir.unwrap_or_else(|| dir.clone());
    fs::create_dir_all(&out_dir).unwrap();
    let t_all = Instant::now();
    for &slot in &slots {
        let name = format!("kv48-{tag}-s{slot:02}.bin");
        let t0 = Instant::now();
        let (n_keys, old_max, p, cap) = if from_f32 {
            let cname = format!("v3-{tag}-s{slot:02}.f32");
            let b = fs::read(dir.join(&cname)).unwrap_or_else(|e| panic!("{cname}: {e}"));
            assert_eq!(&b[0..8], b"V3F32001", "{cname}: bad header");
            let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
            let nk = u(16);
            let maxk = u(20);
            assert_eq!(u(12), NKV, "{cname}: heads");
            assert_eq!(b.len(), 40 + NKV * nk * 128 * 4, "{cname}: size");
            println!("slot {slot:02}: {cname} f32 capture n_keys {nk} max_keys {maxk}");
            (nk, maxk, Vec::new(), Some(b[40..].to_vec()))
        } else {
            let path = dir.join(&name);
            let p = read_ckpt_payload(&path);
            let hist = if slot == 11 || slot == 17 { 0 } else { HIST_BYTES };
            let kv = (p.len() - hist) / 2;
            let old_max = kv / (NKV * 80);
            let n_keys = if keys_limit > 0 { keys_limit.min(old_max) } else { old_max };
            println!("slot {slot:02}: {name} old_max {old_max} encode {n_keys}");
            (n_keys, old_max, p, None)
        };
        let keycap = keycap(n_keys);
        let noff = noff(n_keys);
        let blob_u32 = SIDE_U32 + 8 * keycap + 8 * noff + 64 * keycap;
        let mut blob = vec![0u8; blob_u32 * 4];
        let mut vrows = vec![0u8; NKV * n_keys * V3_ROW];
        let fit_idx: Vec<usize> = (0..n_keys).step_by(8).collect();
        let vbase = NKV * old_max * 80; // V starts after all K heads
        for h in 0..NKV {
            // gather this head's V rows: f32 capture, or q4 -> f32
            let mut src = vec![0.0f32; n_keys * D];
            if let Some(cap) = &cap {
                let o = h * n_keys * 128 * 4;
                for j in 0..n_keys * D {
                    src[j] = f32::from_le_bytes(cap[o + j * 4..o + j * 4 + 4].try_into().unwrap());
                }
            } else {
                for j in 0..n_keys {
                    let o = vbase + (h * old_max + j) * 80;
                    deq_row(&p[o..o + 80], &mut src[j * D..j * D + D]);
                }
            }
            let (fit, codes, pcode, kcode) = fit_head(&src, n_keys, &fit_idx, 0.05, TableFmt::F16);
            // fixed side block, with this head's list geometry
            let mut side = side_head_bytes(&fit);
            side[35344..35348].copy_from_slice(&(n_keys as u32).to_le_bytes());
            side[35348..35352].copy_from_slice(&(fit.sel.len() as u32).to_le_bytes());
            side[35352..35356].copy_from_slice(&((h * keycap) as u32).to_le_bytes());
            side[35356..35360].copy_from_slice(&((h * noff) as u32).to_le_bytes());
            blob[h * 8840 * 4..h * 8840 * 4 + side.len()].copy_from_slice(&side);
            // key list
            let kb = SIDE_U32 + h * keycap;
            for (i, &k) in fit.sel.iter().enumerate() {
                blob[(kb + i) * 4..(kb + i) * 4 + 4].copy_from_slice(&k.to_le_bytes());
            }
            // chunk offsets
            let ob = SIDE_U32 + 8 * keycap + h * noff;
            let offs = chunk_offsets(&fit.sel, n_keys, 2048);
            for (i, &o) in offs.iter().enumerate().take(noff) {
                blob[(ob + i) * 4..(ob + i) * 4 + 4].copy_from_slice(&o.to_le_bytes());
            }
            // sparse plane codes
            let pb = SIDE_U32 + 8 * keycap + 8 * noff + h * keycap * 8;
            for (i, _) in fit.sel.iter().enumerate() {
                let packed = pack2(&kcode[i * D..i * D + D], D);
                blob[(pb + i * 8) * 4..(pb + i * 8) * 4 + 32].copy_from_slice(&packed);
            }
            // the 48 B row
            for j in 0..n_keys {
                let o = (h * n_keys + j) * V3_ROW;
                let b = &mut vrows[o..o + V3_ROW];
                b[0..32].copy_from_slice(&pack2(&codes[j * D..j * D + D], D));
                b[32..48].copy_from_slice(&pack2(&pcode[j * V3_PLANE_M..j * V3_PLANE_M + V3_PLANE_M], V3_PLANE_M));
            }
            println!("  head {h}: {} selected, {:.1} s", fit.sel.len(), t0.elapsed().as_secs_f64());
        }
        // file
        let mut file = Vec::with_capacity(32 + blob.len() + vrows.len());
        file.extend_from_slice(V3_MAGIC);
        for x in [1u32, NKV as u32, n_keys as u32, keycap as u32, noff as u32, blob.len() as u32] {
            file.extend_from_slice(&x.to_le_bytes());
        }
        file.extend_from_slice(&blob);
        file.extend_from_slice(&vrows);
        let oname = format!("kv48-{tag}-s{slot:02}.v3");
        fs::write(out_dir.join(&oname), &file).unwrap();
        println!("  wrote {oname} {:.2} MB  [{:.1} s]",
            file.len() as f64 / 1e6, t0.elapsed().as_secs_f64());
    }
    println!("total {:.1} s", t_all.elapsed().as_secs_f64());
}
