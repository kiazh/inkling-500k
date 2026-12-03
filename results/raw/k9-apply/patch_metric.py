import re, sys
p = r"C:\Users\kiash\inkling-500k-wt\k9\rust-engine\src\bin\k9-convert.rs"
s = open(p, encoding="utf-8").read()
orig = s

s = s.replace("use std::path::{Path, PathBuf};", "use std::path::{Path, PathBuf};\nuse std::collections::HashMap;", 1)

metric_src = r'''
const ALPHA: [f64; NKV] = [0.3, 0.1, 0.3, 0.1, 0.1, 0.1, 0.5, 0.1];

#[derive(Clone)]
struct MetricLayer { m: Vec<f32>, u: Vec<f32>, ntop: usize }

fn load_metric(path: &Path) -> Result<HashMap<usize, MetricLayer>, Box<dyn std::error::Error>> {
    let all = fs::read(path)?;
    if all.len() < 20 || &all[0..4] != b"K9M1" { return Err("bad K9M1 header".into()); }
    let nl = u32::from_le_bytes(all[4..8].try_into().unwrap()) as usize;
    let nkv = u32::from_le_bytes(all[8..12].try_into().unwrap()) as usize;
    let hd = u32::from_le_bytes(all[12..16].try_into().unwrap()) as usize;
    let ntop = u32::from_le_bytes(all[16..20].try_into().unwrap()) as usize;
    if nkv != NKV || hd != HD { return Err("metric geometry mismatch".into()); }
    let mut off = 20usize;
    let mut out = HashMap::new();
    for _ in 0..nl {
        let layer = u32::from_le_bytes(all[off..off + 4].try_into().unwrap()) as usize; off += 4;
        let m: Vec<f32> = (0..NKV * HD * HD).map(|_| {
            let v = f32::from_le_bytes(all[off..off + 4].try_into().unwrap()); off += 4; v
        }).collect();
        let u: Vec<f32> = (0..NKV * HD * ntop).map(|_| {
            let v = f32::from_le_bytes(all[off..off + 4].try_into().unwrap()); off += 4; v
        }).collect();
        out.insert(layer, MetricLayer { m, u, ntop });
    }
    Ok(out)
}

'''
s = s.replace("fn main() -> Result<(), Box<dyn std::error::Error>> {", metric_src + "fn main() -> Result<(), Box<dyn std::error::Error>> {", 1)

s = s.replace("    let mut qcheck_on = false;", "    let mut qcheck_on = false;\n    let mut metric_path: Option<PathBuf> = None;", 1)
s = s.replace('            "--qcheck" => { qcheck_on = true; i += 1; }',
              '            "--qcheck" => { qcheck_on = true; i += 1; }\n            "--metric" => { metric_path = Some(PathBuf::from(&args[i + 1])); i += 2; }', 1)
s = s.replace("    fs::create_dir_all(&out_dir)?;",
              "    fs::create_dir_all(&out_dir)?;\n    let metrics = match &metric_path { Some(p) => load_metric(p)?, None => HashMap::new() };", 1)
s = s.replace('        println!("slot {slot:02}: {max_keys} keys");',
              '        println!("slot {slot:02}: {max_keys} keys");\n        let met = metrics.get(&slot);', 1)

old_pca = """                let (_val, vecs) = eig_sym(&cov, HD);"""
new_pca = """                if let Some(met) = met {
                    let mm = &met.m[h * HD * HD..(h + 1) * HD * HD];
                    let ct: f64 = (0..HD).map(|d| cov[d * HD + d]).sum::<f64>().max(1e-30);
                    let mt: f64 = (0..HD).map(|d| mm[d * HD + d] as f64).sum::<f64>().max(1e-30);
                    let al = ALPHA[h];
                    for a in 0..HD {
                        for b in 0..HD {
                            cov[a * HD + b] = cov[a * HD + b] / ct + al * (mm[a * HD + b] as f64) / mt;
                        }
                    }
                }
                let (_val, vecs) = eig_sym(&cov, HD);"""
assert old_pca in s
s = s.replace(old_pca, new_pca, 1)

old_lam = """                    lam[h * HD + d] = (0..max_keys).step_by(16)
                        .map(|t| (ys[t * HD + d] as f64).powi(2)).sum::<f64>();"""
new_lam = """                    if let Some(met) = met {
                        let mm = &met.m[h * HD * HD..(h + 1) * HD * HD];
                        let mut l = 0.0f64;
                        for a in 0..HD {
                            for b in 0..HD {
                                l += pc[d * HD + a] as f64 * mm[a * HD + b] as f64 * pc[d * HD + b] as f64;
                            }
                        }
                        lam[h * HD + d] = l;
                    } else {
                        lam[h * HD + d] = (0..max_keys).step_by(16)
                            .map(|t| (ys[t * HD + d] as f64).powi(2)).sum::<f64>();
                    }"""
assert old_lam in s
s = s.replace(old_lam, new_lam, 1)

old_order = """            let mut order: Vec<usize> = (0..HD).collect();
            order.sort_by(|&a, &b| er[b].partial_cmp(&er[a]).unwrap());"""
new_order = """            let mut score = er.clone();
            if let Some(met) = met {
                for d in 0..HD { score[d] *= lam[h * HD + d]; }
                let _ = &met.u;
            }
            let mut order: Vec<usize> = (0..HD).collect();
            order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap());"""
assert old_order in s
s = s.replace(old_order, new_order, 1)

old_ns = """            let ns = sorted[(sorted.len() - 1) * 999 / 1000].max(1e-30);  // p99.9, robust"""
new_ns = """            let ns = sorted[sorted.len() - 1].max(1e-30);  // probe uses max(n)"""
assert old_ns in s
s = s.replace(old_ns, new_ns, 1)

open(p, "w", encoding="utf-8", newline="").write(s)
print("patched", len(orig), "->", len(s))
