import sys
p = r"C:\Users\kiash\inkling-500k-wt\k9\rust-engine\src\bin\k9-convert.rs"
s = open(p, encoding="utf-8").read()
orig = s

def rep(old, new, count=1):
    global s
    assert old in s, "MISSING: " + old[:80]
    s = s.replace(old, new, count)

# 1. struct
rep("    top: Vec<Vec<usize>>,", "    u: Vec<Vec<f32>>,")

# 2. qcheck qsk
rep("""        let mut qsk = vec![0.0f32; 32];
        for c in 0..32 {
            let mut a = 0.0f32;
            for k in 0..32 { a += k9.s[h][c * 32 + k] * qp[k9.top[h][k]]; }
            qsk[c] = a;
        }""",
"""        let mut t = [0.0f32; 32];
        for k in 0..32 {
            let mut a = 0.0f32;
            for d in 0..HD { a += qp[d] * k9.u[h][d * 32 + k]; }
            t[k] = a;
        }
        let mut qsk = vec![0.0f32; 32];
        for c in 0..32 {
            let mut a = 0.0f32;
            for k in 0..32 { a += k9.s[h][c * 32 + k] * t[k]; }
            qsk[c] = a;
        }""")

# 3. self_check delta
rep("""            for k in 0..32 { delta[k9.top[h][k]] = yvc[k]; }""",
"""            for d in 0..HD {
                let mut a = 0.0f32;
                for k in 0..32 { a += k9.u[h][d * 32 + k] * yvc[k]; }
                delta[d] = a;
            }""")

# 4. self_check n2/z
rep("""            let mut n2 = 0.0f32;
            for k in 0..32 { n2 += r[k9.top[h][k]] * r[k9.top[h][k]]; }""",
"""            let mut z = [0.0f32; 32];
            for k in 0..32 {
                let mut a = 0.0f32;
                for d in 0..HD { a += r[d] * k9.u[h][d * 32 + k]; }
                z[k] = a;
            }
            let mut n2 = 0.0f32;
            for k in 0..32 { n2 += z[k] * z[k]; }""")
rep("for j in 0..32 { a += k9.s[h][k * 32 + j] * (r[k9.top[h][j]] / nd_a); }",
    "for j in 0..32 { a += k9.s[h][k * 32 + j] * (z[j] / nd_a); }")

# 5. self_check delta2
rep("""            let mut delta2 = vec![0.0f32; HD];
            for k in 0..32 {
                let mut a = 0.0f32;
                for c in 0..32 { a += k9.s[h][c * 32 + k] * y2a[c]; }
                delta2[k9.top[h][k]] = a * nd_a;
            }""",
"""            let mut yv2 = [0.0f32; 32];
            for k in 0..32 {
                let mut a = 0.0f32;
                for c in 0..32 { a += k9.s[h][c * 32 + k] * y2a[c]; }
                yv2[k] = a;
            }
            let mut delta2 = vec![0.0f32; HD];
            for d in 0..HD {
                let mut a = 0.0f32;
                for k in 0..32 { a += k9.u[h][d * 32 + k] * yv2[k]; }
                delta2[d] = a * nd_a;
            }""")

# 6. pack local top -> u
rep("        let mut top = vec![Vec::new(); NKV];", "        let mut u = vec![Vec::new(); NKV];")

# 7. pack sketch block
rep("""            let tl = order[..32].to_vec();
            let mut z = vec![0.0f32; max_keys * 32];
            let mut nv = vec![0.0f32; max_keys];
            for t in 0..max_keys {
                let mut a = 0.0f64;
                for k in 0..32 { let v = ys[t * HD + tl[k]] - yh[t * HD + tl[k]]; z[t * 32 + k] = v; a += (v as f64).powi(2); }
                nv[t] = a.sqrt() as f32;
            }""",
"""            let tl = order[..32].to_vec();
            let u_h: Vec<f32> = if let Some(met) = met {
                let mut uu = vec![0.0f32; HD * 32];
                for c in 0..HD {
                    for k in 0..32 {
                        let mut a = 0.0f64;
                        for d in 0..HD {
                            a += pc[c * HD + d] as f64 * met.u[h * HD * 32 + d * 32 + k] as f64;
                        }
                        uu[c * 32 + k] = a as f32;
                    }
                }
                uu
            } else {
                let mut uu = vec![0.0f32; HD * 32];
                for k in 0..32 { uu[tl[k] * 32 + k] = 1.0; }
                uu
            };
            let mut z = vec![0.0f32; max_keys * 32];
            let mut nv = vec![0.0f32; max_keys];
            for t in 0..max_keys {
                let mut a = 0.0f64;
                for k in 0..32 {
                    let mut v = 0.0f64;
                    for c in 0..HD { v += (ys[t * HD + c] - yh[t * HD + c]) as f64 * u_h[c * 32 + k] as f64; }
                    z[t * 32 + k] = v as f32;
                    a += v * v;
                }
                nv[t] = a.sqrt() as f32;
            }""")
rep("            top[h] = tl;", "            u[h] = u_h;")

# 8. K9 construction
rep("            top, s: srot, sq: sqv, vlevels, vcodes, vdec, vbias };",
    "            u, s: srot, sq: sqv, vlevels, vcodes, vdec, vbias };")

# 9. write
rep('    f.write_all(b"K9C1\\0\\0\\0\\0")?;', '    f.write_all(b"K9C2\\0\\0\\0\\0")?;')
rep("""        f.write_all(&(k.top[h].len() as u32).to_le_bytes())?;
        for &x in &k.top[h] { f.write_all(&(x as u32).to_le_bytes())?; }""",
"""        f.write_all(&(32u32).to_le_bytes())?;
        for x in &k.u[h] { f.write_all(&f16(*x).to_le_bytes())?; }""")

# 10. verify local top -> u
rep("    let mut top = vec![Vec::new(); NKV];", "    let mut u = vec![Vec::new(); NKV];")
rep("""        let ln = u32::from_le_bytes(all[off..off + 4].try_into().unwrap()) as usize; off += 4;
        top[h] = (0..ln).map(|_| { let x = u32::from_le_bytes(all[off..off + 4].try_into().unwrap()) as usize; off += 4; x }).collect();""",
"""        let ln = u32::from_le_bytes(all[off..off + 4].try_into().unwrap()) as usize; off += 4;
        u[h] = (0..ln * HD).map(|_| { let x = h16(u16::from_le_bytes(all[off..off + 2].try_into().unwrap())); off += 2; x }).collect();""")

# 11. verify delta
rep("            for k in 0..32 { delta[top[h][k]] = yv[k]; }",
"""            for d in 0..HD {
                let mut a = 0.0f32;
                for k in 0..32 { a += u[h][d * 32 + k] * yv[k]; }
                delta[d] = a;
            }""")

# 12. verify diag block -> simple print
start = s.find("            if t == 0 && h == 0 {")
end = s.find("            for d in 0..HD {", start)
assert start != -1 and end != -1
s = s[:start] + "            if t == 0 && h == 0 { println!(\"  diag t0 h0: U sketch\"); }\n" + s[end:]

# header check
rep("    let mut off = 8 + 12;", "    assert_eq!(&all[0..4], b\"K9C2\");\n    let mut off = 8 + 12;")

open(p, "w", encoding="utf-8", newline="").write(s)
print("patched", len(orig), "->", len(s))
