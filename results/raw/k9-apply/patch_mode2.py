import sys
p = r"C:\Users\kiash\inkling-500k-wt\k9\rust-engine\src\bin\serve-500k.rs"
s = open(p, encoding="utf-8").read()
orig = s

def rep(old, new):
    global s
    assert old in s, "MISSING: " + old[:100]
    s = s.replace(old, new, 1)

# const
rep('    const SCORES_SPV: &[u8] = include_bytes!("../../shaders/attn_scores.spv");',
    '    const SCORES_SPV: &[u8] = include_bytes!("../../shaders/attn_scores.spv");\n'
    '    const K9_SCORES_SPV: &[u8] = include_bytes!("../../shaders/attn_scores_k9.spv");')

# push struct after ScorePush
rep("""    struct ScorePush {
        n_keys: u32, max_keys: u32, n_heads: u32, n_kv_heads: u32, hd: u32,
        extent: u32, scale: f32, tau: f32, query_pos: u32, n_rep: u32,
    }""",
"""    struct ScorePush {
        n_keys: u32, max_keys: u32, n_heads: u32, n_kv_heads: u32, hd: u32,
        extent: u32, scale: f32, tau: f32, query_pos: u32, n_rep: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct K9ScorePush {
        n_keys: u32, max_keys: u32, n_heads: u32, n_kv_heads: u32, hd: u32,
        extent: u32, scale: f32, tau: f32, query_pos: u32, n_rep: u32,
        nscale: [f32; 8],
    }""")

# Attn2 fields
rep("""        max_keys: usize,
        n_blocks_max: usize,
        n_chunks_max: usize,
    }""",
"""        max_keys: usize,
        n_blocks_max: usize,
        n_chunks_max: usize,
        k9_scores: Vec<Option<Pipe>>,
        k9_qproj: Vec<Option<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet, u32)>>,
        k9_nscale: Vec<[f32; 8]>,
    }""")

# new vectors
rep("""            let mut per_layer = Vec::new();
            let mut fused_layer = Vec::new();
            let mut v3_vred = Vec::new();
            let mut v3_fred = Vec::new();
            let mut v3_plane = Vec::new();""",
"""            let mut per_layer = Vec::new();
            let mut fused_layer = Vec::new();
            let mut v3_vred = Vec::new();
            let mut v3_fred = Vec::new();
            let mut v3_plane = Vec::new();
            let mut k9_scores = Vec::new();
            let mut k9_qproj = Vec::new();
            let mut k9_nscale = Vec::new();""")

# skip branch
rep("""                    per_layer.push(None); fused_layer.push(None); v3_vred.push(None); v3_fred.push(None);
                    v3_plane.push(None);
                    continue;""",
"""                    per_layer.push(None); fused_layer.push(None); v3_vred.push(None); v3_fred.push(None);
                    v3_plane.push(None);
                    k9_scores.push(None); k9_qproj.push(None); k9_nscale.push([0.0; 8]);
                    continue;""")

# after q4 ps bind
rep("""                let ps = gpu.pipe(SCORES_SPV, 6, 40)?;
                gpu.bind(&ps, &[&acts.dqc, kb, &acts.drc, &l.rel_bias, &scores, &part]);""",
"""                let ps = gpu.pipe(SCORES_SPV, 6, 40)?;
                gpu.bind(&ps, &[&acts.dqc, kb, &acts.drc, &l.rel_bias, &scores, &part]);
                let mut k9s = None;
                let mut k9q = None;
                if !swa {
                    if let Some(k) = &l.k9 {
                        let ps2 = gpu.pipe(K9_SCORES_SPV, 12, 72)?;
                        gpu.bind(&ps2, &[&k.qp, &k.codes, &k.levels, &k.geom, &k.lvoff,
                                         &k.signs, &k.norms, &k.sq, &acts.drc, &l.rel_bias,
                                         &scores, &part]);
                        k9s = Some(ps2);
                        k9q = Some((k.p_qproj.pipeline, k.p_qproj.layout, k.p_qproj.set,
                                    k.p_qproj.bindings));
                    }
                }
                k9_scores.push(k9s); k9_qproj.push(k9q); k9_nscale.push([0.0; 8]);""")

# Ok Self
rep("""            Ok(Self { scores, part, stats, vpart, cstat, p_stats, p_sred, p_vred, p_fred,
                swa, win: None, per_layer, fused_layer, v3_vred, v3_fred, v3_plane,
                v3, v3_keycap, v3_noff, wsel, max_keys, n_blocks_max, n_chunks_max })""",
"""            Ok(Self { scores, part, stats, vpart, cstat, p_stats, p_sred, p_vred, p_fred,
                swa, win: None, per_layer, fused_layer, v3_vred, v3_fred, v3_plane,
                v3, v3_keycap, v3_noff, wsel, max_keys, n_blocks_max, n_chunks_max,
                k9_scores, k9_qproj, k9_nscale })""")

# dispatch scores
rep("""            gpu.dispatch(cmd, ps, bytemuck::bytes_of(&sp), (((n_keys + 255) / 256) as u32, NKV as u32, 1));
            gpu.barrier(cmd);""",
"""            if let Some(ps2) = self.k9_scores[li].as_ref() {
                let q = self.k9_qproj[li].as_ref().unwrap();
                let qp = Pipe { pipeline: q.0, layout: q.1, set: q.2, bindings: q.3 };
                gpu.dispatch(cmd, &qp, bytemuck::bytes_of(&QProjPush { q0: q0 as u32 }),
                             (NH as u32, 1, 1));
                gpu.barrier(cmd);
                let sp2 = K9ScorePush {
                    n_keys: n_keys as u32, max_keys: self.max_keys as u32,
                    n_heads: NH as u32, n_kv_heads: NKV as u32, hd: HD as u32,
                    extent: EXTENT, scale: 1.0 / (HD as f32).sqrt(), tau,
                    query_pos: qpos, n_rep: 3, nscale: self.k9_nscale[li],
                };
                gpu.dispatch(cmd, ps2, bytemuck::bytes_of(&sp2),
                             (((n_keys + 255) / 256) as u32, NKV as u32, 1));
            } else {
                gpu.dispatch(cmd, ps, bytemuck::bytes_of(&sp), (((n_keys + 255) / 256) as u32, NKV as u32, 1));
            }
            gpu.barrier(cmd);""")

# nscale update after the main load (unique context, not the bench branch)
rep("""        eprintln!("== loading {ckpt_tag} ({ctx} tokens) ==");
        let h2d_pre_ckpt = gpu::h2d();
        let q4_tag = ckpt_tag.strip_suffix("-k9").unwrap_or(ckpt_tag.as_str());
        load_any(&gpu, &chain, &ckpt_dir, q4_tag, ctx)?;
        if k9_serve() { k9_load(&gpu, &mut chain, &ckpt_dir, &ckpt_tag)?; }""",
"""        eprintln!("== loading {ckpt_tag} ({ctx} tokens) ==");
        let h2d_pre_ckpt = gpu::h2d();
        let q4_tag = ckpt_tag.strip_suffix("-k9").unwrap_or(ckpt_tag.as_str());
        load_any(&gpu, &chain, &ckpt_dir, q4_tag, ctx)?;
        if k9_serve() { k9_load(&gpu, &mut chain, &ckpt_dir, &ckpt_tag)?; }
        if k9_serve() {
            for (ii, ll) in chain.layers.iter().enumerate() {
                if let Some(kk) = &ll.k9 { attn2.k9_nscale[ii] = kk.nscale; }
            }
        }""")

open(p, "w", encoding="utf-8", newline="").write(s)
print("patched", len(orig), "->", len(s))
