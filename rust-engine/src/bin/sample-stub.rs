// sample-stub: logits-only sampling primitives for the engine.
// Not connected to the output head yet; this is the CPU-side sampler contract.
//
// Implements greedy, temperature softmax, top-k, top-p, and a deterministic LCG
// draw. The self-test runs on a fixed logit vector.

use anyhow::{bail, Result};

fn softmax(logits: &[f32], temp: f32) -> Vec<f64> {
    let t = temp.max(1e-6) as f64;
    let m = logits.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v as f64 / t));
    let mut e: Vec<f64> = logits.iter().map(|&v| ((v as f64 / t) - m).exp()).collect();
    let z: f64 = e.iter().sum();
    for v in &mut e {
        *v /= z;
    }
    e
}

fn greedy(logits: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best
}

fn top_k(probs: &[f64], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap().then(a.cmp(&b)));
    idx.truncate(k.min(probs.len()));
    idx
}

fn top_p(probs: &[f64], p: f64) -> Vec<usize> {
    let idx = top_k(probs, probs.len());
    let mut out = Vec::new();
    let mut cum = 0.0;
    for i in idx {
        out.push(i);
        cum += probs[i];
        if cum >= p {
            break;
        }
    }
    out
}

fn lcg_draw(probs: &[f64], seed: &mut u64) -> usize {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*seed >> 11) as f64) / ((1u64 << 53) as f64);
    let mut cum = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cum += p;
        if u < cum {
            return i;
        }
    }
    probs.len() - 1
}

fn main() -> Result<()> {
    let logits = [1.0f32, 3.0, 2.0, 0.5, -1.0];
    let probs = softmax(&logits, 1.0);
    let sum: f64 = probs.iter().sum();
    let g = greedy(&logits);
    let k2 = top_k(&probs, 2);
    let p80 = top_p(&probs, 0.8);
    let mut seed = 0x1234_5678_9abc_def0u64;
    let draw = lcg_draw(&probs, &mut seed);
    println!("logits: {logits:?}");
    println!("probs: {:?}", probs.iter().map(|v| (v * 1e6).round() / 1e6).collect::<Vec<_>>());
    println!("greedy={g} top2={k2:?} top_p80={p80:?} lcg_draw={draw}");
    let mut ok = true;
    if (sum - 1.0).abs() > 1e-12 {
        println!("FAIL: probs sum {sum}");
        ok = false;
    }
    if g != 1 {
        println!("FAIL: greedy");
        ok = false;
    }
    if k2 != vec![1, 2] {
        println!("FAIL: top-k");
        ok = false;
    }
    if p80.first() != Some(&1) {
        println!("FAIL: top-p");
        ok = false;
    }
    if probs[draw] <= 0.0 {
        println!("FAIL: draw");
        ok = false;
    }
    println!("RESULT: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        bail!("sampler self-test failed");
    }
    Ok(())
}
