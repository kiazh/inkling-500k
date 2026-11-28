use std::env;

const GPU_GBS: f64 = 320.0;
const PCIE_GBS: f64 = 25.0;
const KV_500K_GB: f64 = 4.78; // measured q4_0: 4,401 + 56 MiB
const ACTIVE_EXPERT_GB: f64 = 0.34; // IQ1_S gate/up + Q2_0 down, 8 of 128 experts
const ACTIVE_NON_EXPERT_GB: f64 = 0.20;
const EXPERT_TOTAL_GIB: f64 = 5.50; // raw IQ1_S/Q2_0 expert bytes in the GGUF

fn main() {
    let args: Vec<String> = env::args().collect();
    let cpu_gbs: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(40.0);
    let overlap: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.85);

    println!("Inkling 2 Mini 500K budget (RX 6700 10 GB, 320 GB/s, i7-8700)");
    println!("per-token bytes: KV {KV_500K_GB:.2} GB + active experts {ACTIVE_EXPERT_GB:.2} GB + active non-expert {ACTIVE_NON_EXPERT_GB:.2} GB");
    println!("CPU cold-expert bandwidth assumed: {cpu_gbs:.0} GB/s; GPU/CPU overlap efficiency: {overlap:.2}");
    println!();
    println!("{:>8} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10}", "cache", "hit", "GPU ms", "CPU ms", "max ms", "tok/s", "serial t/s");
    for cache_gib in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
        let hit = (cache_gib / EXPERT_TOTAL_GIB).min(0.95);
        let gpu_gb = KV_500K_GB + ACTIVE_EXPERT_GB * hit + ACTIVE_NON_EXPERT_GB;
        let cpu_gb = ACTIVE_EXPERT_GB * (1.0 - hit);
        let gpu_ms = gpu_gb / GPU_GBS * 1000.0;
        let cpu_ms = cpu_gb / cpu_gbs * 1000.0;
        let max_ms = gpu_ms.max(cpu_ms);
        let tps = 1000.0 / (max_ms / overlap);
        let serial = 1000.0 / (gpu_ms + cpu_ms);
        println!("{cache_gib:>7.1}G {:>6.0}% {gpu_ms:>10.1} {cpu_ms:>10.1} {max_ms:>10.1} {tps:>10.1} {serial:>10.1}", hit * 100.0);
    }
    println!();
    println!("Measured anchors on this card:");
    println!("  all-GPU 4K decode (no KV): 37.4 tok/s");
    println!("  128K cold decode (llama.cpp, ncmoe6): 19.76 tok/s");
    println!("  500K Strata RDNA2 (SQ-10, fits by streaming): 8.2-8.7 tok/s");
    println!("  4 GiB cache at 4K, all experts host, CPU share 0.95: 12.58 tok/s");
    println!();
    println!("Gate: 40 tok/s at 500K needs a >=4 GiB hot cache, >=40 GB/s CPU misses,");
    println!("and real overlap of CPU misses with GPU KV/attention. Without overlap the");
    println!("serial column is the ceiling and stays below 20.");
}
