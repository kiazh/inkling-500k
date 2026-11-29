"""Record of how patches/chat-500k-decode-wiring.patch was produced.

The decode-loop wiring sits on top of another agent's uncommitted sampling
changes, so it could not be committed on its own. This script reconstructs the
file without our hunks (by putting the pre-wiring decode block back) and diffs
it against the working tree.

It is a generation record, not a repeatable build step: the reconstruction needs
the working tree as it was on 2026-11-29 (decode sampling present, chat wiring
not yet applied). Running it on a clean checkout will fail the sanity assert.
"""
from pathlib import Path

root = Path(r"C:\Users\kiash\inkling-500k")
target = root / "rust-engine" / "src" / "bin" / "prefill-chain.rs"
cur = target.read_bytes().decode("utf-8")

OLD_HEAD = """        let mut tok = ids[ctx - 1];
        let mut q0 = ctx;
        let mut gen: Vec<u32> = Vec::new();
        let temp: f32 = args.iter().position(|a| a == "--temp")
            .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(0.7);
        let top_p: f32 = args.iter().position(|a| a == "--top-p")
            .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(0.9);
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut recent: Vec<u32> = Vec::new();
        let t_all = Instant::now();
        for step in 0..decode_n {
            let xs = load_x_ids(&g, t_embd, &tok_norm, &[tok], eps)?;
            gpu.upload(&chain.acts.x0, &f32_bytes(&xs))?;
            chain.zero_state(&gpu, 1)?;
            let tw = Instant::now();
            let gms = chain.run_chunk(&gpu, 1, q0, q0 + 1, true)?;
            chain.head.as_ref().unwrap().step(&gpu, eps)?;
            let lg = chain.head.as_ref().unwrap().logits(&gpu)?;
            let nt = sample_logits(&lg, &mut rng, &mut recent, temp, top_p);
            let wall = tw.elapsed().as_secs_f64() * 1e3;
            println!("  decode {step:3}: tok {nt:6} GPU {gms:8.1} ms wall {wall:8.1} ms ({:.2} tok/s)",
                1e3 / wall.max(0.001));
            if step == 0 || step % 32 == 0 {
                let mut top: Vec<usize> = (0..lg.len()).collect();
                top.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
                let s: Vec<String> = top[..5].iter().map(|&i| format!("{i}:{:.4}", lg[i])).collect();
                println!("  logits top5: {}", s.join(" "));
            }
            gen.push(nt);
            tok = nt;
            q0 += 1;
        }
        let wall = t_all.elapsed().as_secs_f64();
        std::fs::write(dir48.join("decode500-ids.txt"),
            gen.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\\n"))?;
        println!("== decode {decode_n} tokens: {wall:.1} s = {:.2} tok/s ==", decode_n as f64 / wall);
        return Ok(());
    }
"""

start_marker = "        let mut tok = ids[ctx - 1];\n        let mut q0 = ctx;\n"
end_marker = "    // ------------------------------------------------------------ validation"
i = cur.index(start_marker)
j = cur.index(end_marker)
# sanity: the region we replace must contain our wiring
assert "think_budget" in cur[i:j], "wiring not found in expected region"

pre = cur[:i]
post = cur[j:]
m6_only = pre + OLD_HEAD + "\n" + post
# drop our module include
m6_only = m6_only.replace('#[path = "../chat.rs"]\nmod chat;\n', "")

tmp = root / "build" / "_prefill-chain-m6only.rs"
tmp.write_bytes(m6_only.encode("utf-8"))

patch = root / "patches" / "chat-500k-decode-wiring.patch"
patch.parent.mkdir(exist_ok=True)
import subprocess
r = subprocess.run(
    ["git", "diff", "--no-index", "--no-color", str(tmp), str(target)],
    capture_output=True, text=True, encoding="utf-8", errors="replace",
)
diff = r.stdout
lines = diff.splitlines()
if lines and lines[0].startswith("diff --git"):
    lines[0] = "diff --git a/rust-engine/src/bin/prefill-chain.rs b/rust-engine/src/bin/prefill-chain.rs"
for k, line in enumerate(lines):
    if line.startswith("--- "):
        lines[k] = "--- a/rust-engine/src/bin/prefill-chain.rs"
    elif line.startswith("+++ "):
        lines[k] = "+++ b/rust-engine/src/bin/prefill-chain.rs"
diff = "\n".join(lines) + "\n"
patch.write_text(diff, encoding="utf-8")
print(f"wrote {patch} ({len(diff.splitlines())} lines)")
print("\n".join(diff.splitlines()[:12]))
