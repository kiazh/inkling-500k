// Temporary protocol mock for the agentic-code harness. Not part of the
// engine: it only exercises the PS1 line protocol, stderr drain, and parser.
use std::io::{BufRead, Read, Write};

fn main() {
    println!("device: MOCK type=DISCRETE_GPU vendor=0x0");
    println!("GPU: MOCK");
    eprintln!("  total setup 0.01 s, allocated 0.00 GB");
    eprintln!("  checkpoint mock: 0.00 MB in 0.01 s");
    let stdin = std::io::stdin();
    let mut sin = std::io::BufReader::new(stdin.lock());
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let mut turn = 0usize;
    loop {
        let mut hdr = String::new();
        if sin.read_line(&mut hdr).unwrap_or(0) == 0 { break; }
        let hdr = hdr.trim();
        if hdr.is_empty() { continue; }
        if hdr == "QUIT" { break; }
        let p: Vec<&str> = hdr.split_whitespace().collect();
        if p.len() < 4 || p[0] != "TURN" { eprintln!("mock: bad {hdr:?}"); break; }
        let id = p[1];
        let nbytes: usize = p[3].parse().unwrap_or(0);
        let mut buf = vec![0u8; nbytes];
        let _ = sin.read_exact(&mut buf);
        let mut nl = [0u8; 1];
        let _ = sin.read_exact(&mut nl);
        turn += 1;
        let prompt = format!("1,2,3,{turn}");
        let answer = format!("10,11,{turn}");
        let append = format!("10,11,{turn},200010,200006");
        writeln!(out, "PROMPT {id} {prompt}").unwrap();
        writeln!(out, "BEGIN {id}").unwrap();
        writeln!(out, "mock answer for turn {turn}").unwrap();
        writeln!(out, "END {id}").unwrap();
        writeln!(out, "APPEND {id} {append}").unwrap();
        writeln!(out, "ANSWER {id} {answer}").unwrap();
        writeln!(out, "METRICS {id} turn_ms=123.4 ttft_ms=50.0 decode_s=0.100 tok_s=20.0 ntok=3 prompt_tok=4 pos={}", 1000 + turn).unwrap();
        out.flush().unwrap();
    }
}
