//! CPU-only chat prompt builder for the Inkling 2 500K engine.
//!
//! Renders the chat template, encodes it to token ids, and checks the pieces
//! that the decode loop depends on. It never opens a GPU device and never runs
//! inference.
//!
//! Examples:
//!   cargo run --release --bin chat-plan -- --prompt "Name a color." --effort medium
//!   cargo run --release --bin chat-plan -- --prompt "Hi" --out-ids ..\fixtures\chat-hi.ids
//!   cargo run --release --bin chat-plan -- --check
//!   cargo run --release --bin chat-plan -- --encode-file ..\fixtures\prompt-500k.txt \
//!       --encode-check ..\fixtures\prompt-500k.ids
use std::path::PathBuf;

#[path = "../chat.rs"]
mod chat;

use chat::{ChatConfig, ChatSession, Message, Next, ReasoningEffort, SpecialTokens, Vocab};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn usage() {
    eprintln!(
        "usage: chat-plan [--model PATH] [--system TEXT] [--prompt TEXT] [--prompt-file PATH]\n\
         \x20                 [--assistant TEXT] [--reasoning TEXT] [--effort NAME|FLOAT]\n\
         \x20                 [--think-budget N] [--max-tokens N] [--no-prime]\n\
         \x20                 [--out-ids PATH] [--print-ids] [--print-text] [--specials]\n\
         \x20                 [--check] [--encode-file PATH --encode-check REF.ids]"
    );
}

fn default_model() -> PathBuf {
    if let Ok(p) = std::env::var("INKLING_GGUF") {
        return PathBuf::from(p);
    }
    let p = PathBuf::from(r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf");
    if p.exists() {
        p
    } else {
        PathBuf::from(r"C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf")
    }
}

fn write_ids(path: &PathBuf, ids: &[u32]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    std::fs::write(path, bytes)
}

/// Drive a session with a fake model that always samples `fake`.
/// Returns (fed tokens after the prompt, number of samples before the first
/// forced feed, total samples).
fn drive(prompt: Vec<u32>, st: SpecialTokens, budget: Option<usize>, max: usize, fake: u32) -> (Vec<u32>, usize, usize) {
    let base = prompt.len();
    let mut s = ChatSession::new(prompt, st, budget, max);
    let mut fed = 0usize;
    let mut forced = Vec::new();
    let mut sampled = 0usize;
    let mut think_before = None;
    let mut guard = 0;
    loop {
        guard += 1;
        if guard > 100_000 {
            break;
        }
        match s.next() {
            Next::Feed(t) => {
                s.on_fed(t);
                if fed >= base {
                    if think_before.is_none() {
                        think_before = Some(sampled);
                    }
                    forced.push(t);
                }
                fed += 1;
            }
            Next::Sample => {
                s.push(fake);
                sampled += 1;
            }
            Next::Stop => break,
        }
    }
    (forced, think_before.unwrap_or(sampled), sampled)
}

/// Self-check of every piece that does not need a GPU. Returns the number of
/// failures so the process exit code reflects them.
fn self_check(v: &Vocab) -> usize {
    let mut fails = 0usize;
    let mut check = |name: &str, ok: bool, detail: String| {
        if ok {
            println!("PASS {name} {detail}");
        } else {
            fails += 1;
            println!("FAIL {name} {detail}");
        }
    };

    let st = match SpecialTokens::from_vocab(v) {
        Ok(st) => st,
        Err(e) => {
            println!("FAIL special-tokens {e}");
            return 1;
        }
    };
    check("special-tokens", st == SpecialTokens::expected(), format!("{st:?}"));

    // Encoder reference ids from build/b12810-vulkan/llama-tokenize --ids.
    let cases: [(&str, &[u32]); 7] = [
        ("Hello world", &[32269, 150770]),
        ("HelloWorld", &[32269, 3402]),
        (" voices", &[193067]),
        ("Gutenberg", &[48686, 4309]),
        ("The Project Gutenberg eBook", &[371, 153020, 220, 48686, 4309, 149888, 3890]),
        ("x=1;y=2", &[87, 28, 16, 26, 88, 28, 17]),
        ("a  b", &[64, 220, 149963]),
    ];
    for (text, want) in cases {
        let got = v.encode(text);
        check("encode", got == want, format!("{text:?} -> {got:?} (want {want:?})"));
    }

    // Template: 2-turn conversation.
    let msgs = [
        Message::system("You are terse."),
        Message::user("Hi"),
        Message::assistant("Hello!"),
        Message::user("Name a color."),
    ];
    let cfg = ChatConfig { system: None, effort: ReasoningEffort::Num(0.9), prime_thinking: true };
    let want = concat!(
        "<|message_system|><|content_text|>You are terse.<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
        "<|message_user|><|content_text|>Hi<|end_message|>",
        "<|message_model|><|content_text|>Hello!<|end_message|><|content_model_end_sampling|>",
        "<|message_user|><|content_text|>Name a color.<|end_message|>",
        "<|message_model|><|content_thinking|>",
    );
    let got = chat::render(&msgs, &cfg);
    check("template-2-turn", got == want, format!("{} chars", got.len()));

    // Effort.
    let medium = ReasoningEffort::parse("medium").map(|e| e.value());
    check("effort-name", medium == Ok(0.7), format!("{medium:?}"));
    let num = ReasoningEffort::parse("0.7").map(|e| e.value());
    check("effort-float", num == Ok(0.7), format!("{num:?}"));

    // Budget forcing at 0 / 1 / 50 on a scripted model.
    for budget in [0usize, 1, 50] {
        let prompt = vec![
            st.message_user,
            st.content_text,
            100,
            101,
            st.end_message,
            st.message_model,
            st.content_thinking,
        ];
        let (forced, think_before, _) = drive(prompt, st, Some(budget), 500, 1000);
        check(
            "budget",
            forced.len() == 3
                && forced == vec![st.end_message, st.message_model, st.content_text]
                && think_before == budget,
            format!("budget {budget}: think_before={think_before} forced={forced:?}"),
        );
    }

    // Stop token.
    let prompt = vec![st.message_user, st.content_text, 1, st.end_message, st.message_model, st.content_thinking];
    let mut s = ChatSession::new(prompt, st, None, 100);
    let mut n = 0;
    loop {
        match s.next() {
            Next::Feed(t) => s.on_fed(t),
            Next::Sample => {
                n += 1;
                s.push(if n == 3 { st.model_end_sampling } else { 1000 });
            }
            Next::Stop => break,
        }
    }
    check(
        "stop-token",
        s.generated().last() == Some(&st.model_end_sampling) && s.generated().len() == 3,
        format!("{:?}", s.generated()),
    );

    // Detokenizer round trip on prose.
    let round = chat::detokenize(v, &v.encode("Hi,  OK"));
    check("detok", round == "Hi,  OK", format!("{round:?}"));

    // Sampling default is 0.6/1.0 and greedy warns.
    check(
        "sampling-defaults",
        chat::DEFAULT_TEMP == 0.6
            && chat::DEFAULT_TOP_P == 1.0
            && chat::Sampler::greedy_warning(0.0).is_some(),
        format!("temp={} top_p={}", chat::DEFAULT_TEMP, chat::DEFAULT_TOP_P),
    );

    fails
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 1 {
        usage();
        return;
    }
    let model = arg(&args, "--model").map(PathBuf::from).unwrap_or_else(default_model);

    let t0 = std::time::Instant::now();
    let v = match Vocab::load(&model) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("cannot load vocab from {}: {e}", model.display());
            std::process::exit(2);
        }
    };
    eprintln!(
        "vocab {} tokens, model={} pre={}, loaded in {:.2} s",
        v.n_vocab(),
        v.model,
        v.pre,
        t0.elapsed().as_secs_f64()
    );

    if let Some(src) = arg(&args, "--encode-file") {
        let text = std::fs::read_to_string(&src).expect("read encode file");
        let t = std::time::Instant::now();
        let ids = v.encode(&text);
        let secs = t.elapsed().as_secs_f64();
        println!("encoded {src}: {} chars -> {} ids in {secs:.2} s", text.chars().count(), ids.len());
        if let Some(refp) = arg(&args, "--encode-check") {
            let raw = std::fs::read(&refp).expect("read reference ids");
            let want: Vec<u32> = raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let n = want.len().min(ids.len());
            let bad = (0..n).find(|&i| ids[i] != want[i]);
            match bad {
                None if want.len() == ids.len() => {
                    println!("ENCODE-CHECK PASS: {n} / {n} ids identical to {refp}");
                }
                None => {
                    println!(
                        "ENCODE-CHECK FAIL: prefix matches but lengths differ ({} vs {})",
                        ids.len(),
                        want.len()
                    );
                    std::process::exit(1);
                }
                Some(i) => {
                    println!("ENCODE-CHECK FAIL at id {i}: got {} want {} ({i} of {n} matched)", ids[i], want[i]);
                    std::process::exit(1);
                }
            }
        }
        return;
    }

    if args.iter().any(|a| a == "--specials") {
        let st = SpecialTokens::from_vocab(&v).expect("special tokens");
        for (name, id) in [
            (chat::S_MESSAGE_USER, st.message_user),
            (chat::S_MESSAGE_MODEL, st.message_model),
            (chat::S_MESSAGE_SYSTEM, st.message_system),
            (chat::S_CONTENT_TEXT, st.content_text),
            (chat::S_CONTENT_THINKING, st.content_thinking),
            (chat::S_END_MESSAGE, st.end_message),
            (chat::S_MODEL_END_SAMPLING, st.model_end_sampling),
        ] {
            println!("{id}\t{}\ttype={}", name, v.token_types[id as usize]);
        }
    }

    if args.iter().any(|a| a == "--check") {
        let fails = self_check(&v);
        if fails > 0 {
            println!("{fails} check(s) FAILED");
            std::process::exit(1);
        }
        println!("all chat checks PASS");
        return;
    }

    let prompt_text = match (arg(&args, "--prompt"), arg(&args, "--prompt-file")) {
        (_, Some(p)) => std::fs::read_to_string(&p).expect("read prompt file"),
        (Some(p), None) => p,
        (None, None) => {
            usage();
            return;
        }
    };

    let mut msgs: Vec<Message> = Vec::new();
    msgs.push(Message::user(prompt_text));
    if let Some(a) = arg(&args, "--assistant") {
        match arg(&args, "--reasoning") {
            Some(r) => msgs.push(Message::assistant_turn(r, a)),
            None => msgs.push(Message::assistant(a)),
        }
    }

    let effort = match arg(&args, "--effort") {
        Some(e) => match ReasoningEffort::parse(&e) {
            Ok(e) => e,
            Err(err) => {
                eprintln!("{err}");
                std::process::exit(2);
            }
        },
        None => ReasoningEffort::default(),
    };
    let cfg = ChatConfig {
        system: arg(&args, "--system"),
        effort,
        prime_thinking: !args.iter().any(|a| a == "--no-prime"),
    };

    let text = chat::render(&msgs, &cfg);
    let st = SpecialTokens::from_vocab(&v).expect("special tokens");
    let ids = v.encode_mixed(&text);

    let budget: Option<usize> = arg(&args, "--think-budget").and_then(|s| s.parse().ok());
    let max_tokens: usize = arg(&args, "--max-tokens").and_then(|s| s.parse().ok()).unwrap_or(4096);

    if args.iter().any(|a| a == "--print-text") {
        println!("----- template -----\n{text}\n----- end -----");
    }
    println!(
        "effort={} ({}), think_budget={:?}, max_tokens={}, prompt_tokens={}",
        cfg.effort.render(),
        match cfg.effort {
            ReasoningEffort::Named(n) => n,
            ReasoningEffort::Num(_) => "numeric",
        },
        budget,
        max_tokens,
        ids.len()
    );
    println!(
        "first ids: {:?}  last ids: {:?}",
        &ids[..ids.len().min(8)],
        &ids[ids.len().saturating_sub(4)..]
    );
    if cfg.prime_thinking {
        let n = ids.len();
        assert_eq!(&ids[n - 2..], &[st.message_model, st.content_thinking], "primed turn");
        println!("primed turn: <|message_model|><|content_thinking|> ({} {})", ids[n - 2], ids[n - 1]);
    }
    if args.iter().any(|a| a == "--print-ids") {
        println!("{ids:?}");
    }
    if args.iter().any(|a| a == "--roundtrip") {
        let back = chat::detokenize(&v, &ids);
        if back == text {
            println!("roundtrip: exact (detokenize(encode(text)) == text)");
        } else {
            println!("roundtrip: MISMATCH\n--- got ---\n{back}\n--- want ---\n{text}");
        }
    }
    if let Some(out) = arg(&args, "--out-ids") {
        let p = PathBuf::from(&out);
        write_ids(&p, &ids).expect("write ids");
        println!("wrote {} ids ({} bytes, u32 LE) to {}", ids.len(), ids.len() * 4, p.display());
    }
    if let Some(b) = budget {
        println!(
            "thinking budget: {} tokens after <|content_thinking|>, then force ids {:?}",
            b,
            st.force_end_of_thinking()
        );
    }
}
