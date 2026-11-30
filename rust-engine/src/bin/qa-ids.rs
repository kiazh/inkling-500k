//! Build token-id files for the serve-path probes. CPU only: no GPU, no inference.
//!
//! Uses `chat.rs`, so the ids are the same encoder serve uses.
//!
//! Forms:
//!   turn    doc + [end_message, message_user, content_text] + q
//!           + [end_message, message_model, content_thinking]
//!   inline  doc + [message_system, content_text, effort, end_message,
//!           message_user, content_text] + q + prime   (serve-500k's old assembly)
//!   docpre  [message_system, content_text, effort, end_message,
//!           message_user, content_text] + doc          (checkpoint for the fix)
//!   fixed   docpre + turn                             (the canonical prompt)
//!   render2 chat::render([user(doc text), user(q)]) encoded with specials
//!           (--doc-text PATH; the exact llama.cpp 16K reference prompt)
//!
//! Usage:
//!   qa-ids --doc-ids fixtures/prompt-500k.ids --n-doc 4096 --question "..." \
//!          --form turn --out results/ref-logits/prompt-4096q.ids
//!   qa-ids --doc-text results/raw/serve-500k/llama16k-prompt.doc.txt \
//!          --question "..." --form render2 --out /tmp/render.ids
//!   qa-ids --encode-text PATH --out PATH
use std::path::PathBuf;

#[path = "../chat.rs"]
mod chat;

use chat::{ChatConfig, Message, Vocab};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn write_ids(path: &PathBuf, ids: &[u32]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    std::fs::write(path, bytes)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = arg(&args, "--model")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf"));
    let out = arg(&args, "--out").unwrap_or_default();
    let v = Vocab::load(&model).expect("load vocab");

    if let Some(f) = arg(&args, "--encode-text") {
        let t = std::fs::read_to_string(&f).expect("read encode text");
        let ids = chat::encode_with_specials(&v, &t);
        println!("encode_with_specials {f}: {} chars -> {} ids", t.chars().count(), ids.len());
        if !out.is_empty() {
            write_ids(&PathBuf::from(&out), &ids).expect("write ids");
            println!("wrote {} ids to {out}", ids.len());
        }
        return;
    }

    let form = arg(&args, "--form").unwrap_or_else(|| "turn".to_string());
    let question = arg(&args, "--question").unwrap_or_default();
    let cfg = ChatConfig::default();
    let effort = cfg.effort.render();

    if form == "render2" {
        let f = arg(&args, "--doc-text").expect("--doc-text required for render2");
        let doc_text = std::fs::read_to_string(&f).expect("read doc text");
        let text = chat::render(&[Message::user(doc_text), Message::user(question.clone())], &cfg);
        let ids = chat::encode_with_specials(&v, &text);
        println!("render2: {} chars -> {} ids", text.chars().count(), ids.len());
        write_ids(&PathBuf::from(&out), &ids).expect("write ids");
        println!("wrote {} ids to {out}", ids.len());
        return;
    }

    let doc_path = arg(&args, "--doc-ids").expect("--doc-ids required");
    let n_doc: usize = arg(&args, "--n-doc").and_then(|s| s.parse().ok()).expect("--n-doc required");
    if out.is_empty() {
        panic!("--out required");
    }
    let st = chat::SpecialTokens::from_vocab(&v).expect("special tokens");
    let raw = std::fs::read(&doc_path).expect("read doc ids");
    if raw.len() % 4 != 0 {
        panic!("doc ids file is not u32 LE");
    }
    let doc: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    if doc.len() < n_doc {
        panic!("doc has {} ids, need {n_doc}", doc.len());
    }

    let preamble = |out: &mut Vec<u32>| {
        out.push(st.message_system);
        out.push(st.content_text);
        out.extend(v.encode(&format!("Thinking effort level: {effort}")));
        out.push(st.end_message);
        out.push(st.message_user);
        out.push(st.content_text);
    };
    let tail = |out: &mut Vec<u32>| {
        out.push(st.end_message);
        out.push(st.message_user);
        out.push(st.content_text);
        out.extend(v.encode(&question));
        out.push(st.end_message);
        out.push(st.message_model);
        out.push(st.content_thinking);
    };

    let mut ids: Vec<u32> = Vec::new();
    match form.as_str() {
        "turn" => {
            ids.extend_from_slice(&doc[..n_doc]);
            tail(&mut ids);
        }
        "inline" => {
            ids.extend_from_slice(&doc[..n_doc]);
            preamble(&mut ids);
            ids.extend(v.encode(&question));
            ids.push(st.end_message);
            ids.push(st.message_model);
            ids.push(st.content_thinking);
        }
        "docpre" => {
            preamble(&mut ids);
            ids.extend_from_slice(&doc[..n_doc]);
        }
        "fixed" => {
            preamble(&mut ids);
            ids.extend_from_slice(&doc[..n_doc]);
            tail(&mut ids);
        }
        other => panic!("unknown --form {other}"),
    }

    let first_tail = if form == "docpre" { ids.len() } else { n_doc };
    println!("form={form} effort={effort}: doc {n_doc} -> {} ids", ids.len());
    println!("first {:?} last {:?}", &ids[..ids.len().min(10)], &ids[ids.len().saturating_sub(10)..]);
    if form != "docpre" {
        println!("turn ids: {:?}", &ids[first_tail..]);
        println!("turn text: {:?}", chat::detokenize(&v, &ids[first_tail..]));
    }
    write_ids(&PathBuf::from(&out), &ids).expect("write ids");
    println!("wrote {} ids ({} bytes) to {out}", ids.len(), ids.len() * 4);
}
