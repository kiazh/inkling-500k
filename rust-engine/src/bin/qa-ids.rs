//! Build the exact token-id file for the 4096-document + question-turn probe.
//!
//! CPU only: no GPU, no inference. Uses `chat.rs` so the ids are identical to
//! what `serve-500k` feeds.
//!
//! Two forms:
//!   --form turn   : [end_message, message_user, content_text] + encode(q)
//!                   + [end_message, message_model, content_thinking]
//!   --form serve  : the full wrapper serve-500k builds today
//!                   [message_system, content_text] + encode("Thinking effort level: medium")
//!                   + [end_message, message_user, content_text] + encode(q)
//!                   + [end_message, message_model, content_thinking]
//!
//! Usage:
//!   qa-ids --doc-ids fixtures/prompt-500k.ids --n-doc 4096 \
//!          --question "..." --form turn --out results/ref-logits/prompt-4096q.ids
use std::path::PathBuf;

#[path = "../chat.rs"]
mod chat;

use chat::Vocab;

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
    let doc_path = arg(&args, "--doc-ids").expect("--doc-ids required");
    let n_doc: usize = arg(&args, "--n-doc").and_then(|s| s.parse().ok()).expect("--n-doc required");
    let question = arg(&args, "--question").expect("--question required");
    let form = arg(&args, "--form").unwrap_or_else(|| "turn".to_string());
    let out = arg(&args, "--out").expect("--out required");

    let v = Vocab::load(&model).expect("load vocab");
    let st = chat::SpecialTokens::from_vocab(&v).expect("special tokens");
    let raw = std::fs::read(&doc_path).expect("read doc ids");
    if raw.len() % 4 != 0 {
        panic!("doc ids file is not u32 LE");
    }
    let doc: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    if doc.len() < n_doc {
        panic!("doc has {} ids, need {n_doc}", doc.len());
    }

    let mut ids: Vec<u32> = doc[..n_doc].to_vec();
    if form == "serve" {
        ids.push(st.message_system);
        ids.push(st.content_text);
        ids.extend(v.encode(&format!("Thinking effort level: {}", chat::ChatConfig::default().effort.render())));
        ids.push(st.end_message);
    }
    ids.push(st.message_user);
    ids.push(st.content_text);
    let q = v.encode(&question);
    ids.extend(q.iter().copied());
    ids.push(st.end_message);
    ids.push(st.message_model);
    ids.push(st.content_thinking);

    // The leading end_message belongs to the document turn: in a document Q&A
    // the checkpoint's last document token is not necessarily end_message, so
    // only add it when the caller asks for the literal turn form.
    if form == "turn" {
        ids.insert(n_doc, st.end_message);
    }

    let tail_start = n_doc;
    println!("form={form}: doc {n_doc} + turn {} = {} ids", ids.len() - n_doc, ids.len());
    println!("question encodes to {} ids: {:?}", q.len(), q);
    println!("turn ids: {:?}", &ids[tail_start..]);
    println!("tail text: {:?}", chat::detokenize(&v, &ids[tail_start..]));
    println!("last 4 ids: {:?}", &ids[ids.len() - 4..]);
    write_ids(&PathBuf::from(&out), &ids).expect("write ids");
    println!("wrote {} ids ({} bytes) to {}", ids.len(), ids.len() * 4, out);
}
