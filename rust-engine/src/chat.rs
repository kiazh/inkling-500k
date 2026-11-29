//! Chat / instruct support for the Inkling 2 500K engine: template, tokenizer,
//! thinking budget, sampling defaults, detokenizer.
//!
//! Everything here is pure CPU. It is shared by the CPU prompt builder
//! (`bin/chat-plan.rs`) and the decode loop (`bin/prefill-chain.rs`), and is
//! unit-tested without a GPU.
//!
//! The template and the special-token ids were dumped from
//! `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` (`tokenizer.chat_template` and
//! `tokenizer.ggml.tokens`); see `docs/chat-500k.md`.
//!
//! Encoder fidelity: the pre-tokenizer is the llama.cpp `LLAMA_VOCAB_PRE_TYPE_INKLING`
//! regex (`build/atomic-src/src/llama-vocab.cpp`), byte-level BPE is rank-greedy
//! over `tokenizer.ggml.merges`, with the whole-fragment vocabulary shortcut that
//! llama.cpp applies (`ignore_merges`). Measured on `fixtures/prompt-500k.txt`:
//! 499,995 / 499,995 ids identical to `fixtures/prompt-500k.ids`.
#![allow(dead_code)]

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::Path;

// ---------------------------------------------------------------------------
// Special tokens
// ---------------------------------------------------------------------------

pub const S_MESSAGE_USER: &str = "<|message_user|>";
pub const S_MESSAGE_MODEL: &str = "<|message_model|>";
pub const S_MESSAGE_SYSTEM: &str = "<|message_system|>";
pub const S_CONTENT_TEXT: &str = "<|content_text|>";
pub const S_CONTENT_THINKING: &str = "<|content_thinking|>";
pub const S_END_MESSAGE: &str = "<|end_message|>";
pub const S_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// The seven control tokens this engine emits. All are `token_type = 3`
/// (CONTROL) in the GGUF, each appears exactly once in the vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecialTokens {
    pub message_user: u32,
    pub message_model: u32,
    pub message_system: u32,
    pub content_text: u32,
    pub content_thinking: u32,
    pub end_message: u32,
    pub model_end_sampling: u32,
}

impl SpecialTokens {
    /// Measured from `models/Inkling-2-Mini-UD-IQ2_XXS.gguf`
    /// (`results/raw/chat500k/token-dump.txt`). Asserted by the unit tests.
    pub const fn expected() -> Self {
        Self {
            message_user: 200000,
            message_model: 200001,
            message_system: 200002,
            content_text: 200004,
            content_thinking: 200008,
            end_message: 200010,
            model_end_sampling: 200006,
        }
    }

    pub const NAMES: [&'static str; 7] = [
        S_MESSAGE_USER,
        S_MESSAGE_MODEL,
        S_MESSAGE_SYSTEM,
        S_CONTENT_TEXT,
        S_CONTENT_THINKING,
        S_END_MESSAGE,
        S_MODEL_END_SAMPLING,
    ];

    /// Resolve every control token from the vocabulary. Fails loudly if a token
    /// is missing or appears more than once.
    pub fn from_vocab(v: &Vocab) -> Result<Self, String> {
        let mut ids = [0u32; 7];
        for (k, name) in Self::NAMES.iter().enumerate() {
            let hits: Vec<u32> = v
                .tokens
                .iter()
                .enumerate()
                .filter(|(_, t)| t.as_str() == *name)
                .map(|(i, _)| i as u32)
                .collect();
            match hits.len() {
                1 => ids[k] = hits[0],
                0 => return Err(format!("special token {name} missing from vocabulary")),
                n => return Err(format!("special token {name} appears {n} times (want 1)")),
            }
        }
        Ok(Self {
            message_user: ids[0],
            message_model: ids[1],
            message_system: ids[2],
            content_text: ids[3],
            content_thinking: ids[4],
            end_message: ids[5],
            model_end_sampling: ids[6],
        })
    }

    /// The three tokens that close thinking and open the answer.
    pub fn force_end_of_thinking(&self) -> [u32; 3] {
        [self.end_message, self.message_model, self.content_text]
    }

    pub fn is_special(&self, id: u32) -> bool {
        [
            self.message_user,
            self.message_model,
            self.message_system,
            self.content_text,
            self.content_thinking,
            self.end_message,
            self.model_end_sampling,
        ]
        .contains(&id)
    }
}

// ---------------------------------------------------------------------------
// Reasoning effort
// ---------------------------------------------------------------------------

/// `reasoning_effort` as the template accepts it: a name or a number in
/// [0.0, 0.99]. The model author's map: none 0.0, minimal 0.1, low 0.2,
/// medium 0.7, high 0.9, xhigh 0.99, max 0.99. Unspecified => 0.9.
pub const EFFORT_MAP: [(&str, f32); 7] = [
    ("none", 0.0),
    ("minimal", 0.1),
    ("low", 0.2),
    ("medium", 0.7),
    ("high", 0.9),
    ("xhigh", 0.99),
    ("max", 0.99),
];

pub const EFFORT_DEFAULT: f32 = 0.9;
pub const EFFORT_MAX: f32 = 0.99;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReasoningEffort {
    Num(f32),
    Named(&'static str),
}

impl Default for ReasoningEffort {
    fn default() -> Self {
        ReasoningEffort::Num(EFFORT_DEFAULT)
    }
}

impl ReasoningEffort {
    pub fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim();
        if t.is_empty() {
            return Err("empty reasoning_effort".into());
        }
        for (name, _) in EFFORT_MAP.iter() {
            if t.eq_ignore_ascii_case(name) {
                return Ok(ReasoningEffort::Named(name));
            }
        }
        let num: f32 = t
            .parse()
            .map_err(|_| format!("unknown reasoning_effort: {s} (want a name or 0.0-0.99)"))?;
        if !(0.0..=EFFORT_MAX).contains(&num) {
            return Err(format!("reasoning_effort must be in [0.0, 0.99], got {num}"));
        }
        Ok(ReasoningEffort::Num(num))
    }

    pub fn value(&self) -> f32 {
        match self {
            ReasoningEffort::Num(v) => *v,
            ReasoningEffort::Named(n) => EFFORT_MAP
                .iter()
                .find(|(k, _)| k == n)
                .map(|(_, v)| *v)
                .unwrap_or(EFFORT_DEFAULT),
        }
    }

    /// The template prints `0` for zero and the plain number otherwise
    /// (`{{ num }}` on a Python float).
    pub fn render(&self) -> String {
        let v = self.value();
        if v == 0.0 {
            "0".to_string()
        } else {
            format!("{v}")
        }
    }
}

// ---------------------------------------------------------------------------
// Messages and template rendering
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// Assistant-only: the reasoning block that precedes the answer.
    pub reasoning: Option<String>,
}

impl Message {
    pub fn system(s: impl Into<String>) -> Self {
        Self { role: Role::System, content: s.into(), reasoning: None }
    }
    pub fn user(s: impl Into<String>) -> Self {
        Self { role: Role::User, content: s.into(), reasoning: None }
    }
    pub fn assistant(s: impl Into<String>) -> Self {
        Self { role: Role::Assistant, content: s.into(), reasoning: None }
    }
    pub fn assistant_turn(reasoning: impl Into<String>, answer: impl Into<String>) -> Self {
        Self { role: Role::Assistant, content: answer.into(), reasoning: Some(reasoning.into()) }
    }
}

#[derive(Debug, Clone)]
pub struct ChatConfig {
    /// Optional system prompt. Rendered as an ordinary system message in front
    /// of `messages`; the effort message always follows it.
    pub system: Option<String>,
    pub effort: ReasoningEffort,
    /// Append `<|message_model|><|content_thinking|>` so the model starts its
    /// assistant turn. The template itself has no `add_generation_prompt`
    /// branch, so the caller has to prime the turn.
    pub prime_thinking: bool,
}

impl Default for ChatConfig {
    fn default() -> Self {
        Self { system: None, effort: ReasoningEffort::default(), prime_thinking: true }
    }
}

/// Render the chat template to the exact string the model expects.
///
/// user turn:      `<|message_user|><|content_text|>TEXT<|end_message|>`
/// assistant turn: `<|message_model|><|content_thinking|>REASONING<|end_message|>`
///                 `<|message_model|><|content_text|>ANSWER<|end_message|>`
///                 `<|content_model_end_sampling|>`
/// The effort system message is emitted immediately before the first
/// non-system message (or at the end when every message is a system message).
pub fn render(messages: &[Message], cfg: &ChatConfig) -> String {
    fn push_effort(out: &mut String, cfg: &ChatConfig) {
        out.push_str(S_MESSAGE_SYSTEM);
        out.push_str(S_CONTENT_TEXT);
        out.push_str("Thinking effort level: ");
        out.push_str(&cfg.effort.render());
        out.push_str(S_END_MESSAGE);
    }
    fn push_message(out: &mut String, m: &Message) {
        let header = match m.role {
            Role::System => S_MESSAGE_SYSTEM,
            Role::User => S_MESSAGE_USER,
            Role::Assistant => S_MESSAGE_MODEL,
        };
        let has_reasoning = m.role == Role::Assistant && m.reasoning.is_some();
        if has_reasoning {
            out.push_str(header);
            out.push_str(S_CONTENT_THINKING);
            out.push_str(m.reasoning.as_deref().unwrap_or(""));
            out.push_str(S_END_MESSAGE);
        }
        // The template skips an empty assistant text block only when that
        // assistant message already rendered reasoning.
        let skip_text = m.role == Role::Assistant && m.content.is_empty() && has_reasoning;
        if !skip_text {
            out.push_str(header);
            out.push_str(S_CONTENT_TEXT);
            out.push_str(&m.content);
            out.push_str(S_END_MESSAGE);
        }
        if m.role == Role::Assistant {
            out.push_str(S_MODEL_END_SAMPLING);
        }
    }

    let mut out = String::new();
    let mut effort_emitted = false;

    if let Some(sys) = &cfg.system {
        push_message(&mut out, &Message::system(sys.clone()));
    }
    for m in messages {
        if !effort_emitted && m.role != Role::System {
            push_effort(&mut out, cfg);
            effort_emitted = true;
        }
        push_message(&mut out, m);
    }
    if !effort_emitted {
        push_effort(&mut out, cfg);
    }
    if cfg.prime_thinking {
        out.push_str(S_MESSAGE_MODEL);
        out.push_str(S_CONTENT_THINKING);
    }
    out
}

// ---------------------------------------------------------------------------
// Vocabulary: GGUF metadata reader + byte-level BPE encoder
// ---------------------------------------------------------------------------

fn io_err(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64(r)?;
    if len > 64 * 1024 * 1024 {
        return Err(io_err(format!("string too large: {len}")));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn gguf_type_size(t: u32) -> io::Result<u64> {
    Ok(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return Err(io_err(format!("unsupported metadata type {t}"))),
    })
}

/// Skip one metadata value, seeking over arrays instead of reading them.
fn skip_value<R: Read + Seek>(r: &mut R, t: u32) -> io::Result<()> {
    match t {
        8 => {
            let n = read_u64(r)?;
            r.seek_relative(n as i64)?;
        }
        9 => {
            let elem = read_u32(r)?;
            let n = read_u64(r)?;
            if n > 100_000_000 {
                return Err(io_err(format!("array too large: {n}")));
            }
            if elem == 8 {
                for _ in 0..n {
                    let len = read_u64(r)?;
                    r.seek_relative(len as i64)?;
                }
            } else if elem == 9 {
                return Err(io_err("nested metadata arrays are not supported"));
            } else {
                r.seek_relative(gguf_type_size(elem)? as i64 * n as i64)?;
            }
        }
        _ => r.seek_relative(gguf_type_size(t)? as i64)?,
    }
    Ok(())
}

fn read_string_array<R: Read + Seek>(r: &mut R) -> io::Result<Vec<String>> {
    let elem = read_u32(r)?;
    let n = read_u64(r)?;
    if elem != 8 {
        return Err(io_err(format!("expected string array, got element type {elem}")));
    }
    if n > 10_000_000 {
        return Err(io_err(format!("string array too large: {n}")));
    }
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        out.push(read_string(r)?);
    }
    Ok(out)
}

fn read_u32_array<R: Read + Seek>(r: &mut R) -> io::Result<Vec<u32>> {
    let elem = read_u32(r)?;
    let n = read_u64(r)?;
    // token_type is stored as i32 in this GGUF (element type 5).
    if elem != 4 && elem != 5 {
        return Err(io_err(format!("expected u32/i32 array, got element type {elem}")));
    }
    let mut out = Vec::with_capacity(n as usize);
    if elem == 4 {
        for _ in 0..n {
            out.push(read_u32(r)?);
        }
    } else {
        for _ in 0..n {
            let v = read_u32(r)? as i32;
            out.push(v.max(0) as u32);
        }
    }
    Ok(out)
}

/// GPT-2 byte -> unicode map. The GGUF stores token strings in this alphabet,
/// so `" "` is stored as `"\u{0120}"` and any raw byte is recoverable.
fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(0xa1u8..=0xacu8);
    bs.extend(0xaeu8..=0xffu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        map[*b as usize] = char::from_u32(*c).unwrap();
    }
    map
}

fn byte_to_char() -> &'static [char; 256] {
    use std::sync::OnceLock;
    static M: OnceLock<[char; 256]> = OnceLock::new();
    M.get_or_init(bytes_to_unicode)
}

fn char_to_byte() -> &'static HashMap<char, u8> {
    use std::sync::OnceLock;
    static M: OnceLock<HashMap<char, u8>> = OnceLock::new();
    M.get_or_init(|| {
        let enc = byte_to_char();
        (0..=255u8).map(|b| (enc[b as usize], b)).collect()
    })
}

pub fn byte_encode(bytes: &[u8]) -> String {
    let m = byte_to_char();
    bytes.iter().map(|&b| m[b as usize]).collect()
}

pub fn byte_decode(s: &str) -> Vec<u8> {
    let m = char_to_byte();
    let mut out = Vec::with_capacity(s.len());
    for c in s.chars() {
        match m.get(&c) {
            Some(&b) => out.push(b),
            // Not a byte-mapped char (special token text): keep its UTF-8.
            None => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out
}

/// A GGUF tokenizer, loaded from the metadata section only (no tensors).
pub struct Vocab {
    pub path: std::path::PathBuf,
    pub model: String,
    pub pre: String,
    pub tokens: Vec<String>,
    pub token_types: Vec<u32>,
    pub chat_template: Option<String>,
    id_of: HashMap<String, u32>,
    /// `"left\u{1}right"` -> rank (index in `tokenizer.ggml.merges`).
    ranks: HashMap<String, u32>,
}

impl Vocab {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(io_err("bad GGUF magic"));
        }
        let version = read_u32(&mut r)?;
        if version != 3 {
            return Err(io_err(format!("unsupported GGUF version {version}")));
        }
        let _n_tensors = read_u64(&mut r)?;
        let n_kv = read_u64(&mut r)?;

        let mut tokens: Option<Vec<String>> = None;
        let mut token_types: Option<Vec<u32>> = None;
        let mut merges: Option<Vec<String>> = None;
        let mut model = String::new();
        let mut pre = String::new();
        let mut chat_template = None;

        for _ in 0..n_kv {
            let key = read_string(&mut r)?;
            let t = read_u32(&mut r)?;
            match (key.as_str(), t) {
                ("tokenizer.ggml.tokens", 9) => tokens = Some(read_string_array(&mut r)?),
                ("tokenizer.ggml.token_type", 9) => token_types = Some(read_u32_array(&mut r)?),
                ("tokenizer.ggml.merges", 9) => merges = Some(read_string_array(&mut r)?),
                ("tokenizer.ggml.model", 8) => model = read_string(&mut r)?,
                ("tokenizer.ggml.pre", 8) => pre = read_string(&mut r)?,
                ("tokenizer.chat_template", 8) => chat_template = Some(read_string(&mut r)?),
                _ => skip_value(&mut r, t)?,
            }
        }

        let tokens = tokens.ok_or_else(|| io_err("missing tokenizer.ggml.tokens"))?;
        let merges = merges.ok_or_else(|| io_err("missing tokenizer.ggml.merges"))?;
        let token_types = token_types.unwrap_or_else(|| vec![1; tokens.len()]);

        let mut id_of = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            // First occurrence wins, matching llama.cpp's token_to_id map.
            id_of.entry(t.clone()).or_insert(i as u32);
        }

        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            // llama.cpp splits at the first space at index >= 1.
            if let Some(pos) = m.char_indices().skip(1).find(|(_, c)| *c == ' ').map(|(i, _)| i) {
                let (a, b) = (&m[..pos], &m[pos + 1..]);
                ranks.entry(merge_key(a, b)).or_insert(rank as u32);
            }
        }

        Ok(Self { path, model, pre, tokens, token_types, chat_template, id_of, ranks })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.id_of.get(token).copied()
    }

    /// Byte-level encode of plain text (no special-token scanning).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for frag in self.fragments(text) {
            self.encode_fragment(frag, &mut out);
        }
        out
    }

    /// Encode text that may contain control-token literals, emitting their ids.
    pub fn encode_mixed(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        loop {
            let mut best: Option<(usize, &str, u32)> = None;
            for name in SpecialTokens::NAMES.iter() {
                if let Some(p) = rest.find(name) {
                    if best.map(|(bp, _, _)| p < bp).unwrap_or(true) {
                        if let Some(id) = self.id(name) {
                            best = Some((p, name, id));
                        }
                    }
                }
            }
            match best {
                Some((p, name, id)) => {
                    if p > 0 {
                        out.extend(self.encode(&rest[..p]));
                    }
                    out.push(id);
                    rest = &rest[p + name.len()..];
                    if rest.is_empty() {
                        break;
                    }
                }
                None => {
                    if !rest.is_empty() {
                        out.extend(self.encode(rest));
                    }
                    break;
                }
            }
        }
        out
    }

    fn encode_fragment(&self, frag: &str, out: &mut Vec<u32>) {
        if frag.is_empty() {
            return;
        }
        // Whole-fragment shortcut: llama.cpp's `ignore_merges` path. This is why
        // " voices" is the single token 193067 rather than "Ġ"+"voic"+"es".
        let sym: String = byte_encode(frag.as_bytes());
        if let Some(&id) = self.id_of.get(&sym) {
            out.push(id);
            return;
        }
        let mut parts: Vec<String> = sym.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for k in 0..parts.len().saturating_sub(1) {
                if let Some(&rank) = self.ranks.get(&merge_key(&parts[k], &parts[k + 1])) {
                    if best.map(|(br, _)| rank < br).unwrap_or(true) {
                        best = Some((rank, k));
                    }
                }
            }
            let Some((_, k)) = best else { break };
            let merged = format!("{}{}", parts[k], parts[k + 1]);
            parts[k..k + 2].clone_from_slice(&[merged.clone(), merged]);
            parts.remove(k + 1);
        }
        for p in parts {
            match self.id_of.get(&p) {
                Some(&id) => out.push(id),
                // Unreachable for a well-formed byte-level vocab; byte fallback.
                None => out.extend(p.chars().filter_map(|c| char_to_byte().get(&c).map(|&b| b as u32))),
            }
        }
    }

    /// Pre-tokenizer: the llama.cpp `PRE_TYPE_INKLING` regex (o200k family with
    /// `\p{M}` in the letter classes). Gaps between matches are fragments too.
    fn fragments<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let n = chars.len();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < n {
            let end = frag_end(&chars, i);
            debug_assert!(end > i);
            let b0 = chars[i].0;
            let b1 = if end < n { chars[end].0 } else { text.len() };
            out.push(&text[b0..b1]);
            i = end;
        }
        out
    }
}

fn merge_key(a: &str, b: &str) -> String {
    let mut s = String::with_capacity(a.len() + b.len() + 1);
    s.push_str(a);
    s.push('\u{1}');
    s.push_str(b);
    s
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic() || is_mark(c)
}

fn is_mark(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x0610..=0x061A
        | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC | 0x0900..=0x0903
        | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0E31 | 0x0E34..=0x0E3A
        | 0x0E47..=0x0E4E | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF
        | 0xFE20..=0xFE2F)
}

fn is_low_ascii(c: char) -> bool {
    c.is_ascii_lowercase()
}

fn is_up_ascii(c: char) -> bool {
    c.is_ascii_uppercase()
}

fn is_punct(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !c.is_numeric()
}

/// `'s` `'t` `'re` `'ve` `'m` `'ll` `'d` (any ASCII case).
fn contraction_end(chars: &[(usize, char)], i: usize) -> usize {
    let n = chars.len();
    if i >= n || chars[i].1 != '\'' {
        return i;
    }
    let at = |k: usize| -> Option<char> { chars.get(k).map(|(_, c)| c.to_ascii_lowercase()) };
    match at(i + 1) {
        Some('s') | Some('t') | Some('m') | Some('d') => i + 2,
        Some('r') | Some('v') => {
            if at(i + 2) == Some('e') {
                i + 3
            } else {
                i
            }
        }
        Some('l') => {
            if at(i + 2) == Some('l') {
                i + 3
            } else {
                i
            }
        }
        _ => i,
    }
}

/// Alternatives A/B of the INKLING regex: optional non-CR/LF letter/number
/// char, then letters (upper-ish run then lower-ish run), then a contraction.
fn match_word(chars: &[(usize, char)], i: usize) -> Option<usize> {
    let n = chars.len();
    let c = chars[i].1;
    let lead_ok = !(c == '\r' || c == '\n' || is_letter(c) || c.is_numeric());
    let leads = if lead_ok { [1usize, 0] } else { [0usize, 0] };
    for (tries, lead) in leads.iter().enumerate() {
        if tries == 1 && !lead_ok {
            break;
        }
        let start = i + lead;
        if start >= n {
            continue;
        }
        // upper-ish run
        let mut j = start;
        while j < n && is_letter(chars[j].1) && !is_low_ascii(chars[j].1) {
            j += 1;
        }
        // lower-ish run with backtracking over the split point
        let mut split = j;
        loop {
            let mut t = split;
            while t < n && is_letter(chars[t].1) && !is_up_ascii(chars[t].1) {
                t += 1;
            }
            if t > start {
                let e = contraction_end(chars, t);
                return Some(e);
            }
            if split == start {
                break;
            }
            split -= 1;
        }
    }
    None
}

/// End (char index) of the leftmost alternative that matches at `i`.
fn frag_end(chars: &[(usize, char)], i: usize) -> usize {
    let n = chars.len();
    let c = chars[i].1;

    if let Some(e) = match_word(chars, i) {
        return e;
    }
    // C: \p{N}{1,3}
    if c.is_numeric() {
        let mut j = i;
        while j < n && j - i < 3 && chars[j].1.is_numeric() {
            j += 1;
        }
        return j;
    }
    // D:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        let mut j = i;
        if c == ' ' && i + 1 < n && is_punct(chars[i + 1].1) {
            j += 1;
        }
        if j < n && is_punct(chars[j].1) {
            while j < n && is_punct(chars[j].1) {
                j += 1;
            }
            while j < n && matches!(chars[j].1, '\r' | '\n' | '/') {
                j += 1;
            }
            return j;
        }
    }
    if c.is_whitespace() {
        let mut run = i;
        while run < n && chars[run].1.is_whitespace() {
            run += 1;
        }
        // E: \s*[\r\n]+ -- consume through the last newline of the run.
        if let Some(last) = (i..run).rev().find(|&k| matches!(chars[k].1, '\r' | '\n')) {
            return last + 1;
        }
        // F: \s+(?!\S) -- all but the last space when a word follows.
        if run < n && run > i + 1 {
            return run - 1;
        }
        // G: \s+
        return run;
    }
    i + 1
}

// ---------------------------------------------------------------------------
// Detokenizer
// ---------------------------------------------------------------------------

/// Decode token ids to readable text. Control tokens are printed as their
/// literal `<|...|>` strings so logs show the turn structure.
/// Encode text containing the template markers as literal strings, emitting
/// their control ids instead of subword spelling (llama.cpp parses them).
pub fn encode_with_specials(v: &Vocab, text: &str) -> Vec<u32> {
    const M: [(&str, u32); 7] = [
        ("<|message_system|>", 200002), ("<|message_user|>", 200000),
        ("<|message_model|>", 200001), ("<|content_text|>", 200004),
        ("<|content_thinking|>", 200008), ("<|end_message|>", 200010),
        ("<|content_model_end_sampling|>", 200006),
    ];
    let mut out = Vec::new();
    let mut rest = text;
    loop {
        let mut best: Option<(usize, &str, u32)> = None;
        for (s, id) in M {
            if let Some(p) = rest.find(s) {
                if best.map_or(true, |(bp, _, _)| p < bp) { best = Some((p, s, id)); }
            }
        }
        match best {
            Some((p, s, id)) => {
                out.extend(v.encode(&rest[..p]));
                out.push(id);
                rest = &rest[p + s.len()..];
            }
            None => { out.extend(v.encode(rest)); break; }
        }
    }
    out
}

pub fn detokenize(v: &Vocab, ids: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &id in ids {
        match v.tokens.get(id as usize) {
            Some(t) if is_control(v, id) => {
                // Flush pending bytes first so multibyte text stays valid.
                bytes.extend_from_slice(t.as_bytes());
            }
            Some(t) => bytes.extend_from_slice(&byte_decode(t)),
            None => bytes.extend_from_slice(format!("<|unknown:{id}|>").as_bytes()),
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn is_control(v: &Vocab, id: u32) -> bool {
    // token_type 3 = CONTROL in the GGUF enum (1 = NORMAL, 2 = UNKNOWN,
    // 3 = CONTROL, 4 = USER_DEFINED, 5 = UNUSED, 6 = BYTE).
    v.token_types.get(id as usize).copied() == Some(3)
}

/// Split a generated stream into (thinking, answer, control-token ids).
///
/// Thinking is the text between `<|content_thinking|>` and the next
/// `<|end_message|>`; the answer is everything after `<|content_text|>`.
pub fn split_thinking(v: &Vocab, st: &SpecialTokens, ids: &[u32]) -> (String, String, Vec<u32>) {
    let mut thinking: Vec<u32> = Vec::new();
    let mut answer: Vec<u32> = Vec::new();
    let mut control = Vec::new();
    let mut in_think = false;
    let mut in_answer = false;
    for &id in ids {
        if st.is_special(id) {
            control.push(id);
            if id == st.content_thinking {
                in_think = true;
                in_answer = false;
            } else if id == st.end_message {
                in_think = false;
            } else if id == st.content_text {
                in_think = false;
                in_answer = true;
            } else if id == st.message_model || id == st.model_end_sampling {
                in_think = false;
                in_answer = false;
            }
            continue;
        }
        if in_think {
            thinking.push(id);
        } else if in_answer {
            answer.push(id);
        }
    }
    (detokenize(v, &thinking), detokenize(v, &answer), control)
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

/// The model author's recommended defaults. Temperature 0 is explicitly warned
/// against: this family loops inside its thinking at greedy decoding.
pub const DEFAULT_TEMP: f32 = 0.6;
pub const DEFAULT_TOP_P: f32 = 1.0;
/// Recent-token logit dampening used by the existing chain decode path.
pub const REPEAT_DAMP: f32 = 1.1;
pub const REPEAT_WINDOW: usize = 64;

pub struct Sampler {
    pub temp: f32,
    pub top_p: f32,
    pub rng: u64,
    pub recent: Vec<u32>,
    pub greedy_warned: bool,
}

impl Sampler {
    pub fn new(temp: f32, top_p: f32) -> Self {
        Self {
            temp,
            top_p,
            rng: 0x9e37_79b9_7f4a_7c15,
            recent: Vec::new(),
            greedy_warned: false,
        }
    }

    /// Warning text when the caller asks for `--temp 0`, or `None`.
    pub fn greedy_warning(temp: f32) -> Option<&'static str> {
        if temp == 0.0 {
            Some(
                "WARNING: --temp 0 (greedy/argmax) is not a supported chat setting for this \
                 model family. The model author's card says greedy decoding loops inside its \
                 thinking. Use --temp 0.6 --top-p 1.0; --temp 0 is an escape hatch for \
                 deterministic debugging only.",
            )
        } else {
            None
        }
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temp == 0.0 {
            self.greedy_warned = true;
            let mut best = 0usize;
            for (i, &x) in logits.iter().enumerate() {
                if x > logits[best] {
                    best = i;
                }
            }
            self.recent.push(best as u32);
            if self.recent.len() > REPEAT_WINDOW {
                self.recent.remove(0);
            }
            return best as u32;
        }
        sample_logits(logits, &mut self.rng, &mut self.recent, self.temp, self.top_p)
    }
}

/// Temperature + nucleus sampling with the chain decode path's recent-token
/// dampening. Kept byte-for-byte compatible with `prefill-chain::sample_logits`.
pub fn sample_logits(lg: &[f32], rng: &mut u64, recent: &mut Vec<u32>, temp: f32, top_p: f32) -> u32 {
    let mut v = lg.to_vec();
    for &id in recent.iter().rev().take(REPEAT_WINDOW) {
        let i = id as usize;
        if i < v.len() {
            v[i] = if v[i] > 0.0 { v[i] / REPEAT_DAMP } else { v[i] * REPEAT_DAMP };
        }
    }
    let mx = v.iter().cloned().fold(-1e30f32, f32::max);
    let mut p: Vec<(f32, u32)> = v
        .iter()
        .enumerate()
        .map(|(i, &x)| (((x - mx) / temp).exp(), i as u32))
        .collect();
    let sum: f32 = p.iter().map(|x| x.0).sum();
    p.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut acc = 0.0f32;
    let mut cut = p.len();
    for (i, &(q, _)) in p.iter().enumerate() {
        acc += q / sum;
        if acc >= top_p {
            cut = i + 1;
            break;
        }
    }
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    let r = ((*rng >> 40) as f32 / (1u64 << 24) as f32) * acc;
    let mut a = 0.0f32;
    let mut pick = p[0].1;
    for &(q, id) in &p[..cut] {
        a += q / sum;
        if r <= a {
            pick = id;
            break;
        }
    }
    recent.push(pick);
    if recent.len() > REPEAT_WINDOW {
        recent.remove(0);
    }
    pick
}

// ---------------------------------------------------------------------------
// Thinking budget
// ---------------------------------------------------------------------------

/// Counts tokens emitted after `<|content_thinking|>` and reports the three
/// tokens that force the end of thinking when the budget is reached.
///
/// `budget = Some(0)` means "no thinking tokens": the force sequence is emitted
/// immediately after the prompt's `<|content_thinking|>`.
#[derive(Debug, Clone)]
pub struct ThinkBudget {
    pub budget: Option<usize>,
    pub thinking_tokens: usize,
    pub fired: bool,
}

impl ThinkBudget {
    pub fn new(budget: Option<usize>) -> Self {
        Self { budget, thinking_tokens: 0, fired: false }
    }

    /// Call when the prompt's last `<|content_thinking|>` is consumed. Resets
    /// the counter so history reasoning never counts against this turn.
    pub fn enter_turn(&mut self) {
        self.thinking_tokens = 0;
        self.fired = false;
    }

    pub fn hit(&self) -> bool {
        match self.budget {
            Some(b) => self.thinking_tokens >= b,
            None => false,
        }
    }

    /// Record one *generated* token that lives inside the thinking block.
    /// Returns the forced tokens exactly once (when the budget is reached).
    pub fn observe_thinking_token(&mut self, st: &SpecialTokens) -> Option<[u32; 3]> {
        if self.fired {
            return None;
        }
        self.thinking_tokens += 1;
        if self.hit() {
            self.fired = true;
            Some(st.force_end_of_thinking())
        } else {
            None
        }
    }

    /// `budget = 0` fires before any thinking token is generated.
    pub fn fire_if_zero(&mut self, st: &SpecialTokens) -> Option<[u32; 3]> {
        if !self.fired && self.budget == Some(0) {
            self.fired = true;
            Some(st.force_end_of_thinking())
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Chat session: drives a decode loop, forcing the end of thinking at the budget
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Next {
    /// Feed this token to the model (prompt token, or a forced control token).
    Feed(u32),
    /// Sample from the logits of the last fed token.
    Sample,
    /// Generation is over.
    Stop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Prompt,
    Thinking,
    Answer,
    Done,
}

/// Owns the prompt, the phase bookkeeping and the budget forcing for one turn.
///
/// Protocol:
/// ```ignore
/// loop {
///     match sess.next() {
///         Next::Feed(t) => { run_model(t); logits = ...; }
///         Next::Sample => { let t = sampler.sample(logits); sess.push(t); }
///         Next::Stop => break,
///     }
/// }
/// ```
pub struct ChatSession {
    pub st: SpecialTokens,
    pub phase: Phase,
    pub budget: ThinkBudget,
    pub max_tokens: usize,
    prompt: Vec<u32>,
    pi: usize,
    pending: Vec<u32>,
    generated: Vec<u32>,
    done: bool,
}

impl ChatSession {
    pub fn new(prompt: Vec<u32>, st: SpecialTokens, budget: Option<usize>, max_tokens: usize) -> Self {
        // The prompt ends with <|message_model|><|content_thinking|>; history
        // reasoning from earlier turns may also contain the marker, so take the
        // last one.
        let last_think = prompt.iter().rposition(|&t| t == st.content_thinking);
        let phase = if last_think.is_some() { Phase::Thinking } else { Phase::Answer };
        Self {
            st,
            phase,
            budget: ThinkBudget::new(budget),
            max_tokens,
            prompt,
            pi: 0,
            pending: Vec::new(),
            generated: Vec::new(),
            done: false,
        }
    }

    pub fn prompt_ids(&self) -> &[u32] {
        &self.prompt
    }

    pub fn generated(&self) -> &[u32] {
        &self.generated
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Next thing the driver must do.
    pub fn next(&mut self) -> Next {
        if self.done {
            return Next::Stop;
        }
        if self.pi < self.prompt.len() {
            return Next::Feed(self.prompt[self.pi]);
        }
        if let Some(&t) = self.pending.first() {
            return Next::Feed(t);
        }
        if self.generated.len() >= self.max_tokens {
            self.done = true;
            return Next::Stop;
        }
        // Budget 0 forces the end of thinking before any thinking token is
        // sampled, i.e. right after the prompt's <|content_thinking|>.
        if self.phase == Phase::Thinking {
            if let Some(f) = self.budget.fire_if_zero(&self.st) {
                self.pending = f.to_vec();
                self.phase = Phase::Answer;
                return Next::Feed(self.pending[0]);
            }
        }
        Next::Sample
    }

    /// Consume the token returned by `next()`.
    pub fn on_fed(&mut self, t: u32) {
        if self.pi < self.prompt.len() {
            let expect = self.prompt[self.pi];
            debug_assert_eq!(expect, t, "prompt feed out of order");
            self.pi += 1;
            if t == self.st.content_thinking {
                self.phase = Phase::Thinking;
                self.budget.enter_turn();
            }
            return;
        }
        if let Some(&head) = self.pending.first() {
            debug_assert_eq!(head, t, "forced feed out of order");
            if head == t {
                self.pending.remove(0);
            }
            if t == self.st.content_text {
                self.phase = Phase::Answer;
            }
        }
    }

    /// Record a sampled token.
    pub fn push(&mut self, t: u32) {
        self.generated.push(t);
        if t == self.st.model_end_sampling {
            self.done = true;
            return;
        }
        if self.phase == Phase::Thinking && t == self.st.end_message {
            self.phase = Phase::Answer;
            return;
        }
        if t == self.st.content_thinking {
            self.phase = Phase::Thinking;
            self.budget.enter_turn();
            return;
        }
        if t == self.st.content_text {
            self.phase = Phase::Answer;
            return;
        }
        if self.phase == Phase::Thinking {
            if let Some(force) = self.budget.observe_thinking_token(&self.st) {
                self.pending = force.to_vec();
                self.phase = Phase::Answer;
            }
        }
        if self.generated.len() >= self.max_tokens {
            self.done = true;
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn model_path() -> Option<std::path::PathBuf> {
        if let Ok(p) = std::env::var("INKLING_GGUF") {
            let p = std::path::PathBuf::from(p);
            return if p.exists() { Some(p) } else { None };
        }
        for cand in [
            r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf",
            r"C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf",
        ] {
            let p = std::path::PathBuf::from(cand);
            if p.exists() {
                return Some(p);
            }
        }
        None
    }

    /// Always runs: the hard-coded ids are the measured ones, and the synthetic
    /// vocabulary resolution must reproduce them.
    #[test]
    fn special_token_ids_are_200000_family() {
        let st = SpecialTokens::expected();
        assert_eq!(st.message_user, 200000);
        assert_eq!(st.message_model, 200001);
        assert_eq!(st.message_system, 200002);
        assert_eq!(st.content_text, 200004);
        assert_eq!(st.model_end_sampling, 200006);
        assert_eq!(st.content_thinking, 200008);
        assert_eq!(st.end_message, 200010);
        assert_eq!(st.force_end_of_thinking(), [200010, 200001, 200004]);

        // Synthetic vocab with the seven tokens at exactly these ids.
        let mut tokens: Vec<String> = (0..200000).map(|i| format!("t{i}")).collect();
        // fill ids 200000..200011 in ascending order
        let names = [
            (200000u32, S_MESSAGE_USER),
            (200001, S_MESSAGE_MODEL),
            (200002, S_MESSAGE_SYSTEM),
            (200003, "<|unused_200003|>"),
            (200004, S_CONTENT_TEXT),
            (200005, "<|content_image|>"),
            (200006, S_MODEL_END_SAMPLING),
            (200007, "<|unused_200007|>"),
            (200008, S_CONTENT_THINKING),
            (200009, "<|unused_200009|>"),
            (200010, S_END_MESSAGE),
        ];
        for (id, name) in names {
            assert_eq!(id as usize, tokens.len(), "id/token table drift");
            tokens.push(name.to_string());
        }
        let v = Vocab::synthetic(tokens.clone(), vec![]);
        let got = SpecialTokens::from_vocab(&v).expect("resolve control tokens");
        assert_eq!(got, st);

        // Duplicates must fail loudly.
        let mut dup = tokens.clone();
        dup.push(S_CONTENT_TEXT.to_string());
        let v2 = Vocab::synthetic(dup, vec![]);
        let err = SpecialTokens::from_vocab(&v2).unwrap_err();
        assert!(err.contains("appears 2 times"), "unexpected error: {err}");

        // Missing must fail loudly.
        let mut miss = tokens.clone();
        let idx = miss.iter().position(|t| t == S_END_MESSAGE).unwrap();
        miss.remove(idx);
        let v3 = Vocab::synthetic(miss, vec![]);
        let err = SpecialTokens::from_vocab(&v3).unwrap_err();
        assert!(err.contains("missing"), "unexpected error: {err}");
    }

    #[test]
    fn gguf_ids_match_measurement() {
        let Some(path) = model_path() else {
            eprintln!("SKIP gguf_ids_match_measurement: model not found");
            return;
        };
        let v = Vocab::load(&path).expect("load vocab");
        assert_eq!(v.model, "gpt2");
        assert_eq!(v.pre, "inkling2");
        assert!(v.n_vocab() >= 200_011);
        let st = SpecialTokens::from_vocab(&v).expect("resolve control tokens from GGUF");
        assert_eq!(st, SpecialTokens::expected(), "GGUF ids drifted from the measurement");
        for (name, id) in [
            (S_MESSAGE_USER, st.message_user),
            (S_MESSAGE_MODEL, st.message_model),
            (S_MESSAGE_SYSTEM, st.message_system),
            (S_CONTENT_TEXT, st.content_text),
            (S_CONTENT_THINKING, st.content_thinking),
            (S_END_MESSAGE, st.end_message),
            (S_MODEL_END_SAMPLING, st.model_end_sampling),
        ] {
            assert_eq!(v.tokens[id as usize], name);
            assert_eq!(v.token_types[id as usize], 3, "{name} should be a CONTROL token");
        }
    }

    #[test]
    fn encoder_matches_reference_ids() {
        let Some(path) = model_path() else {
            eprintln!("SKIP encoder_matches_reference_ids: model not found");
            return;
        };
        let v = Vocab::load(&path).expect("load vocab");
        // Reference ids from build/b12810-vulkan/llama-tokenize --ids.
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
            assert_eq!(v.encode(text), want, "encode mismatch for {text:?}");
        }
        // Round trip through the detokenizer.
        let ids = v.encode("Hi,  OK");
        assert_eq!(detokenize(&v, &ids), "Hi,  OK");
    }

    #[test]
    fn mixed_encoding_emits_control_tokens() {
        let Some(path) = model_path() else {
            eprintln!("SKIP mixed_encoding_emits_control_tokens: model not found");
            return;
        };
        let v = Vocab::load(&path).expect("load vocab");
        let ids = v.encode_mixed("a<|end_message|>b");
        assert_eq!(ids.len(), 3);
        assert_eq!(ids[1], 200010);
    }

    fn expected_two_turn() -> String {
        let msgs = [
            Message::system("You are terse."),
            Message::user("Hi"),
            Message::assistant("Hello!"),
            Message::user("Name a color."),
        ];
        let cfg = ChatConfig {
            system: None,
            effort: ReasoningEffort::Num(0.9),
            prime_thinking: true,
        };
        render(&msgs, &cfg)
    }

    #[test]
    fn template_two_turns() {
        let want = concat!(
            "<|message_system|><|content_text|>You are terse.<|end_message|>",
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
            "<|message_user|><|content_text|>Hi<|end_message|>",
            "<|message_model|><|content_text|>Hello!<|end_message|><|content_model_end_sampling|>",
            "<|message_user|><|content_text|>Name a color.<|end_message|>",
            "<|message_model|><|content_thinking|>",
        );
        assert_eq!(expected_two_turn(), want);
    }

    #[test]
    fn template_system_prefix_and_assistant_reasoning() {
        let msgs = [
            Message::user("q"),
            Message::assistant_turn("why", "because"),
            Message::user("q2"),
        ];
        let cfg = ChatConfig {
            system: Some("SYS".into()),
            effort: ReasoningEffort::Named("none"),
            prime_thinking: false,
        };
        let want = concat!(
            "<|message_system|><|content_text|>SYS<|end_message|>",
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
            "<|message_user|><|content_text|>q<|end_message|>",
            "<|message_model|><|content_thinking|>why<|end_message|>",
            "<|message_model|><|content_text|>because<|end_message|><|content_model_end_sampling|>",
            "<|message_user|><|content_text|>q2<|end_message|>",
        );
        assert_eq!(render(&msgs, &cfg), want);
    }

    #[test]
    fn effort_string_vs_float() {
        for (name, v) in EFFORT_MAP {
            assert_eq!(ReasoningEffort::parse(name).unwrap().value(), v);
            assert_eq!(ReasoningEffort::parse(name).unwrap(), ReasoningEffort::Named(name));
            assert_eq!(ReasoningEffort::parse(&v.to_string()).unwrap().value(), v);
        }
        assert_eq!(ReasoningEffort::parse("MEDIUM").unwrap().value(), 0.7);
        assert_eq!(ReasoningEffort::Named("medium").value(), 0.7);
        assert_eq!(ReasoningEffort::Num(0.7).value(), 0.7);
        assert_eq!(ReasoningEffort::Named("none").render(), "0");
        assert_eq!(ReasoningEffort::Num(0.9).render(), "0.9");
        assert_eq!(ReasoningEffort::Num(0.99).render(), "0.99");
        assert_eq!(ReasoningEffort::default().value(), 0.9);
        assert!(ReasoningEffort::parse("1.0").is_err());
        assert!(ReasoningEffort::parse("-0.1").is_err());
        assert!(ReasoningEffort::parse("bogus").is_err());
    }

    /// Drive a session with a scripted model: every sampled token is `fake`.
    /// Returns (fed tokens in order, sampled tokens in order).
    fn drive(prompt: Vec<u32>, budget: usize, fake: u32, max_tokens: usize) -> (Vec<u32>, Vec<u32>) {
        let st = SpecialTokens::expected();
        let mut s = ChatSession::new(prompt, st, Some(budget), max_tokens);
        let mut fed = Vec::new();
        let mut sampled = Vec::new();
        let mut guard = 0;
        loop {
            guard += 1;
            assert!(guard < 10_000, "session did not terminate");
            match s.next() {
                Next::Feed(t) => {
                    s.on_fed(t);
                    fed.push(t);
                }
                Next::Sample => {
                    sampled.push(fake);
                    s.push(fake);
                }
                Next::Stop => break,
            }
        }
        (fed, sampled)
    }

    fn prompt() -> Vec<u32> {
        let st = SpecialTokens::expected();
        vec![st.message_user, st.content_text, 100, 101, st.end_message,
             st.message_model, st.content_thinking]
    }

    #[test]
    fn budget_forcing_zero_one_fifty() {
        let st = SpecialTokens::expected();
        let base = prompt().len();

        // budget 0: force immediately after the prompt's content_thinking,
        // before any thinking token is sampled.
        let (fed, sampled) = drive(prompt(), 0, 1000, 40);
        assert_eq!(&fed[base..], &[st.end_message, st.message_model, st.content_text]);
        assert!(sampled.iter().all(|&t| t == 1000));
        assert_eq!(sampled.len(), 40);

        // budget 1: one thinking token, then the forced triple.
        let (fed, sampled) = drive(prompt(), 1, 1000, 40);
        assert_eq!(&fed[base..], &[st.end_message, st.message_model, st.content_text]);
        assert_eq!(sampled.len(), 40);

        // budget 50: 50 thinking tokens, then the forced triple.
        let (fed, sampled) = drive(prompt(), 50, 1000, 200);
        assert_eq!(&fed[base..], &[st.end_message, st.message_model, st.content_text]);
        assert_eq!(sampled.len(), 200);
    }

    /// The budget must stop thinking at exactly N tokens, checked with a model
    /// that keeps emitting thinking tokens forever.
    #[test]
    fn budget_phase_transition_is_exact() {
        let st = SpecialTokens::expected();
        for n in [0usize, 1, 2, 50] {
            let mut s = ChatSession::new(prompt(), st, Some(n), 1000);
            let base = prompt().len();
            let mut fed = 0usize;
            let mut tail = Vec::new();
            let mut thinking = 0usize;
            let mut guard = 0;
            loop {
                guard += 1;
                assert!(guard < 100_000);
                match s.next() {
                    Next::Feed(t) => {
                        s.on_fed(t);
                        if fed >= base {
                            tail.push(t);
                        }
                        fed += 1;
                    }
                    Next::Sample => {
                        if s.phase == Phase::Thinking {
                            thinking += 1;
                        }
                        s.push(1000);
                    }
                    Next::Stop => break,
                }
            }
            assert_eq!(thinking, n, "budget {n} must allow exactly {n} thinking tokens");
            assert_eq!(
                tail,
                vec![st.end_message, st.message_model, st.content_text],
                "forced triple for budget {n}"
            );
            assert_eq!(s.phase, Phase::Answer, "n={n}");
        }
    }

    #[test]
    fn stop_token_ends_generation() {
        let st = SpecialTokens::expected();
        let mut s = ChatSession::new(prompt(), st, None, 1000);
        let mut guard = 0;
        loop {
            guard += 1;
            assert!(guard < 10_000);
            match s.next() {
                Next::Feed(t) => s.on_fed(t),
                Next::Sample => {
                    if s.generated().len() == 3 {
                        s.push(st.model_end_sampling);
                    } else {
                        s.push(1000);
                    }
                }
                Next::Stop => break,
            }
        }
        assert_eq!(s.generated().last(), Some(&st.model_end_sampling));
        assert_eq!(s.generated().len(), 4);
        assert!(s.is_done());
    }

    #[test]
    fn max_tokens_ends_generation() {
        let st = SpecialTokens::expected();
        let mut s = ChatSession::new(prompt(), st, None, 5);
        let mut guard = 0;
        loop {
            guard += 1;
            assert!(guard < 10_000);
            match s.next() {
                Next::Feed(t) => s.on_fed(t),
                Next::Sample => s.push(1000),
                Next::Stop => break,
            }
        }
        assert_eq!(s.generated().len(), 5);
    }

    #[test]
    fn model_ends_thinking_on_its_own() {
        // If the model emits end_message itself, the budget must not fire a
        // second time.
        let st = SpecialTokens::expected();
        let mut s = ChatSession::new(prompt(), st, Some(10), 100);
        let mut guard = 0;
        loop {
            guard += 1;
            assert!(guard < 10_000);
            match s.next() {
                Next::Feed(t) => s.on_fed(t),
                Next::Sample => {
                    let n = s.generated().len();
                    let t = match n {
                        0 => 1000,
                        1 => st.end_message,
                        2 => st.message_model,
                        3 => st.content_text,
                        4 => 2000,
                        _ => st.model_end_sampling,
                    };
                    s.push(t);
                }
                Next::Stop => break,
            }
        }
        assert_eq!(s.phase, Phase::Answer);
        assert_eq!(s.generated(), &[1000, st.end_message, st.message_model, st.content_text, 2000, st.model_end_sampling]);
    }

    #[test]
    fn sampler_greedy_warning_and_determinism() {
        assert!(Sampler::greedy_warning(0.0).is_some());
        assert!(Sampler::greedy_warning(0.6).is_none());
        let mut s = Sampler::new(0.0, 1.0);
        let logits = vec![0.1, 5.0, 0.2];
        assert_eq!(s.sample(&logits), 1);
        // temp 0.6 is stochastic but a huge logit gap still wins almost always
        let mut s = Sampler::new(0.6, 1.0);
        let logits = vec![-10.0, 10.0, -10.0];
        assert_eq!(s.sample(&logits), 1);
        // top_p = 1.0 keeps the full distribution
        let mut a = Sampler::new(0.6, 1.0);
        let mut b = Sampler::new(0.6, 1.0);
        let lg: Vec<f32> = (0..16).map(|i| (i as f32) * 0.3).collect();
        let mut seq_a = Vec::new();
        for _ in 0..20 {
            seq_a.push(a.sample(&lg));
        }
        let mut seq_b = Vec::new();
        for _ in 0..20 {
            seq_b.push(b.sample(&lg));
        }
        assert_eq!(seq_a, seq_b, "same seed must reproduce");
    }

    #[test]
    fn detokenizer_and_stream_split() {
        let st = SpecialTokens::expected();
        // Synthetic vocab in the byte-mapped alphabet.
        let mut tokens: Vec<String> = (0..200110).map(|i| format!("x{i}")).collect();
        for (id, name) in [
            (200000u32, S_MESSAGE_USER),
            (200001, S_MESSAGE_MODEL),
            (200002, S_MESSAGE_SYSTEM),
            (200004, S_CONTENT_TEXT),
            (200006, S_MODEL_END_SAMPLING),
            (200008, S_CONTENT_THINKING),
            (200010, S_END_MESSAGE),
        ] {
            tokens[id as usize] = name.to_string();
        }
        let mut v = Vocab::synthetic(tokens, vec![]);
        let ids = [
            st.message_model,
            st.content_thinking,
            200100,
            200101,
            st.end_message,
            st.message_model,
            st.content_text,
            200102,
            st.end_message,
        ];
        v.tokens[200100] = byte_encode(b"think");
        v.tokens[200101] = byte_encode(b"ing");
        v.tokens[200102] = byte_encode(b"answer");
        let (think, answer, control) = split_thinking(&v, &st, &ids);
        assert_eq!(think, "thinking");
        assert_eq!(answer, "answer");
        assert_eq!(control.len(), 6);
        let text = detokenize(&v, &ids);
        assert!(text.contains("<|content_thinking|>thinking<|end_message|>"));
        assert!(text.ends_with("answer<|end_message|>"));
    }

    #[test]
    fn byte_map_roundtrip() {
        for b in 0..=255u8 {
            let s = byte_encode(&[b]);
            assert_eq!(byte_decode(&s), vec![b]);
        }
        // space is the 0x120 marker
        assert_eq!(byte_encode(b" "), "\u{120}");
        assert_eq!(byte_decode("\u{120}"), b" ".to_vec());
    }
}

#[cfg(test)]
impl Vocab {
    /// Vocabulary for tests that do not need the GGUF file.
    pub fn synthetic(tokens: Vec<String>, merges: Vec<String>) -> Self {
        let mut id_of = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            id_of.entry(t.clone()).or_insert(i as u32);
        }
        let mut ranks = HashMap::new();
        for (rank, m) in merges.iter().enumerate() {
            if let Some(pos) = m.char_indices().skip(1).find(|(_, c)| *c == ' ').map(|(i, _)| i) {
                ranks.entry(merge_key(&m[..pos], &m[pos + 1..])).or_insert(rank as u32);
            }
        }
        Self {
            path: std::path::PathBuf::new(),
            model: "gpt2".into(),
            pre: "inkling2".into(),
            // Mark "<|...|>" entries as CONTROL so the detokenizer prints them
            // literally, like the real vocabulary does.
            token_types: tokens
                .iter()
                .map(|t| if t.starts_with("<|") && t.ends_with("|>") { 3 } else { 1 })
                .collect(),
            tokens,
            chat_template: None,
            id_of,
            ranks,
        }
    }
}
