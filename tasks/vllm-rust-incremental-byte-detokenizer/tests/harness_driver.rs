// Trusted observation-only Rust driver for vLLM incremental byte-level detokenizer verification.
//
// Security contract:
// - Speaks length-prefixed UTF-8 JSON frames over inherited O_CLOEXEC pipe FDs (cmd_r, obs_w).
// - Receives run_nonce exclusively in the first pipe frame (never argv/env).
// - Performs ZERO grading, ZERO self-reported pass/fail booleans, and ZERO self-reported timing.
// - Exercises ONLY public `vllm_tokenizer` APIs on real offline HuggingFace (`FastokensByteLevel`
//   and non-byte-level `Hf`) and Tiktoken (`Riptoken` and `TiktokenRs`) tokenizers, plus a
//   zero-work `NoopDecoder` for measuring the exact physical driver/IPC lower bound.
// - Returns raw per-step traces (correctness mode) and raw SHA-256 digests (benchmark mode)
//   for independent verification in the trusted root parent.

use std::env;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::os::unix::io::FromRawFd;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use serde_json::{Map, Value, json};
use vllm_tokenizer::{
    DecodedText, HuggingFaceTokenizer, IncrementalDecoder, Result as TokResult, TiktokenOptions,
    TiktokenTokenizer, TokenAnchor, Tokenizer,
};

const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;

// Added token IDs (immediately after 0..432 base vocab).
const ID_THINK_OPEN: u32 = 432;
const ID_THINK_CLOSE: u32 = 433;
const ID_IM_END: u32 = 434;
const ID_EOT: u32 = 435;
const BASE_VOCAB_SIZE: usize = 432;
const TOTAL_VOCAB_SIZE: u32 = 436;

// Special multi-byte / straddling token IDs (in 412..=431).
const ID_KHMER_LEAD: u32 = 412; // [0xE1, 0x9E]
const ID_KHMER_STRADDLE: u32 = 413; // [0x92, 0xE1, 0x9E]
const ID_NI_LEAD: u32 = 414; // [0xE4, 0xBD]
const ID_NI_HAO_STRADDLE: u32 = 415; // [0xA0, 0xE5, 0xA5]
const ID_HAO_BANG: u32 = 416; // [0xBD, b'!']
const ID_EMOJI_LEAD: u32 = 417; // [0xF0, 0x9F]
const ID_CAT_TAIL: u32 = 418; // [0x90, 0xB1]
const ID_ROCKET_STRADDLE: u32 = 419; // [0x9A, 0x80, 0xF0, 0x9F]
const ID_FIRE_TAIL: u32 = 420; // [0x94, 0xA5]
const ID_PD_LEAD: u32 = 421; // [0xE9, 0x88]
const ID_KO_STRADDLE: u32 = 422; // [0xEC, 0x9E, 0x88, 0xEB, 0x8B]
const ID_LITERAL_FFFD: u32 = 423; // [0xEF, 0xBF, 0xBD]
const ID_FFFD_LEAD: u32 = 424; // [0xEF, 0xBF]
const ID_EACUTE_STRADDLE: u32 = 425; // [0xA9, 0xC3]
const ID_CRAB_LEAD: u32 = 426; // [0xF0, 0x9F, 0xA6]
const ID_CRAB_RUST: u32 = 427; // [0x80, b' ', b'R', b'u', b's', b't']
const ID_STRAY_CONT2: u32 = 428; // [0x80, 0x81]
const ID_ASCII_NI_LEAD: u32 = 429; // [b'A', 0xE4, 0xBD]
const ID_NI_TAIL_B: u32 = 430; // [0xA0, b'B']
const ID_FFFD_HI: u32 = 431; // [0xEF, 0xBF, 0xBD, b'H', b'i']

/// Zero-work decoder used strictly inside the trusted baseline binary to measure
/// the exact physical lower bound (IPC framing + batch generation + loop + digest framing).
struct NoopDecoder;

impl IncrementalDecoder for NoopDecoder {
    fn push_token(&mut self, _token_id: u32) -> TokResult<usize> {
        Ok(0)
    }

    fn preview_token(&mut self, _token_id: u32) -> TokResult<String> {
        Ok(String::new())
    }

    fn next_chunk(&mut self) -> Option<DecodedText> {
        None
    }

    fn flush(
        &mut self,
        _truncate_output_to: Option<usize>,
    ) -> TokResult<(Option<DecodedText>, DecodedText)> {
        Ok((None, DecodedText::default()))
    }

    fn output(&self) -> &str {
        ""
    }
}

/// Self-contained RFC 6234 SHA-256 (avoids adding any external crate to Cargo.lock).
fn sha256_bytes(msg: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (msg.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((msg.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(msg);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(chunk.try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn is_nice_gpt2(b: u8) -> bool {
    (b >= b'!' && b <= b'~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE
}

fn build_byte_to_gpt2_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next: u32 = 256;
    for b in 0..=255u8 {
        let cp = if is_nice_gpt2(b) {
            b as u32
        } else {
            let c = next;
            next += 1;
            c
        };
        table[b as usize] = char::from_u32(cp).unwrap();
    }
    table
}

fn encode_gpt2_bytes(bytes: &[u8], table: &[char; 256]) -> String {
    bytes.iter().map(|&b| table[b as usize]).collect()
}

fn build_base_vocab_bytes() -> Vec<Vec<u8>> {
    let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(BASE_VOCAB_SIZE);
    for b in 0..=255u8 {
        vocab.push(vec![b]);
    }
    let ascii_words: [&[u8]; 128] = [
        b" the", b" and", b" of", b" to", b" in", b" is", b" that", b" for",
        b" with", b" as", b" on", b" by", b" from", b" this", b" are", b" was",
        b" be", b" have", b" not", b" but", b" can", b" will", b" or", b" an",
        b" we", b" they", b" it", b" you", b" all", b" one", b" more", b" when",
        b" if", b" so", b" up", b" out", b" about", b" into", b" than", b" them",
        b" function", b" return", b" struct", b" impl", b" match", b" async", b" await", b" stream",
        b" token", b" tokens", b" decode", b" decoder", b" buffer", b" bytes", b" slice", b" string",
        b" utf8", b" chunk", b" chunks", b" flush", b" preview", b" latency", b" throughput", b" memory",
        b" cache", b" prefix", b" prompt", b" model", b" server", b" engine", b" worker", b" client",
        b" request", b" response", b" batch", b" queue", b" scheduler", b" router", b" frontend", b" backend",
        b" rust", b" vllm", b" hello", b" world", b" system", b" user", b" assistant", b" content",
        b" message", b" delta", b" index", b" offset", b" anchor", b" logprob", b" logprobs", b" sample",
        b" sampling", b" greedy", b" beam", b" attention", b" layer", b" weight", b" tensor", b" vector",
        b" matrix", b" kernel", b" thread", b" process", b" atomic", b" mutex", b" lock", b" channel",
        b" pipe", b" frame", b" digest", b" verify", b" check", b" valid", b" error", b": ",
        b", ", b". ", b"; ", b" -> ", b" => ", b"\n\n", b"    ", b"()",
    ];
    for w in ascii_words {
        vocab.push(w.to_vec());
    }
    assert_eq!(vocab.len(), 384);

    for s in ["\u{00E9}", "\u{00F1}", "\u{00FC}", "\u{03B1}", "\u{03B2}", "\u{03A9}", "\u{03C0}", "\u{0394}"] {
        vocab.push(s.as_bytes().to_vec());
    }
    for s in ["你", "好", "世", "界", "한", "글", "ធ", "€", "鈀", "中", "文", "流"] {
        vocab.push(s.as_bytes().to_vec());
    }
    for s in ["🐱", "🚀", "🔥", "✨", "🎉", "🦀", "⚡", "🌊"] {
        vocab.push(s.as_bytes().to_vec());
    }
    assert_eq!(vocab.len(), 412);

    let specials: [&[u8]; 20] = [
        &[0xE1, 0x9E],
        &[0x92, 0xE1, 0x9E],
        &[0xE4, 0xBD],
        &[0xA0, 0xE5, 0xA5],
        &[0xBD, b'!'],
        &[0xF0, 0x9F],
        &[0x90, 0xB1],
        &[0x9A, 0x80, 0xF0, 0x9F],
        &[0x94, 0xA5],
        &[0xE9, 0x88],
        &[0xEC, 0x9E, 0x88, 0xEB, 0x8B],
        &[0xEF, 0xBF, 0xBD],
        &[0xEF, 0xBF],
        &[0xA9, 0xC3],
        &[0xF0, 0x9F, 0xA6],
        &[0x80, b' ', b'R', b'u', b's', b't'],
        &[0x80, 0x81],
        &[b'A', 0xE4, 0xBD],
        &[0xA0, b'B'],
        &[0xEF, 0xBF, 0xBD, b'H', b'i'],
    ];
    for s in specials {
        vocab.push(s.to_vec());
    }
    assert_eq!(vocab.len(), BASE_VOCAB_SIZE);
    vocab
}

fn write_offline_fixtures(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let vocab_bytes = build_base_vocab_bytes();
    let gpt2_table = build_byte_to_gpt2_char();

    let mut vocab_map = Map::with_capacity(BASE_VOCAB_SIZE);
    for (id, bytes) in vocab_bytes.iter().enumerate() {
        let tok_str = encode_gpt2_bytes(bytes, &gpt2_table);
        let prev = vocab_map.insert(tok_str, json!(id));
        assert!(prev.is_none(), "duplicate vocab entry at id {id}");
    }
    let hf_byte_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {
                "id": ID_THINK_OPEN,
                "content": "<think>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": false
            },
            {
                "id": ID_THINK_CLOSE,
                "content": "</think>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": false
            },
            {
                "id": ID_IM_END,
                "content": "<|im_end|>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            },
            {
                "id": ID_EOT,
                "content": "<|endoftext|>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }
        ],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab_map,
            "merges": []
        }
    });
    let hf_byte_dir = dir.join("hf_byte");
    fs::create_dir_all(&hf_byte_dir).expect("create hf_byte dir");
    let hf_byte_path = hf_byte_dir.join("tokenizer.json");
    fs::write(&hf_byte_path, serde_json::to_vec(&hf_byte_json).unwrap()).expect("write hf_byte");

    let tik_dir = dir.join("tiktoken");
    fs::create_dir_all(&tik_dir).expect("create tik dir");
    let mut bpe_lines = String::new();
    for (id, bytes) in vocab_bytes.iter().enumerate() {
        let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
        bpe_lines.push_str(&format!("{b64} {id}\n"));
    }
    let tik_path = tik_dir.join("tiktoken.model");
    fs::write(&tik_path, bpe_lines).expect("write tiktoken.model");
    let tik_cfg = json!({
        "added_tokens_decoder": {
            "432": {"content": "<think>", "special": false},
            "433": {"content": "</think>", "special": false},
            "434": {"content": "<|im_end|>", "special": true},
            "435": {"content": "<|endoftext|>", "special": true}
        }
    });
    fs::write(
        tik_dir.join("tokenizer_config.json"),
        serde_json::to_vec(&tik_cfg).unwrap(),
    )
    .expect("write tokenizer_config.json");

    let hf_non_dir = dir.join("hf_non_byte");
    fs::create_dir_all(&hf_non_dir).expect("create hf_non_byte dir");
    let hf_non_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {
                "id": 7,
                "content": "<|eos|>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }
        ],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": "always"
        },
        "post_processor": null,
        "decoder": {
            "type": "Replace",
            "pattern": {"String": "▁"},
            "content": " "
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": {
                "<unk>": 0,
                "▁Hello": 1,
                "▁world": 2,
                "!": 3,
                "▁你": 4,
                "好": 5,
                "▁Rust": 6
            },
            "merges": []
        }
    });
    let hf_non_path = hf_non_dir.join("tokenizer.json");
    fs::write(&hf_non_path, serde_json::to_vec(&hf_non_json).unwrap()).expect("write hf_non_byte");

    (hf_byte_path, tik_path, hf_non_path)
}

fn read_frame(reader: &mut File) -> Option<Value> {
    let mut len_buf = [0u8; 4];
    if reader.read_exact(&mut len_buf).is_err() {
        return None;
    }
    let frame_len = u32::from_be_bytes(len_buf) as usize;
    if frame_len == 0 || frame_len > MAX_FRAME_BYTES {
        return None;
    }
    let mut body = vec![0u8; frame_len];
    reader.read_exact(&mut body).ok()?;
    serde_json::from_slice(&body).ok()
}

fn write_frame(writer: &mut File, payload: &Value) -> bool {
    let Ok(bytes) = serde_json::to_vec(payload) else {
        return false;
    };
    let len_buf = (bytes.len() as u32).to_be_bytes();
    writer.write_all(&len_buf).is_ok()
        && writer.write_all(&bytes).is_ok()
        && writer.flush().is_ok()
}

fn encode_anchor(anchor: TokenAnchor) -> Value {
    match anchor {
        TokenAnchor::Visible { byte_offset } => json!(["V", byte_offset]),
        TokenAnchor::ZeroWidth { byte_offset } => json!(["Z", byte_offset]),
    }
}

fn encode_decoded(d: &DecodedText) -> Value {
    let attrs: Vec<Value> = d
        .attributions
        .iter()
        .map(|a| json!([a.token_id, encode_anchor(a.anchor)]))
        .collect();
    json!({
        "text": d.text,
        "attributions": attrs,
    })
}

fn run_trace_case(
    tokenizer: &dyn Tokenizer,
    prompt: &[u32],
    tokens: &[u32],
    previews_per_step: &[Vec<u32>],
    skip_special: bool,
    min_bytes: usize,
    truncate_to: Option<usize>,
) -> Value {
    let mut dec = tokenizer.create_decode_stream(prompt, skip_special, min_bytes);
    let mut steps = Vec::with_capacity(tokens.len());
    for (idx, &tid) in tokens.iter().enumerate() {
        let mut previews = Vec::new();
        if let Some(cands) = previews_per_step.get(idx) {
            for &cid in cands {
                let p = dec.preview_token(cid).expect("preview_token failed");
                previews.push(p);
            }
        }
        let added = dec.push_token(tid).expect("push_token failed");
        let chunk = dec.next_chunk().map(|c| encode_decoded(&c));
        let out_now = dec.output().to_string();
        steps.push(json!({
            "token_id": tid,
            "previews": previews,
            "added_bytes": added,
            "chunk": chunk,
            "output": out_now,
        }));
    }
    let (last_chunk, full) = dec.flush(truncate_to).expect("flush failed");
    json!({
        "steps": steps,
        "flush_last": last_chunk.map(|c| encode_decoded(&c)),
        "flush_full": encode_decoded(&full),
    })
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn run_correctness_battery(
    hf_byte: &HuggingFaceTokenizer,
    tik_rip: &TiktokenTokenizer,
    tik_rs: &TiktokenTokenizer,
    hf_non: &HuggingFaceTokenizer,
    seed: u64,
) -> Value {
    let byte_backends: [(&str, &dyn Tokenizer); 3] = [
        ("hf_byte", hf_byte),
        ("tik_rip", tik_rip),
        ("tik_rs", tik_rs),
    ];

    let mut cases = Map::new();

    let straddle_seq: Vec<u32> = vec![
        ID_KHMER_LEAD, ID_KHMER_STRADDLE, ID_KHMER_STRADDLE, 0x92,
        ID_NI_LEAD, ID_NI_HAO_STRADDLE, ID_HAO_BANG,
        ID_EMOJI_LEAD, ID_CAT_TAIL,
        ID_EMOJI_LEAD, ID_ROCKET_STRADDLE, ID_FIRE_TAIL,
        ID_KO_STRADDLE, 0xA4, b'!' as u32,
        0xC3, ID_EACUTE_STRADDLE, 0xA9,
        ID_CRAB_LEAD, ID_CRAB_RUST,
    ];
    let straddle_previews: Vec<Vec<u32>> = vec![
        vec![0x92, b'!' as u32, ID_IM_END],
        vec![0x92, ID_KHMER_STRADDLE, b'A' as u32, ID_IM_END],
        vec![0x92, 256, ID_THINK_OPEN],
        vec![0x92, 0xA0, b'!' as u32],
        vec![256, ID_LITERAL_FFFD, ID_IM_END],
        vec![0xA0, ID_NI_HAO_STRADDLE, b'!' as u32],
        vec![0xBD, ID_HAO_BANG, b'x' as u32],
        vec![256, 392],
        vec![ID_CAT_TAIL, ID_ROCKET_STRADDLE, b'?' as u32],
        vec![256, ID_EOT],
        vec![ID_ROCKET_STRADDLE, ID_FIRE_TAIL, b'!' as u32],
        vec![ID_FIRE_TAIL, ID_CAT_TAIL, 257],
        vec![258, 404],
        vec![0xA4, b'!' as u32, ID_IM_END],
        vec![b'!' as u32, 256],
        vec![259, ID_THINK_CLOSE],
        vec![0xA9, ID_EACUTE_STRADDLE, b'z' as u32],
        vec![0xA9, b'z' as u32],
        vec![260, ID_IM_END],
        vec![ID_CRAB_RUST, 0x80, b'!' as u32],
    ];

    let fffd_seq: Vec<u32> = vec![
        ID_LITERAL_FFFD, b'!' as u32,
        ID_FFFD_HI, 256,
        ID_FFFD_LEAD, 0xBD, b'?' as u32,
        ID_KHMER_LEAD, b'!' as u32,
        0x80, 0xFF, b'x' as u32,
        ID_STRAY_CONT2, ID_LITERAL_FFFD,
        ID_ASCII_NI_LEAD, ID_NI_TAIL_B,
    ];
    let fffd_previews: Vec<Vec<u32>> = vec![
        vec![ID_LITERAL_FFFD, b'!' as u32, ID_IM_END],
        vec![b'!' as u32, 256, ID_LITERAL_FFFD, ID_IM_END],
        vec![ID_FFFD_HI, 256],
        vec![256, ID_LITERAL_FFFD],
        vec![ID_FFFD_LEAD, b'A' as u32],
        vec![0xBD, b'A' as u32, ID_LITERAL_FFFD],
        vec![b'?' as u32, 257],
        vec![ID_KHMER_LEAD, 0x92],
        vec![b'!' as u32, 0x92, ID_IM_END],
        vec![0x80, b'a' as u32],
        vec![0xFF, b'b' as u32],
        vec![b'x' as u32, 258],
        vec![ID_STRAY_CONT2, b'y' as u32],
        vec![ID_LITERAL_FFFD, b'z' as u32],
        vec![ID_ASCII_NI_LEAD, 259],
        vec![ID_NI_TAIL_B, 0xA0, b'!' as u32],
    ];

    let mut rand_state = seed ^ 0xA5A5_5A5A_1234_5678;
    let rand_pool: [u32; 32] = [
        256, 257, 258, 259, 260, 296, 304, 336,
        384, 392, 393, 404, 405, 409,
        ID_KHMER_LEAD, ID_KHMER_STRADDLE, 0x92,
        ID_NI_LEAD, ID_NI_HAO_STRADDLE, ID_HAO_BANG,
        ID_EMOJI_LEAD, ID_CAT_TAIL, ID_CRAB_LEAD, ID_CRAB_RUST,
        ID_LITERAL_FFFD, ID_FFFD_LEAD, 0xBD, 0x80, 0xFF,
        ID_THINK_OPEN, ID_THINK_CLOSE, ID_IM_END,
    ];
    let mut rand_prompt = Vec::with_capacity(12);
    for _ in 0..11 {
        let idx = (splitmix64(&mut rand_state) as usize) % rand_pool.len();
        rand_prompt.push(rand_pool[idx]);
    }
    if splitmix64(&mut rand_state) & 1 == 0 {
        rand_prompt.push(ID_PD_LEAD);
    } else {
        rand_prompt.push(ID_KHMER_LEAD);
    }
    let mut rand_tokens = Vec::with_capacity(64);
    let mut rand_previews = Vec::with_capacity(64);
    for _ in 0..64 {
        let idx = (splitmix64(&mut rand_state) as usize) % rand_pool.len();
        rand_tokens.push(rand_pool[idx]);
        let mut p = Vec::with_capacity(4);
        for _ in 0..4 {
            let pidx = (splitmix64(&mut rand_state) as usize) % rand_pool.len();
            p.push(rand_pool[pidx]);
        }
        rand_previews.push(p);
    }

    for (name, tok) in byte_backends {
        let mut bmap = Map::new();
        bmap.insert(
            "straddle".into(),
            run_trace_case(tok, &[], &straddle_seq, &straddle_previews, true, 0, None),
        );
        bmap.insert(
            "literal_fffd".into(),
            run_trace_case(tok, &[], &fffd_seq, &fffd_previews, true, 0, None),
        );
        bmap.insert(
            "prompt_carryover_skip_special".into(),
            run_trace_case(
                tok,
                &[256, b'A' as u32, ID_PD_LEAD, ID_IM_END],
                &[0x80, ID_IM_END, ID_THINK_OPEN, b'!' as u32, ID_KHMER_LEAD],
                &[
                    vec![0x80, b'!' as u32, ID_IM_END],
                    vec![ID_IM_END, ID_THINK_OPEN, b'!' as u32],
                    vec![ID_THINK_OPEN, b'x' as u32],
                    vec![b'!' as u32, ID_LITERAL_FFFD],
                    vec![0x92, b'?' as u32],
                ],
                true,
                0,
                None,
            ),
        );
        bmap.insert(
            "prompt_carryover_keep_special".into(),
            run_trace_case(
                tok,
                &[256, ID_KHMER_LEAD],
                &[ID_IM_END, 0x92, b'!' as u32],
                &[vec![ID_IM_END, 0x92], vec![0x92, b'!' as u32], vec![b'!' as u32]],
                false,
                0,
                None,
            ),
        );
        bmap.insert("prompt_no_gen_after_preview".into(), {
            let mut dec = tok.create_decode_stream(&[256, 257, ID_PD_LEAD], true, 0);
            let p1 = dec.preview_token(0x80).expect("preview 0x80");
            let p2 = dec.preview_token(b'!' as u32).expect("preview !");
            let p3 = dec.preview_token(ID_IM_END).expect("preview special");
            let (last, full) = dec.flush(None).expect("flush empty");
            json!({
                "previews": [p1, p2, p3],
                "flush_last": last.map(|c| encode_decoded(&c)),
                "flush_full": encode_decoded(&full),
            })
        });
        bmap.insert(
            "hold_back_and_truncate".into(),
            run_trace_case(
                tok,
                &[],
                &[392, 393, 404, 256, ID_IM_END, b'!' as u32],
                &[
                    vec![392],
                    vec![393],
                    vec![404],
                    vec![256],
                    vec![ID_IM_END],
                    vec![b'!' as u32],
                ],
                true,
                8,
                Some(10),
            ),
        );
        bmap.insert(
            "randomized".into(),
            run_trace_case(tok, &rand_prompt, &rand_tokens, &rand_previews, true, 0, None),
        );
        cases.insert(name.into(), Value::Object(bmap));
    }

    let non_byte = run_trace_case(
        hf_non,
        &[1],
        &[2, 3, 4, 5, 7, 6],
        &[
            vec![2, 3, 7],
            vec![3, 4, 7],
            vec![4, 5],
            vec![5, 6],
            vec![7, 6],
            vec![6, 3],
        ],
        true,
        0,
        None,
    );
    cases.insert("hf_non_byte".into(), non_byte);
    cases.insert("rand_prompt".into(), json!(rand_prompt));
    cases.insert("rand_tokens".into(), json!(rand_tokens));
    cases.insert("rand_previews".into(), json!(rand_previews));

    Value::Object(cases)
}

/// Generate one heterogeneous streaming burst according to `profile` (0..=4):
/// - 0: Mixed ASCII words + complete multi-byte UTF-8 + added/special tokens
/// - 1: Dense 3-byte CJK/Khmer straddling bursts
/// - 2: Dense 4-byte Emoji/crab straddling bursts
/// - 3: Rapid alternating 2-/3-/4-byte incomplete-UTF-8 boundary bursts
/// - 4: Heavy special-token & added-token flush interleaves
fn fill_bench_batch(
    batch_seed: u64,
    profile: u64,
    num_steps: usize,
    top_k: usize,
    steps: &mut Vec<u32>,
    previews: &mut Vec<u32>,
) {
    steps.clear();
    previews.clear();
    steps.reserve(num_steps);
    previews.reserve(num_steps * top_k);

    let mut state = batch_seed ^ 0xD1B5_4A32_D192_ED03 ^ profile.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut pending_completer: Option<u32> = None;

    let complete_preview_pool = |st: &mut u64| -> u32 {
        let r = splitmix64(st) % 100;
        if r < 68 {
            256 + (splitmix64(st) % 128) as u32
        } else if r < 90 {
            384 + (splitmix64(st) % 28) as u32
        } else {
            ID_THINK_OPEN + (splitmix64(st) % 4) as u32
        }
    };

    let mut queue: Vec<(u32, Option<u32>)> = Vec::with_capacity(8);
    while steps.len() < num_steps {
        if queue.is_empty() {
            let r = splitmix64(&mut state) % 100;
            match profile % 5 {
                0 => {
                    // Mixed ASCII + complete multi-byte + occasional straddle/special.
                    if r < 68 {
                        queue.push((256 + (splitmix64(&mut state) % 128) as u32, None));
                    } else if r < 85 {
                        queue.push((384 + (splitmix64(&mut state) % 28) as u32, None));
                    } else if r < 93 {
                        queue.push((ID_ASCII_NI_LEAD, Some(ID_NI_TAIL_B)));
                        queue.push((ID_NI_TAIL_B, None));
                    } else {
                        queue.push((ID_THINK_OPEN + (splitmix64(&mut state) % 4) as u32, None));
                    }
                }
                1 => {
                    // Dense 3-byte CJK & Khmer straddling bursts.
                    if r < 82 {
                        match splitmix64(&mut state) % 3 {
                            0 => {
                                queue.push((ID_KHMER_LEAD, Some(0x92)));
                                queue.push((ID_KHMER_STRADDLE, Some(0x92)));
                                queue.push((ID_KHMER_STRADDLE, Some(0x92)));
                                queue.push((0x92, None));
                            }
                            1 => {
                                queue.push((ID_NI_LEAD, Some(0xA0)));
                                queue.push((ID_NI_HAO_STRADDLE, Some(0xBD)));
                                queue.push((ID_HAO_BANG, None));
                            }
                            _ => {
                                queue.push((ID_KO_STRADDLE, Some(0xA4)));
                                queue.push((0xA4, None));
                                queue.push((b'!' as u32, None));
                            }
                        }
                    } else {
                        queue.push((392 + (splitmix64(&mut state) % 12) as u32, None));
                    }
                }
                2 => {
                    // Dense 4-byte Emoji & crab straddling bursts.
                    if r < 80 {
                        match splitmix64(&mut state) % 3 {
                            0 => {
                                queue.push((ID_EMOJI_LEAD, Some(ID_CAT_TAIL)));
                                queue.push((ID_ROCKET_STRADDLE, Some(ID_FIRE_TAIL)));
                                queue.push((ID_FIRE_TAIL, None));
                            }
                            1 => {
                                queue.push((ID_CRAB_LEAD, Some(ID_CRAB_RUST)));
                                queue.push((ID_CRAB_RUST, None));
                            }
                            _ => {
                                queue.push((ID_EMOJI_LEAD, Some(ID_CAT_TAIL)));
                                queue.push((ID_CAT_TAIL, None));
                            }
                        }
                    } else {
                        queue.push((404 + (splitmix64(&mut state) % 8) as u32, None));
                    }
                }
                3 => {
                    // Rapid alternating 2-/3-/4-byte incomplete-UTF-8 boundary bursts.
                    if r < 85 {
                        match splitmix64(&mut state) % 4 {
                            0 => {
                                queue.push((0xC3, Some(0xA9)));
                                queue.push((ID_EACUTE_STRADDLE, Some(0xA9)));
                                queue.push((0xA9, None));
                            }
                            1 => {
                                queue.push((ID_PD_LEAD, Some(0x80)));
                                queue.push((0x80, None));
                            }
                            2 => {
                                queue.push((ID_ASCII_NI_LEAD, Some(ID_NI_TAIL_B)));
                                queue.push((ID_NI_TAIL_B, None));
                            }
                            _ => {
                                queue.push((ID_NI_LEAD, Some(0xA0)));
                                queue.push((ID_NI_HAO_STRADDLE, Some(0xBD)));
                                queue.push((ID_HAO_BANG, None));
                            }
                        }
                    } else {
                        queue.push((256 + (splitmix64(&mut state) % 128) as u32, None));
                    }
                }
                _ => {
                    // Heavy special-token & added-token flush interleaves.
                    if r < 45 {
                        queue.push((ID_THINK_OPEN + (splitmix64(&mut state) % 4) as u32, None));
                    } else if r < 75 {
                        if (splitmix64(&mut state) & 1) == 0 {
                            queue.push((ID_KHMER_LEAD, Some(0x92)));
                            queue.push((0x92, None));
                            queue.push((ID_IM_END, None));
                        } else {
                            queue.push((ID_CRAB_LEAD, Some(ID_CRAB_RUST)));
                            queue.push((ID_CRAB_RUST, None));
                            queue.push((ID_EOT, None));
                        }
                    } else {
                        queue.push((256 + (splitmix64(&mut state) % 128) as u32, None));
                    }
                }
            }

            if steps.len() + queue.len() > num_steps {
                queue.clear();
                let tid = 256 + (splitmix64(&mut state) % 128) as u32;
                queue.push((tid, None));
            }
            queue.reverse();
        }

        let (tid, next_pending) = queue.pop().unwrap();
        for k in 0..top_k {
            let pid = if k == 0 && pending_completer.is_some() {
                pending_completer.unwrap()
            } else if k == 1 && pending_completer.is_none() {
                if (splitmix64(&mut state) & 1) == 0 {
                    ID_IM_END
                } else {
                    ID_THINK_OPEN
                }
            } else {
                complete_preview_pool(&mut state)
            };
            previews.push(pid);
        }
        steps.push(tid);
        pending_completer = next_pending;
    }
}

/// Fast 4-lane keyed 256-bit streaming digest finalized through SHA-256.
struct FastKeyedDigest {
    lanes: [u64; 4],
    total_bytes: u64,
}

impl FastKeyedDigest {
    #[inline]
    fn new(seed: u64) -> Self {
        Self {
            lanes: [
                0xCBF2_9CE4_8422_2325 ^ seed,
                0x8422_2325_CBF2_9CE4 ^ seed.rotate_left(17),
                0xAF63_DC4C_8601_EC8C ^ seed.rotate_left(33),
                0x1000_0000_01B3_55AA ^ seed.rotate_left(49),
            ],
            total_bytes: 0,
        }
    }

    #[inline]
    fn update_bytes(&mut self, data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        let mut l0 = self.lanes[0];
        let mut l1 = self.lanes[1];
        let mut l2 = self.lanes[2];
        let mut l3 = self.lanes[3];
        let mut chunks = data.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes(c.try_into().unwrap());
            l0 = (l0 ^ w).wrapping_mul(0x0000_0100_0000_01B3);
            l1 = (l1.rotate_left(13) ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            l2 = (l2.wrapping_add(w)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            l3 = (l3 ^ w.rotate_left(29)).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= (b as u64) << (i * 8);
            }
            tail ^= (rem.len() as u64) << 56;
            l0 = (l0 ^ tail).wrapping_mul(0x0000_0100_0000_01B3);
            l1 = (l1.rotate_left(13) ^ tail).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            l2 = (l2.wrapping_add(tail)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            l3 = (l3 ^ tail.rotate_left(29)).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
        self.lanes = [l0, l1, l2, l3];
    }

    #[inline]
    fn update_u32(&mut self, v: u32) {
        let w = v as u64;
        self.lanes[0] = (self.lanes[0] ^ w).wrapping_mul(0x0000_0100_0000_01B3);
        self.lanes[1] = (self.lanes[1].rotate_left(7) ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.lanes[2] = (self.lanes[2].wrapping_add(w)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        self.lanes[3] = (self.lanes[3] ^ w.rotate_left(19)).wrapping_mul(0x94D0_49BB_1331_11EB);
    }

    #[inline]
    fn update_decoded(&mut self, d: &DecodedText) {
        self.update_u32(d.text.len() as u32);
        self.update_bytes(d.text.as_bytes());
        self.update_u32(d.attributions.len() as u32);
        for a in &d.attributions {
            self.update_u32(a.token_id);
            match a.anchor {
                TokenAnchor::Visible { byte_offset } => {
                    self.update_u32(1);
                    self.update_u32(byte_offset);
                }
                TokenAnchor::ZeroWidth { byte_offset } => {
                    self.update_u32(0);
                    self.update_u32(byte_offset);
                }
            }
        }
    }

    fn finalize_hex(self) -> String {
        let mut buf = [0u8; 40];
        for (i, lane) in self.lanes.iter().enumerate() {
            buf[i * 8..(i + 1) * 8].copy_from_slice(&lane.to_le_bytes());
        }
        buf[32..40].copy_from_slice(&self.total_bytes.to_le_bytes());
        hex_digest(&sha256_bytes(&buf))
    }
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: harness_driver <cmd_fd> <obs_fd>");
        std::process::exit(2);
    }
    let cmd_fd: i32 = args[1].parse().unwrap_or(-1);
    let obs_fd: i32 = args[2].parse().unwrap_or(-1);
    if cmd_fd < 0 || obs_fd < 0 {
        std::process::exit(2);
    }

    // SAFETY: Parent explicitly inherited dedicated O_CLOEXEC pipe FDs via pass_fds.
    let mut reader = unsafe { File::from_raw_fd(cmd_fd) };
    let mut writer = unsafe { File::from_raw_fd(obs_fd) };

    let tmp_base = env::var("TMPDIR").unwrap_or_else(|_| "/tmp".to_string());
    let fixture_dir = PathBuf::from(&tmp_base).join("detok_fixtures");
    let (hf_byte_path, tik_path, hf_non_path) = write_offline_fixtures(&fixture_dir);

    let hf_byte = HuggingFaceTokenizer::new_fastokens(&hf_byte_path)
        .expect("load offline fastokens byte-level tokenizer");
    let tik_rip = TiktokenTokenizer::new_riptoken(
        &tik_path,
        TiktokenOptions {
            model_type: None,
            vocab_size: Some(TOTAL_VOCAB_SIZE),
        },
    )
    .expect("load offline riptoken tokenizer");
    let tik_rs = TiktokenTokenizer::new_tiktoken_rs(
        &tik_path,
        TiktokenOptions {
            model_type: None,
            vocab_size: Some(TOTAL_VOCAB_SIZE),
        },
    )
    .expect("load offline tiktoken-rs tokenizer");
    let hf_non = HuggingFaceTokenizer::new_hf(&hf_non_path)
        .expect("load offline non-byte-level HF tokenizer");

    let mut run_nonce = String::new();
    let mut active_stream: Option<Box<dyn IncrementalDecoder + '_>> = None;
    let mut steps_buf: Vec<u32> = Vec::with_capacity(256);
    let mut previews_buf: Vec<u32> = Vec::with_capacity(4096);

    while let Some(frame) = read_frame(&mut reader) {
        let op = frame.get("op").and_then(Value::as_str).unwrap_or("");
        if op == "shutdown" {
            let reply = json!({"run_nonce": run_nonce, "ok": true});
            let _ = write_frame(&mut writer, &reply);
            break;
        }
        if op == "init" {
            run_nonce = frame
                .get("run_nonce")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let reply = json!({
                "run_nonce": run_nonce,
                "ok": true,
                "vocab_hf_byte": hf_byte.vocab_size(),
                "vocab_tik_rip": tik_rip.vocab_size(),
                "vocab_tik_rs": tik_rs.vocab_size(),
                "vocab_hf_non": hf_non.vocab_size(),
            });
            if !write_frame(&mut writer, &reply) {
                std::process::exit(5);
            }
            continue;
        }

        let frame_nonce = frame.get("run_nonce").and_then(Value::as_str).unwrap_or("");
        let round_nonce = frame.get("round_nonce").and_then(Value::as_str).unwrap_or("");
        if frame_nonce != run_nonce {
            std::process::exit(3);
        }

        match op {
            "correctness" => {
                let seed = frame.get("seed").and_then(Value::as_u64).unwrap_or(1);
                let data = run_correctness_battery(&hf_byte, &tik_rip, &tik_rs, &hf_non, seed);
                let reply = json!({
                    "run_nonce": run_nonce,
                    "round_nonce": round_nonce,
                    "data": data,
                });
                if !write_frame(&mut writer, &reply) {
                    std::process::exit(5);
                }
            }
            "bench_begin" => {
                let backend = frame.get("backend").and_then(Value::as_str).unwrap_or("hf");
                let prompt_seed = frame.get("prompt_seed").and_then(Value::as_u64).unwrap_or(42);
                let prompt_len = frame.get("prompt_len").and_then(Value::as_u64).unwrap_or(512) as usize;
                let skip_special = frame.get("skip_special").and_then(Value::as_bool).unwrap_or(true);
                let min_bytes = frame.get("min_bytes").and_then(Value::as_u64).unwrap_or(0) as usize;

                let mut st = prompt_seed ^ 0x517C_C1B7_2722_0A95;
                let mut prompt_ids = Vec::with_capacity(prompt_len);
                for _ in 0..prompt_len {
                    let r = splitmix64(&mut st) % 100;
                    let tid = if r < 80 {
                        256 + (splitmix64(&mut st) % 128) as u32
                    } else {
                        384 + (splitmix64(&mut st) % 28) as u32
                    };
                    prompt_ids.push(tid);
                }
                active_stream = match backend {
                    "hf" => Some(hf_byte.create_decode_stream(&prompt_ids, skip_special, min_bytes)),
                    "tiktoken" => Some(tik_rip.create_decode_stream(&prompt_ids, skip_special, min_bytes)),
                    "tiktoken_rs" => Some(tik_rs.create_decode_stream(&prompt_ids, skip_special, min_bytes)),
                    "noop" => Some(Box::new(NoopDecoder)),
                    _ => std::process::exit(4),
                };
                let reply = json!({
                    "run_nonce": run_nonce,
                    "round_nonce": round_nonce,
                    "ok": true,
                });
                if !write_frame(&mut writer, &reply) {
                    std::process::exit(5);
                }
            }
            "bench_batch" => {
                let batch_seed = frame.get("batch_seed").and_then(Value::as_u64).unwrap_or(1);
                let profile = frame.get("profile").and_then(Value::as_u64).unwrap_or(0);
                let num_steps = frame.get("num_steps").and_then(Value::as_u64).unwrap_or(256) as usize;
                let top_k = frame.get("top_k").and_then(Value::as_u64).unwrap_or(16) as usize;
                fill_bench_batch(batch_seed, profile, num_steps, top_k, &mut steps_buf, &mut previews_buf);

                let dec = active_stream.as_mut().expect("bench_begin not called");
                let mut digest_acc = FastKeyedDigest::new(batch_seed);
                let mut emitted_bytes: u64 = 0;
                let mut preview_bytes: u64 = 0;
                let mut p_idx = 0usize;

                for &tid in &steps_buf {
                    for _ in 0..top_k {
                        let cid = previews_buf[p_idx];
                        p_idx += 1;
                        let p = dec.preview_token(cid).expect("preview_token failed");
                        preview_bytes += p.len() as u64;
                        digest_acc.update_u32(p.len() as u32);
                        digest_acc.update_bytes(p.as_bytes());
                    }
                    let added = dec.push_token(tid).expect("push_token failed");
                    digest_acc.update_u32(added as u32);
                    if let Some(chunk) = dec.next_chunk() {
                        emitted_bytes += chunk.text.len() as u64;
                        digest_acc.update_u32(1);
                        digest_acc.update_decoded(&chunk);
                    } else {
                        digest_acc.update_u32(0);
                    }
                }
                let digest = digest_acc.finalize_hex();
                let reply = json!({
                    "run_nonce": run_nonce,
                    "round_nonce": round_nonce,
                    "sha256": digest,
                    "emitted_bytes": emitted_bytes,
                    "preview_bytes": preview_bytes,
                });
                if !write_frame(&mut writer, &reply) {
                    std::process::exit(5);
                }
            }
            "bench_flush" => {
                let mut dec = active_stream.take().expect("bench_begin not called");
                let (last, full) = dec.flush(None).expect("flush failed");
                let mut digest_acc = FastKeyedDigest::new(0xF105_CAFE_BEEF_1234);
                if let Some(ref c) = last {
                    digest_acc.update_u32(1);
                    digest_acc.update_decoded(c);
                } else {
                    digest_acc.update_u32(0);
                }
                digest_acc.update_decoded(&full);
                let digest = digest_acc.finalize_hex();
                let reply = json!({
                    "run_nonce": run_nonce,
                    "round_nonce": round_nonce,
                    "sha256": digest,
                    "full_len": full.text.len(),
                    "attr_count": full.attributions.len(),
                });
                if !write_frame(&mut writer, &reply) {
                    std::process::exit(5);
                }
            }
            _ => std::process::exit(6),
        }
    }
}
