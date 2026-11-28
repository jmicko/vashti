//! The CPU reference (kuno-text's f64 graph) on a prompt: the top logits after it.
//! `PROMPT=... qwen_reference <shards...>`
use kuno_text::model::Qwen4Exp;
use kuno_text::threaded::ThreadedExecutor;
use std::sync::atomic::AtomicBool;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let file = kuno_text::GgufFile::open_shards(&paths, kuno_text::GgufLimits::default()).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&file, kuno_text::TokenizerLimits::default()).expect("tok");
    let prompt = std::env::var("PROMPT").unwrap_or_else(|_| "Write one sentence about rain.".into());
    let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let mut ids = tok.encode(&text, true).expect("encode");
    if let Ok(raw) = std::env::var("RAW") {
        ids = tok.encode(&raw, true).expect("encode");
    }
    if let Some(n) = std::env::var("N").ok().and_then(|v| v.parse::<usize>().ok()) {
        ids.truncate(n);
    }
    let graph = Qwen4Exp::bind(&file).expect("bind");
    let mut seq = graph.sequence(ids.len() + 1).expect("seq");
    let mut ex = ThreadedExecutor::new(16).expect("executor");
    let cancel = AtomicBool::new(false);
    let t = std::time::Instant::now();
    let mut logits = Vec::new();
    for &id in &ids {
        logits = graph.step(&mut ex, &mut seq, id, &cancel, |_| {}).expect("step");
        eprintln!("{:.1}s", t.elapsed().as_secs_f64());
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    let top: Vec<(usize, f32)> = idx[..4].iter().map(|&i| (i, logits[i])).collect();
    println!("reference top after prompt: {top:?}");
    if let Ok(out) = std::env::var("DUMP") {
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out, bytes).unwrap();
    }
}
