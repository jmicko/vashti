//! Greedy decoding with qwen4exp, printing each step's chosen token and the most probable
//! tokens with their probabilities (softmax of the full logits) as JSON lines, to compare with
//! llama.cpp's `/completion` `n_probs` on the same prompt.
//! `PROMPT=... N=32 TOP=5 cargo run --release -p kuno-llm --example qwen_probs -- <shards...>`
//! `PROMPT_IDS` (a JSON array of token ids) bypasses the tokenizer.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::arch::qwen4exp::Qwen4Exp;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    let ids: Vec<u32> = match std::env::var("PROMPT_IDS") {
        Ok(json) => serde_json::from_str(&json).expect("PROMPT_IDS"),
        Err(_) => {
            let prompt = std::env::var("PROMPT").unwrap_or_else(|_| "Write one sentence about rain.".into());
            let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
            tok.encode(&text, true).expect("encode")
        }
    };
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let top: usize = std::env::var("TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).expect("gpu");
    let t0 = std::time::Instant::now();
    let ctx = std::env::var("CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let mut m = Qwen4Exp::new(&g, gpu, ctx).expect("engine");
    eprintln!("loaded in {:.1}s; prompt {} tokens", t0.elapsed().as_secs_f64(), ids.len());
    println!("{}", serde_json::json!({"prompt": ids}));
    // CHUNK: the prompt in pieces of this many tokens (1: the single-token path only).
    let chunk: usize = std::env::var("CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(ids.len());
    let tp = std::time::Instant::now();
    for piece in ids.chunks(chunk.max(1)) {
        if piece.len() == 1 {
            m.step(piece[0]).expect("step");
        } else {
            m.prompt(piece).expect("prompt");
        }
    }
    eprintln!("prompt in {:.2}s ({:.0} tok/s)", tp.elapsed().as_secs_f64(), ids.len() as f64 / tp.elapsed().as_secs_f64());
    let t1 = std::time::Instant::now();
    for step in 0..n {
        let logits = m.full_logits().expect("logits");
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = logits.iter().map(|&l| ((l - max) as f64).exp()).sum();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let best: Vec<_> = order[..top]
            .iter()
            .map(|&i| serde_json::json!([i, (((logits[i] - max) as f64).exp() / sum), logits[i]]))
            .collect();
        let next = order[0] as u32;
        let piece = tok.decode(&[next]).unwrap_or_default();
        println!("{}", serde_json::json!({"step": step, "token": next, "piece": piece, "top": best}));
        if step + 1 < n {
            m.step(next).expect("step");
        }
    }
    eprintln!("{n} steps in {:.1}s", t1.elapsed().as_secs_f64());
}
