//! Greedy decoding with qwen4exp, one token at a time (a check against the reference).
//! `PROMPT=... N=32 cargo run --release -p kuno-llm --example qwen_greedy -- <shards...>`
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::arch::qwen4exp::Qwen4Exp;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    let prompt = std::env::var("PROMPT").unwrap_or_else(|_| "Write one sentence about rain.".into());
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let ids = tok.encode(&text, true).expect("encode");
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let t0 = std::time::Instant::now();
    let mut m = Qwen4Exp::new(&g, gpu, 2048).expect("engine");
    eprintln!("loaded in {:.1}s; prompt {} tokens", t0.elapsed().as_secs_f64(), ids.len());
    let t1 = std::time::Instant::now();
    for &t in &ids {
        m.step(t).expect("step");
    }
    eprintln!("prompt {:.1}s", t1.elapsed().as_secs_f64());
    let mut out = Vec::new();
    let t2 = std::time::Instant::now();
    for _ in 0..n {
        let logits = m.logits().expect("logits");
        let mut best = 0;
        for (i, v) in logits.iter().enumerate() {
            if *v > logits[best] {
                best = i;
            }
        }
        out.push(best as u32);
        eprint!("{} ", best);
        if best as u32 == tok.eos_token_id() || tok.is_special(best as u32) {
            break;
        }
        m.step(best as u32).expect("step");
    }
    eprintln!("\n{} tokens in {:.1}s", out.len(), t2.elapsed().as_secs_f64());
    println!("{}", tok.decode(&out).unwrap_or_default());
}
