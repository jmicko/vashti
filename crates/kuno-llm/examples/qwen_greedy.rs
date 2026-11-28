//! Greedy decoding with qwen4exp, one token at a time (a check against the reference).
//! `PROMPT=... N=32 cargo run --release -p kuno-llm --example qwen_greedy -- <shards...>`
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::arch::qwen4exp::Qwen4Exp;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    let mut prompt = std::env::var("PROMPT").unwrap_or_else(|_| "Write one sentence about rain.".into());
    if let Ok(path) = std::env::var("PROMPT_FILE") {
        prompt = std::fs::read_to_string(path).expect("prompt file");
    }
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let ids = tok.encode(&text, true).expect("encode");
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let t0 = std::time::Instant::now();
    let mut m = Qwen4Exp::new(&g, gpu, 2048).expect("engine");
    if std::env::var("PROFILE_PROMPT").is_ok() {
        *kuno_llm::ops::PROFILE.lock().unwrap() = Some(Default::default());
    }
    eprintln!("loaded in {:.1}s; prompt {} tokens", t0.elapsed().as_secs_f64(), ids.len());
    let t1 = std::time::Instant::now();
    let batch: usize = std::env::var("BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
    for chunk in ids.chunks(batch) {
        m.forward(chunk, false).expect("forward");
    }
    eprintln!("prompt {:.1}s; route waits {:.2}s, host experts {:.2}s, trades {:.2}s, input {:.2}s", t1.elapsed().as_secs_f64(), m.split[0], m.split[1], m.split[2], m.prep[0]);
    if let Some(map) = kuno_llm::ops::PROFILE.lock().unwrap().as_ref() {
        for (k, (t, c)) in map {
            eprintln!("{k:12} {:8.1} ms  ({c} steps)", t / 1e6);
        }
    }
    let c = m.candidates().expect("candidates");
    eprintln!("top after prompt: {:?}", &c[..4]);
    let mut out = Vec::new();
    m.timing = [0.0; 2];
    m.split = [0.0; 3];
    m.prep = [0.0; 3];
    m.host_count.store(0, std::sync::atomic::Ordering::Relaxed);
    eprintln!("slots per block {}", m.capacity);
    if std::env::var("PROFILE").is_ok() {
        *kuno_llm::ops::PROFILE.lock().unwrap() = Some(Default::default());
    }
    let t2 = std::time::Instant::now();
    for _ in 0..n {
        let best = m.candidates().expect("candidates")[0].0 as usize;
        out.push(best as u32);
        eprint!("{} ", best);
        if std::env::var("KUNO_LLM_NO_HOST").is_err() && (best as u32 == tok.eos_token_id() || tok.is_special(best as u32)) {
            break;
        }
        m.step(best as u32).expect("step");
    }
    eprintln!("\n{} tokens in {:.1}s; device {:.2}s, host experts {:.2}s ({} runs)", out.len(), t2.elapsed().as_secs_f64(), m.timing[0], m.timing[1], m.host_count.load(std::sync::atomic::Ordering::Relaxed));
    eprintln!("input {:.2}s, record {:.2}s, submit {:.2}s", m.prep[0], m.prep[1], m.prep[2]);
    eprintln!("route waits {:.2}s, host experts {:.2}s, trades {:.2}s", m.split[0], m.split[1], m.split[2]);
    if let Some(map) = kuno_llm::ops::PROFILE.lock().unwrap().as_ref() {
        let total: f64 = map.values().map(|v| v.0).sum();
        for (k, (t, c)) in map {
            eprintln!("{k:12} {:8.2} ms/token  ({c} steps)", t / 1e6 / out.len() as f64);
        }
        eprintln!("total {:.2} ms/token", total / 1e6 / out.len() as f64);
    }
    println!("{}", tok.decode(&out).unwrap_or_default());
}
