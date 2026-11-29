//! GLM 5.3 Flash on the shared engine: a prompt (PROMPT, raw: the chat template applied by
//! the caller) a token at a time, then N greedy tokens; prints the text and the speed.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::arch::glm5next::Glm;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let t0 = std::time::Instant::now();
    let g = Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    let prompt = std::env::var("PROMPT").unwrap_or("[gMASK]<sop><|user|>Write one sentence about rain.<|assistant|><think></think>".into());
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let ids = tok.encode(&prompt, true).expect("encode");
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).expect("gpu");
    let mut m = Glm::new(&g, gpu, 4096).expect("engine");
    eprintln!("loaded in {:.1}s; prompt {} tokens; {} residents per block", t0.elapsed().as_secs_f64(), ids.len(), m.banks[0].capacity);
    let t1 = std::time::Instant::now();
    for &i in &ids {
        m.forward(&[i]).expect("forward");
    }
    let top = m.candidates().unwrap();
    eprintln!("prompt {:.1}s; top {:?}", t1.elapsed().as_secs_f64(), &top[..4]);
    let mut x = top[0].0;
    let mut text = Vec::new();
    let t2 = std::time::Instant::now();
    for _ in 0..n {
        text.extend_from_slice(tok.token_bytes(x).unwrap_or(&[]));
        if tok.is_special(x) {
            break;
        }
        m.forward(&[x]).expect("forward");
        x = m.candidates().unwrap()[0].0;
    }
    let dt = t2.elapsed().as_secs_f64();
    println!("{}", String::from_utf8_lossy(&text));
    eprintln!("{n} tokens in {dt:.1}s ({:.1} tok/s)", n as f64 / dt);
}
