//! GLM 5.3 Flash on the shared engine: a prompt (PROMPT, raw: the chat template applied by
//! the caller) a token at a time, then N greedy tokens; prints the text and the speed.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::model::Model;
use kuno_llm::Gguf;
use kuno_llm::arch::glm5next::Glm;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let t0 = std::time::Instant::now();
    let g = Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    let file = std::env::var("PROMPT_FILE").ok().map(|f| std::fs::read_to_string(f).expect("prompt file"));
    let prompt = file.or_else(|| std::env::var("PROMPT").ok()).unwrap_or_else(|| "[gMASK]<sop><|user|>Write one sentence about rain.<|assistant|><think></think>".into());
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let ids = tok.encode(&prompt, true).expect("encode");
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).expect("gpu");
    let mut m = Glm::new(&g, gpu, std::env::var("CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096)).expect("engine");
    // PROMPTS_FILE: prompts separated by lines of ====, each from an empty sequence, N tokens
    // each (an expert profile's corpus with KUNO_LLM_PROFILE_OUT).
    if let Ok(f) = std::env::var("PROMPTS_FILE") {
        let all = std::fs::read_to_string(f).expect("prompts");
        for (i, p) in all.split("\n====\n").enumerate() {
            let ids = tok.encode(p.trim(), true).expect("encode");
            m.reset().expect("reset");
            let mut sampler = kuno_llm::sample::Sampler::new(i as u64, 0.7, 20, 0.95, 0.0);
            let mut made = 0;
            let t = std::time::Instant::now();
            m.decode(&ids, n, 0, &mut sampler, None, kuno_llm::sample::First::Any, &mut |x| {
                made += 1;
                !tok.is_special(x)
            })
            .expect("decode");
            eprintln!("prompt {i}: {} tokens read, {made} made, {:.1}s", ids.len(), t.elapsed().as_secs_f64());
        }
        if let Ok(out) = std::env::var("KUNO_LLM_PROFILE_OUT") {
            m.write_profile(std::path::Path::new(&out)).expect("profile");
            eprintln!("profile written to {out}");
        }
        return;
    }
    eprintln!("loaded in {:.1}s; prompt {} tokens; {} residents per block", t0.elapsed().as_secs_f64(), ids.len(), m.banks[0].capacity);
    let prof = |on: bool| {
        if on {
            *kuno_llm::ops::PROFILE.lock().unwrap() = Some(Default::default());
        } else if let Some(map) = kuno_llm::ops::PROFILE.lock().unwrap().take() {
            let mut v: Vec<_> = map.into_iter().collect();
            v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            for (k, (ns, c)) in v.iter().take(14) {
                eprintln!("{k:14} {:9.1} ms  ({c} steps)", ns / 1e6);
            }
        }
    };
    prof(std::env::var_os("PROFILE_PROMPT").is_some());
    let t1 = std::time::Instant::now();
    let drafts: usize = std::env::var("DRAFTS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    // TEMP: sampled (top-k 20, top-p 0.95) instead of greedy.
    let temp: f32 = std::env::var("TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let mut sampler = if temp > 0.0 { kuno_llm::sample::Sampler::new(7, temp, 20, 0.95, 0.0) } else { kuno_llm::sample::Sampler::new(1, 0.0, 0, 1.0, 0.0) };
    let mut text = Vec::new();
    let mut first_at = None;
    let mut host0 = 0;
    // (The counter, read from the callback while decode holds the engine.)
    let counter: *const std::sync::atomic::AtomicUsize = &m.host_count;
    let mut count = 0;
    m.decode(&ids, n, drafts, &mut sampler, None, kuno_llm::sample::First::Any, &mut |x| {
        if first_at.is_none() {
            first_at = Some(std::time::Instant::now());
            // SAFETY: the engine outlives the decode; an atomic read.
            host0 = unsafe { (*counter).load(std::sync::atomic::Ordering::Relaxed) };
            eprintln!("prompt {:.1}s", t1.elapsed().as_secs_f64());
            prof(false);
            prof(std::env::var_os("PROFILE").is_some());
        }
        count += 1;
        text.extend_from_slice(tok.token_bytes(x).unwrap_or(&[]));
        !tok.is_special(x)
    })
    .expect("decode");
    let dt = first_at.map_or(0.0, |f| f.elapsed().as_secs_f64());
    prof(false);
    println!("{}", String::from_utf8_lossy(&text));
    let st = m.spec_stats;
    eprintln!("verifications {}, drafts {}, accepted {}", st[0], st[1], st[2]);
    let n = count;
    eprintln!("host experts per decoded token: {:.1}", (m.host_count.load(std::sync::atomic::Ordering::Relaxed) - host0) as f64 / n.max(1) as f64);
    eprintln!("{n} tokens in {dt:.1}s ({:.1} tok/s)", (n.max(2) - 1) as f64 / dt);
    if std::env::var_os("CHECK_RECORDS").is_some() {
        eprintln!("records differing from the file: {}", m.check_records().expect("check"));
    }
}
