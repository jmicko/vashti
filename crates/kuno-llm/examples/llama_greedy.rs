//! A llama-family model on the shared engine: a raw prompt (PROMPT, or PROMPT_FILE; the chat
//! template applied by the caller), then N greedy tokens; prints the text and the speeds.
//! Args: the GGUF file(s). CTX: positions (default 8192).
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::model::Model;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = kuno_llm::Gguf::open(&paths).expect("model");
    let limits = kuno_text::TokenizerLimits { max_special_tokens: 4096, ..Default::default() };
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, limits).expect("tokenizer");
    let file = std::env::var("PROMPT_FILE").ok().map(|f| std::fs::read_to_string(f).expect("prompt file"));
    let prompt = file.or_else(|| std::env::var("PROMPT").ok()).unwrap_or_else(|| "The capital of France is".into());
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let ctx: usize = std::env::var("CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);
    let mut ids = tok.encode(&prompt, true).expect("encode");
    if tok.adds_bos() && ids.first() != Some(&tok.bos_token_id()) {
        ids.insert(0, tok.bos_token_id());
    }
    let t0 = std::time::Instant::now();
    let gpu = Gpu::open_copy(std::env::var("GPU_PCI").map(Select::Pci).unwrap_or(Select::Vendor(0x8086))).expect("gpu");
    let mut m = kuno_llm::arch::llama::Llama::new(&g, gpu, ctx).expect("engine");
    eprintln!("loaded in {:.1}s; {:?}; prompt {} tokens", t0.elapsed().as_secs_f64(), m.dims, ids.len());
    // TOP: the prompt's next-token log-probabilities (top 5) and exit.
    if std::env::var_os("TOP").is_some() {
        // TOP_STEP: the last token through the single-token path.
        if std::env::var_os("TOP_STEP").is_some() {
            m.prompt(&ids[..ids.len() - 1]).expect("prompt");
            m.speculate(ids[ids.len() - 1], 0, &mut |c| c[0].0).expect("step");
        } else {
            m.prompt(&ids).expect("prompt");
        }
        let l = m.full_logits().expect("logits");
        let max = l.iter().cloned().fold(f32::MIN, f32::max);
        let lse = max + l.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
        let mut idx: Vec<usize> = (0..l.len()).collect();
        idx.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
        let top: Vec<(String, f32)> = idx[..5].iter().map(|&i| (String::from_utf8_lossy(tok.token_bytes(i as u32).unwrap_or(&[])).into_owned(), ((l[i] - lse) * 1000.0).round() / 1000.0)).collect();
        println!("{top:?}");
        return;
    }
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
    let mut sampler = kuno_llm::sample::Sampler::new(1, 0.0, 0, 1.0, 0.0);
    let mut text = Vec::new();
    let mut first_at = None;
    let mut count = 0;
    m.decode(&ids, n, 0, &mut sampler, None, kuno_llm::sample::First::Any, &mut |x| {
        if first_at.is_none() {
            first_at = Some(std::time::Instant::now());
            eprintln!("prompt {:.2}s ({:.0} tokens/s)", t1.elapsed().as_secs_f64(), ids.len() as f64 / t1.elapsed().as_secs_f64());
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
    eprintln!("{count} tokens in {dt:.1}s ({:.1} tok/s)", (count.max(2) - 1) as f64 / dt);
}
