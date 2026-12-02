//! Where a decoded token's time goes: device busy versus the driver's host work (preparing,
//! recording, submitting passes), time blocked waiting, and everything else on the host.
//! Decodes as the worker serves (every draft the engine takes; MTP when given).
//! `N=128 [MTP=<sidecar>] [CTX=..] cargo run --release -p kuno-llm --example decode_overhead -- <shards...>`
use kuno_image::engine::gpu::{Gpu, Select, timing};
use kuno_llm::model::Model;
use kuno_llm::sample::{First, Sampler};

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = kuno_llm::Gguf::open(&paths).expect("model");
    let mtp = std::env::var("MTP").ok().map(|p| kuno_llm::Gguf::open(&[p]).expect("mtp"));
    let limits = kuno_text::TokenizerLimits { max_special_tokens: 4096, ..Default::default() };
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, limits).expect("tokenizer");
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let ctx: usize = std::env::var("CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);
    let prompt = "Write a long story about a lighthouse keeper who finds a map in a bottle.";
    let text = match g.arch.as_str() {
        "llama" => format!("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
        _ => format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    };
    let ids = tok.encode(&text, true).expect("encode");
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).expect("gpu");
    let mut m: Box<dyn Model + '_> = match g.arch.as_str() {
        "llama" => Box::new(kuno_llm::arch::llama::Llama::new(&g, gpu.clone(), ctx).expect("engine")),
        "qwen4exp" => Box::new(kuno_llm::arch::qwen4exp::Qwen4Exp::with_mtp(&g, gpu.clone(), ctx, mtp.as_ref(), None).expect("engine")),
        "glm5-next" => Box::new(kuno_llm::arch::glm5next::Glm::new(&g, gpu.clone(), ctx).expect("engine")),
        a => panic!("unsupported {a}"),
    };
    let drafts = if std::env::var_os("NO_DRAFTS").is_some() { 0 } else { usize::MAX };
    // Warm-up: the prompt and a few tokens (kernels compiled, caches filled).
    let mut sampler = Sampler::new(1, 0.0, 0, 1.0, 0.0);
    let mut warm = 0;
    m.decode(&ids, 8, drafts, &mut sampler, None, First::Any, &mut |_| {
        warm += 1;
        true
    })
    .expect("warm-up");
    m.reset().expect("reset");
    m.prompt(&ids[..ids.len() - 1]).expect("prompt");
    gpu.timing_start().expect("timing");
    let mut count = 0usize;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut first: Option<std::time::Instant> = None;
    m.decode(&ids[ids.len() - 1..], n, drafts, &mut sampler, None, First::Any, &mut |x| {
        if first.is_none() {
            // From the first token on (its pass included the prompt's tail).
            first = Some(std::time::Instant::now());
            let _ = timing::take();
        }
        count += 1;
        hash = (hash ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
        !tok.is_special(x)
    })
    .expect("decode");
    let wall = first.expect("tokens").elapsed().as_secs_f64() * 1e9;
    let r = timing::take();
    let tokens = (count - 1).max(1) as f64;
    let busy = r.busy_ns();
    let span = r.spans.iter().map(|s| s.1 - s.0).sum::<f64>();
    let ms = |ns: f64| ns / tokens / 1e6;
    println!("arch {}  tokens {}  ({:.1} tok/s)  tokens hash {hash:016x}", g.arch, count - 1, tokens / wall * 1e9);
    println!("per token: wall {:.3} ms", ms(wall));
    println!("  device busy (any pass running)  {:.3} ms  {:.1}%", ms(busy), busy / wall * 100.0);
    println!("  device idle                     {:.3} ms  {:.1}%", ms(wall - busy), (wall - busy) / wall * 100.0);
    println!("  host: driver prepare+record+submit {:.3} ms  ({:.1}%)", ms(r.host_ns as f64), r.host_ns as f64 / wall * 100.0);
    println!("    of which descriptor sets         {:.3} ms", ms(r.sets_ns as f64));
    println!("  host: blocked waiting on device    {:.3} ms  ({:.1}%)", ms(r.wait_ns as f64), r.wait_ns as f64 / wall * 100.0);
    println!("  passes {:.1}/token, dispatches {:.0}/token; pass spans summed {:.3} ms", r.passes as f64 / tokens, r.steps as f64 / tokens, ms(span));
}
