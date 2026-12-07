//! Resizing a loaded qwen4exp model's device experts (`resize_experts`): after each size, every
//! record (device and host) against the file, a greedy reply, its speed and the device's free
//! memory. `SIZES=4096,0,max cargo run --release -p kuno-llm --example expert_resize -- <shards...>`
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::arch::qwen4exp::Qwen4Exp;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    let text = "<|im_start|>user\nWrite a short paragraph about lighthouses.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let ids = tok.encode(text, true).expect("encode");
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).expect("gpu");
    let probe = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let free = || probe.free_memory().unwrap_or(0) >> 20;
    let t0 = std::time::Instant::now();
    let device = gpu.clone();
    let mut m = Qwen4Exp::new(&g, gpu, 4096).expect("engine");
    eprintln!("loaded in {:.1}s: experts {} MiB, device free {} MiB", t0.elapsed().as_secs_f64(), m.expert_bytes() >> 20, free());
    let run = |m: &mut Qwen4Exp, label: &str| -> Vec<u32> {
        m.reset().expect("reset");
        m.prompt(&ids).expect("prompt");
        if std::env::var_os("CHECK_REGION").is_some() {
            let (n, bad) = m.check_region().expect("region");
            eprintln!("{label}: region extras {n}, wrong after the prompt {bad}");
        }
        if std::env::var_os("CHECK_PROMPT").is_some() {
            eprintln!("{label}: records wrong after the prompt: {}", m.check_experts().expect("check"));
        }
        let mut out = Vec::new();
        let mut gap = (f32::MAX, 0);
        let t = std::time::Instant::now();
        for i in 0..n {
            let c = m.candidates().expect("candidates");
            if c[0].1 - c[1].1 < gap.0 {
                gap = (c[0].1 - c[1].1, i);
            }
            let x = c[0].0;
            out.push(x);
            m.step(x).expect("step");
        }
        let text: String = out.iter().flat_map(|&t| tok.token_bytes(t).unwrap_or(&[]).to_vec()).map(char::from).collect();
        eprintln!("{label}: {:.1} tok/s, slots per block {}, closest top two {:.4} at token {}: {:?}", n as f64 / t.elapsed().as_secs_f64(), m.capacity, gap.0, gap.1, &text[..text.len().min(90)]);
        out
    };
    let first = run(&mut m, "as loaded");
    eprintln!("records wrong: {}", m.check_experts().expect("check"));
    let sizes = std::env::var("SIZES").unwrap_or_else(|_| "4096,0,max".into());
    for s in sizes.split(',') {
        let t = std::time::Instant::now();
        if s == "park" || s.starts_with("parkram:") {
            let mut p = kuno_llm::model::Model::park(Box::new(m)).expect("park");
            eprintln!("park: {:.2}s, device free {} MiB, could give {} MiB of RAM", t.elapsed().as_secs_f64(), free(), p.ram_giveable() >> 20);
            if let Some(gib) = s.strip_prefix("parkram:") {
                let (a0, t) = (avail(), std::time::Instant::now());
                // (In two steps: a parked model may be asked again.)
                let want = gib.parse::<u64>().expect("GiB") << 30;
                let half = p.give_ram(&device, want / 2).expect("give");
                eprintln!("give half: {} MiB, could give {} MiB more", half >> 20, p.ram_giveable() >> 20);
                let given = half + p.give_ram(&device, want.saturating_sub(half)).expect("give");
                eprintln!("give: {} MiB in {:.2}s; available {} -> {} MiB; could give {} MiB more", given >> 20, t.elapsed().as_secs_f64(), a0, avail(), p.ram_giveable() >> 20);
            }
            let t = std::time::Instant::now();
            m = Qwen4Exp::unpark(&g, device.clone(), 4096, None, p).expect("unpark");
            eprintln!("unpark: {:.2}s, experts {} MiB, records wrong {}", t.elapsed().as_secs_f64(), m.expert_bytes() >> 20, m.check_experts().expect("check"));
            let out = run(&mut m, "  after park");
            let same = first.iter().zip(&out).take_while(|(a, b)| a == b).count();
            eprintln!("  same first tokens as loaded: {same}/{n}");
            continue;
        }
        let budget = if s == "max" || s == "same" { u64::MAX } else { s.parse::<u64>().expect("size") << 20 };
        let bytes = if s == "same" { m.expert_bytes() } else { m.resize_experts(budget).expect("resize") };
        eprintln!("resize to {s} MiB: {:.2}s, experts {} MiB, device free {} MiB, records wrong {}", t.elapsed().as_secs_f64(), bytes >> 20, free(), m.check_experts().expect("check"));
        let out = run(&mut m, &format!("  at {s}"));
        let same = first.iter().zip(&out).take_while(|(a, b)| a == b).count();
        eprintln!("  same first tokens as loaded: {same}/{n}; records wrong after the reply: {}", m.check_experts().expect("check"));
    }
}

/// The host's available memory (MiB).
fn avail() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<u64>().ok())
        .map_or(0, |kb| kb >> 10)
}
