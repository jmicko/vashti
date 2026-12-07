//! Shrinking and regrowing a loaded GLM's device experts (`shrink_experts`, `regrow`): after
//! each step every record (device and host) against the file, the experts left in the file
//! only, a greedy reply (without drafts), its speed and the device's free memory.
//! `STEPS=8192,grow,all,grow cargo run --release -p kuno-llm --example glm_resize -- <shards...>`
//! (a number: MiB to free; `all`: every expert the banks' own slots can give up; `grow`:
//! `regrow` and the file's experts read back).
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::arch::glm5next::Glm;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    // COUNT: a long prompt instead (counting to COUNT: streamed prompts).
    let text = match std::env::var("COUNT").ok().and_then(|v| v.parse::<u32>().ok()) {
        Some(c) => format!("[gMASK]<sop><|user|>Continue this count: {}<|assistant|><think></think>", (1..=c).map(|n| n.to_string()).collect::<Vec<_>>().join(", ")),
        None => "[gMASK]<sop><|user|>Write a short paragraph about lighthouses.<|assistant|><think></think>".into(),
    };
    let ids = tok.encode(&text, true).expect("encode");
    eprintln!("prompt: {} tokens", ids.len());
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).expect("gpu");
    let probe = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let free = || probe.free_memory().unwrap_or(0) >> 20;
    let t0 = std::time::Instant::now();
    let device = gpu.clone();
    let mut m = Glm::new(&g, gpu, 4096).expect("engine");
    eprintln!("loaded in {:.1}s: experts {} MiB, device free {} MiB", t0.elapsed().as_secs_f64(), m.expert_bytes() >> 20, free());
    let run = |m: &mut Glm, label: &str| -> Vec<u32> {
        m.reset().expect("reset");
        let t = std::time::Instant::now();
        m.prompt(&ids).expect("prompt");
        let tp = t.elapsed().as_secs_f64();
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
            m.forward(&[x]).expect("step");
        }
        let text: String = out.iter().flat_map(|&t| tok.token_bytes(t).unwrap_or(&[]).to_vec()).map(char::from).collect();
        eprintln!("{label}: prompt {tp:.2}s, {:.1} tok/s, closest top two {:.4} at token {}: {:?}", n as f64 / t.elapsed().as_secs_f64(), gap.0, gap.1, &text[..text.len().min(90)]);
        out
    };
    let first = run(&mut m, "as loaded");
    eprintln!("records wrong: {}", m.check_records().expect("check"));
    let steps = std::env::var("STEPS").unwrap_or_else(|_| "8192,grow,all,grow".into());
    for s in steps.split(',') {
        let t = std::time::Instant::now();
        let mut restore = 0.0;
        if let Some(gib) = s.strip_prefix("parkram:") {
            // Parked, then host memory given up: the least used experts to the file.
            let mut p = m.park().expect("park");
            eprintln!("park: {:.2}s, device free {} MiB, could give {} MiB of RAM", t.elapsed().as_secs_f64(), free(), p.ram_giveable() >> 20);
            let (a0, t) = (avail(), std::time::Instant::now());
            // (In two steps: a parked model may be asked again.)
                let want = gib.parse::<u64>().expect("GiB") << 30;
                let half = p.give_ram(&device, want / 2).expect("give");
                eprintln!("give half: {} MiB, could give {} MiB more", half >> 20, p.ram_giveable() >> 20);
                let given = half + p.give_ram(&device, want.saturating_sub(half)).expect("give");
            eprintln!("give: {} MiB in {:.2}s; available {} -> {} MiB; could give {} MiB more", given >> 20, t.elapsed().as_secs_f64(), a0, avail(), p.ram_giveable() >> 20);
            let t = std::time::Instant::now();
            m = Glm::unpark(&g, device.clone(), 4096, p).expect("unpark");
            eprintln!("unpark: {:.2}s, records wrong {}", t.elapsed().as_secs_f64(), m.check_records().expect("check"));
            let out = run(&mut m, "  first reply (experts from the file)");
            let same = first.iter().zip(&out).take_while(|(a, b)| a == b).count();
            eprintln!("  same first tokens as loaded: {same}/{n}");
            let t = std::time::Instant::now();
            m.regrow().expect("regrow");
            let left = m.finish_restore();
            eprintln!("restore: {:.2}s ({left} left in the file), available {} MiB", t.elapsed().as_secs_f64(), avail());
        } else if s == "park" {
            let p = m.park().expect("park");
            eprintln!("park: {:.2}s, device free {} MiB", t.elapsed().as_secs_f64(), free());
            let t = std::time::Instant::now();
            m = Glm::unpark(&g, device.clone(), 4096, p).expect("unpark");
            eprintln!("unpark: {:.2}s, file only {}", t.elapsed().as_secs_f64(), m.finish_restore());
        } else if s == "same" {
            eprintln!("same (no resize)");
        } else if s == "grow" {
            m.regrow().expect("regrow");
            let dt = t.elapsed().as_secs_f64();
            let r = std::time::Instant::now();
            let left = m.finish_restore();
            restore = r.elapsed().as_secs_f64();
            eprintln!("grow: {dt:.2}s, then {restore:.2}s reading back from the file ({left} left there)");
        } else {
            let bytes = if s == "all" { u64::MAX } else { s.parse::<u64>().expect("MiB") << 20 };
            let freed = m.shrink_experts(bytes).expect("shrink");
            eprintln!("free {s} MiB: freed {} MiB in {:.2}s, file only {}", freed >> 20, t.elapsed().as_secs_f64(), m.finish_restore());
        }
        let _ = restore;
        eprintln!("  experts {} MiB, device free {} MiB, records wrong {}", m.expert_bytes() >> 20, free(), m.check_records().expect("check"));
        let out = run(&mut m, &format!("  after {s}"));
        let same = first.iter().zip(&out).take_while(|(a, b)| a == b).count();
        eprintln!("  same first tokens as loaded: {same}/{n}; records wrong after the reply: {}", m.check_records().expect("check"));
    }
}

/// The host's available memory (MiB).
fn avail() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<u64>().ok())
        .map_or(0, |kb| kb >> 10)
}
