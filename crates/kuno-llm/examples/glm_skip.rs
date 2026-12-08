//! What leaving out light host experts (`Glm::skip`) costs and gains. For each share in
//! SKIPS (comma separated; 0 = exact), over fixed synthetic prompts: the exact model's
//! greedy answer (N tokens) is fed back token by token and each next-token choice compared
//! with it (agreement; 0 run twice gives the run-to-run floor: placement changes rounding),
//! then a free-running decode (DRAFTS drafts) for speed. SHOW=1 prints each setting's text.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::arch::glm5next::Glm;
use kuno_llm::model::Model;
use std::sync::atomic::Ordering::Relaxed;

const PROMPTS: &[&str] = &[
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Write a Python function that merges overlapping intervals, with a short explanation.",
    "A train leaves at 9:40 and travels 210 km at 84 km/h. Then it waits 25 minutes and travels another 96 km at 64 km/h. When does it arrive? Explain step by step.",
    "Explain how glaciers form and move, for a curious twelve-year-old.",
    "List ten practical tips for keeping bees in a small backyard, with one sentence each.",
];

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(160);
    let speed_n: usize = std::env::var("SPEED_N").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let drafts: usize = std::env::var("DRAFTS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let skips: Vec<f32> = std::env::var("SKIPS").unwrap_or_else(|_| "0,0,0.05,0.1,0.15,0.25,1".into()).split(',').map(|v| v.parse().expect("skip")).collect();
    let show = std::env::var_os("SHOW").is_some();
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).expect("gpu");
    let mut m = Glm::new(&g, gpu, 4096).expect("engine");
    let prompts: Vec<Vec<u32>> = PROMPTS
        .iter()
        .map(|p| tok.encode(&format!("[gMASK]<sop><|user|>{p}<|assistant|><think></think>"), true).expect("encode"))
        .collect();
    let greedy = |m: &mut Glm, ids: &[u32], n: usize| -> Vec<u32> {
        let mut s = kuno_llm::sample::Sampler::new(1, 0.0, 0, 1.0, 0.0);
        let mut out = Vec::new();
        m.reset().expect("reset");
        m.decode(ids, n, 0, &mut s, None, kuno_llm::sample::First::Any, &mut |x| {
            out.push(x);
            !tok.is_special(x)
        })
        .expect("decode");
        out
    };
    // (Warm: the device's bank follows use; then the reference answers.)
    m.skip = 0.0;
    for ids in &prompts {
        greedy(&mut m, ids, 64);
    }
    let refs: Vec<Vec<u32>> = prompts.iter().map(|ids| greedy(&mut m, ids, n)).collect();
    println!("{:>6} {:>8} {:>8} {:>9} {:>9} {:>8}", "skip", "agree%", "top5%", "host/tok", "skipped%", "tok/s");
    for &skip in &skips {
        m.skip = skip;
        let (mut same, mut near, mut total) = (0usize, 0usize, 0usize);
        let (h0, s0) = (m.host_count.load(Relaxed), m.skipped.load(Relaxed));
        for (ids, r) in prompts.iter().zip(&refs) {
            m.reset().expect("reset");
            m.prompt(&ids[..ids.len() - 1]).expect("prompt");
            m.forward(&ids[ids.len() - 1..]).expect("forward");
            for &want in r {
                let c = m.candidates().expect("candidates");
                total += 1;
                same += (c[0].0 == want) as usize;
                near += c.iter().take(5).any(|x| x.0 == want) as usize;
                if tok.is_special(want) {
                    break;
                }
                m.forward(&[want]).expect("forward");
            }
        }
        let (h, sk) = (m.host_count.load(Relaxed) - h0, m.skipped.load(Relaxed) - s0);
        // Speed: free running, as served (drafts), on the first two prompts.
        let (mut made, mut secs) = (0usize, 0f64);
        for (i, ids) in prompts.iter().take(2).enumerate() {
            m.reset().expect("reset");
            let mut s = kuno_llm::sample::Sampler::new(1, 0.0, 0, 1.0, 0.0);
            let mut text = Vec::new();
            let mut first = None;
            m.decode(ids, speed_n, drafts, &mut s, None, kuno_llm::sample::First::Any, &mut |x| {
                if first.is_none() {
                    first = Some(std::time::Instant::now());
                } else {
                    made += 1;
                }
                text.extend_from_slice(tok.token_bytes(x).unwrap_or(&[]));
                !tok.is_special(x)
            })
            .expect("decode");
            secs += first.map_or(0.0, |f| f.elapsed().as_secs_f64());
            if show {
                eprintln!("--- skip {skip} prompt {i}:\n{}\n", String::from_utf8_lossy(&text));
            }
        }
        // (Host runs counted before the skip: skipped% is of what the CPU would have run.)
        println!(
            "{skip:6.2} {:8.1} {:8.1} {:9.1} {:9.1} {:8.2}",
            100.0 * same as f64 / total as f64,
            100.0 * near as f64 / total as f64,
            h as f64 / total as f64,
            100.0 * sk as f64 / h.max(1) as f64,
            made as f64 / secs.max(1e-9)
        );
    }
}
