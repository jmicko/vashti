//! The single-token and batch paths on the same tokens: their final streams compared.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::arch::qwen4exp::Qwen4Exp;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    let ids = tok.encode("<|im_start|>user\nWrite one sentence about rain.", true).expect("encode");
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let mut m = Qwen4Exp::new(&g, gpu, 2048).expect("engine");
    if std::env::var("SYNC").is_ok() {
        *kuno_llm::ops::PROFILE.lock().unwrap() = Some(Default::default());
    }
    let mut runs = Vec::new();
    let mut traces: Vec<Vec<Vec<f32>>> = Vec::new();
    let modes: Vec<usize> = std::env::var("MODES").unwrap_or("0,1,2".into()).split(',').map(|v| v.parse().unwrap()).collect();
    for &mode in &modes {
        m.reset().unwrap();
        m.trace = Some(Vec::new());
        m.force_batch = mode == 1;
        if mode == 2 {
            m.forward(&ids[..n], false).unwrap();
        } else {
            for &t in &ids[..n] {
                m.forward(&[t], false).unwrap();
            }
        }
        let r = m.residual(if mode == 2 { n } else { 1 }).unwrap();
        let last = r[r.len() - 4 * 2560..].to_vec();
        eprintln!("mode {mode}: top {:?}", &m.candidates().unwrap()[..3]);
        runs.push(last);
        traces.push(m.trace.take().unwrap());
    }
    if traces.len() >= 2 && !traces[0].is_empty() {
        for (i, (a, b)) in traces[0].iter().zip(&traces[1]).enumerate() {
            let d = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let sc = a.iter().map(|v| v.abs()).fold(0f32, f32::max);
            eprintln!("pass {} {}: diff {d:.3e} of {sc:.3}", i / 2, if i % 2 == 0 { "res" } else { "x" });
        }
    }
    for i in 0..runs.len() {
        for j in i + 1..runs.len() {
        let scale = runs[i].iter().map(|v| v.abs()).fold(0f32, f32::max);
        let err = runs[i].iter().zip(&runs[j]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("runs {i} ({}) vs {j} ({}): max diff {err:.3e} of {scale:.3}", modes[i], modes[j]);
        }
    }
}
