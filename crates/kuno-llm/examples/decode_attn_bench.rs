//! Times the decode attention kernel (flash_decode_q8, f16 caches) at Llama 3.1 8B's shape for
//! long contexts: per call and the caches' read rate. Env SPANS: split sizes to try.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::ops::{Ops, Pass};

fn main() {
    let gpu = Gpu::open(Select::Pci("0000:2d:00.0".into())).expect("gpu");
    let o = Ops::new(&gpu).unwrap();
    let (heads, kvh, dim) = (32usize, 8usize, 128usize);
    let max = 131072usize;
    let zeros = |n: usize| kuno_llm::quant::upload(&gpu, kuno_image::engine::gpu::bytes_of(&vec![0.01f32; n])).unwrap();
    // Halves: max positions x kvh x dim per cache (f32 words / 2).
    let k = zeros(max * kvh * dim / 2 + 1024);
    let v = zeros(max * kvh * dim / 2 + 1024);
    let q = zeros(3 * heads * dim);
    let out = zeros(heads * dim);
    let part = zeros(heads * max.div_ceil(16) * (dim + 2));
    let spans: Vec<String> = std::env::var("SPANS").unwrap_or_else(|_| "auto".into()).split(',').map(String::from).collect();
    let ns: Vec<usize> = std::env::var("NS").unwrap_or_else(|_| "16384,32768,65536,120000".into()).split(',').filter_map(|v| v.parse().ok()).collect();
    for n in ns {
        for s in &spans {
            if s == "auto" {
                unsafe { std::env::remove_var("KUNO_LLM_FLASHG_SPAN") };
            } else {
                unsafe { std::env::set_var("KUNO_LLM_FLASHG_SPAN", s) };
            }
            let reps = 20;
            let mut p = Pass::new(&o);
            for _ in 0..reps {
                p.flash_decode_q8(&q, &k, &v, &part, &out, None, None, true, heads, kvh, dim, n, max.div_ceil(16));
            }
            p.run(&gpu).unwrap();
            let t = std::time::Instant::now();
            p.run(&gpu).unwrap();
            let per = t.elapsed().as_secs_f64() / reps as f64;
            let bytes = (n * kvh * dim * 2 * 2) as f64;
            println!("n {n:6} span {s:>4}: {:.2} ms, {:.0} GB/s", per * 1e3, bytes / per / 1e9);
        }
    }
}
