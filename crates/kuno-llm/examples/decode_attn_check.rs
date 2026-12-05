//! The decode attention kernel (flash_decode_q8, f16 caches, grouped) against attention in f64
//! on random data, at Llama 3.1 8B's shape, for lengths and spans (env SPANS).
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::ops::{Ops, Pass};

fn half(x: f32) -> u16 {
    half_bits(x)
}
fn half_bits(x: f32) -> u16 {
    // Round to nearest (normal range only: the data is small).
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        return sign;
    }
    let mant = b & 0x7f_ffff;
    let mut h = (exp as u32) << 10 | (mant >> 13);
    if mant & 0x1000 != 0 {
        h += 1;
    }
    sign | h as u16
}
fn unhalf(h: u16) -> f64 {
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f64;
    let v = if exp == 0 { mant / 1024.0 * 2f64.powi(-14) } else { (1.0 + mant / 1024.0) * 2f64.powi(exp - 15) };
    if h & 0x8000 != 0 { -v } else { v }
}

fn main() {
    let gpu = Gpu::open(Select::Pci(std::env::var("GPU_PCI").unwrap_or("0000:2d:00.0".into()))).expect("gpu");
    let o = Ops::new(&gpu).unwrap();
    let (heads, kvh, dim) = (32usize, 8usize, 128usize);
    let mut seed = 7u64;
    let mut rnd = |scale: f32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    };
    let spans: Vec<String> = std::env::var("SPANS").unwrap_or_else(|_| "auto".into()).split(',').map(String::from).collect();
    for n in [100usize, 3000, 9000, 40000] {
        let q: Vec<f32> = (0..3 * heads * dim).map(|_| rnd(1.0)).collect();
        let k: Vec<u16> = (0..n * kvh * dim).map(|_| half(rnd(2.0))).collect();
        let v: Vec<u16> = (0..n * kvh * dim).map(|_| half(rnd(1.0))).collect();
        let up16 = |x: &[u16]| {
            let mut w = x.to_vec();
            w.resize(w.len() + 4096, 0);
            kuno_llm::quant::upload(&gpu, kuno_image::engine::gpu::bytes_of(&w)).unwrap()
        };
        let (kb, vb) = (up16(&k), up16(&v));
        let qb = kuno_llm::quant::upload(&gpu, kuno_image::engine::gpu::bytes_of(&q)).unwrap();
        let out = kuno_llm::quant::upload(&gpu, kuno_image::engine::gpu::bytes_of(&vec![0f32; heads * dim])).unwrap();
        let part = kuno_llm::quant::upload(&gpu, kuno_image::engine::gpu::bytes_of(&vec![0f32; heads * (n.div_ceil(16) + 1) * (dim + 2)])).unwrap();
        // Reference: per head, softmax(q.k / sqrt(dim)) . v over all n positions.
        let g = heads / kvh;
        let mut reference = vec![0f64; heads * dim];
        for h in 0..heads {
            let kh = h / g;
            let mut logits = vec![0f64; n];
            for t in 0..n {
                let mut d = 0.0;
                for i in 0..dim {
                    d += q[h * dim + i] as f64 * unhalf(k[(t * kvh + kh) * dim + i]);
                }
                logits[t] = d / (dim as f64).sqrt();
            }
            let m = logits.iter().cloned().fold(f64::MIN, f64::max);
            let w: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
            let sum: f64 = w.iter().sum();
            for i in 0..dim {
                let mut a = 0.0;
                for t in 0..n {
                    a += w[t] * unhalf(v[(t * kvh + kh) * dim + i]);
                }
                reference[h * dim + i] = a / sum;
            }
        }
        for s in &spans {
            if s == "auto" {
                unsafe { std::env::remove_var("KUNO_LLM_FLASHG_SPAN") };
            } else {
                unsafe { std::env::set_var("KUNO_LLM_FLASHG_SPAN", s) };
            }
            let mut p = Pass::new(&o);
            p.flash_decode_q8(&qb, &kb, &vb, &part, &out, None, None, true, heads, kvh, dim, n, n.div_ceil(16) + 1);
            p.run(&gpu).unwrap();
            drop(p);
            let rb = gpu.readback((heads * dim * 4) as u64).unwrap();
            let mut got = vec![0f32; heads * dim];
            gpu.read_floats(&out, 0, &rb, &mut got).unwrap();
            let worst = got.iter().zip(&reference).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
            let scale = reference.iter().map(|x| x.abs()).fold(0.0, f64::max);
            println!("n {n:6} span {s:>4}: max abs diff {worst:.2e} (values up to {scale:.3})");
        }
    }
}
