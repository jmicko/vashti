//! The batch attention kernel (flash_sel: flash2, matrices and halves) against the f32 one
//! (flash_ref) on random data, dense and QSA-selected.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::ops::{Ops, Pass};

fn main() {
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let o = Ops::new(&gpu).unwrap();
    let (heads, kvh, dim) = (24usize, 2usize, 256usize);
    let mut seed = 1u64;
    let mut rnd = |scale: f32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    };
    for (base, t, sparse) in [(0usize, 64usize, false), (100, 37, false), (3000, 16, true)] {
        let npos = base + t;
        let q: Vec<f32> = (0..t * 2 * heads * dim).map(|_| rnd(3.0)).collect();
        let k: Vec<f32> = (0..npos * kvh * dim).map(|_| rnd(3.0)).collect();
        let v: Vec<f32> = (0..npos * kvh * dim).map(|_| rnd(1.0)).collect();
        let sel_n = 600usize;
        let mut sel = vec![0u32; t * sel_n];
        let mut cnt = vec![0u32; t];
        for i in 0..t {
            let c = sel_n - i * 7;
            cnt[i] = c as u32;
            for j in 0..c {
                sel[i * sel_n + j] = ((j * 5 + i) % (base + i + 1)) as u32;
            }
        }
        let up = |x: &[f32]| kuno_llm::quant::upload(&gpu, kuno_image::engine::gpu::bytes_of(x)).unwrap();
        let upu = |x: &[u32]| kuno_llm::quant::upload(&gpu, kuno_image::engine::gpu::bytes_of(x)).unwrap();
        let (qb, kb, vb, sb, cb) = (up(&q), up(&k), up(&v), upu(&sel), upu(&cnt));
        let out = gpu.buffer((t * heads * dim * 4) as u64).unwrap();
        let run = |wide: bool| -> Vec<f32> {
            let mut p = Pass::new(&o);
            // q rows: [2 * heads * dim] (q, then the gate).
            let s = if sparse { Some((&sb, &cb, sel_n)) } else { None };
            let gate = [heads * dim, dim, 2 * heads * dim];
            if wide {
                p.flash_sel(&qb, 2 * heads * dim, &kb, &vb, &out, heads * dim, &qb, gate, heads, kvh, dim, base, t, s);
            } else {
                p.flash_ref(&qb, 2 * heads * dim, &kb, &vb, &out, heads * dim, &qb, gate, heads, kvh, dim, base, t, s);
            }
            p.run(&gpu).unwrap();
            let rb = gpu.readback((t * heads * dim * 4) as u64).unwrap();
            let mut r = vec![0f32; t * heads * dim];
            gpu.read_floats(&out, 0, &rb, &mut r).unwrap();
            r
        };
        let a = run(false);
        let b = run(true);
        let (mut worst, mut sum, mut norm) = (0f32, 0f64, 0f64);
        for (x, y) in a.iter().zip(&b) {
            worst = worst.max((x - y).abs());
            sum += ((x - y) * (x - y)) as f64;
            norm += (x * x) as f64;
        }
        println!("base {base} tokens {t} sparse {sparse}: max abs diff {worst:.5}, rel rms {:.2e}", (sum / norm).sqrt());
    }
}
