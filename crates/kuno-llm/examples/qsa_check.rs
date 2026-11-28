//! pool.comp + qsel.comp against kuno-text's qsa_block_scores / qsa_select_blocks on random keys.
use kuno_image::engine::gpu::{Gpu, Select, bytes_of};
use kuno_llm::ops::{Ops, Pass};
use kuno_llm::quant::upload;
use kuno_text::ops::{QsaShape, qsa_block_scores, qsa_select_blocks, rms_norm, rope_neox_heads};

fn main() {
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let o = Ops::new(&gpu).unwrap();
    let shape = QsaShape::qwen38();
    let (dim, heads, bs, rot) = (128usize, 4usize, 4usize, 64usize);
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = |n: usize| -> Vec<f32> { (0..n).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5 }).collect() };
    for &n in &[2049usize, 2500, 5003, 9000] {
        let keys = rnd(n * dim);
        let gamma: Vec<f32> = rnd(dim).iter().map(|v| 1.0 + v).collect();
        let mut q = rnd(heads * dim);
        q = rms_norm(&q, &gamma, dim, 1e-6).unwrap();
        rope_neox_heads(&mut q, dim, rot, (n - 1) as u32, shape.rope_theta).unwrap();
        let positions: Vec<u32> = (0..n as u32).collect();
        let scores = qsa_block_scores(&keys, &q, &gamma, &positions, n, shape).unwrap();
        let want = qsa_select_blocks(&scores, n, bs, 2048).unwrap();
        // GPU
        let half = rot / 2;
        let mut table = Vec::new();
        for p in 0..n { for i in 0..half { let a = p as f32 * shape.rope_theta.powf(-(i as f32) / half as f32); let (s, c) = a.sin_cos(); table.push(c); table.push(s); } }
        let kb = upload(&gpu, bytes_of(&keys)).unwrap();
        let gb = upload(&gpu, bytes_of(&gamma)).unwrap();
        let tb = upload(&gpu, bytes_of(&table)).unwrap();
        let qb = upload(&gpu, bytes_of(&q)).unwrap();
        let pooled = gpu.buffer(((n / bs + 1) * dim * 4) as u64).unwrap();
        let sel = gpu.buffer((2052 * 4) as u64).unwrap();
        let cnt = gpu.buffer(16).unwrap();
        let mut p = Pass::new(&o);
        p.pool(&kb, &pooled, &gb, &tb, dim, bs, 0, n / bs, rot, 1e-6);
        p.qsel(&qb, heads * dim, &pooled, &sel, &cnt, heads, dim, bs, n - 1, 512, 2052, 1);
        p.run(&gpu).unwrap();
        let rb = gpu.readback(2052 * 4).unwrap();
        let mut c = [0f32; 1];
        gpu.read_floats(&cnt, 0, &rb, &mut c).unwrap();
        let count = c[0].to_bits() as usize;
        let mut got = vec![0f32; count];
        gpu.read_floats(&sel, 0, &rb, &mut got).unwrap();
        let got: Vec<usize> = got.iter().map(|v| v.to_bits() as usize).collect();
        let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        println!("n {n}: {} selected (want {}), {} positions agree", got.len(), want.len(), same);
    }
}
