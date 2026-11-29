//! The batched PLE (ple_batch, tokens in parallel) against ple.comp (tokens in order) on
//! random data: streams and the conv history after.
use kuno_image::engine::gpu::{Gpu, Select, bytes_of};
use kuno_llm::ops::{Ops, Pass};
use kuno_llm::quant::upload;

fn main() {
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let o = Ops::new(&gpu).unwrap();
    let (w, hc, k, dil, t) = (2560usize, 4usize, 4usize, 3usize, 37usize);
    let n = w * hc;
    let past = (k - 1) * dil;
    let mut seed = 7u64;
    let mut rnd = |s: f32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * s
    };
    let res: Vec<f32> = (0..t * n).map(|_| rnd(1.0)).collect();
    let key: Vec<f32> = (0..t * n).map(|_| rnd(1.0)).collect();
    let value: Vec<f32> = (0..t * w).map(|_| rnd(1.0)).collect();
    let prm: Vec<f32> = (0..3 * n).map(|_| 1.0 + rnd(0.2)).collect();
    let cw: Vec<f32> = (0..n * k).map(|_| rnd(0.5)).collect();
    let hist: Vec<f32> = (0..n * past).map(|_| rnd(1.0)).collect();
    let up = |v: &[f32]| upload(&gpu, bytes_of(v)).unwrap();
    let read = |b: &kuno_image::engine::gpu::Buffer, len: usize| {
        let rb = gpu.readback((len * 4) as u64).unwrap();
        let mut out = vec![0f32; len];
        gpu.read_floats(b, 0, &rb, &mut out).unwrap();
        out
    };
    let (pb, cb, vb) = (up(&prm), up(&cw), up(&value));
    let (ra, ka, ha) = (up(&res), up(&key), up(&hist));
    let mut p = Pass::new(&o);
    p.ple(&ra, &ka, &vb, &pb, &cb, &ha, w, hc, k, dil, 1e-6, t, None);
    p.run(&gpu).unwrap();
    drop(p);
    let (rb_, kb_, hb_, gb) = (up(&res), up(&key), up(&hist), up(&vec![0f32; t * hc]));
    let mut p = Pass::new(&o);
    p.ple_batch(&rb_, &kb_, &vb, &pb, &cb, &hb_, &gb, w, hc, k, dil, 1e-6, t);
    p.run(&gpu).unwrap();
    drop(p);
    for (name, a, b, len) in [("res", &ra, &rb_, t * n), ("hist", &ha, &hb_, n * past)] {
        let (x, y) = (read(a, len), read(b, len));
        let worst = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let same = x.iter().zip(&y).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        println!("{name}: max diff {worst:e}, {same} of {len} bit-identical");
    }
}
