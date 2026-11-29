//! Products of an mmproj's BF16 matrices on the device (mvt, `T` tokens) against the CPU's.
use kuno_image::engine::gpu::{Gpu, Select, bytes_of};
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = kuno_llm::Gguf::open(&[&a[0]]).unwrap();
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).unwrap();
    let o = kuno_llm::ops::Ops::new(&gpu).unwrap();
    for name in ["v.blk.0.attn_qkv.weight", "v.blk.0.ffn_up.weight", "v.blk.0.ffn_down.weight", "mm.0.weight", "mm.2.weight"] {
        let m = g.matrix(name).unwrap();
        let q = kuno_llm::quant::QMat::upload(&gpu, &m, 1).unwrap();
        for t in [1usize, 20, 300] {
            let x: Vec<f32> = (0..t * m.cols).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
            let xb = kuno_llm::quant::upload(&gpu, bytes_of(&x)).unwrap();
            let yb = kuno_llm::quant::upload(&gpu, bytes_of(&vec![0f32; (t + 64) * m.rows])).unwrap();
            let mut p = kuno_llm::ops::Pass::new(&o);
            p.mvt(&q, &xb, 0, m.cols, &yb, 0, m.rows, t);
            p.run(&gpu).unwrap();
            drop(p);
            let rb = gpu.readback((t * m.rows * 4) as u64).unwrap();
            let mut y = vec![0f32; t * m.rows];
            gpu.read_floats(&yb, 0, &rb, &mut y).unwrap();
            let want = m.matvec(&x[(t - 1) * m.cols..][..m.cols]);
            let got = &y[(t - 1) * m.rows..][..m.rows];
            let err = want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let mag = want.iter().map(|a| a.abs()).fold(0f32, f32::max);
            println!("{name:26} kind {} {}x{} tokens {t:3}: max err {err:.4} (max |y| {mag:.3})", q.kind, m.rows, m.cols);
        }
    }
}
