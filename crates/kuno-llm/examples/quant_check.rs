//! Every weight format of a model on the device against the CPU's decoding: for each format
//! the first matrix of it, some rows, against a random input.
//! `cargo run --release -p kuno-llm --example quant_check -- <gguf shards...>`
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::{Gguf, quant};

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let k = quant::Kernels::new(&gpu).expect("kernels");
    let mut seen = std::collections::BTreeSet::new();
    let mut names: Vec<_> = g.file.tensors().keys().cloned().collect();
    names.sort();
    let mut worst = 0f64;
    for name in names {
        let info = &g.file.tensors()[&name];
        let dt = info.dtype();
        if info.dimensions().len() < 2 || info.row_len() as usize % quant::block(dt).0 != 0 || !seen.insert(dt.gguf_id()) {
            continue;
        }
        let rows = (info.row_count() as usize).min(256);
        let m = g.rows(&name, 0, rows).expect("rows");
        let mut seed = 0x9e3779b97f4a7c15u64;
        let x: Vec<f32> = (0..m.cols)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        let want = m.matvec(&x);
        let qm = quant::QMat::upload(&gpu, &m, 1).expect("upload");
        let xb = quant::upload(&gpu, kuno_image::engine::gpu::bytes_of(&x)).unwrap();
        let yb = gpu.buffer((rows * 4) as u64).unwrap();
        let c = qm.constants(0, 0, 0, false);
        let bufs = [&qm.buffer, &xb, &yb, &k.tables];
        gpu.pass(&[k.qmv(&bufs, &c)]).expect("pass");
        let rb = gpu.readback((rows * 4) as u64).unwrap();
        let mut got = vec![0f32; rows];
        gpu.read_floats(&yb, 0, &rb, &mut got).expect("read");
        let scale = want.iter().map(|v| v.abs() as f64).fold(0.0, f64::max).max(1e-9);
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| ((a - b) as f64).abs())
            .fold(0.0, f64::max)
            / scale;
        worst = worst.max(err);
        println!("{dt:?} {name} {rows}x{}: max err {err:.2e} (of {scale:.3})", m.cols);
    }
    println!("worst {worst:.2e}");
    assert!(worst < 1e-4);
}
