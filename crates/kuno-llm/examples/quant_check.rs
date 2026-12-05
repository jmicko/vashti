//! Every weight format of a model on the device against the CPU's decoding: for each format
//! the first matrix of it, some rows, against a random input.
//! `cargo run --release -p kuno-llm --example quant_check -- <gguf shards...>`
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::{Gguf, quant};

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let gpu = Gpu::open(std::env::var("GPU_PCI").map(Select::Pci).unwrap_or(Select::Vendor(0x8086))).expect("gpu");
    let k = quant::Kernels::new(&gpu).expect("kernels");
    let ops = kuno_llm::ops::Ops::new(&gpu).expect("ops");
    let mut seen = std::collections::BTreeSet::new();
    let mut names: Vec<_> = g.file.tensors().keys().cloned().collect();
    names.sort();
    if let Ok(list) = std::env::var("QCHECK_TENSORS") {
        names = list.split(',').map(String::from).collect();
    }
    let mut worst = 0f64;
    for name in names {
        let info = &g.file.tensors()[&name];
        let dt = info.dtype();
        if info.row_len() as usize % quant::block(dt).0 != 0 || (std::env::var("QCHECK_TENSORS").is_err() && (info.dimensions().len() < 2 || !seen.insert(dt.gguf_id()))) {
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
        // Five tokens at once (qmm): token j's input is x scaled by (j + 1) and shifted.
        let t = 5;
        let xs: Vec<f32> = (0..t).flat_map(|j| x.iter().map(move |v| v * (j + 1) as f32 - 0.01 * j as f32)).collect();
        let xb2 = quant::upload(&gpu, kuno_image::engine::gpu::bytes_of(&xs)).unwrap();
        let yb2 = gpu.buffer((t * rows * 4) as u64).unwrap();
        let c2 = quant::Kernels::batch(qm.constants(0, 0, 0, false), t, m.cols, rows);
        let bufs2 = [&qm.buffer, &xb2, &yb2, &k.tables];
        gpu.pass(&[k.qmm(&bufs2, &c2)]).expect("pass");
        let rb2 = gpu.readback((t * rows * 4) as u64).unwrap();
        let mut got2 = vec![0f32; t * rows];
        gpu.read_floats(&yb2, 0, &rb2, &mut got2).expect("read");
        let mut err2 = 0f64;
        for j in 0..t {
            let want = m.matvec(&xs[j * m.cols..][..m.cols]);
            let sc = want.iter().map(|v| v.abs() as f64).fold(0.0, f64::max).max(1e-9);
            for (a, b) in got2[j * rows..][..rows].iter().zip(&want) {
                err2 = err2.max(((a - b) as f64).abs() / sc);
            }
        }
        worst = worst.max(err2);
        // 40 tokens through the cooperative matrices (the format's own pipeline; half-precision
        // inputs: a looser bound).
        let mut err3 = 0f64;
        if let Some(kc) = ops.qmmc_kind(qm.kind) && rows % 128 == 0 && m.cols % 64 == 0 {
            let t: usize = 40;
            let xs: Vec<f32> = (0..t).flat_map(|j| x.iter().map(move |v| v * (1.0 + j as f32 * 0.05))).collect();
            let xb3 = quant::upload(&gpu, kuno_image::engine::gpu::bytes_of(&xs)).unwrap();
            let yb3 = gpu.buffer((t.next_multiple_of(8) * rows * 4) as u64).unwrap();
            let c3 = [rows as u32, m.cols as u32, qm.kind, 0, 0, 0, t as u32, m.cols as u32, rows as u32, 0, 0];
            let bufs3 = [&qm.buffer, &xb3, &yb3, &k.tables];
            gpu.pass(&[kuno_image::engine::gpu::Step { kernel: kc, buffers: &bufs3, constants: &c3, groups: [(rows / 128) as u32, 1, 1] }]).expect("pass");
            let rb3 = gpu.readback((t * rows * 4) as u64).unwrap();
            let mut got3 = vec![0f32; t * rows];
            gpu.read_floats(&yb3, 0, &rb3, &mut got3).expect("read");
            for j in [0, 17, 39] {
                let want = m.matvec(&xs[j * m.cols..][..m.cols]);
                let sc = want.iter().map(|v| v.abs() as f64).fold(0.0, f64::max).max(1e-9);
                for (a, b) in got3[j * rows..][..rows].iter().zip(&want) {
                    err3 = err3.max(((a - b) as f64).abs() / sc);
                }
            }
        }
        println!("{dt:?} {name} {rows}x{}: max err {err:.2e} (of {scale:.3}), 5 tokens {err2:.2e}, mmc {err3:.2e}", m.cols);
    }
    println!("worst {worst:.2e}");
    assert!(worst < 1e-4);
}
