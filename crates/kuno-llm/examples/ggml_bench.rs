//! llama.cpp's Vulkan mat-vec kernel (SPIR-V from GGML_SPV) on one weight (raw GGUF bytes),
//! against the CPU and timed. `GGML_SPV=... TENSOR=... BLOCK=16|64 ROWS=2 ggml_bench <shards>`
use kuno_image::engine::gpu::{Gpu, Select, Step, bytes_of};
use kuno_llm::{Gguf, quant};

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let spv = std::fs::read(std::env::var("GGML_SPV").unwrap()).unwrap();
    let block: u32 = std::env::var("BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let nrows: u32 = std::env::var("ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let ncols: u32 = std::env::var("COLS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let sub = if block == 16 { Some(16) } else { None };
    let k = gpu.kernel_spec(&spv, 5, 15, sub, &[block, nrows, ncols]).expect("kernel");
    let name = std::env::var("TENSOR").unwrap_or("output.weight".into());
    let m = g.matrix(&name).unwrap();
    let a = quant::upload(&gpu, &m.bytes).unwrap();
    let mut seed = 0x9e3779b97f4a7c15u64;
    let x: Vec<f32> = (0..m.cols * ncols as usize).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5 }).collect();
    let xb = quant::upload(&gpu, bytes_of(&x)).unwrap();
    let yb = gpu.buffer((m.rows * 4 * ncols as usize) as u64).unwrap();
    let dummy = gpu.buffer(16).unwrap();
    let (r, c) = (m.rows as u32, m.cols as u32);
    let pc = [c, c, c, r, r * c, c, r, 0, 0, 1, 1, 1, 1, 0, 0];
    let groups = r.div_ceil(nrows);
    let bufs = [&a, &xb, &yb, &dummy, &dummy];
    let step = || Step { kernel: &k, buffers: &bufs, constants: &pc, groups: [groups.min(65535), 1, groups.div_ceil(65535)] };
    gpu.pass(&[step()]).unwrap();
    let rb = gpu.readback((m.rows * 4) as u64).unwrap();
    let mut got = vec![0f32; m.rows];
    gpu.read_floats(&yb, 0, &rb, &mut got).unwrap();
    let check = m.rows.min(4096);
    let sub_m = g.rows(&name, 0, check).unwrap();
    let want = sub_m.matvec(&x[..m.cols]);
    let sc = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
    let err = got[..check].iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / sc;
    let steps: Vec<Step> = (0..20).map(|_| step()).collect();
    let t = gpu.pass_profiled(&steps, &[]).unwrap();
    let ns = t[1..].iter().sum::<f64>() / 19.0;
    let ko = kuno_llm::quant::Kernels::new(&gpu).unwrap();
    let qm = quant::QMat::upload(&gpu, &m, 1).unwrap();
    let c2 = kuno_llm::quant::Kernels::batch(qm.constants(0, 0, 0, false), ncols as usize, m.cols, m.rows);
    let c1 = qm.constants(0, 0, 0, false);
    let b2 = [&qm.buffer, &xb, &yb, &ko.tables];
    let steps2: Vec<Step> = (0..20).map(|_| if ncols == 1 { ko.qmv(&b2, &c1) } else { ko.qmm(&b2, &c2) }).collect();
    let t2 = gpu.pass_profiled(&steps2, &[]).unwrap();
    let ns2 = t2[1..].iter().sum::<f64>() / 19.0;
    println!("  mine ({} tokens): {:.1} us", ncols, ns2 / 1e3);
    println!("{name} {:?} {}x{} block {block} rows {nrows}: {:.1} us, {:.1} GB/s, err {err:.2e}", m.dtype, m.rows, m.cols, ns / 1e3, m.bytes.len() as f64 / ns);
}
