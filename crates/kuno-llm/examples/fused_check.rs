//! The fused kernels against the CPU: qmv's activation epilogue and SwiGLU input, hcup.
use kuno_image::engine::gpu::{Gpu, Select, bytes_of};
use kuno_llm::ops::{Ops, Pass};
use kuno_llm::{Gguf, quant};

fn rnd(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn read(gpu: &Gpu, b: &kuno_image::engine::gpu::Buffer, n: usize) -> Vec<f32> {
    let rb = gpu.readback((n * 4) as u64).unwrap();
    let mut v = vec![0f32; n];
    gpu.read_floats(b, 0, &rb, &mut v).unwrap();
    v
}

fn diff(a: &[f32], b: &[f32]) -> f32 {
    let sc = b.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-9);
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / sc
}

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let gpu = Gpu::open(std::env::var("GPU_PCI").map(Select::Pci).unwrap_or(Select::Vendor(0x8086))).expect("gpu");
    let o = Ops::new(&gpu).unwrap();
    let mut seed = 0x9e3779b97f4a7c15u64;
    // hc: down (+inject) with activation, then hcup.
    let down = g.concat(&["blk.0.hc_attn_down.weight", "blk.0.hc_attn_inject.weight"]).unwrap();
    let up = g.matrix("blk.0.hc_attn_up.weight").unwrap();
    let norm = rnd(10240, &mut seed);
    let dq = quant::QMat::upload(&gpu, &down, 1).unwrap();
    let uq = quant::QMat::upload(&gpu, &up, 1).unwrap();
    let nb = quant::upload(&gpu, bytes_of(&norm)).unwrap();
    let low = gpu.buffer(324 * 4).unwrap();
    let x = gpu.buffer(2560 * 4).unwrap();
    let mut p = Pass::new(&o);
    p.mv_ex(&dq, &nb, 0, &low, 0, 320, 0.25, false);
    p.hcup(&uq, &low, 324, &nb, &x, 2560, 4, 1);
    p.run(&gpu).unwrap();
    let cdown = down.matvec(&norm);
    let mut clow = cdown.clone();
    for v in clow.iter_mut().take(320) {
        let a = *v * 0.25;
        *v = a / (1.0 + (-a).exp());
    }
    let glow = read(&gpu, &low, 324);
    println!("down+act: {:.2e}", diff(&glow, &clow));
    let cup = up.matvec(&clow[..320]);
    let cx: Vec<f32> = (0..2560)
        .map(|d| (0..4).map(|c| norm[c * 2560 + d] / (1.0 + (-cup[c * 2560 + d]).exp())).sum::<f32>() / 4.0)
        .collect();
    println!("hcup: {:.2e}", diff(&read(&gpu, &x, 2560), &cx));
    // shared down with a SwiGLU input.
    let sd = g.matrix("blk.0.ffn_down_shexp.weight").unwrap();
    let sq = quant::QMat::upload(&gpu, &sd, 1).unwrap();
    let gu = rnd(1280, &mut seed);
    let gb = quant::upload(&gpu, bytes_of(&gu)).unwrap();
    let y = gpu.buffer(2560 * 4).unwrap();
    let mut p = Pass::new(&o);
    p.mv_ex(&sq, &gb, 0, &y, 0, 0, 0.0, true);
    p.run(&gpu).unwrap();
    let act: Vec<f32> = (0..640).map(|i| gu[i] / (1.0 + (-gu[i]).exp()) * gu[640 + i]).collect();
    println!("glu down: {:.2e}", diff(&read(&gpu, &y, 2560), &sd.matvec(&act)));
}
