//! The language engine's startup driver check, with its margin (worst error / allowed).
fn main() {
    let gpu = kuno_image::engine::gpu::Gpu::open(std::env::var("GPU_PCI").map(kuno_image::engine::gpu::Select::Pci).unwrap_or(kuno_image::engine::gpu::Select::Vendor(0x8086))).expect("gpu");
    let ops = kuno_llm::ops::Ops::new(&gpu).expect("ops");
    let t = std::time::Instant::now();
    let m = kuno_llm::self_check::measure(&gpu, &ops).expect("check");
    println!("worst {m:.4} of allowed (pass <= 1) in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
}
