//! Reading host-visible memory from a shader across the bus: copyw from a mapped buffer.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::ops::{Ops, Pass};

fn main() {
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let o = Ops::new(&gpu).unwrap();
    let bytes = 512u64 << 20;
    let src = gpu.mapped(bytes).unwrap();
    let dst = gpu.buffer(bytes).unwrap();
    let dev = gpu.buffer(bytes).unwrap();
    let words = (bytes / 4) as usize;
    for (name, s) in [("host -> device", src.buffer()), ("device -> device", &dev)] {
        for parts in [1usize, 64, 512] {
            let mut p = Pass::new(&o);
            let n = words / parts;
            for i in 0..parts {
                p.copyw(n, s, i * n, &dst, i * n);
                p.indep();
            }
            p.run(&gpu).unwrap();
            let t = std::time::Instant::now();
            for _ in 0..4 {
                p.run(&gpu).unwrap();
            }
            let sec = t.elapsed().as_secs_f64() / 4.0;
            println!("{name}, {parts} copies: {:.1} GB/s", bytes as f64 / sec / 1e9);
        }
    }
}
