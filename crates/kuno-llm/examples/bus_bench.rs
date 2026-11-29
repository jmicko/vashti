//! Reading host-visible memory from a shader across the bus: copyw from a mapped buffer.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::ops::{Ops, Pass};

fn main() {
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).expect("gpu");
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
    // The copy engine: the same bytes in 2 MiB regions (an expert record's size), and whole.
    for region in [2usize << 20, 64 << 20, bytes as usize] {
        let regions: Vec<(u64, u64, u64)> = (0..bytes as usize / region).map(|i| ((i * region) as u64, (i * region) as u64, region as u64)).collect();
        let t = std::time::Instant::now();
        for _ in 0..4 {
            // SAFETY: both buffers live until the copy is waited for.
            unsafe { gpu.copy_regions_begin(&[(src.buffer(), &dst, &regions)], &[], &[]) }.unwrap().wait().unwrap();
        }
        let sec = t.elapsed().as_secs_f64() / 4.0;
        println!("copy engine, {} MiB regions: {:.1} GB/s", region >> 20, bytes as f64 / sec / 1e9);
    }
}
