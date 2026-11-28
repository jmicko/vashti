//! The device's cost per dispatch: N tiny copies in one pass, with and without barriers.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::ops::{Ops, Pass};

fn main() {
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let o = Ops::new(&gpu).unwrap();
    let a = gpu.buffer(4096).unwrap();
    let b = gpu.buffer(4096).unwrap();
    for indep in [false, true] {
        for n in [100usize, 1000] {
            let mut p = Pass::new(&o);
            for _ in 0..n {
                p.copy(64, 1, &a, 0, 0, &b, 0, 0);
                if indep {
                    p.indep();
                }
            }
            p.run(&gpu).unwrap();
            let t = std::time::Instant::now();
            for _ in 0..5 {
                p.run(&gpu).unwrap();
            }
            let per = t.elapsed().as_secs_f64() / 5.0 / n as f64;
            *kuno_llm::ops::PROFILE.lock().unwrap() = Some(Default::default());
            p.run(&gpu).unwrap();
            let gpu_ns: f64 = kuno_llm::ops::PROFILE.lock().unwrap().take().unwrap().values().map(|v| v.0).sum();
            println!("{n} dispatches, independent {indep}: {:.2} us each wall, {:.2} us device (serialized)", per * 1e6, gpu_ns / 1e3 / n as f64);
        }
    }
}
