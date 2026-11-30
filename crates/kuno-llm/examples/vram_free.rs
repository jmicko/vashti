//! Prints the device's free memory (the Vulkan budget: every process's use counts), for
//! memory comparisons of runners on the same GPU. Arg: PCI address.
fn main() {
    let pci = std::env::args().nth(1).unwrap_or_else(|| "0000:2d:00.0".into());
    let gpu = kuno_image::engine::gpu::Gpu::open_copy(kuno_image::engine::gpu::Select::Pci(pci)).expect("gpu");
    println!("{}", gpu.free_memory().unwrap_or(0) >> 20);
}
