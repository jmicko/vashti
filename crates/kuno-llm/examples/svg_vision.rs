//! Unlimited-SVG's vision encoder against the f32 CPU reference (ref_vision.py's dumps in a
//! reference run's directory): the resized position tables, then SAM's, CLIP's and the
//! projector's outputs. Usage: svg_vision <model.gguf> <reference out dir> [runs]
fn load(path: &str) -> Vec<f32> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

/// Max |a - b| and the error's RMS relative to the reference's RMS.
fn compare(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: lengths");
    let max = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let err: f64 = got.iter().zip(want).map(|(a, b)| f64::from(a - b).powi(2)).sum();
    let norm: f64 = want.iter().map(|b| f64::from(*b).powi(2)).sum();
    println!("{name}: max |diff| {max:.3e}, relative rms {:.3e}", (err / norm).sqrt());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let g = kuno_llm::Gguf::open(&[args[1].clone()]).unwrap();
    let dir = &args[2];
    let runs: usize = args.get(3).map_or(1, |s| s.parse().unwrap());
    let pos = g.vector("sam.pos_embed").unwrap();
    compare("sam positions", &kuno_llm::svg_vision::resize_bicubic_aa(&pos, 64, 128, 768), &load(&format!("{dir}/pos_sam.f32")));
    let gpu = kuno_image::engine::gpu::Gpu::open_copy(std::env::var("GPU_PCI").map(kuno_image::engine::gpu::Select::Pci).unwrap_or(kuno_image::engine::gpu::Select::Vendor(0x8086))).unwrap();
    let t0 = std::time::Instant::now();
    let v = kuno_llm::svg_vision::SvgVision::new(&g, gpu).unwrap();
    println!("load {:.2}s", t0.elapsed().as_secs_f64());
    let pix = load(&format!("{dir}/pix.f32"));
    let mut s = None;
    for _ in 0..runs {
        let t0 = std::time::Instant::now();
        let r = v.stages(&pix).unwrap();
        let sum = |x: &[f32]| x.iter().map(|v| f64::from(*v).abs()).sum::<f64>();
        println!("encode {:.3}s (sums sam {:.6e} clip {:.6e} proj {:.6e})", t0.elapsed().as_secs_f64(), sum(&r.sam), sum(&r.clip), sum(&r.proj));
        s = Some(r);
    }
    let s = s.unwrap();
    if std::env::var("PROFILE").is_ok() {
        *kuno_llm::ops::PROFILE.lock().unwrap() = Some(Default::default());
        v.stages(&pix).unwrap();
        let mut rows: Vec<_> = kuno_llm::ops::PROFILE.lock().unwrap().take().unwrap().into_iter().collect();
        rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        for (k, (t, n)) in rows {
            println!("{k:>20} {t:9.3} {n}");
        }
    }
    // SAM's output is [channel][cell] in the reference, [cell][channel] here.
    let sam_ref = load(&format!("{dir}/sam32.f32"));
    let cells = sam_ref.len() / 1024;
    let sam_t: Vec<f32> = (0..cells * 1024).map(|i| sam_ref[(i % 1024) * cells + i / 1024]).collect();
    compare("sam", &s.sam, &sam_t);
    compare("clip", &s.clip, &load(&format!("{dir}/clip32.f32")));
    compare("projector", &s.proj, &load(&format!("{dir}/proj32.f32")));
    if let Some(out) = args.get(4) {
        let bytes: Vec<u8> = s.proj.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out, bytes).unwrap();
    }
}
