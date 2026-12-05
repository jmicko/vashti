//! Unlimited-SVG's language model against a reference run of Baidu's pipeline: the image rows
//! from the reference's projector output (`projector.f32`, 32x32 rows) laid out as the model
//! takes them (a row of 32 then image_newline, 32 times, then view_seperator), the reference
//! prompt, then greedy steps compared with the reference's tokens.
//! Usage: svg_lm <model.gguf> <reference out dir> [steps] [projector file] [f32 reference file]
//! (defaults projector.f32 and f32_top.json in the directory).
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let g = kuno_llm::Gguf::open(&[args[1].clone()]).unwrap();
    let dir = &args[2];
    let steps: usize = args.get(3).map_or(200, |s| s.parse().unwrap());
    let ids = |f: &str| -> Vec<u32> { std::fs::read_to_string(format!("{dir}/{f}")).unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect() };
    let (prompt, want) = (ids("prompt.txt"), ids("generated.txt"));
    let raw = std::fs::read(args.get(4).cloned().unwrap_or(format!("{dir}/projector.f32"))).unwrap();
    let proj: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let (newline, sep) = (g.vector("image_newline").unwrap(), g.vector("view_seperator").unwrap());
    let n = newline.len();
    let mut rows = Vec::new();
    for y in 0..32 {
        rows.extend_from_slice(&proj[y * 32 * n..][..32 * n]);
        rows.extend_from_slice(&newline);
    }
    rows.extend_from_slice(&sep);
    let gpu = kuno_image::engine::gpu::Gpu::open_copy(std::env::var("GPU_PCI").map(kuno_image::engine::gpu::Select::Pci).unwrap_or(kuno_image::engine::gpu::Select::Vendor(0x8086))).unwrap();
    let t0 = std::time::Instant::now();
    let mut m = kuno_llm::arch::deepseek_ocr::DeepseekOcr::new(&g, gpu, 32768).unwrap();
    println!("load {:.2}s", t0.elapsed().as_secs_f64());
    m.set_image(rows).unwrap();
    let t0 = std::time::Instant::now();
    // PROMPT_CHUNK: the prompt in batches of this many tokens (1: as decode steps).
    match std::env::var("PROMPT_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(c) => prompt.chunks(c).for_each(|b| m.forward(b).unwrap()),
        None => m.prompt(&prompt).unwrap(),
    }
    println!("prompt {} tokens {:.3}s", prompt.len(), t0.elapsed().as_secs_f64());
    // f32 CPU reference (ref_logits.py): per step the top two ids and logits.
    let f32_top: Vec<(u32, f32, u32, f32)> = std::fs::read_to_string(args.get(5).cloned().unwrap_or(format!("{dir}/f32_top.json")))
        .map(|s| {
            let v: Vec<f64> = s.split(|c: char| c == '[' || c == ']' || c == ',').filter_map(|x| x.trim().parse().ok()).collect();
            v.chunks_exact(4).map(|r| (r[0] as u32, r[1] as f32, r[2] as u32, r[3] as f32)).collect()
        })
        .unwrap_or_default();
    let (mut f32_same, mut f32_diff, mut worst) = (0, Vec::new(), 0f32);
    let t0 = std::time::Instant::now();
    let (mut same, mut first_diff) = (0, None);
    for i in 0..steps.min(want.len()) {
        let c = m.candidates().unwrap();
        let got = c[0].0;
        if let Some(&(id, l0, _, l1)) = f32_top.get(i) {
            if id == got { f32_same += 1 } else { f32_diff.push((i, got, id, l0 - l1)) }
            worst = worst.max((c[0].1 - l0).abs());
        }
        if got == want[i] {
            same += 1;
        } else if first_diff.is_none() {
            first_diff = Some((i, got, want[i], c[0].1 - c[1].1));
        }
        if got == 1 {
            break;
        }
        // Teacher-forced: the reference's token, so later steps still compare.
        m.forward(&[want[i]]).unwrap();
    }
    let dt = t0.elapsed().as_secs_f64();
    if !f32_top.is_empty() {
        println!("vs f32 reference: {f32_same}/{} agree, top logit off by at most {worst:.3}; differences (step, kuno, f32, f32 margin) {:?}", f32_top.len().min(steps.min(want.len())), &f32_diff[..f32_diff.len().min(8)]);
    }
    println!("{same}/{} steps agree; {:.1} tok/s; first difference {first_diff:?}", steps.min(want.len()), steps.min(want.len()) as f64 / dt);
}
