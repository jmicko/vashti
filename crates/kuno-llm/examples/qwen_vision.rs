//! Qwen3.8 Flash Next with a picture: the mmproj encodes a binary PPM (size a multiple of 32),
//! its rows fill the prompt's <|image_pad|> run, then N greedy tokens describe it.
//! Args: the model's shards, mmproj, image.ppm. PROMPT: the question.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::arch::qwen4exp::Qwen4Exp;
use kuno_llm::model::Model;

fn ppm(path: &str) -> (Vec<u8>, usize, usize) {
    let d = std::fs::read(path).unwrap();
    let mut f = Vec::new();
    let mut i = 0;
    while f.len() < 4 {
        while d[i].is_ascii_whitespace() {
            i += 1;
        }
        let s = i;
        while !d[i].is_ascii_whitespace() {
            i += 1;
        }
        f.push(String::from_utf8_lossy(&d[s..i]).into_owned());
    }
    let (w, h): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
    (d[i + 1..i + 1 + w * h * 3].to_vec(), w, h)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n_args = a.len();
    let g = kuno_llm::Gguf::open(&a[..n_args - 2]).expect("model");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    let vg = kuno_llm::Gguf::open(&[&a[n_args - 2]]).expect("mmproj");
    let (rgb, w, h) = ppm(&a[n_args - 1]);
    let t0 = std::time::Instant::now();
    let enc = kuno_llm::vision::Encoder::new(&vg, Gpu::open_copy(Select::Vendor(0x8086)).unwrap()).expect("encoder");
    let image = enc.encode(&rgb, w, h).expect("encode");
    eprintln!("image: {}x{} cells in {:.2}s (with the encoder's load)", image.nx, image.ny, t0.elapsed().as_secs_f64());
    drop(enc);
    let question = std::env::var("PROMPT").unwrap_or_else(|_| "Describe this picture in two sentences.".into());
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(80);
    let enc_ids = |s: &str| tok.encode(s, true).expect("encode");
    let pad = enc_ids("<|image_pad|>");
    assert_eq!(pad.len(), 1, "image pad token");
    let mut ids = enc_ids("<|im_start|>user\n<|vision_start|>");
    ids.extend(std::iter::repeat(pad[0]).take(image.nx * image.ny));
    // (Qwen4's prompt with thinking off; Qwen3.8's otherwise.)
    let qwen4 = g.meta("tokenizer.ggml.pre").and_then(kuno_text::MetadataValue::as_str) == Some("qwen4");
    let reply = if qwen4 { "<|im_start|>assistant\n<think></think>" } else { "<|im_start|>assistant\n<think>\n\n</think>\n\n" };
    if qwen4 {
        ids = [enc_ids("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"), ids].concat();
    }
    ids.extend(enc_ids(&format!("<|vision_end|>{question}<|im_end|>\n{reply}")));
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).expect("gpu");
    let mut m = Qwen4Exp::with_mtp(&g, gpu, 8192, None, None).expect("engine");
    m.set_images(vec![image]).expect("images");
    let mut sampler = kuno_llm::sample::Sampler::new(1, 0.0, 0, 1.0, 0.0);
    let mut text = Vec::new();
    let t1 = std::time::Instant::now();
    m.decode(&ids, n, 0, &mut sampler, None, kuno_llm::sample::First::Any, &mut |x| {
        text.extend_from_slice(tok.token_bytes(x).unwrap_or(&[]));
        !tok.is_special(x)
    })
    .expect("decode");
    println!("{}", String::from_utf8_lossy(&text));
    eprintln!("prompt {} tokens + answer in {:.1}s", ids.len(), t1.elapsed().as_secs_f64());
}
