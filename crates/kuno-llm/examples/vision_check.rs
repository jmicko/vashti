//! Encodes a binary PPM image (any size: resized as the encoder's preprocessing) and compares
//! the rows with a reference file from strata-vision ('SVE1' header, f32 rows).
//! Args: mmproj GGUF, image .ppm, reference .emb.
use kuno_image::engine::gpu::{Gpu, Select};

fn ppm(path: &str) -> (Vec<u8>, usize, usize) {
    let d = std::fs::read(path).unwrap();
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while d[i].is_ascii_whitespace() {
            i += 1;
        }
        if d[i] == b'#' {
            while d[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let s = i;
        while !d[i].is_ascii_whitespace() {
            i += 1;
        }
        fields.push(String::from_utf8_lossy(&d[s..i]).into_owned());
    }
    assert_eq!(fields[0], "P6");
    let (w, h): (usize, usize) = (fields[1].parse().unwrap(), fields[2].parse().unwrap());
    (d[i + 1..i + 1 + w * h * 3].to_vec(), w, h)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = kuno_llm::Gguf::open(&[&a[0]]).unwrap();
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).unwrap();
    let t0 = std::time::Instant::now();
    let enc = kuno_llm::vision::Encoder::new(&g, gpu).unwrap();
    eprintln!("loaded in {:.2}s", t0.elapsed().as_secs_f64());
    let (rgb, w, h) = ppm(&a[1]);
    for round in 0..2 {
        if round == 1 && std::env::var_os("PROFILE").is_some() {
            *kuno_llm::ops::PROFILE.lock().unwrap() = Some(Default::default());
        }
        let t = std::time::Instant::now();
        // (MAX_TOKENS: the most image tokens, default 300 as strata-vision's.)
        let max: usize = std::env::var("MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
        let e = enc.encode_picture(&rgb, w, h, 8, max).unwrap();
        eprintln!("encode {round}: {}x{} cells in {:.3}s", e.nx, e.ny, t.elapsed().as_secs_f64());
        if let Some(map) = kuno_llm::ops::PROFILE.lock().unwrap().take() {
            let mut v: Vec<_> = map.into_iter().collect();
            v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            for (k, (ns, c)) in v {
                eprintln!("  {k:16} {:8.1} ms ({c} steps)", ns / 1e6);
            }
        }
        if round == 1 && a.len() > 2 {
            let r = std::fs::read(&a[2]).unwrap();
            let word = |i: usize| i32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap()) as usize;
            let (n, nx, ny, d) = (word(1), word(2), word(3), word(4));
            assert_eq!((nx, ny, d), (e.nx, e.ny, enc.out_width), "shape");
            let reff: Vec<f32> = r[20..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let (mut worst, mut sum, mut maxd) = (1.0f64, 0.0f64, 0.0f32);
            let mut worst_at = (0usize, 0f64, 0f64);
            let mut norms = 0f64;
            for i in 0..n {
                let (x, y) = (&e.rows[i * d..][..d], &reff[i * d..][..d]);
                let dot: f64 = x.iter().zip(y).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
                let nx2: f64 = x.iter().map(|a| (*a as f64).powi(2)).sum();
                let ny2: f64 = y.iter().map(|a| (*a as f64).powi(2)).sum();
                let c = dot / (nx2.sqrt() * ny2.sqrt());
                if c < worst {
                    worst_at = (i, nx2.sqrt(), ny2.sqrt());
                }
                norms += ny2.sqrt();
                worst = worst.min(c);
                sum += c;
                maxd = maxd.max(x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
            }
            println!("tokens {n}: cosine mean {:.5}, worst {:.5}, max abs diff {maxd:.4}", sum / n as f64, worst);
            println!("  worst row {} (x {}, y {}): norm {:.2} here, {:.2} reference; mean reference norm {:.2}", worst_at.0, worst_at.0 % nx, worst_at.0 / nx, worst_at.1, worst_at.2, norms / n as f64);
        }
    }
}
