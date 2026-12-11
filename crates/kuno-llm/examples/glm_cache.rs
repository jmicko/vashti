//! Prototype of a chat cache: a long prompt's state exported after the prompt, kept (in RAM;
//! encrypted on disk), imported into a reset engine; its reply against the one after
//! reading the prompt. Times: reading the prompt, export, encrypt + write, read + decrypt,
//! import. `COUNT=1500 N=32 cargo run --release -p kuno-llm --example glm_cache -- <shards...>`
//! (CACHE_FILE: where the encrypted state goes, default ./glm_cache.bin, removed after).
use chacha20poly1305::aead::{Aead, KeyInit};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::arch::glm5next::Glm;
use std::io::Write;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let tok = kuno_text::Qwen35Tokenizer::from_gguf(&g.file, kuno_text::TokenizerLimits::default()).expect("tokenizer");
    let count: u32 = std::env::var("COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(1500);
    let text = format!("[gMASK]<sop><|user|>Continue this count: {}<|assistant|><think></think>", (1..=count).map(|n| n.to_string()).collect::<Vec<_>>().join(", "));
    let ids = tok.encode(&text, true).expect("encode");
    let n: usize = std::env::var("N").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let gpu = Gpu::open_copy(Select::Vendor(0x8086)).expect("gpu");
    let t0 = std::time::Instant::now();
    let mut m = Glm::new(&g, gpu.clone(), (ids.len() + n + 64).next_multiple_of(1024)).expect("engine");
    eprintln!("loaded in {:.1}s; prompt {} tokens", t0.elapsed().as_secs_f64(), ids.len());
    let reply = |m: &mut Glm| -> Vec<u32> {
        let mut out = Vec::new();
        for _ in 0..n {
            let x = m.candidates().expect("candidates")[0].0;
            out.push(x);
            m.forward(&[x]).expect("step");
        }
        out
    };
    // Warm-up (kernels, first-use costs), then the measured read.
    m.reset().unwrap();
    m.prompt(&ids[..ids.len().min(256)]).unwrap();
    m.reset().unwrap();
    // (The state is kept before the last token: a reply's first step runs it, which also
    // makes the logits the state does not hold.)
    let (head, last) = ids.split_at(ids.len() - 1);
    let t = std::time::Instant::now();
    m.prompt(head).expect("prompt");
    let t_prompt = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let state = m.export_state().expect("export");
    let t_export = t.elapsed().as_secs_f64();
    let history = m.sequence().to_vec();
    m.forward(last).expect("last");
    let a = reply(&mut m);

    // Encrypted on disk: a key made now, only in memory.
    let mut key = [0u8; 32];
    let mut nonce = [0u8; 12];
    getrandom(&mut key);
    getrandom(&mut nonce);
    let cipher = ChaCha20Poly1305::new(Key::from_slice(&key));
    let path = std::env::var("CACHE_FILE").unwrap_or_else(|_| "glm_cache.bin".into());
    let t = std::time::Instant::now();
    let sealed = cipher.encrypt(Nonce::from_slice(&nonce), state.bytes()).expect("encrypt");
    let t_encrypt = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    {
        let mut f = std::fs::File::create(&path).expect("create");
        f.write_all(&sealed).expect("write");
        f.sync_all().expect("sync");
    }
    let t_write = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let read = std::fs::read(&path).expect("read");
    let t_read = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let opened = cipher.decrypt(Nonce::from_slice(&nonce), read.as_slice()).expect("decrypt");
    let t_decrypt = t.elapsed().as_secs_f64();
    std::fs::remove_file(&path).ok();
    assert!(opened == state.bytes());
    let mut back = kuno_llm::model::State::empty(&gpu, opened.len() as u64).expect("room");
    back.bytes_mut().copy_from_slice(&opened);

    let t = std::time::Instant::now();
    m.import_state(&back, &history).expect("import");
    let t_import = t.elapsed().as_secs_f64();
    m.forward(last).expect("last");
    let b = reply(&mut m);
    let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let mib = state.len() as f64 / (1 << 20) as f64;
    eprintln!("state {mib:.0} MiB for {} tokens ({:.1} KiB/token)", history.len(), state.len() as f64 / 1024.0 / history.len() as f64);
    eprintln!("read prompt {t_prompt:.2}s | export {t_export:.3}s, import {t_import:.3}s | encrypt {t_encrypt:.3}s, decrypt {t_decrypt:.3}s | write+sync {t_write:.3}s, read (page cache) {t_read:.3}s, cold read ~{:.3}s at 3.2 GB/s", state.len() as f64 / 3.2e9);
    eprintln!("same reply tokens after import: {same}/{n}");
}

/// Random bytes from the kernel (getrandom(2) through /dev/urandom).
fn getrandom(out: &mut [u8]) {
    use std::io::Read;
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(out)).expect("random");
}
