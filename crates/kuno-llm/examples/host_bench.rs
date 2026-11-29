//! The host's expert sums on one block of a model (every expert in host memory): GB/s of
//! records read for `K` experts a token, over random expert sets.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::experts::{Bank, Names};

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let l: usize = std::env::var("BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let k: usize = std::env::var("K").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    let nm = Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") };
    let b = Bank::load_split(&gpu, &g, &nm, &[], &[], None, true).expect("bank");
    let x: Vec<f32> = (0..b.d).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
    let experts = b.slot.len();
    let mut seed = 12345u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };
    // The ceiling: the same records only read (u64 sums), in parallel.
    {
        use rayon::prelude::*;
        let rounds = 40;
        let t = std::time::Instant::now();
        let mut acc = 0u64;
        for _ in 0..rounds {
            let chosen: Vec<usize> = (0..k).map(|_| next() % experts).collect();
            let parts: Vec<&[u8]> = chosen.iter().map(|&e| {
                let h = b.host_expert(e).unwrap();
                // gate starts the record; the record is contiguous
                let start = h.gate.bytes.as_ptr();
                // SAFETY: one record is contiguous in the arena.
                unsafe { std::slice::from_raw_parts(start, b.record_bytes()) }
            }).collect();
            acc = acc.wrapping_add(parts.par_iter().flat_map(|p| p.par_chunks(64 << 10)).map(|c| {
                let (_, words, _) = unsafe { c.align_to::<u64>() };
                words.iter().fold(0u64, |a, w| a.wrapping_add(*w))
            }).sum::<u64>());
        }
        let s = t.elapsed().as_secs_f64();
        println!("read only: {:.1} GB/s ({acc})", (rounds * k * b.record_bytes()) as f64 / s / 1e9);
    }
    for _ in 0..3 {
        let rounds = 40;
        let t = std::time::Instant::now();
        for _ in 0..rounds {
            let chosen: Vec<(usize, f32)> = (0..k).map(|_| (next() % experts, 0.1)).collect();
            std::hint::black_box(b.host_sum(&chosen, &x));
        }
        let s = t.elapsed().as_secs_f64();
        let bytes = (rounds * k * b.record_bytes()) as f64;
        println!("{k} experts: {:.2} ms a round, {:.1} GB/s", s / rounds as f64 * 1e3, bytes / s / 1e9);
    }
}
