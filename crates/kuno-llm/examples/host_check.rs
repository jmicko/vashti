//! host_sum and host_batch on the same input (one block's experts, all on the host), and
//! the f64 decode of the same experts.
use kuno_image::engine::gpu::{Gpu, Select};
use kuno_llm::Gguf;
use kuno_llm::experts::{Bank, Names};

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(&paths).expect("open");
    let gpu = Gpu::open(Select::Vendor(0x8086)).expect("gpu");
    for l in [0usize, 1, 3] {
        let n = Names {
            gate: format!("blk.{l}.ffn_gate_exps.weight"),
            up: format!("blk.{l}.ffn_up_exps.weight"),
            down: format!("blk.{l}.ffn_down_exps.weight"),
        };
        let bank = Bank::load(&gpu, &g, &n, 0).expect("bank");
        let mut seed = 0x9e3779b97f4a7c15u64;
        let x: Vec<f32> = (0..2560)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        let chosen: Vec<(usize, f32)> = (0..10).map(|k| (k * 37 + 5, 0.1 + 0.01 * k as f32)).collect();
        let a = bank.host_sum(&chosen, &x);
        let picks: Vec<(usize, usize, f32)> = chosen.iter().map(|&(e, w)| (0, e, w)).collect();
        let b = bank.host_batch(&picks, &x, 1);
        // f64 decode reference
        let mut want = vec![0f64; 2560];
        for &(e, w) in &chosen {
            let h = bank.host[e].as_ref().unwrap();
            let gt = h.gate.matvec(&x);
            let up = h.up.matvec(&x);
            let act: Vec<f32> = gt.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let dn = h.down.matvec(&act);
            for (o, v) in want.iter_mut().zip(dn) {
                *o += f64::from(w) * f64::from(v);
            }
        }
        let scale = want.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let d = |v: &[f32]| v.iter().zip(&want).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0.0, f64::max);
        let ab = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        for n in [1usize, 3, 5] {
            let ch: Vec<(usize, f32)> = (0..n).map(|k| (k * 37 + 5, 0.1)).collect();
            for _ in 0..3 {
                bank.host_sum(&ch, &x);
            }
            let reps = 50;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(bank.host_sum(&ch, &x));
            }
            let per = t.elapsed().as_secs_f64() / reps as f64;
            let bytes: usize = ch.iter().map(|(e, _)| { let h = bank.host[*e].as_ref().unwrap(); h.gate.bytes.len() + h.up.bytes.len() + h.down.bytes.len() }).sum();
            println!("block {l}: {n} experts in {:.3} ms ({:.1} GB/s)", per * 1e3, bytes as f64 / per / 1e9);
        }
        println!("block {l} ({:?}/{:?}): sum vs batch {ab:.2e}; vs f64: sum {:.2e}, batch {:.2e} (of {scale:.3})", bank.gkind, bank.dkind, d(&a), d(&b));
    }
}
