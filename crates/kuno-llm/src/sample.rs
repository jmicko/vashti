//! Sampling the next token on the host from the device's candidates (the most probable
//! TOP_CANDIDATES, largest first), in Ollama's order: top_k, temperature, softmax, top_p,
//! min_p, then a draw from a seeded generator (the same seed and logits give the same
//! tokens). Temperature 0 is greedy. top_k 0 (no limit) takes every candidate.
pub struct Sampler {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    state: u64,
}

/// What the first token of a reply may be.
pub enum First<'a> {
    Any,
    /// Not one of these (a continued reply must not end at once).
    Not(&'a [u32]),
    /// One of these (a healed token: those whose text starts with the cut one's).
    Only(&'a [u32]),
}

impl Sampler {
    pub fn new(seed: u64, temperature: f32, top_k: usize, top_p: f32, min_p: f32) -> Self {
        Self { temperature, top_k, top_p, min_p, state: seed }
    }

    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// splitmix64, as a uniform in [0, 1).
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A token from `candidates` (id, logit), largest first.
    pub fn choose(&mut self, candidates: &[(u32, f32)]) -> u32 {
        if candidates.is_empty() {
            return 0;
        }
        if self.greedy() {
            return candidates[0].0;
        }
        let k = if self.top_k == 0 { candidates.len() } else { self.top_k.min(candidates.len()) };
        let c = &candidates[..k];
        let top = c[0].1;
        let mut p: Vec<f64> = c.iter().map(|x| (((x.1 - top) / self.temperature) as f64).exp()).collect();
        let sum: f64 = p.iter().sum();
        p.iter_mut().for_each(|v| *v /= sum);
        // top_p: the smallest prefix reaching it (at least one).
        let mut n = p.len();
        if self.top_p < 1.0 {
            let mut acc = 0.0;
            for (i, v) in p.iter().enumerate() {
                acc += v;
                if acc >= f64::from(self.top_p) {
                    n = i + 1;
                    break;
                }
            }
        }
        // min_p: those at least min_p times the best.
        if self.min_p > 0.0 {
            let floor = p[0] * f64::from(self.min_p);
            n = n.min(p.iter().take_while(|v| **v >= floor).count().max(1));
        }
        let total: f64 = p[..n].iter().sum();
        let mut r = self.uniform() * total;
        for (i, v) in p[..n].iter().enumerate() {
            r -= v;
            if r <= 0.0 {
                return c[i].0;
            }
        }
        c[n - 1].0
    }
}
