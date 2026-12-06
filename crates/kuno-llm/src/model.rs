//! What serving needs of an architecture's engine (`Model`), and the decode driver they share.
use crate::Result;
use crate::sample::{First, Sampler};

/// Chooses a token from candidates (a sampler's choice).
pub type Choose<'a> = dyn FnMut(&[(u32, f32)]) -> u32 + 'a;

/// Candidates a forward leaves (the most probable next tokens, largest first).
pub const TOP_CANDIDATES: usize = 64;

/// An architecture's engine, as serving drives it: a sequence of positions it extends by
/// prompts and steps, saved points to resume from, and candidates for the next token.
pub trait Model {
    /// Reads `tokens` at the next positions (any length the context allows).
    fn prompt(&mut self, tokens: &[u32]) -> Result<()>;
    /// The last forward's most probable next tokens and their logits, largest first.
    fn candidates(&self) -> Result<Vec<(u32, f32)>>;
    /// The last forward's logits over the whole vocabulary.
    fn full_logits(&self) -> Result<Vec<f32>>;
    /// Runs `x`, with up to `drafts` drafted tokens after it verified (none: one step); the
    /// tokens it settles, `sample` choosing each from its candidates, the last unread.
    fn speculate(&mut self, x: u32, drafts: usize, sample: &mut Choose) -> Result<Vec<u32>>;
    /// Frees up to `bytes` of device memory without unloading (the least used experts leave
    /// the device; replies run the same, slower). Returns the bytes freed. Engines that cannot
    /// refuse (`experts_not_resizable`). Between requests only.
    fn free_device(&mut self, bytes: u64) -> Result<u64> {
        let _ = bytes;
        Err("experts_not_resizable")
    }
    /// After `free_device`: takes back what the device has free now (before a request).
    fn regrow(&mut self) -> Result<()> {
        Ok(())
    }
    /// Whether `park` can give up the whole device while keeping the model's experts.
    fn parkable(&self) -> bool {
        false
    }
    /// Gives up the device wholly: the engine goes, its experts' banks stay in host memory
    /// (the least used, for host_only banks, left in the model file to make room for the
    /// device's) for the next engine of the same model to start from. Between requests only.
    fn park(self: Box<Self>) -> Result<Parked> {
        Err("experts_not_resizable")
    }
    /// The share of drafts recently accepted under which a step drafts only one ahead (a
    /// rejected later draft costs more than it saves), or None: always all.
    fn draft_threshold(&self) -> Option<f32> {
        None
    }
    /// Drafts a step takes at most (0: no draft block loaded).
    fn draft_limit(&self) -> usize;
    /// Pictures for the next prompt, in order (each fills the next run of image tokens);
    /// models without vision decline.
    fn set_images(&mut self, images: Vec<crate::vision::Encoded>) -> Result<()> {
        if images.is_empty() { Ok(()) } else { Err("native_images_unsupported") }
    }
    /// The tokens at its positions.
    fn sequence(&self) -> &[u32];
    /// The next position.
    fn position(&self) -> usize;
    /// Positions it can hold.
    fn max_positions(&self) -> usize;
    /// Whether its sequence starts with `tokens`'s.
    fn holds(&self, tokens: &[u32]) -> bool;
    /// Saved point `k`'s length, if one is saved.
    fn point(&self, k: usize) -> Option<usize>;
    /// Saves the current state as point `k`.
    fn save_point(&mut self, k: usize) -> Result<()>;
    /// Restores point `k` (false: none saved).
    fn rewind(&mut self, k: usize) -> Result<bool>;
    /// Back to an empty sequence.
    fn reset(&mut self) -> Result<()>;
    /// Drops every saved point.
    fn forget_points(&mut self);

    /// Reads `feed`, saves it as point `save`, then makes up to `count` tokens (the first
    /// constrained by `first`), each given to `emit` until it returns false; `drafts` drafted
    /// per step at most.
    #[allow(clippy::too_many_arguments)]
    fn decode(&mut self, feed: &[u32], count: usize, drafts: usize, sampler: &mut Sampler, save: Option<usize>, first: First, emit: &mut dyn FnMut(u32) -> bool) -> Result<()> {
        self.prompt(feed)?;
        if let Some(k) = save {
            self.save_point(k)?;
        }
        if count == 0 {
            return Ok(());
        }
        let candidates = match first {
            First::Any => self.candidates()?,
            First::Not(stops) => self.candidates()?.into_iter().filter(|c| !stops.contains(&c.0)).collect(),
            First::Only(allowed) => {
                let logits = self.full_logits()?;
                let mut c: Vec<(u32, f32)> = allowed.iter().map(|&t| (t, logits[t as usize])).collect();
                c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                c.truncate(TOP_CANDIDATES);
                c
            }
        };
        let mut x = sampler.choose(&candidates);
        let mut outputs = 1;
        if !emit(x) {
            return Ok(());
        }
        let drafts = drafts.min(self.draft_limit());
        let threshold = self.draft_threshold();
        // The recent share of drafts accepted (an average over steps).
        let mut rate = 1.0f32;
        while outputs < count {
            let room = count - outputs;
            let k = match threshold {
                Some(t) if rate < t => drafts.min(1),
                _ => drafts,
            }
            .min(room - 1);
            let ys = self.speculate(x, k, &mut |c| sampler.choose(c))?;
            if k > 0 {
                rate = 0.85 * rate + 0.15 * (ys.len().saturating_sub(1) as f32 / k as f32);
            }
            for &y in &ys {
                outputs += 1;
                if !emit(y) || outputs >= count {
                    return Ok(());
                }
            }
            x = *ys.last().ok_or("native_worker_failed")?;
        }
        Ok(())
    }
}

/// A parked model's host part: its experts' banks (and a draft block's, if any), their recent
/// use kept, and the device memory its experts took as loaded.
pub struct Parked {
    pub arch: String,
    pub banks: Vec<crate::experts::Bank>,
    pub draft: Option<crate::experts::Bank>,
    pub loaded_bytes: u64,
}
