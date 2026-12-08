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
    /// Leaves out light experts its CPU would compute (`skip`: their share of a token's chosen
    /// weight; 0 = exact). Whether that changed what it computes (its caches then don't hold
    /// for the new setting). Models without host experts compute exactly anyway.
    fn set_skip(&mut self, skip: f32) -> bool {
        let _ = skip;
        false
    }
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
    /// Its engine computes experts left in the model file from the file (and reads them
    /// back as host memory allows); else it reads them all back before it runs.
    pub computes_from_file: bool,
}

impl Parked {
    /// Host bytes the banks can still give up (`give_ram` of everything).
    pub fn ram_giveable(&self) -> u64 {
        self.plan_ram(u64::MAX).1
    }

    /// Host bytes it must have back before it runs again (experts it gave up that its
    /// engine cannot compute from the file).
    pub fn ram_needed(&self) -> u64 {
        if self.computes_from_file {
            return 0;
        }
        self.banks.iter().map(|b| (b.disk.iter().filter(|&&d| d).count().saturating_sub(b.free_hslots.len()) * b.record_bytes()) as u64).sum()
    }

    /// Gives up at least `bytes` of host memory if it can (whole arena chunks: about a GiB
    /// each; a bank's last chunk made anew at the size of the records it keeps), the least
    /// used experts first, left in the model file only; the most used ones, half as many as
    /// the device held as loaded, always stay (an unpark finds them in memory). The bytes
    /// given up.
    pub fn give_ram(&mut self, gpu: &kuno_image::engine::gpu::Gpu, bytes: u64) -> Result<u64> {
        let (plan, freed) = self.plan_ram(bytes);
        for (b, (drops, chunks, fit)) in self.banks.iter_mut().zip(plan) {
            if chunks > 0 || fit {
                b.shed(gpu, &drops, chunks, fit)?;
            }
        }
        Ok(freed)
    }

    /// Per bank the experts to drop, the chunks that frees and whether its last chunk is
    /// made anew to fit; and the bytes freed.
    fn plan_ram(&self, bytes: u64) -> (Vec<(Vec<usize>, usize, bool)>, u64) {
        let nb = self.banks.len();
        let mut plan: Vec<(Vec<usize>, usize, bool)> = vec![(Vec::new(), 0, false); nb];
        // (Every bank's experts count toward the most used kept, whether it can shed or not.)
        let mut held: Vec<(usize, usize)> = (0..nb)
            .flat_map(|i| {
                let b = &self.banks[i];
                (0..b.hslot.len()).filter(move |&e| b.hslot[e] != u32::MAX).map(move |e| (i, e))
            })
            .collect();
        // Most used first (ties: the lower expert number, as the profiles order them).
        let uses = |&(i, e): &(usize, usize)| self.banks[i].uses.get(e).copied().unwrap_or(0.0);
        held.sort_by(|a, b| uses(b).total_cmp(&uses(a)));
        let mut kept = 0u64;
        let skip = held
            .iter()
            .take_while(|&&(i, _)| {
                let more = kept < self.loaded_bytes / 2;
                kept += self.banks[i].record_bytes() as u64;
                more
            })
            .count();
        // Per bank: its free slots, its chunks still kept, and the experts picked since the
        // last chunk it gave.
        let mut free: Vec<usize> = self.banks.iter().map(|b| b.free_hslots.len()).collect();
        let mut chunks: Vec<usize> = self.banks.iter().map(|b| b.arena.len()).collect();
        let mut pending: Vec<Vec<usize>> = vec![Vec::new(); nb];
        let mut freed = 0u64;
        for &(i, e) in held[skip..].iter().rev() {
            if freed >= bytes {
                break;
            }
            let b = &self.banks[i];
            if !b.sheddable() || b.file.is_none() {
                continue;
            }
            let rec = b.record_bytes() as u64;
            if chunks[i] == 1 {
                // The last chunk: made to fit, its free slots and each expert dropped given.
                if !plan[i].2 {
                    plan[i].2 = true;
                    freed += (free[i] + pending[i].len()) as u64 * rec;
                    plan[i].0.append(&mut pending[i]);
                    free[i] = 0;
                }
                plan[i].0.push(e);
                freed += rec;
                continue;
            }
            pending[i].push(e);
            // The last chunk can go once the empty slots could take every record it holds.
            let last = b.chunk_records(chunks[i] - 1);
            if free[i] + pending[i].len() >= last {
                free[i] = free[i] + pending[i].len() - last;
                chunks[i] -= 1;
                plan[i].0.append(&mut pending[i]);
                plan[i].1 += 1;
                freed += last as u64 * rec;
            }
        }
        (plan, freed)
    }
}
