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
    /// The sequence's state (every cache its positions filled, recurrent states), copied to
    /// host memory: with `sequence()`, what `import_state` takes back. Between requests.
    fn export_state(&self) -> Result<State> {
        Err("state_unsupported")
    }
    /// Back to a state `export_state` gave for `history` (the tokens it had run): saved
    /// points are not kept. Between requests.
    fn import_state(&mut self, state: &State, history: &[u32]) -> Result<()> {
        let _ = (state, history);
        Err("state_unsupported")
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
    /// Back to an empty sequence with nothing of the chats it ran left in its memory: every
    /// cache, recurrent state, saved point and token history zeroed. Before the system
    /// sleeps (device memory is copied to host memory then, and so into any hibernation
    /// image). Between requests.
    fn scrub(&mut self) -> Result<()>;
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

/// A sequence's saved state (`Model::export_state`): host memory the device copies from
/// and to directly (it holds what was written: content, never written to disk as is).
pub struct State {
    mem: kuno_image::engine::gpu::Mapped,
    len: u64,
}

impl Drop for State {
    fn drop(&mut self) {
        // (Released memory is cleared by the kernel before reuse; this clears it now.)
        let b = self.bytes_mut();
        b.fill(0);
        std::hint::black_box(&b);
    }
}

impl State {
    pub fn new(mem: kuno_image::engine::gpu::Mapped, len: u64) -> Self {
        Self { mem, len }
    }
    /// Room for a state of `len` bytes, to fill through `bytes_mut` (one read back from disk).
    pub fn empty(gpu: &kuno_image::engine::gpu::Gpu, len: u64) -> Result<Self> {
        Ok(Self { mem: gpu.mapped(len.max(4))?, len })
    }
    /// Its bytes.
    pub fn len(&self) -> u64 {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn buffer(&self) -> &kuno_image::engine::gpu::Buffer {
        self.mem.buffer()
    }
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: only the passes of `export_state` and `import_state` touch it, and they wait.
        unsafe { &self.mem.bytes()[..self.len as usize] }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above; `&mut self` makes the slice the only one.
        unsafe { &mut self.mem.bytes_mut()[..self.len as usize] }
    }
}

/// A parked model's host part: its experts' banks (and a draft block's, if any), their recent
/// use kept, and the device memory its experts took as loaded.
pub struct Parked {
    pub arch: String,
    pub banks: Vec<crate::experts::Bank>,
    pub draft: Option<crate::experts::Bank>,
    pub loaded_bytes: u64,
    /// Host memory its host_only banks (no host record of the device's own experts) held
    /// as it parked: what they hold again once back (the device's own leave theirs).
    pub host_bytes: u64,
    /// Its engine computes experts left in the model file from the file (and reads them
    /// back as host memory allows); else it reads them all back before it runs.
    pub computes_from_file: bool,
}

impl Parked {
    /// Host bytes the banks can still give up (`give_ram` of everything).
    pub fn ram_giveable(&self) -> u64 {
        self.plan_ram(u64::MAX).1
    }

    /// Host bytes it reads back before it runs again (every expert it gave up: an engine
    /// that could compute them from the file runs far slower so, measured 2026-12-06).
    pub fn ram_needed(&self) -> u64 {
        // Banks whose device experts have no host records (host_only) take the device's share
        // as loaded from the file straight to the device: the host holds the rest, in the room
        // its arenas have now and new chunks. Others hold every record on the host.
        let (only, other): (Vec<_>, Vec<_>) = self.banks.iter().partition(|b| b.host_only);
        let rest: u64 = other.iter().map(|b| (b.disk.iter().filter(|&&d| d).count().saturating_sub(b.free_hslots.len()) * b.record_bytes()) as u64).sum();
        rest + self.host_bytes.saturating_sub(host_held(&only))
    }

    /// Gives up at least `bytes` of host memory if it can: whole arena chunks (about a GiB
    /// each), those whose experts were used least first (per byte), every expert in them
    /// left in the model file only. Nothing is copied: a chunk given becomes one of a single
    /// record, the experts kept stay where they are. The most used stay in host memory,
    /// for the device to take back from there. The bytes given up.
    /// Host memory the arenas of these banks that are host_only take.
    pub fn host_held_by(banks: &[crate::experts::Bank]) -> u64 {
        host_held(&banks.iter().filter(|b| b.host_only).collect::<Vec<_>>())
    }

    pub fn give_ram(&mut self, gpu: &kuno_image::engine::gpu::Gpu, bytes: u64) -> Result<u64> {
        let (plan, _) = self.plan_ram(bytes);
        let mut freed = 0u64;
        for (b, chunks) in self.banks.iter_mut().zip(plan) {
            if !chunks.is_empty() {
                freed += b.give_chunks(gpu, &chunks)?;
            }
        }
        Ok(freed)
    }

    /// Per bank the chunks to give; and the bytes that frees.
    fn plan_ram(&self, bytes: u64) -> (Vec<Vec<usize>>, u64) {
        let nb = self.banks.len();
        // Every chunk that can go: (bank, chunk, its experts' use per byte, bytes it frees).
        let mut all: Vec<(usize, usize, f32, u64)> = Vec::new();
        for (i, b) in self.banks.iter().enumerate() {
            if !b.sheddable() || b.file.is_none() {
                continue;
            }
            let rec = b.record_bytes() as u64;
            for c in 0..b.arena.len() {
                let n = b.chunk_records(c);
                if n <= 1 {
                    continue;
                }
                let slots = c * b.per_chunk..c * b.per_chunk + n;
                let heat: f32 = (0..b.hslot.len()).filter(|&e| b.hslot[e] != u32::MAX && slots.contains(&(b.hslot[e] as usize))).map(|e| b.uses.get(e).copied().unwrap_or(0.0)).sum();
                let gives = (n as u64 - 1) * rec;
                all.push((i, c, heat / gives.max(1) as f32, gives));
            }
        }
        all.sort_by(|a, b| a.2.total_cmp(&b.2));
        let mut plan: Vec<Vec<usize>> = vec![Vec::new(); nb];
        let mut freed = 0u64;
        for (i, c, _, gives) in all {
            if freed >= bytes {
                break;
            }
            plan[i].push(c);
            freed += gives;
        }
        (plan, freed)
    }
}

/// Host memory `banks`' arenas take (slots free or not).
fn host_held(banks: &[&crate::experts::Bank]) -> u64 {
    banks.iter().map(|b| ((0..b.arena.len()).map(|c| b.chunk_records(c)).sum::<usize>() * b.record_bytes()) as u64).sum()
}
