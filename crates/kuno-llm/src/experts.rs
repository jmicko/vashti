//! Where a MoE block's routed experts live: a bank of slots on the device (`qmoe.comp`, any
//! GGUF formats) and the rest in host memory for the CPU.
use kuno_image::engine::gpu::{Buffer, Gpu, Mapped, bytes_of};
use kuno_text::TensorType;

use crate::quant::{self, upload};
use crate::{Gguf, Result};


/// Rows of a GGUF weight in place (host memory).
pub struct Rows<'a> {
    pub dtype: TensorType,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub bytes: &'a [u8],
}

impl Rows<'_> {
    /// `out[r] = row r . x` in f64 (a reference).
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let mut row = vec![0f32; self.cols];
        (0..self.rows)
            .map(|r| {
                self.dtype.decode(&self.bytes[r * self.row_bytes..][..self.row_bytes], &mut row).expect("decode");
                row.iter().zip(x).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32
            })
            .collect()
    }
}

/// One expert's weights in host memory (GGUF layout): gate and up [ff][d], down [d][ff].
pub struct HostExpert<'a> {
    pub gate: Rows<'a>,
    pub up: Rows<'a>,
    pub down: Rows<'a>,
}

/// Expert records per host-visible arena chunk (about 1 GiB each).
const CHUNK_BYTES: usize = 1 << 30;

/// The tensor names of a block's stacked experts.
pub struct Names {
    pub gate: String,
    pub up: String,
    pub down: String,
}

pub struct Bank {
    pub gkind: TensorType,
    pub dkind: TensorType,
    pub ff: usize,
    pub d: usize,
    pub rec_words: usize,
    pub up_off: usize,
    pub down_off: usize,
    pub capacity: usize,
    pub w: Option<Buffer>,
    /// Slot per expert (u32::MAX: on the host), on the device and here.
    pub slots: Buffer,
    pub slot: Vec<u32>,
    /// Every expert's record (the device's layout) in host-visible memory: the CPU computes
    /// from it in place, trades copy from it, prompts read it across the bus. `per_chunk`
    /// records per chunk; none for banks wholly on the device.
    pub arena: Vec<Mapped>,
    pub per_chunk: usize,
    pub gate_row_bytes: usize,
    pub down_row_bytes: usize,
    /// Per slot the expert in it, here and on the device (for qmec); every expert id in
    /// order (the arena chunks' order lists).
    pub resident: Vec<usize>,
    pub resident_buf: Buffer,
    pub ids: Buffer,
    /// Slots from `capacity` on (`extra` of them) are in the shared extras buffer `xbuf`
    /// from word `xoff`: the device's while no long batch runs (one overwrites them, and they
    /// are copied back after).
    pub extra: usize,
    pub xoff: usize,
    /// The SwiGLU's clamp (GLM's: silu(min(g, c)) * clamp(u, -c, c)); 0 for none.
    pub clamp: f32,
    /// Experts each token chooses (a batch's assignments are token * used + k).
    pub used: usize,
    /// Per expert its host slot (its record's place in the arena), or u32::MAX; with
    /// `host_only` the device's own residents have none.
    pub hslot: Vec<u32>,
    pub host_only: bool,
    /// With `load_host`: every record in plain host memory (no arena).
    pub plain: Vec<u8>,
    pub xbuf: Option<std::sync::Arc<Buffer>>,
    /// Recent use per expert (a count decaying by half every HALF_LIFE tokens; in memory
    /// only: nothing about requests is kept).
    pub uses: Vec<f32>,
    /// Experts held only in the model file (`demote` dropped them from host memory for
    /// experts leaving the device): the host computes them from the file's mapping.
    pub disk: Vec<bool>,
    /// Host slots no expert holds (`promote` emptied them; `restored` fills them).
    pub free_hslots: Vec<u32>,
    pub file: Option<FileRecords>,
}

/// A bank's stacked expert tensors in the model file's mapping (read-only; the kernel reads
/// their pages from disk as they are touched).
#[derive(Clone, Copy)]
pub struct FileRecords {
    gate: *const u8,
    up: *const u8,
    down: *const u8,
    gate_bytes: usize,
    down_bytes: usize,
    experts: usize,
}

// SAFETY: read-only views of an immutable file mapping that outlives the banks (`map_file`).
unsafe impl Send for FileRecords {}
unsafe impl Sync for FileRecords {}

impl FileRecords {
    /// Expert `e`'s gate, up and down rows in the mapping.
    fn parts(&self, e: usize) -> Option<(&[u8], &[u8], &[u8])> {
        if e >= self.experts {
            return None;
        }
        // SAFETY: each tensor holds `experts` records of these sizes (checked in `map_file`);
        // the mapping outlives the bank.
        unsafe {
            Some((
                std::slice::from_raw_parts(self.gate.add(e * self.gate_bytes), self.gate_bytes),
                std::slice::from_raw_parts(self.up.add(e * self.gate_bytes), self.gate_bytes),
                std::slice::from_raw_parts(self.down.add(e * self.down_bytes), self.down_bytes),
            ))
        }
    }

    /// Expert `e`'s record (the device's layout: parts from words 0, `up_off`, `down_off`)
    /// into `out`.
    pub fn write(&self, e: usize, out: &mut [u8], up_off: usize, down_off: usize) -> Result<()> {
        let (g, u, d) = self.parts(e).ok_or("model_read_failed")?;
        out.get_mut(..g.len()).ok_or("model_read_failed")?.copy_from_slice(g);
        out.get_mut(up_off * 4..up_off * 4 + u.len()).ok_or("model_read_failed")?.copy_from_slice(u);
        out.get_mut(down_off * 4..down_off * 4 + d.len()).ok_or("model_read_failed")?.copy_from_slice(d);
        Ok(())
    }
}

/// silu(g) * u, clamped at c when c > 0 (GLM's SwiGLU).
pub fn swiglu(g: f32, u: f32, c: f32) -> f32 {
    let (g, u) = if c > 1e-6 { (g.min(c), u.clamp(-c, c)) } else { (g, u) };
    g / (1.0 + (-g).exp()) * u
}

/// Device memory free, in bytes allocations can take: the driver's budget figure corrected by
/// how much a probe allocation moves it (Mesa's Xe figures drop by ~0.9 of each allocation, so
/// they understate the room by ~10%).
pub fn device_free(gpu: &Gpu) -> u64 {
    let f0 = gpu.free_memory().unwrap_or(0);
    const PROBE: u64 = 256 << 20;
    let ratio = gpu
        .buffer(PROBE)
        .ok()
        .and_then(|b| {
            let f1 = gpu.free_memory()?;
            drop(b);
            Some(f0.saturating_sub(f1) as f64 / PROBE as f64)
        })
        .filter(|r| (0.5..=1.0).contains(r))
        .unwrap_or(1.0);
    (f0 as f64 / ratio) as u64
}

/// Tokens for a use's weight to halve.
pub const HALF_LIFE: f32 = 64.0;

/// A ranking of (block, expert) pairs by routing frequency (Strata's `STRP` profile).
pub fn read_profile(bytes: &[u8], blocks: usize, experts: usize) -> Result<Vec<(usize, usize)>> {
    let word = |i: usize| bytes.get(4 + 4 * i..8 + 4 * i).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    if bytes.get(..4) != Some(b"STRP") || word(0) != Some(1) || word(1) != Some(blocks) || word(2) != Some(experts) {
        return Err("expert_profile_invalid");
    }
    let n = word(4).ok_or("expert_profile_invalid")?;
    let pairs = bytes.get(24..24 + 4 * n).ok_or("expert_profile_invalid")?;
    pairs
        .chunks_exact(4)
        .map(|p| {
            let (l, e) = (u16::from_le_bytes([p[0], p[1]]) as usize, u16::from_le_bytes([p[2], p[3]]) as usize);
            if l < blocks && e < experts { Ok((l, e)) } else { Err("expert_profile_invalid") }
        })
        .collect()
}

/// Bytes of one expert's record on the device.
/// The host memory a block's bank takes: every expert (`host_only`: all but the `on_device`
/// first ones in the device's slots). Checked for all blocks before a model loads.
pub fn host_bytes(g: &Gguf, n: &Names, on_device: usize, host_only: bool) -> Result<u64> {
    let gi = g.file.tensors().get(&n.gate).ok_or("model_tensor_missing")?;
    let experts = gi.dimensions()[2] as usize;
    let hosts = if host_only { experts - on_device.min(experts) } else { experts };
    Ok((hosts * record_bytes(g, n)?) as u64)
}

pub fn record_bytes(g: &Gguf, n: &Names) -> Result<usize> {
    let t = g.file.tensors();
    let gi = t.get(&n.gate).ok_or("model_tensor_missing")?;
    let di = t.get(&n.down).ok_or("model_tensor_missing")?;
    let experts = gi.dimensions()[2] as usize;
    let rows = |i: &kuno_text::TensorInfo| {
        (i.row_count() as usize / experts * quant::row_bytes(i.dtype(), i.row_len() as usize)).next_multiple_of(16)
    };
    Ok(2 * rows(gi) + rows(di))
}

impl Bank {
    /// Block experts `n`, the first `capacity` on the device.
    pub fn load(gpu: &Gpu, g: &Gguf, n: &Names, capacity: usize) -> Result<Self> {
        let experts = g.file.tensors().get(&n.gate).ok_or("model_tensor_missing")?.dimensions()[2] as usize;
        Self::load_with(gpu, g, n, &(0..capacity.min(experts)).collect::<Vec<_>>())
    }

    /// Block experts `n`, those listed in `resident` (distinct ids) on the device.
    pub fn load_with(gpu: &Gpu, g: &Gguf, n: &Names, resident: &[usize]) -> Result<Self> {
        Self::load_split(gpu, g, n, resident, &[], None, false)
    }

    /// `load_with`, and `extra` experts in slots from `resident.len()` on, held in the shared
    /// extras buffer from word `x.1` (records back to back).
    ///
    /// `host_only`: host memory holds only the experts not in the device's own slots (the
    /// host's and the extras), in host slots; a trade into a device slot then swaps the two
    /// records (models larger than host memory holds twice).
    #[allow(clippy::too_many_arguments)]
    pub fn load_split(gpu: &Gpu, g: &Gguf, n: &Names, resident: &[usize], extra: &[usize], x: Option<(&std::sync::Arc<Buffer>, usize)>, host_only: bool) -> Result<Self> {
        Self::load_full(gpu, g, n, resident, extra, x, host_only, false, false)
    }

    /// A bank only the host computes from (a draft block's): its records in plain host
    /// memory (not device-visible: the driver caps that).
    pub fn load_host(gpu: &Gpu, g: &Gguf, n: &Names) -> Result<Self> {
        Self::load_full(gpu, g, n, &[], &[], None, true, true, false)
    }

    /// A bank loaded parked (a model loaded while its device is busy): every expert in host
    /// memory but `on_device`, those the device takes when it runs (left in the file till then).
    pub fn load_parked(gpu: &Gpu, g: &Gguf, n: &Names, on_device: &[usize]) -> Result<Self> {
        let mut b = Self::load_full(gpu, g, n, on_device, &[], None, true, false, true)?;
        for &e in on_device {
            b.disk[e] = true;
        }
        Ok(b)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_full(gpu: &Gpu, g: &Gguf, n: &Names, resident: &[usize], extra: &[usize], x: Option<(&std::sync::Arc<Buffer>, usize)>, host_only: bool, plain: bool, parked: bool) -> Result<Self> {
        // Records are read from the file straight into place (no copy of whole tensors).
        let view = |name: &str| g.file.tensor(name).ok_or("model_tensor_missing");
        let (gv, uv, dv) = (view(&n.gate)?, view(&n.up)?, view(&n.down)?);
        let (gi, ui, di) = (gv.info(), uv.info(), dv.info());
        let experts = gi.dimensions()[2] as usize;
        let (d, ff) = (gi.row_len() as usize, di.row_len() as usize);
        if gi.row_count() as usize != ff * experts || ui.dtype() != gi.dtype() || ui.row_count() != gi.row_count() || di.row_count() as usize != d * experts {
            return Err("model_file_invalid");
        }
        let (gate_row_bytes, down_row_bytes) = (gi.row_bytes() as usize, di.row_bytes() as usize);
        let (gkind, dkind) = (gi.dtype(), di.dtype());
        // (`parked`: the device's own are left out of the host and not placed either.)
        let skipped = resident.len().min(experts);
        let capacity = if parked { 0 } else { skipped };
        let gate_bytes = ff * gate_row_bytes;
        let down_bytes = d * down_row_bytes;
        // Every expert stays in host memory (the device's are copies: trades then only copy
        // up), or with `host_only` every one not in the device's slots.
        let hosts: Vec<usize> = if host_only {
            let base: std::collections::HashSet<usize> = resident[..skipped].iter().copied().collect();
            (0..experts).filter(|e| !base.contains(e)).collect()
        } else {
            (0..experts).collect()
        };
        let mut hslot = vec![u32::MAX; experts];
        for (k, &e) in hosts.iter().enumerate() {
            hslot[e] = k as u32;
        }
        let host_need = (hosts.len() * (2 * gate_bytes + down_bytes)) as u64;
        kuno_image::host_memory::take(host_need)?;
        // A record: gate rows, up rows, down rows (raw), each part starting on 16 bytes.
        let gseg = gate_bytes.next_multiple_of(16);
        let dseg = down_bytes.next_multiple_of(16);
        let up_off = gseg / 4;
        let down_off = 2 * gseg / 4;
        let rec_words = (2 * gseg + dseg) / 4;
        let rec = rec_words * 4;
        // Positional reads in parallel; past the page cache (O_DIRECT) when the model is
        // larger than free memory (it would only evict itself).
        let reader = g.file.positional_reader().map_err(|_| "model_read_failed")?;
        let rec_of = |e: usize, out: &mut [u8]| -> Result<()> {
            let fail = |_| "model_read_failed";
            reader.read_range_direct(gv, (e * gate_bytes) as u64, &mut out[..gate_bytes]).map_err(fail)?;
            reader.read_range_direct(uv, (e * gate_bytes) as u64, &mut out[gseg..gseg + gate_bytes]).map_err(fail)?;
            reader.read_range_direct(dv, (e * down_bytes) as u64, &mut out[2 * gseg..2 * gseg + down_bytes]).map_err(fail)
        };
        let per_chunk = (CHUNK_BYTES / rec).max(1);
        let mut arena = Vec::new();
        let mut plain_bytes = Vec::new();
        if plain {
            use rayon::prelude::*;
            plain_bytes = vec![0u8; hosts.len() * rec];
            plain_bytes.par_chunks_mut(rec).enumerate().try_for_each(|(i, out)| rec_of(hosts[i], out))?;
        }
        for c in 0..if plain { 0 } else { hosts.len().div_ceil(per_chunk) } {
            let n = per_chunk.min(hosts.len() - c * per_chunk);
            // Again as it goes (other programs grow too; the host may start thrashing).
            if c > 0 {
                kuno_image::host_memory::take(((hosts.len() - c * per_chunk) * rec) as u64)?;
            }
            let m = gpu.mapped((n * rec) as u64)?;
            // SAFETY: just made; no pass uses it yet.
            let bytes = unsafe { m.bytes_mut() };
            // In parallel: the records' reads fault the mapped file in, page by page.
            use rayon::prelude::*;
            bytes[..n * rec].par_chunks_mut(rec).enumerate().try_for_each(|(i, out)| rec_of(hosts[c * per_chunk + i], out))?;
            arena.push(m);
        }
        let mut slot = vec![u32::MAX; experts];
        let extra = if x.is_some() { extra } else { &[] };
        for (i, &e) in extra.iter().enumerate() {
            slot[e] = (capacity + i) as u32;
            if let Some((xb, xoff)) = x {
                let h = hslot[e] as usize;
                gpu.copy(arena[h / per_chunk].buffer(), ((h % per_chunk) * rec) as u64, rec as u64, xb, (xoff * 4 + i * rec) as u64)?;
            }
        }
        let all: Vec<usize> = resident[..capacity].iter().chain(extra).copied().collect();
        let w = if capacity > 0 {
            let mut bytes = vec![0u8; capacity * rec];
            {
                use rayon::prelude::*;
                // From the arena (already read), else (host_only) from the file.
                let (arena, hslot) = (&arena, &hslot);
                bytes.par_chunks_mut(rec).zip(&resident[..capacity]).try_for_each(|(out, &e)| -> Result<()> {
                    let h = hslot[e];
                    if h == u32::MAX {
                        return rec_of(e, out);
                    }
                    let h = h as usize;
                    // SAFETY: the arenas are filled and not yet used by any pass.
                    let a = unsafe { arena[h / per_chunk].bytes() };
                    out.copy_from_slice(&a[(h % per_chunk) * rec..][..rec]);
                    Ok(())
                })?;
            }
            for (i, &e) in resident.iter().take(capacity).enumerate() {
                slot[e] = i as u32;
            }
            Some(upload(gpu, &bytes)?)
        } else {
            None
        };
        Ok(Self {
            gkind,
            dkind,
            ff,
            d,
            rec_words,
            up_off,
            down_off,
            capacity,
            w,
            slots: upload(gpu, bytes_of(&slot))?,
            resident_buf: upload(gpu, bytes_of(&all.iter().map(|&e| e as u32).collect::<Vec<u32>>().into_iter().chain([u32::MAX]).collect::<Vec<u32>>()))?,
            ids: upload(gpu, bytes_of(&(0..experts as u32).collect::<Vec<u32>>()))?,
            resident: all,
            extra: extra.len(),
            clamp: 0.0,
            used: 10,
            hslot,
            host_only,
            plain: plain_bytes,
            xoff: x.map_or(0, |x| x.1),
            xbuf: x.map(|x| x.0.clone()),
            uses: vec![0.0; experts],
            disk: vec![false; experts],
            free_hslots: Vec::new(),
            file: None,
            slot,
            arena,
            per_chunk,
            gate_row_bytes,
            down_row_bytes,
        })
    }

    /// Places the bank's experts on the device anew: `base` in its own slots, `extra` in the
    /// shared extras buffer `x` (from word `x.1`), the rest on the host only. Every record is
    /// copied from the host arena (no file reads), so only banks holding every expert on the
    /// host can be resized. The old device copies go first (their memory is free before the
    /// new ones are made). Between requests only (no pass or trade may be using the bank).
    pub fn reslot(&mut self, gpu: &Gpu, base: &[usize], extra: &[usize], x: Option<(&std::sync::Arc<Buffer>, usize)>) -> Result<()> {
        if self.host_only || self.arena.is_empty() || !self.plain.is_empty() {
            return Err("experts_not_resizable");
        }
        self.w = None;
        self.xbuf = None;
        let rec = self.rec_words * 4;
        let experts = self.slot.len();
        let capacity = base.len();
        let extra = if x.is_some() { extra } else { &[] };
        let mut slot = vec![u32::MAX; experts];
        // Each record straight from its host copy (the arena is device-visible): one
        // submission per buffer, at the bus's speed.
        // Per arena chunk the records (its offset, the destination's, bytes).
        let lists = |experts: &[usize], at: &dyn Fn(usize) -> u64| -> Result<Vec<Vec<(u64, u64, u64)>>> {
            let mut lists = vec![Vec::new(); self.arena.len()];
            for (i, &e) in experts.iter().enumerate() {
                let (chunk, w) = self.host_at(e).ok_or("experts_not_resizable")?;
                lists[chunk].push((w as u64 * 4, at(i), rec as u64));
            }
            Ok(lists)
        };
        let copy = |to: &Buffer, lists: &[Vec<(u64, u64, u64)>]| {
            let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = self.arena.iter().zip(lists).filter(|(_, r)| !r.is_empty()).map(|(a, r)| (a.buffer(), to, r.as_slice())).collect();
            gpu.copy_regions(&copies)
        };
        if let Some((xb, xoff)) = x {
            for (i, &e) in extra.iter().enumerate() {
                slot[e] = (capacity + i) as u32;
            }
            copy(xb, &lists(extra, &|i| (xoff * 4 + i * rec) as u64)?)?;
        }
        let w = if capacity > 0 {
            let w = gpu.buffer((capacity * rec) as u64)?;
            for (i, &e) in base.iter().enumerate() {
                slot[e] = i as u32;
            }
            copy(&w, &lists(base, &|i| (i * rec) as u64)?)?;
            Some(w)
        } else {
            None
        };
        let all: Vec<usize> = base.iter().chain(extra).copied().collect();
        self.capacity = capacity;
        self.w = w;
        self.slots = upload(gpu, bytes_of(&slot))?;
        self.slot = slot;
        self.resident_buf = upload(gpu, bytes_of(&all.iter().map(|&e| e as u32).chain([u32::MAX]).collect::<Vec<u32>>()))?;
        self.resident = all;
        self.extra = extra.len();
        self.xoff = x.map_or(0, |x| x.1);
        self.xbuf = x.map(|x| x.0.clone());
        Ok(())
    }

    /// The device memory the bank's own slots take (its extras are in the shared buffer).
    pub fn device_bytes(&self) -> u64 {
        (self.capacity * self.rec_words * 4) as u64
    }

    /// Points the bank at its tensors in the model file's mapping (`GgufFile::
    /// enable_mapped_weights` first), so experts can be dropped from host memory. The bank
    /// must not outlive `g`.
    pub fn map_file(&mut self, g: &Gguf, n: &Names) -> Result<()> {
        let view = |name: &str| g.file.tensor(name).ok_or("model_tensor_missing");
        let (gv, uv, dv) = (view(&n.gate)?, view(&n.up)?, view(&n.down)?);
        let experts = self.slot.len();
        let gate_bytes = self.ff * self.gate_row_bytes;
        let down_bytes = self.d * self.down_row_bytes;
        let reader = g.file.positional_reader().map_err(|_| "model_read_failed")?;
        let map = |v, len: usize| -> Result<*const u8> {
            Ok(reader.mapped_range(v, 0, len).map_err(|_| "model_read_failed")?.ok_or("model_read_failed")?.as_ptr())
        };
        self.file = Some(FileRecords {
            gate: map(gv, experts * gate_bytes)?,
            up: map(uv, experts * gate_bytes)?,
            down: map(dv, experts * down_bytes)?,
            gate_bytes,
            down_bytes,
            experts,
        });
        Ok(())
    }

    /// host_only banks: the device's own residents `victims` move to host memory, into the
    /// host slots of `drops` (host experts, not extras), which are left in the file only
    /// (`map_file` first). Between requests only (no pass or trade may be using the bank).
    pub fn demote(&mut self, gpu: &Gpu, victims: &[usize], drops: &[usize]) -> Result<()> {
        if victims.is_empty() {
            return Ok(());
        }
        let w = self.w.as_ref().ok_or("experts_not_resizable")?;
        if !self.host_only || self.file.is_none() || victims.len() != drops.len() {
            return Err("experts_not_resizable");
        }
        // (The kernels take a bank without slots for one wholly on the host, extras too.)
        if victims.len() >= self.capacity && self.extra > 0 {
            return Err("experts_not_resizable");
        }
        let rec = (self.rec_words * 4) as u64;
        let mut lists = vec![Vec::new(); self.arena.len()];
        for (&v, &d) in victims.iter().zip(drops) {
            let s = self.slot[v] as usize;
            if s >= self.capacity || self.slot[d] != u32::MAX || self.disk[d] {
                return Err("experts_not_resizable");
            }
            let (chunk, at) = self.host_at(d).ok_or("experts_not_resizable")?;
            lists[chunk].push((s as u64 * rec, at as u64 * 4, rec));
        }
        let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = self.arena.iter().zip(&lists).filter(|(_, r)| !r.is_empty()).map(|(a, r)| (w, a.buffer(), r.as_slice())).collect();
        gpu.copy_regions(&copies)?;
        for (&v, &d) in victims.iter().zip(drops) {
            self.hslot[v] = self.hslot[d];
            self.hslot[d] = u32::MAX;
            self.disk[d] = true;
        }
        let base: Vec<usize> = self.resident[..self.capacity].iter().copied().filter(|e| !victims.contains(e)).collect();
        self.rebuild(gpu, &base)
    }

    /// host_only banks: host experts `promote` join the device's own residents; their host
    /// slots are left empty (`free_hslots`). Between requests only.
    pub fn promote(&mut self, gpu: &Gpu, promote: &[usize]) -> Result<()> {
        if promote.is_empty() {
            return Ok(());
        }
        if !self.host_only || promote.iter().any(|&e| self.slot[e] != u32::MAX || self.host_at(e).is_none()) {
            return Err("experts_not_resizable");
        }
        let base: Vec<usize> = self.resident[..self.capacity].iter().chain(promote).copied().collect();
        self.rebuild(gpu, &base)?;
        for &e in promote {
            self.free_hslots.push(self.hslot[e]);
            self.hslot[e] = u32::MAX;
        }
        Ok(())
    }

    /// `n` more host slots, empty (`free_hslots`), in new arena chunks: for experts dropped to
    /// the file whose host slots the device did not take back. Between requests only.
    pub fn add_host_slots(&mut self, gpu: &Gpu, n: usize) -> Result<()> {
        if self.arena.is_empty() || self.per_chunk == 0 || !self.plain.is_empty() {
            return Err("experts_not_resizable");
        }
        let rec = self.rec_words * 4;
        kuno_image::host_memory::take((n * rec) as u64)?;
        let mut left = n;
        while left > 0 {
            let k = left.min(self.per_chunk);
            // (Slot numbers: chunk index * per_chunk on, whatever the last chunk holds.)
            let first = self.arena.len() * self.per_chunk;
            self.arena.push(gpu.mapped((k * rec) as u64)?);
            self.free_hslots.extend((first..first + k).map(|h| h as u32));
            left -= k;
        }
        Ok(())
    }

    /// A parked bank gives up arena chunks `chunks` (any of them): every expert in them is
    /// left in the file only, and each chunk becomes one of a single record (its slot free),
    /// so slot numbers stay as they are. Nothing is copied. The bytes freed.
    pub fn give_chunks(&mut self, gpu: &Gpu, chunks: &[usize]) -> Result<u64> {
        if !self.sheddable() || self.file.is_none() || chunks.iter().any(|&c| c >= self.arena.len()) {
            return Err("experts_not_resizable");
        }
        let rec = self.rec_words * 4;
        let mut freed = 0u64;
        for &c in chunks {
            let n = self.chunk_records(c);
            if n <= 1 {
                continue;
            }
            let slots = c * self.per_chunk..c * self.per_chunk + n;
            for e in 0..self.hslot.len() {
                if self.hslot[e] != u32::MAX && slots.contains(&(self.hslot[e] as usize)) {
                    self.hslot[e] = u32::MAX;
                    self.disk[e] = true;
                }
            }
            self.free_hslots.retain(|&h| !slots.contains(&(h as usize)));
            self.arena[c] = gpu.mapped(rec as u64)?;
            self.free_hslots.push(slots.start as u32);
            freed += ((n - 1) * rec) as u64;
        }
        Ok(freed)
    }

    /// Records arena chunk `c` holds.
    pub fn chunk_records(&self, c: usize) -> usize {
        // SAFETY: only the length is read.
        self.arena.get(c).map_or(0, |m| unsafe { m.bytes() }.len() / (self.rec_words * 4).max(1))
    }

    /// Whether `shed` may take arena chunks: parked (no device copies), records in arena
    /// chunks.
    pub fn sheddable(&self) -> bool {
        self.per_chunk > 0 && self.plain.is_empty() && !self.arena.is_empty() && self.capacity == 0 && self.extra == 0
    }

    /// A parked bank gives up its last `chunks` arena chunks: `drops` (host experts) go to
    /// the file only, and the records left in those chunks move into free slots of the
    /// chunks kept. `drops` must leave enough free slots (the caller counts them). `fit`:
    /// then the one chunk kept is made anew at the size of the records it holds (at least
    /// one: a bank keeps an arena).
    pub fn shed(&mut self, gpu: &Gpu, drops: &[usize], chunks: usize, fit: bool) -> Result<()> {
        if !self.sheddable() || chunks >= self.arena.len() || self.file.is_none() || (fit && self.arena.len() - chunks != 1) {
            return Err("experts_not_resizable");
        }
        if drops.iter().any(|&e| self.hslot.get(e).is_none_or(|&h| h == u32::MAX)) {
            return Err("experts_not_resizable");
        }
        let keep = self.arena.len() - chunks;
        let cut = (keep * self.per_chunk) as u32;
        let mut empty: Vec<u32> = self.free_hslots.iter().copied().filter(|&h| h < cut).collect();
        empty.extend(drops.iter().map(|&e| self.hslot[e]).filter(|&h| h < cut));
        let movers: Vec<usize> = (0..self.hslot.len()).filter(|&e| self.hslot[e] != u32::MAX && self.hslot[e] >= cut && !drops.contains(&e)).collect();
        if movers.len() > empty.len() {
            return Err("experts_not_resizable");
        }
        for &e in drops {
            self.hslot[e] = u32::MAX;
            self.disk[e] = true;
        }
        let rec = self.rec_words * 4;
        for e in movers {
            let to = empty.pop().expect("counted above");
            let (sc, sa) = self.host_slot_at(self.hslot[e] as usize);
            let (dc, da) = self.host_slot_at(to as usize);
            // SAFETY: parked: nothing else reads or writes the arena; the two records are in
            // different chunks (the source's is shed, the target's kept).
            unsafe {
                let src = self.arena[sc].bytes()[sa * 4..][..rec].as_ptr();
                let dst = self.arena[dc].bytes_mut()[da * 4..][..rec].as_mut_ptr();
                std::ptr::copy_nonoverlapping(src, dst, rec);
            }
            self.hslot[e] = to;
        }
        self.free_hslots = empty;
        self.arena.truncate(keep);
        if fit {
            let live: Vec<usize> = (0..self.hslot.len()).filter(|&e| self.hslot[e] != u32::MAX).collect();
            let chunk = gpu.mapped((live.len().max(1) * rec) as u64)?;
            for (k, &e) in live.iter().enumerate() {
                let (sc, sa) = self.host_slot_at(self.hslot[e] as usize);
                // SAFETY: parked: nothing else reads or writes the arena; the new chunk is
                // not yet shared.
                unsafe {
                    let src = self.arena[sc].bytes()[sa * 4..][..rec].as_ptr();
                    let dst = chunk.bytes_mut()[k * rec..][..rec].as_mut_ptr();
                    std::ptr::copy_nonoverlapping(src, dst, rec);
                }
                self.hslot[e] = k as u32;
            }
            self.free_hslots = if live.is_empty() { vec![0] } else { Vec::new() };
            self.arena[0] = chunk;
        }
        Ok(())
    }

    /// Every expert dropped to the file back in host memory (new arena chunks for those the
    /// free slots do not cover), read from the file now. Parked banks, before they are
    /// placed again by banks that compute only from host records.
    pub fn restore_all(&mut self, gpu: &Gpu) -> Result<()> {
        let dropped: Vec<usize> = (0..self.disk.len()).filter(|&e| self.disk[e]).collect();
        self.restore(gpu, &dropped)
    }

    /// As `restore_all`, for `experts` (those in the file only; others are skipped).
    pub fn restore(&mut self, gpu: &Gpu, experts: &[usize]) -> Result<()> {
        let file = self.file.ok_or("experts_not_resizable")?;
        let (up, down) = (self.up_off, self.down_off);
        self.restore_using(gpu, experts, &|e, out| file.write(e, out, up, down))
    }

    /// `restore_all` by positional reads of the model file (`n`: the bank's tensors),
    /// large and in parallel (past the page cache when the model is larger than free
    /// memory), as a load reads: at the disk's speed, where faulting the mapping in page by
    /// page reads at about half of it.
    pub fn restore_direct(&mut self, gpu: &Gpu, g: &Gguf, n: &Names) -> Result<()> {
        let dropped: Vec<usize> = (0..self.disk.len()).filter(|&e| self.disk[e]).collect();
        if dropped.is_empty() {
            return Ok(());
        }
        let view = |name: &str| g.file.tensor(name).ok_or("model_tensor_missing");
        let (gv, uv, dv) = (view(&n.gate)?, view(&n.up)?, view(&n.down)?);
        let (gate_bytes, down_bytes) = (self.ff * self.gate_row_bytes, self.d * self.down_row_bytes);
        let (up, down) = (self.up_off * 4, self.down_off * 4);
        let reader = g.file.positional_reader().map_err(|_| "model_read_failed")?;
        self.restore_using(gpu, &dropped, &|e, out| {
            let fail = |_| "model_read_failed";
            reader.read_range_direct(gv, (e * gate_bytes) as u64, out.get_mut(..gate_bytes).ok_or("model_read_failed")?).map_err(fail)?;
            reader.read_range_direct(uv, (e * gate_bytes) as u64, out.get_mut(up..up + gate_bytes).ok_or("model_read_failed")?).map_err(fail)?;
            reader.read_range_direct(dv, (e * down_bytes) as u64, out.get_mut(down..down + down_bytes).ok_or("model_read_failed")?).map_err(fail)
        })
    }

    /// `restore_direct` for many banks (`names[i]`: bank `i`'s tensors) at once: one bank's
    /// new host memory is made (the kernel clears it, about a third of the time) while
    /// others read. The host's memory is checked once, for all of them, first.
    pub fn restore_banks(banks: &mut [Bank], gpu: &Gpu, g: &Gguf, names: &[Names]) -> Result<()> {
        let need: u64 = banks.iter().map(|b| (b.disk.iter().filter(|&&d| d).count().saturating_sub(b.free_hslots.len()) * b.record_bytes()) as u64).sum();
        if need > 0 {
            kuno_image::host_memory::take(need)?;
        }
        use rayon::prelude::*;
        banks.par_iter_mut().zip(names.par_iter()).try_for_each(|(b, n)| b.restore_direct(gpu, g, n))
    }

    /// Experts in the file only among `experts` into free host slots (new chunks for those
    /// the free slots do not cover), each record by `read`, in parallel.
    fn restore_using(&mut self, gpu: &Gpu, experts: &[usize], read: &(dyn Fn(usize, &mut [u8]) -> Result<()> + Sync)) -> Result<()> {
        let dropped: Vec<usize> = experts.iter().copied().filter(|&e| self.disk.get(e).copied().unwrap_or(false)).collect();
        if dropped.is_empty() {
            return Ok(());
        }
        let short = dropped.len().saturating_sub(self.free_hslots.len());
        if short > 0 {
            self.add_host_slots(gpu, short)?;
        }
        struct Dst(*mut u8);
        // SAFETY: each job writes its own free slot; nothing else touches them meanwhile.
        unsafe impl Send for Dst {}
        unsafe impl Sync for Dst {}
        let rec = self.rec_words * 4;
        let jobs: Vec<(usize, u32, Dst)> = dropped
            .iter()
            .zip(&self.free_hslots)
            .map(|(&e, &hs)| {
                let (c, at) = self.host_slot_at(hs as usize);
                // SAFETY: as above.
                (e, hs, Dst(unsafe { self.arena[c].bytes_mut()[at * 4..][..rec].as_mut_ptr() }))
            })
            .collect();
        {
            use rayon::prelude::*;
            jobs.par_iter().try_for_each(|(e, _, d)| {
                // SAFETY: as above; the slot's record is `rec` bytes.
                let out = unsafe { std::slice::from_raw_parts_mut(d.0, rec) };
                read(*e, out)
            })?;
        }
        for (e, hs, _) in jobs {
            self.restored(e, hs);
        }
        Ok(())
    }

    /// Forgets the extras' device copies (each has its host record): they are host experts
    /// again. The device's tables follow at the next `rebuild`, `place_from_host` or `reslot`.
    pub fn drop_extras(&mut self) -> Result<()> {
        let extras: Vec<usize> = self.resident[self.capacity..].to_vec();
        if extras.iter().any(|&e| self.host_at(e).is_none()) {
            return Err("experts_not_resizable");
        }
        for &e in &extras {
            self.slot[e] = u32::MAX;
        }
        self.resident.truncate(self.capacity);
        self.extra = 0;
        self.xbuf = None;
        self.xoff = 0;
        Ok(())
    }

    /// Lets go of every device copy (a parked model's bank: the experts are in host memory
    /// or the file). Only after `drop_extras`, and for host_only banks `demote` of every
    /// resident (else their records would be lost).
    pub fn release_device(&mut self, gpu: &Gpu) -> Result<()> {
        if self.host_only && self.capacity > 0 || self.extra > 0 {
            return Err("experts_not_resizable");
        }
        self.w = None;
        self.capacity = 0;
        self.resident.clear();
        self.slot.iter_mut().for_each(|s| *s = u32::MAX);
        self.slots = upload(gpu, bytes_of(&self.slot))?;
        self.resident_buf = upload(gpu, bytes_of(&[u32::MAX]))?;
        Ok(())
    }

    /// host_only banks without device copies (parked): `base` into the device's own slots,
    /// each record from its host slot (then left free, `free_hslots`) or, dropped to the
    /// file, from the file's mapping; `extra` (each with a host record) into the extras
    /// buffer `x` from word `x.1`.
    pub fn place_from_host(&mut self, gpu: &Gpu, g: &Gguf, n: &Names, base: &[usize], extra: &[usize], x: Option<(&std::sync::Arc<Buffer>, usize)>) -> Result<()> {
        if !self.host_only || self.capacity > 0 || self.extra > 0 || extra.iter().any(|&e| self.host_at(e).is_none()) {
            return Err("experts_not_resizable");
        }
        let rec = self.rec_words * 4;
        let extra = if x.is_some() { extra } else { &[] };
        // Extras (each has a host record): copied from the arena.
        if let Some((xb, xoff)) = x {
            let mut lists = vec![Vec::new(); self.arena.len()];
            for (i, &e) in extra.iter().enumerate() {
                let (chunk, w) = self.host_at(e).ok_or("experts_not_resizable")?;
                lists[chunk].push((w as u64 * 4, (xoff * 4 + i * rec) as u64, rec as u64));
            }
            let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = self.arena.iter().zip(&lists).filter(|(_, r)| !r.is_empty()).map(|(a, r)| (a.buffer(), &**xb, r.as_slice())).collect();
            if !copies.is_empty() {
                gpu.copy_regions(&copies)?;
            }
        }
        // The device's own: written straight into the upload's staging memory, in parallel,
        // from the arena, else read from the file (positional reads, past the page cache when
        // the model is larger than free memory, as a load reads).
        let w = if base.is_empty() {
            None
        } else {
            let view = |name: &str| g.file.tensor(name).ok_or("model_tensor_missing");
            let (gv, uv, dv) = (view(&n.gate)?, view(&n.up)?, view(&n.down)?);
            let (gate_bytes, down_bytes) = (self.ff * self.gate_row_bytes, self.d * self.down_row_bytes);
            let (up, down) = (self.up_off * 4, self.down_off * 4);
            let reader = g.file.positional_reader().map_err(|_| "model_read_failed")?;
            let this = &*self;
            Some(gpu.filled((base.len() * rec).max(4).next_multiple_of(4) as u64, |bytes| {
                use rayon::prelude::*;
                bytes[..base.len() * rec].par_chunks_mut(rec).zip(base).try_for_each(|(out, &e)| -> Result<()> {
                    match this.host_at(e) {
                        Some((chunk, w)) => {
                            // SAFETY: parked: no pass or copy writes the arena meanwhile.
                            let a = unsafe { this.arena[chunk].bytes() };
                            out.copy_from_slice(&a[w * 4..][..rec]);
                            Ok(())
                        }
                        None => {
                            let fail = |_| "model_read_failed";
                            reader.read_range_direct(gv, (e * gate_bytes) as u64, out.get_mut(..gate_bytes).ok_or("model_read_failed")?).map_err(fail)?;
                            reader.read_range_direct(uv, (e * gate_bytes) as u64, out.get_mut(up..up + gate_bytes).ok_or("model_read_failed")?).map_err(fail)?;
                            reader.read_range_direct(dv, (e * down_bytes) as u64, out.get_mut(down..down + down_bytes).ok_or("model_read_failed")?).map_err(fail)
                        }
                    }
                })?;
                bytes[base.len() * rec..].fill(0);
                Ok(())
            })?)
        };
        let mut slot = vec![u32::MAX; self.slot.len()];
        for (i, &e) in base.iter().chain(extra).enumerate() {
            slot[e] = i as u32;
        }
        for &e in base {
            if self.hslot[e] != u32::MAX {
                self.free_hslots.push(self.hslot[e]);
                self.hslot[e] = u32::MAX;
            }
            self.disk[e] = false;
        }
        let all: Vec<usize> = base.iter().chain(extra).copied().collect();
        self.w = w;
        self.capacity = base.len();
        self.slots = upload(gpu, bytes_of(&slot))?;
        self.slot = slot;
        self.resident_buf = upload(gpu, bytes_of(&all.iter().map(|&e| e as u32).chain([u32::MAX]).collect::<Vec<u32>>()))?;
        self.resident = all;
        self.extra = extra.len();
        self.xoff = x.map_or(0, |x| x.1);
        self.xbuf = x.map(|x| x.0.clone());
        Ok(())
    }

    /// Expert `e`, dropped to the file, is back in free host slot `hs` (its record written
    /// there).
    pub fn restored(&mut self, e: usize, hs: u32) {
        if self.disk[e] && let Some(i) = self.free_hslots.iter().position(|&h| h == hs) {
            self.free_hslots.swap_remove(i);
            self.hslot[e] = hs;
            self.disk[e] = false;
        }
    }

    /// The device's own slots anew for `base`, each record from the old slots or its host
    /// slot (the extras stay where they are, numbered after the new slots).
    fn rebuild(&mut self, gpu: &Gpu, base: &[usize]) -> Result<()> {
        let rec = (self.rec_words * 4) as u64;
        let w = if base.is_empty() {
            None
        } else {
            let w = gpu.buffer(base.len() as u64 * rec)?;
            let mut moved = Vec::new();
            let mut lists = vec![Vec::new(); self.arena.len()];
            for (i, &e) in base.iter().enumerate() {
                let s = self.slot[e] as usize;
                if s < self.capacity {
                    moved.push((s as u64 * rec, i as u64 * rec, rec));
                } else {
                    let (chunk, at) = self.host_at(e).ok_or("experts_not_resizable")?;
                    lists[chunk].push((at as u64 * 4, i as u64 * rec, rec));
                }
            }
            let mut copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = self.arena.iter().zip(&lists).filter(|(_, r)| !r.is_empty()).map(|(a, r)| (a.buffer(), &w, r.as_slice())).collect();
            if let Some(old) = self.w.as_ref().filter(|_| !moved.is_empty()) {
                copies.push((old, &w, &moved));
            }
            gpu.copy_regions(&copies)?;
            Some(w)
        };
        let experts = self.slot.len();
        let extras: Vec<usize> = self.resident[self.capacity..].to_vec();
        let mut slot = vec![u32::MAX; experts];
        for (i, &e) in base.iter().chain(&extras).enumerate() {
            slot[e] = i as u32;
        }
        let all: Vec<usize> = base.iter().chain(&extras).copied().collect();
        self.w = w;
        self.capacity = base.len();
        self.slots = upload(gpu, bytes_of(&slot))?;
        self.slot = slot;
        self.resident_buf = upload(gpu, bytes_of(&all.iter().map(|&e| e as u32).chain([u32::MAX]).collect::<Vec<u32>>()))?;
        self.resident = all;
        Ok(())
    }

    /// Expert `e`'s weights in host memory, or for one dropped to the file, in its mapping
    /// (None for banks wholly on the device).
    pub fn host_expert(&self, e: usize) -> Option<HostExpert<'_>> {
        let (g, u, d) = match self.host_at(e) {
            Some((chunk, at)) => {
                // SAFETY: the arena is written at load and by trade passes the host waits for
                // before it computes from the slots they touch.
                let bytes = if self.plain.is_empty() { unsafe { self.arena[chunk].bytes() } } else { &self.plain[..] };
                let r = &bytes[at * 4..][..self.rec_words * 4];
                (r, &r[self.up_off * 4..], &r[self.down_off * 4..])
            }
            None if self.disk.get(e) == Some(&true) => self.file.as_ref()?.parts(e)?,
            None => return None,
        };
        fn rows(dtype: TensorType, rows: usize, cols: usize, row_bytes: usize, r: &[u8]) -> Rows<'_> {
            Rows { dtype, rows, cols, row_bytes, bytes: &r[..rows * row_bytes] }
        }
        Some(HostExpert {
            gate: rows(self.gkind, self.ff, self.d, self.gate_row_bytes, g),
            up: rows(self.gkind, self.ff, self.d, self.gate_row_bytes, u),
            down: rows(self.dkind, self.d, self.ff, self.down_row_bytes, d),
        })
    }

    /// Expert `e`'s record in the arena: (chunk, word offset).
    pub fn host_at(&self, e: usize) -> Option<(usize, usize)> {
        if self.arena.is_empty() && self.plain.is_empty() {
            return None;
        }
        let h = *self.hslot.get(e)?;
        if h == u32::MAX {
            return None;
        }
        Some(self.host_slot_at(h as usize))
    }

    /// Records that differ from the file's (a check of trades' copies and bookkeeping): every
    /// expert's on the device where its slot says, and in its host slot if it has one.
    pub fn check_records(&self, gpu: &Gpu, g: &Gguf, n: &Names) -> Result<usize> {
        self.check_some(gpu, g, n, &(0..self.slot.len()).collect::<Vec<_>>(), true)
    }

    /// `check_records` for `experts` only (`host`: their host copies too).
    pub fn check_some(&self, gpu: &Gpu, g: &Gguf, n: &Names, experts: &[usize], host: bool) -> Result<usize> {
        let view = |name: &str| g.file.tensor(name).ok_or("model_tensor_missing");
        let (gv, uv, dv) = (view(&n.gate)?, view(&n.up)?, view(&n.down)?);
        let gate_bytes = gv.info().row_bytes() as usize * dv.info().row_len() as usize;
        let down_bytes = dv.info().row_bytes() as usize * gv.info().row_len() as usize;
        let gseg = gate_bytes.next_multiple_of(16);
        let reader = g.file.positional_reader().map_err(|_| "model_read_failed")?;
        let rec = self.record_bytes();
        let mut want = vec![0u8; rec];
        let mut bad = 0;
        for &e in experts {
            let fail = |_| "model_read_failed";
            reader.read_range_direct(gv, (e * gate_bytes) as u64, &mut want[..gate_bytes]).map_err(fail)?;
            reader.read_range_direct(uv, (e * gate_bytes) as u64, &mut want[gseg..gseg + gate_bytes]).map_err(fail)?;
            reader.read_range_direct(dv, (e * down_bytes) as u64, &mut want[2 * gseg..2 * gseg + down_bytes]).map_err(fail)?;
            let parts = |r: &[u8]| r[..gate_bytes] == want[..gate_bytes] && r[gseg..gseg + gate_bytes] == want[gseg..gseg + gate_bytes] && r[2 * gseg..2 * gseg + down_bytes] == want[2 * gseg..2 * gseg + down_bytes];
            if self.slot[e] != u32::MAX {
                let (in_x, word) = self.slot_word(self.slot[e] as usize);
                let buf = if in_x { self.xbuf.as_deref() } else { self.w.as_ref() };
                if !buf.is_some_and(|buf| gpu.download(buf, word as u64 * 4, rec).is_ok_and(|r| parts(&r))) {
                    if std::env::var_os("KUNO_LLM_CHECK_VERBOSE").is_some() {
                        eprintln!("record wrong: expert {e} device slot {} (extras {in_x}, word {word}) of {}", self.slot[e], self.capacity);
                    }
                    bad += 1;
                }
            }
            if host
                && let Some((chunk, at)) = self.host_at(e)
                && self.plain.is_empty()
            {
                // SAFETY: no pass or copy writes the arena while the engine is idle.
                let bytes = unsafe { self.arena[chunk].bytes() };
                if !parts(&bytes[at * 4..at * 4 + rec]) {
                    if std::env::var_os("KUNO_LLM_CHECK_VERBOSE").is_some() {
                        eprintln!("record wrong: expert {e} host chunk {chunk} word {at}");
                    }
                    bad += 1;
                }
            }
        }
        Ok(bad)
    }

    /// Host slot `h`'s record: (chunk, word offset).
    pub fn host_slot_at(&self, h: usize) -> (usize, usize) {
        if !self.plain.is_empty() {
            return (0, h * self.rec_words);
        }
        (h / self.per_chunk, (h % self.per_chunk) * self.rec_words)
    }

    /// A batch's counts (how often its `tokens` chose each expert): uses decay by the batch.
    pub fn note_counts(&mut self, counts: &[u32], tokens: usize) {
        let decay = 0.5f32.powf(tokens as f32 / HALF_LIFE);
        for (u, &c) in self.uses.iter_mut().zip(counts) {
            *u = *u * decay + c as f32 / tokens as f32 * HALF_LIFE.min(tokens as f32);
        }
    }

    /// One token's choice: every expert's use decays, the chosen ones' grows.
    pub fn note(&mut self, chosen: &[usize]) {
        let decay = 0.5f32.powf(1.0 / HALF_LIFE);
        self.uses.iter_mut().for_each(|u| *u *= decay);
        for &e in chosen {
            self.uses[e] += 1.0;
        }
    }

    /// Plans a trade: the most used host expert replaces the least used resident one, when it
    /// is used clearly more. The bookkeeping changes now; the device's copy (from the arena)
    /// must run before the bank is next used. Returns (slot, expert in, expert out, the host
    /// slot the expert in comes from).
    pub fn plan_trade(&mut self) -> Option<(usize, usize, usize, usize)> {
        let (s, hot, cold, hs) = self.peek_trade(&[])?;
        self.apply_trade(s, hot, cold, hs);
        Some((s, hot, cold, hs))
    }

    /// `plan_trade`'s choice without the bookkeeping (`apply_trade`); experts in `avoid`
    /// are not brought in.
    pub fn peek_trade(&self, avoid: &[usize]) -> Option<(usize, usize, usize, usize)> {
        self.w.as_ref()?;
        if self.arena.is_empty() {
            return None;
        }
        let hot = (0..self.uses.len())
            .filter(|e| self.slot[*e] == u32::MAX && !self.disk[*e] && !avoid.contains(e))
            .max_by(|a, b| self.uses[*a].total_cmp(&self.uses[*b]))?;
        let (s, cold) = self
            .resident
            .iter()
            .enumerate()
            .min_by(|a, b| self.uses[*a.1].total_cmp(&self.uses[*b.1]))
            .map(|(s, e)| (s, *e))?;
        if self.uses[hot] < 1.25 * self.uses[cold] + 0.5 {
            return None;
        }
        Some((s, hot, cold, self.hslot[hot] as usize))
    }

    /// A peeked trade's bookkeeping, if it still applies (slot `s` holds `cold`, `hot` is in
    /// host slot `hs`).
    pub fn apply_trade(&mut self, s: usize, hot: usize, cold: usize, hs: usize) -> bool {
        if self.resident.get(s) != Some(&cold) || self.slot[hot] != u32::MAX || self.hslot[hot] as usize != hs {
            return false;
        }
        self.slot[hot] = s as u32;
        self.slot[cold] = u32::MAX;
        self.resident[s] = hot;
        // host_only, into a device slot: the two records swap places (the cold one goes to
        // the host slot the hot one leaves; `swaps`).
        if self.swaps(s) {
            self.hslot[cold] = hs as u32;
            self.hslot[hot] = u32::MAX;
        }
        true
    }

    /// Whether a trade into slot `s` swaps records (the slot has no host copy behind it).
    pub fn swaps(&self, s: usize) -> bool {
        self.host_only && s < self.capacity
    }

    /// The record's bytes on the device.
    pub fn record_bytes(&self) -> usize {
        self.rec_words * 4
    }

    /// qmoe's constants for the extras: the first slot in them, their first word.
    pub fn extras(&self) -> [u32; 2] {
        [self.capacity as u32, self.xoff as u32]
    }

    /// The word of slot `s`'s record and whether it is in the extras buffer.
    pub fn slot_word(&self, s: usize) -> (bool, usize) {
        if s < self.capacity { (false, s * self.rec_words) } else { (true, self.xoff + (s - self.capacity) * self.rec_words) }
    }

    /// qmoe's constants for `mode`.
    pub fn constants(&self, mode: u32, used: usize) -> [u32; 9] {
        [
            mode,
            self.gkind.gguf_id(),
            self.dkind.gguf_id(),
            self.ff as u32,
            self.d as u32,
            used as u32,
            self.rec_words as u32,
            self.up_off as u32,
            self.down_off as u32,
        ]
    }

    /// The host's sum over the chosen experts not on the device: weight * down(silu(gate x) * up x).
    pub fn host_sum(&self, chosen: &[(usize, f32)], x: &[f32]) -> Vec<f32> {
        use crate::cpu::{Q8, dot, input_block};
        use rayon::prelude::*;
        const CHUNK: usize = 32;
        let hosts: Vec<(HostExpert, f32)> = chosen
            .iter()
            .filter_map(|&(e, w)| self.host_expert(e).map(|h| (h, w)))
            .collect();
        let (ff, d) = (self.ff, self.d);
        let qx = Q8::new(x, input_block(self.gkind));
        let mut gu = vec![0f32; hosts.len() * 2 * ff];
        gu.par_chunks_mut(CHUNK).enumerate().for_each_init(Vec::new, |scratch, (c, out)| {
            for (j, o) in out.iter_mut().enumerate() {
                let r = c * CHUNK + j;
                let (k, rr) = (r / (2 * ff), r % (2 * ff));
                let (m, row) = if rr < ff { (&hosts[k].0.gate, rr) } else { (&hosts[k].0.up, rr - ff) };
                *o = dot(m.dtype, &m.bytes[row * m.row_bytes..][..m.row_bytes], &qx, scratch);
            }
        });
        let acts: Vec<Q8> = gu
            .chunks_exact(2 * ff)
            .map(|v| {
                let a: Vec<f32> = (0..ff).map(|i| swiglu(v[i], v[ff + i], self.clamp)).collect();
                Q8::new(&a, input_block(self.dkind))
            })
            .collect();
        let mut sum = vec![0f32; d];
        sum.par_chunks_mut(CHUNK).enumerate().for_each_init(Vec::new, |scratch, (c, out)| {
            for (j, o) in out.iter_mut().enumerate() {
                let r = c * CHUNK + j;
                let mut t = 0f32;
                for ((h, w), a) in hosts.iter().zip(&acts) {
                    let m = &h.down;
                    t += w * dot(m.dtype, &m.bytes[r * m.row_bytes..][..m.row_bytes], a, scratch);
                }
                *o = t;
            }
        });
        sum
    }

    /// `host_sum` for a batch: `picks` are (token, expert, weight) for the experts not on the
    /// device; `xs` the tokens' inputs ([tokens][d]). Each expert's rows are read once for
    /// all its tokens. Returns [tokens][d].
    pub fn host_batch(&self, picks: &[(usize, usize, f32)], xs: &[f32], tokens: usize) -> Vec<f32> {
        use crate::cpu::{Q8, RowQ8, decode_q8, dot, dot_rows, input_block};
        use rayon::prelude::*;
        const CHUNK: usize = 32;
        let (ff, d) = (self.ff, self.d);
        let mut out = vec![0f32; tokens * d];
        if picks.is_empty() {
            return out;
        }
        let mut order: Vec<&(usize, usize, f32)> = picks.iter().collect();
        order.sort_by_key(|p| (p.1, p.0));
        // Per expert: (its weights, first entry, entries).
        let mut groups: Vec<(HostExpert, usize, usize)> = Vec::new();
        for (i, p) in order.iter().enumerate() {
            match groups.last_mut() {
                Some(g) if order[g.1].1 == p.1 => g.2 += 1,
                _ => groups.push((self.host_expert(p.1).expect("host expert"), i, 1)),
            }
        }
        let clock = std::time::Instant::now();
        // Only the tokens with picks here quantized (in parallel); qx[i] is token i's.
        let mut used = vec![false; tokens];
        for p in picks {
            used[p.0] = true;
        }
        let qx: Vec<Q8> = xs
            .par_chunks_exact(d)
            .take(tokens)
            .enumerate()
            .map(|(i, x)| if used[i] { Q8::new(x, input_block(self.gkind)) } else { Q8::new(&[], input_block(self.gkind)) })
            .collect();
        let n = order.len();
        // gate|up per entry.
        let mut gu = vec![0f32; n * 2 * ff];
        let tasks: Vec<(usize, usize)> = (0..groups.len())
            .flat_map(|g| (0..(2 * ff).div_ceil(CHUNK)).map(move |c| (g, c)))
            .collect();
        let gu_ptr = gu.as_mut_ptr() as usize;
        tasks.par_iter().for_each_init(|| (Vec::new(), RowQ8::new(d)), |(scratch, rq), &(g, c)| {
            let (ex, first, count) = &groups[g];
            let (first, count) = (*first, *count);
            for rr in c * CHUNK..((c + 1) * CHUNK).min(2 * ff) {
                let (m, row) = if rr < ff { (&ex.gate, rr) } else { (&ex.up, rr - ff) };
                let bytes = &m.bytes[row * m.row_bytes..][..m.row_bytes];
                let decoded = count > 1 && qx[0].block > 0 && decode_q8(m.dtype, bytes, rq);
                if decoded {
                    let mut vals = [0f32; 4];
                    let mut e0 = first;
                    while e0 < first + count {
                        let k = (first + count - e0).min(4);
                        let xs: [&Q8; 4] = std::array::from_fn(|j| &qx[order[e0 + j.min(k - 1)].0]);
                        dot_rows(rq, &xs[..k], &mut vals[..k]);
                        for j in 0..k {
                            // SAFETY: each (entry, row) is written by exactly one task.
                            unsafe { *(gu_ptr as *mut f32).add((e0 + j) * 2 * ff + rr) = vals[j] };
                        }
                        e0 += k;
                    }
                    continue;
                }
                for e in first..first + count {
                    let v = dot(m.dtype, bytes, &qx[order[e].0], scratch);
                    // SAFETY: each (entry, row) is written by exactly one task.
                    unsafe { *(gu_ptr as *mut f32).add(e * 2 * ff + rr) = v };
                }
            }
        });
        let t_gu = clock.elapsed().as_secs_f64();
        let acts: Vec<Q8> = gu
            .par_chunks_exact(2 * ff)
            .map(|v| {
                let a: Vec<f32> = (0..ff).map(|i| swiglu(v[i], v[ff + i], self.clamp)).collect();
                Q8::new(&a, input_block(self.dkind))
            })
            .collect();
        let mut part = vec![0f32; n * d];
        let part_ptr = part.as_mut_ptr() as usize;
        let tasks: Vec<(usize, usize)> = (0..groups.len())
            .flat_map(|g| (0..d.div_ceil(CHUNK)).map(move |c| (g, c)))
            .collect();
        tasks.par_iter().for_each_init(|| (Vec::new(), RowQ8::new(ff)), |(scratch, rq), &(g, c)| {
            let (ex, first, count) = &groups[g];
            let (first, count) = (*first, *count);
            let m = &ex.down;
            for r in c * CHUNK..((c + 1) * CHUNK).min(d) {
                let bytes = &m.bytes[r * m.row_bytes..][..m.row_bytes];
                let decoded = count > 1 && acts[first].block > 0 && decode_q8(m.dtype, bytes, rq);
                if decoded {
                    let mut vals = [0f32; 4];
                    let mut e0 = first;
                    while e0 < first + count {
                        let k = (first + count - e0).min(4);
                        let xs: [&Q8; 4] = std::array::from_fn(|j| &acts[e0 + j.min(k - 1)]);
                        dot_rows(rq, &xs[..k], &mut vals[..k]);
                        for j in 0..k {
                            // SAFETY: each (entry, row) is written by exactly one task.
                            unsafe { *(part_ptr as *mut f32).add((e0 + j) * d + r) = order[e0 + j].2 * vals[j] };
                        }
                        e0 += k;
                    }
                    continue;
                }
                for e in first..first + count {
                    let v = order[e].2 * dot(m.dtype, bytes, &acts[e], scratch);
                    // SAFETY: each (entry, row) is written by exactly one task.
                    unsafe { *(part_ptr as *mut f32).add(e * d + r) = v };
                }
            }
        });
        let t_down = clock.elapsed().as_secs_f64();
        for (e, p) in order.iter().enumerate() {
            for (o, v) in out[p.0 * d..][..d].iter_mut().zip(&part[e * d..][..d]) {
                *o += v;
            }
        }
        if std::env::var("KUNO_LLM_HOSTTIME").is_ok() {
            eprintln!("host batch: {} picks, {} experts, {:.1} ms (gate/up {:.1}), total {:.1} ms", n, groups.len(), t_down * 1e3, t_gu * 1e3, clock.elapsed().as_secs_f64() * 1e3);
        }
        out
    }

    /// A block whose gate and up are one stacked tensor ([2ff][d] per expert: gate rows,
    /// then up), every expert on the device.
    pub fn load_fused(gpu: &Gpu, g: &Gguf, gate_up: &str, down: &str) -> Result<Self> {
        let gu = g.matrix(gate_up)?;
        let dn = g.matrix(down)?;
        let experts = g.file.tensors()[gate_up].dimensions()[2] as usize;
        let (d, ff) = (gu.cols, dn.cols);
        if gu.rows != 2 * ff * experts || dn.rows != d * experts {
            return Err("model_file_invalid");
        }
        let gseg = (ff * gu.row_bytes).next_multiple_of(16);
        let dseg = (d * dn.row_bytes).next_multiple_of(16);
        let rec_words = (2 * gseg + dseg) / 4;
        let mut bytes = vec![0u8; experts * rec_words * 4];
        for e in 0..experts {
            let r = &mut bytes[e * rec_words * 4..][..rec_words * 4];
            let half = ff * gu.row_bytes;
            let src = &gu.bytes[e * 2 * half..][..2 * half];
            r[..half].copy_from_slice(&src[..half]);
            r[gseg..gseg + half].copy_from_slice(&src[half..]);
            r[2 * gseg..2 * gseg + d * dn.row_bytes].copy_from_slice(&dn.bytes[e * d * dn.row_bytes..][..d * dn.row_bytes]);
        }
        let slot: Vec<u32> = (0..experts as u32).collect();
        Ok(Self {
            gkind: gu.dtype,
            dkind: dn.dtype,
            ff,
            d,
            rec_words,
            up_off: gseg / 4,
            down_off: 2 * gseg / 4,
            capacity: experts,
            w: Some(upload(gpu, &bytes)?),
            slots: upload(gpu, bytes_of(&slot))?,
            resident_buf: upload(gpu, bytes_of(&slot))?,
            ids: upload(gpu, bytes_of(&slot))?,
            slot,
            arena: Vec::new(),
            per_chunk: 0,
            gate_row_bytes: gu.row_bytes,
            down_row_bytes: dn.row_bytes,
            resident: (0..experts).collect(),
            extra: 0,
            clamp: 0.0,
            used: 10,
            hslot: Vec::new(),
            host_only: false,
            plain: Vec::new(),
            xoff: 0,
            xbuf: None,
            uses: vec![0.0; experts],
            disk: vec![false; experts],
            free_hslots: Vec::new(),
            file: None,
        })
    }
}

/// A planned trade: (bank, slot, expert in, expert out, the host slot the expert in comes from).
pub type Trade = (usize, usize, usize, usize, usize);

/// Plans up to `n` trades over the banks (one per bank at most, starting at `turn`); their
/// copies run at the start of the next forward (`record_trades`).
pub fn plan_trades(banks: &mut [Bank], pending: &mut Vec<Trade>, turn: &mut usize, n: usize) {
    let blocks = banks.len();
    if blocks == 0 {
        return;
    }
    for i in 0..blocks {
        if pending.len() >= n {
            break;
        }
        let l = (*turn + i) % blocks;
        if let Some((slot, e, out, hs)) = banks[l].plan_trade() {
            pending.push((l, slot, e, out, hs));
        }
    }
    *turn = (*turn + 1) % blocks;
}

/// The staged trades' device copies and slot-table updates (recorded first in a forward).
/// Swaps (host_only banks, into a device slot) take three phases, a barrier after each:
/// the device's records aside, every incoming record onto the device, the outgoing ones
/// into the host slots the incoming left.
pub fn record_trades<'a>(p: &mut crate::ops::Pass<'a>, banks: &'a [Bank], pending: &[Trade], trade_tmp: Option<&'a Buffer>, trade_rec_words: usize) {
    p.label("trades");
    let swaps: Vec<usize> = (0..pending.len()).filter(|&i| banks[pending[i].0].swaps(pending[i].1)).collect();
    let tmp = trade_tmp.filter(|_| !swaps.is_empty());
    let phase = |p: &mut crate::ops::Pass<'a>, ops: Vec<(usize, &'a Buffer, usize, &'a Buffer, usize)>| {
        let n = ops.len();
        for (i, (words, src, so, dst, d)) in ops.into_iter().enumerate() {
            p.copyw(words, src, so, dst, d);
            if i + 1 < n {
                p.indep();
            }
        }
    };
    if let Some(tmp) = tmp {
        let aside = swaps
            .iter()
            .enumerate()
            .filter_map(|(k, &i)| {
                let (l, slot, ..) = pending[i];
                let b = &banks[l];
                Some((b.record_bytes() / 4, b.w.as_ref()?, slot * b.rec_words, tmp, k * trade_rec_words))
            })
            .collect();
        phase(p, aside);
    }
    let incoming = pending
        .iter()
        .filter_map(|&(l, slot, _, _, hs)| {
            let b = &banks[l];
            let w = b.w.as_ref()?;
            let (chunk, at) = b.host_slot_at(hs);
            let (in_x, word) = b.slot_word(slot);
            let dst = if in_x { b.xbuf.as_deref().unwrap_or(w) } else { w };
            Some((b.record_bytes() / 4, b.arena[chunk].buffer(), at, dst, word))
        })
        .collect();
    phase(p, incoming);
    if let Some(tmp) = tmp {
        let back = swaps
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let (l, _, _, _, hs) = pending[i];
                let b = &banks[l];
                let (chunk, at) = b.host_slot_at(hs);
                (b.record_bytes() / 4, tmp as &Buffer, k * trade_rec_words, b.arena[chunk].buffer(), at)
            })
            .collect::<Vec<_>>();
        for (words, src, so, dst, d) in back {
            p.copyw(words, src, so, dst, d);
            p.indep();
        }
    }
    for &(l, slot, e, out, _) in pending {
        let bank = &banks[l];
        if bank.w.is_none() {
            continue;
        }
        p.word(&bank.slots, e, slot as u32);
        p.indep();
        p.word(&bank.slots, out, u32::MAX);
        p.indep();
        p.word(&bank.resident_buf, slot, e as u32);
        p.indep();
    }
}
