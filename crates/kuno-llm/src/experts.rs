//! Where a MoE block's routed experts live: a bank of slots on the device (`qmoe.comp`, any
//! GGUF formats) and the rest in host memory for the CPU.
use kuno_image::engine::gpu::{Buffer, Gpu, bytes_of};
use kuno_text::TensorType;

use crate::quant::{self, upload};
use crate::{Gguf, Matrix, Result};

/// Memory left to the rest of the system when host experts are allocated.
pub const HOST_FLOOR: u64 = 12 << 30;

/// MemAvailable, in bytes.
pub fn available_memory() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// One expert's weights in host memory (GGUF layout): gate and up [ff][d], down [d][ff].
pub struct HostExpert {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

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
    pub host: Vec<Option<HostExpert>>,
    /// Per slot the expert in it.
    pub resident: Vec<usize>,
    /// Recent use per expert (a count decaying by half every HALF_LIFE tokens; in memory
    /// only: nothing about requests is kept).
    pub uses: Vec<f32>,
}

/// Tokens for a use's weight to halve.
pub const HALF_LIFE: f32 = 64.0;

/// One expert's device record: gate, up and down bytes, each part on 16 bytes.
fn record(gate: &Matrix, up: &Matrix, down: &Matrix, bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes];
    record_into(gate, up, down, &mut out);
    out
}

/// `record` into `out` (its exact size; padding left as it is).
fn record_into(gate: &Matrix, up: &Matrix, down: &Matrix, out: &mut [u8]) {
    let g = gate.bytes.len().next_multiple_of(16);
    out[..gate.bytes.len()].copy_from_slice(&gate.bytes);
    out[g..g + up.bytes.len()].copy_from_slice(&up.bytes);
    out[2 * g..2 * g + down.bytes.len()].copy_from_slice(&down.bytes);
}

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
        let gate = g.matrix(&n.gate)?;
        let up = g.matrix(&n.up)?;
        let down = g.matrix(&n.down)?;
        let experts = g.file.tensors()[&n.gate].dimensions()[2] as usize;
        let (d, ff) = (gate.cols, down.cols);
        if gate.rows != ff * experts || up.dtype != gate.dtype || down.rows != d * experts {
            return Err("model_file_invalid");
        }
        let capacity = resident.len().min(experts);
        let one = |m: &Matrix, e: usize, rows: usize| Matrix {
            dtype: m.dtype,
            rows,
            cols: m.cols,
            row_bytes: m.row_bytes,
            bytes: m.bytes[e * rows * m.row_bytes..][..rows * m.row_bytes].to_vec(),
        };
        let gate_bytes = ff * gate.row_bytes;
        // Every expert stays in host memory (the device's are copies): trades then only copy
        // up, never back.
        let host_need = (experts * (2 * gate_bytes + d * down.row_bytes)) as u64;
        if available_memory().is_some_and(|a| a < host_need + HOST_FLOOR) {
            return Err("host_memory_low");
        }
        // A record: gate rows, up rows, down rows (raw), each part starting on 16 bytes.
        let gseg = (ff * gate.row_bytes).next_multiple_of(16);
        let dseg = (d * down.row_bytes).next_multiple_of(16);
        let up_off = gseg / 4;
        let down_off = 2 * gseg / 4;
        let rec_words = (2 * gseg + dseg) / 4;
        let mut slot = vec![u32::MAX; experts];
        let mut host = Vec::with_capacity(experts);
        let w = if capacity > 0 {
            let mut bytes = Vec::with_capacity(capacity * rec_words * 4);
            for (i, &e) in resident.iter().take(capacity).enumerate() {
                bytes.extend_from_slice(&record(&one(&gate, e, ff), &one(&up, e, ff), &one(&down, e, d), rec_words * 4));
                slot[e] = i as u32;
            }
            Some(upload(gpu, &bytes)?)
        } else {
            None
        };
        for e in 0..experts {
            host.push(Some(HostExpert {
                gate: one(&gate, e, ff),
                up: one(&up, e, ff),
                down: one(&down, e, d),
            }));
        }
        Ok(Self {
            gkind: gate.dtype,
            dkind: down.dtype,
            ff,
            d,
            rec_words,
            up_off,
            down_off,
            capacity,
            w,
            slots: upload(gpu, bytes_of(&slot))?,
            resident: resident[..capacity].to_vec(),
            uses: vec![0.0; experts],
            slot,
            host,
        })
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
    /// is used clearly more. Its record (padded) goes to `stage`; the bookkeeping changes now
    /// and the device's copy must run before the bank is next used. Returns (slot, expert in,
    /// expert out).
    pub fn plan_trade(&mut self, stage: &mut [u8]) -> Option<(usize, usize, usize)> {
        self.w.as_ref()?;
        let hot = (0..self.uses.len())
            .filter(|e| self.slot[*e] == u32::MAX)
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
        let h = self.host[hot].as_ref()?;
        record_into(&h.gate, &h.up, &h.down, &mut stage[..self.rec_words * 4]);
        self.slot[hot] = s as u32;
        self.slot[cold] = u32::MAX;
        self.resident[s] = hot;
        Some((s, hot, cold))
    }

    /// The record's bytes on the device.
    pub fn record_bytes(&self) -> usize {
        self.rec_words * 4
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
        let hosts: Vec<(&HostExpert, f32)> = chosen
            .iter()
            .filter_map(|&(e, w)| self.host[e].as_ref().map(|h| (h, w)))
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
                let a: Vec<f32> = (0..ff).map(|i| v[i] / (1.0 + (-v[i]).exp()) * v[ff + i]).collect();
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
        let mut groups: Vec<(&HostExpert, usize, usize)> = Vec::new();
        for (i, p) in order.iter().enumerate() {
            match groups.last_mut() {
                Some(g) if order[g.1].1 == p.1 => g.2 += 1,
                _ => groups.push((self.host[p.1].as_ref().expect("host expert"), i, 1)),
            }
        }
        let clock = std::time::Instant::now();
        let qx: Vec<Q8> = xs.chunks_exact(d).take(tokens).map(|x| Q8::new(x, input_block(self.gkind))).collect();
        let n = order.len();
        // gate|up per entry.
        let mut gu = vec![0f32; n * 2 * ff];
        let tasks: Vec<(usize, usize)> = (0..groups.len())
            .flat_map(|g| (0..(2 * ff).div_ceil(CHUNK)).map(move |c| (g, c)))
            .collect();
        let gu_ptr = gu.as_mut_ptr() as usize;
        tasks.par_iter().for_each_init(|| (Vec::new(), RowQ8::new(d)), |(scratch, rq), &(g, c)| {
            let (ex, first, count) = groups[g];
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
                let a: Vec<f32> = (0..ff).map(|i| v[i] / (1.0 + (-v[i]).exp()) * v[ff + i]).collect();
                Q8::new(&a, input_block(self.dkind))
            })
            .collect();
        let mut part = vec![0f32; n * d];
        let part_ptr = part.as_mut_ptr() as usize;
        let tasks: Vec<(usize, usize)> = (0..groups.len())
            .flat_map(|g| (0..d.div_ceil(CHUNK)).map(move |c| (g, c)))
            .collect();
        tasks.par_iter().for_each_init(|| (Vec::new(), RowQ8::new(ff)), |(scratch, rq), &(g, c)| {
            let (ex, first, count) = groups[g];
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
            slot,
            host: (0..experts).map(|_| None).collect(),
            resident: (0..experts).collect(),
            uses: vec![0.0; experts],
        })
    }
}
