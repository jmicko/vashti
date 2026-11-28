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

/// Bytes of one expert's record on the device.
pub fn record_bytes(g: &Gguf, n: &Names) -> Result<usize> {
    let t = g.file.tensors();
    let gi = t.get(&n.gate).ok_or("model_tensor_missing")?;
    let di = t.get(&n.down).ok_or("model_tensor_missing")?;
    let experts = gi.dimensions()[2] as usize;
    let rows = |i: &kuno_text::TensorInfo| {
        let (values, words) = quant::block(i.dtype());
        i.row_count() as usize / experts * (i.row_len() as usize / values) * words * 4
    };
    Ok(2 * rows(gi) + rows(di))
}

impl Bank {
    /// Block experts `n`, the first `capacity` on the device.
    pub fn load(gpu: &Gpu, g: &Gguf, n: &Names, capacity: usize) -> Result<Self> {
        let gate = g.matrix(&n.gate)?;
        let up = g.matrix(&n.up)?;
        let down = g.matrix(&n.down)?;
        let experts = g.file.tensors()[&n.gate].dimensions()[2] as usize;
        let (d, ff) = (gate.cols, down.cols);
        if gate.rows != ff * experts || up.dtype != gate.dtype || down.rows != d * experts {
            return Err("model_file_invalid");
        }
        let capacity = capacity.min(experts);
        let one = |m: &Matrix, e: usize, rows: usize| Matrix {
            dtype: m.dtype,
            rows,
            cols: m.cols,
            row_bytes: m.row_bytes,
            bytes: m.bytes[e * rows * m.row_bytes..][..rows * m.row_bytes].to_vec(),
        };
        let gate_bytes = ff * gate.row_bytes;
        let host_need = ((experts - capacity) * (2 * gate_bytes + d * down.row_bytes)) as u64;
        if available_memory().is_some_and(|a| a < host_need + HOST_FLOOR) {
            return Err("host_memory_low");
        }
        let (gv, gw) = quant::block(gate.dtype);
        let (dv, dw) = quant::block(down.dtype);
        let grw = d / gv * gw;
        let drw = ff / dv * dw;
        let up_off = ff * grw;
        let down_off = 2 * ff * grw;
        let rec_words = down_off + d * drw;
        let mut slot = vec![u32::MAX; experts];
        let mut host = Vec::with_capacity(experts);
        let w = if capacity > 0 {
            let mut bytes = Vec::with_capacity(capacity * rec_words * 4);
            for (e, s) in slot.iter_mut().enumerate().take(capacity) {
                bytes.extend_from_slice(&quant::padded(&one(&gate, e, ff)));
                bytes.extend_from_slice(&quant::padded(&one(&up, e, ff)));
                bytes.extend_from_slice(&quant::padded(&one(&down, e, d)));
                *s = e as u32;
            }
            Some(upload(gpu, &bytes)?)
        } else {
            None
        };
        for e in 0..experts {
            host.push(if e < capacity {
                None
            } else {
                Some(HostExpert {
                    gate: one(&gate, e, ff),
                    up: one(&up, e, ff),
                    down: one(&down, e, d),
                })
            });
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
            resident: (0..capacity).collect(),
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

    /// Moves the most used host expert onto the device in place of the least used resident
    /// one (which goes to host memory), when it is used clearly more. No pass may be
    /// running. Returns whether it traded.
    pub fn trade(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some(w) = &self.w else { return Ok(false) };
        let Some(hot) = (0..self.uses.len())
            .filter(|e| self.slot[*e] == u32::MAX)
            .max_by(|a, b| self.uses[*a].total_cmp(&self.uses[*b]))
        else {
            return Ok(false);
        };
        let (s, cold) = self
            .resident
            .iter()
            .enumerate()
            .min_by(|a, b| self.uses[*a.1].total_cmp(&self.uses[*b.1]))
            .map(|(s, e)| (s, *e))
            .ok_or("expert_bank_empty")?;
        if self.uses[hot] < 1.25 * self.uses[cold] + 0.5 {
            return Ok(false);
        }
        let rec = self.rec_words * 4;
        let back = gpu.download(w, (s * rec) as u64, rec)?;
        let h = self.host[hot].take().ok_or("expert_bank_invalid")?;
        let mut bytes = Vec::with_capacity(rec);
        bytes.extend_from_slice(&quant::padded(&h.gate));
        bytes.extend_from_slice(&quant::padded(&h.up));
        bytes.extend_from_slice(&quant::padded(&h.down));
        gpu.upload(w, (s * rec) as u64, &bytes)?;
        let m = |dtype: TensorType, rows: usize, like: &Matrix, b: &[u8]| Matrix {
            dtype,
            rows,
            cols: like.cols,
            row_bytes: like.row_bytes,
            bytes: quant::unpadded(dtype, b),
        };
        let (g, d) = (self.up_off * 4, self.down_off * 4);
        self.host[cold] = Some(HostExpert {
            gate: m(self.gkind, self.ff, &h.gate, &back[..g]),
            up: m(self.gkind, self.ff, &h.up, &back[g..d]),
            down: m(self.dkind, self.d, &h.down, &back[d..]),
        });
        self.slot[hot] = s as u32;
        self.slot[cold] = u32::MAX;
        self.resident[s] = hot;
        gpu.upload(&self.slots, (hot * 4) as u64, bytes_of(&[s as u32]))?;
        gpu.upload(&self.slots, (cold * 4) as u64, bytes_of(&[u32::MAX]))?;
        Ok(true)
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
}
