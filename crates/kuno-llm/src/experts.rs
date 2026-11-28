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
}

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
            slot,
            host,
        })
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
}
