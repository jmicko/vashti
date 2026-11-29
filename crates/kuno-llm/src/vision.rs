//! Qwen-VL vision encoders (mmproj GGUF, `clip.projector_type = qwen3vl_merger`): an image
//! (already resized to a multiple of patch * merge) becomes rows the language model reads in
//! place of its image tokens. As llama.cpp's tools/mtmd/models/qwen3vl.cpp: patches (the two
//! temporal kernels summed for a still image) in 2x2-merge order, a learned position table
//! resized bilinearly (align corners), blocks of LN / attention with 2-D rotary / LN / GELU MLP,
//! a final LN, and the merger (4 tokens -> one, GELU MLP) into the language model's width.
use kuno_image::engine::gpu::{Buffer, Gpu, bytes_of};

use crate::ops::{Ops, Pass};
use crate::quant::{QMat, upload};
use crate::{Gguf, Result};

fn floats(gpu: &Gpu, v: &[f32]) -> Result<Buffer> {
    upload(gpu, bytes_of(v))
}
/// A float matrix's columns padded with zeros to `cols` (the device formats read whole blocks
/// of 32 values a row: 4304-wide rows would misalign).
fn pad_cols(m: crate::Matrix, cols: usize) -> Result<crate::Matrix> {
    if m.cols == cols {
        return Ok(m);
    }
    let elem = match m.dtype {
        kuno_text::TensorType::F32 => 4,
        kuno_text::TensorType::F16 | kuno_text::TensorType::Bf16 => 2,
        _ => return Err("vision_projector_unsupported"),
    };
    let mut bytes = vec![0u8; m.rows * cols * elem];
    for r in 0..m.rows {
        bytes[r * cols * elem..][..m.cols * elem].copy_from_slice(&m.bytes[r * m.row_bytes..][..m.cols * elem]);
    }
    Ok(crate::Matrix { dtype: m.dtype, rows: m.rows, cols, row_bytes: cols * elem, bytes })
}
fn zeros(gpu: &Gpu, n: usize) -> Result<Buffer> {
    floats(gpu, &vec![0f32; n.max(4)])
}

struct Block {
    ln1: (Buffer, Buffer),
    qkv: QMat,
    qkv_b: Buffer,
    o: QMat,
    o_b: Buffer,
    ln2: (Buffer, Buffer),
    up: QMat,
    up_b: Buffer,
    down: QMat,
    down_b: Buffer,
}

pub struct Encoder {
    gpu: Gpu,
    o: Ops,
    pub width: usize,
    pub heads: usize,
    pub patch: usize,
    pub merge: usize,
    pub out_width: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
    /// The feed-forward width, padded (the up rows' stride).
    ffp: usize,
    /// Patch kernel (both temporal kernels summed) [width][3*patch*patch] and bias.
    patch_w: Buffer,
    patch_b: Buffer,
    /// The learned position table [grid][grid][width] (host: resized per image).
    positions: Vec<f32>,
    grid: usize,
    blocks: Vec<Block>,
    post_ln: (Buffer, Buffer),
    mm0: QMat,
    mm0_b: Buffer,
    mm2: QMat,
    mm2_b: Buffer,
}

/// An image's encoder output: rows of `out_width`, row i at merged cell (x = i % nx, y = i / nx).
pub struct Encoded {
    pub rows: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
}

impl Encoder {
    pub fn new(g: &Gguf, gpu: Gpu) -> Result<Self> {
        let u = |k: &str| g.meta(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or("model_file_invalid");
        let proj = match g.meta("clip.projector_type") {
            Some(kuno_text::MetadataValue::String(s)) => s.clone(),
            _ => String::new(),
        };
        if proj != "qwen3vl_merger" {
            return Err("vision_projector_unsupported");
        }
        let width = u("clip.vision.embedding_length")?;
        let heads = u("clip.vision.attention.head_count")?;
        let patch = u("clip.vision.patch_size")?;
        let merge = u("clip.vision.spatial_merge_size").unwrap_or(2);
        let out_width = u("clip.vision.projection_dim")?;
        let layers = u("clip.vision.block_count")?;
        let eps = match g.meta("clip.vision.attention.layer_norm_epsilon") {
            Some(kuno_text::MetadataValue::Float(f)) => *f as f32,
            _ => 1e-6,
        };
        let triple = |k: &str, d: f32| -> [f32; 3] {
            match g.meta(k) {
                Some(kuno_text::MetadataValue::Array(a)) if a.len() == 3 => {
                    let f = |v: &kuno_text::MetadataValue| match v {
                        kuno_text::MetadataValue::Float(x) => *x as f32,
                        _ => d,
                    };
                    [f(&a[0]), f(&a[1]), f(&a[2])]
                }
                _ => [d; 3],
            }
        };
        let (mean, std) = (triple("clip.vision.image_mean", 0.5), triple("clip.vision.image_std", 0.5));
        if width % heads != 0 || (width / heads) % 4 != 0 {
            return Err("vision_projector_unsupported");
        }
        let o = Ops::new(&gpu)?;
        let mat = |name: &str| -> Result<QMat> { QMat::upload(&gpu, &g.matrix(name)?, 1) };
        let vec = |name: &str| -> Result<Buffer> { floats(&gpu, &g.vector(name)?) };
        // Patch kernels [out][c][ky][kx] (ggml ne: kx, ky, c, out), the temporal pair summed.
        let k0 = g.vector("v.patch_embd.weight")?;
        let k1 = if g.has("v.patch_embd.weight.1") { g.vector("v.patch_embd.weight.1")? } else { vec![0.0; k0.len()] };
        let pw: Vec<f32> = k0.iter().zip(&k1).map(|(a, b)| a + b).collect();
        if pw.len() != width * 3 * patch * patch {
            return Err("model_file_invalid");
        }
        let positions = g.vector("v.position_embd.weight")?;
        let grid = ((positions.len() / width) as f64).sqrt() as usize;
        if grid * grid * width != positions.len() {
            return Err("model_file_invalid");
        }
        // The feed-forward width padded to a multiple of 64 (zero columns and bias).
        let ff = g.matrix("v.blk.0.ffn_up.weight")?.rows;
        let ffp = ff.next_multiple_of(64);
        let blocks = (0..layers)
            .map(|l| {
                let b = |s: &str| format!("v.blk.{l}.{s}");
                let mut up_b = g.vector(&b("ffn_up.bias"))?;
                up_b.resize(ffp, 0.0);
                Ok(Block {
                    ln1: (vec(&b("ln1.weight"))?, vec(&b("ln1.bias"))?),
                    qkv: mat(&b("attn_qkv.weight"))?,
                    qkv_b: vec(&b("attn_qkv.bias"))?,
                    o: mat(&b("attn_out.weight"))?,
                    o_b: vec(&b("attn_out.bias"))?,
                    ln2: (vec(&b("ln2.weight"))?, vec(&b("ln2.bias"))?),
                    up: mat(&b("ffn_up.weight"))?,
                    up_b: floats(&gpu, &up_b)?,
                    down: QMat::upload(&gpu, &pad_cols(g.matrix(&b("ffn_down.weight"))?, ffp)?, 1)?,
                    down_b: vec(&b("ffn_down.bias"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch_w: floats(&gpu, &pw)?,
            patch_b: vec("v.patch_embd.bias")?,
            post_ln: (vec("v.post_ln.weight")?, vec("v.post_ln.bias")?),
            mm0: mat("mm.0.weight")?,
            mm0_b: vec("mm.0.bias")?,
            mm2: mat("mm.2.weight")?,
            mm2_b: vec("mm.2.bias")?,
            positions,
            grid,
            blocks,
            o,
            gpu,
            width,
            heads,
            patch,
            merge,
            out_width,
            eps,
            mean,
            std,
            ffp,
        })
    }

    /// The position table resized bilinearly (align corners) to ph x pw: [ph][pw][width].
    fn resized_positions(&self, ph: usize, pw: usize) -> Vec<f32> {
        let (g, w) = (self.grid, self.width);
        let src = |c: usize, n: usize| -> (usize, usize, f32) {
            if n <= 1 {
                return (0, 0, 0.0);
            }
            let f = c as f32 * (g - 1) as f32 / (n - 1) as f32;
            let i0 = (f.floor() as usize).min(g - 1);
            (i0, (i0 + 1).min(g - 1), f - i0 as f32)
        };
        let mut out = vec![0f32; ph * pw * w];
        for y in 0..ph {
            let (y0, y1, fy) = src(y, ph);
            for x in 0..pw {
                let (x0, x1, fx) = src(x, pw);
                let at = |yy: usize, xx: usize| &self.positions[(yy * g + xx) * w..][..w];
                let (a, b, c, d) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
                let o = &mut out[(y * pw + x) * w..][..w];
                for i in 0..w {
                    let top = a[i] * (1.0 - fx) + b[i] * fx;
                    let bot = c[i] * (1.0 - fx) + d[i] * fx;
                    o[i] = top * (1.0 - fy) + bot * fy;
                }
            }
        }
        out
    }

    /// Encodes an RGB image (rows of width*3 bytes; width and height multiples of patch*merge).
    pub fn encode(&self, rgb: &[u8], width: usize, height: usize) -> Result<Encoded> {
        let (p, m, w) = (self.patch, self.merge, self.width);
        if width % (p * m) != 0 || height % (p * m) != 0 || rgb.len() != width * height * 3 || width == 0 || height == 0 {
            return Err("vision_image_invalid");
        }
        let (pw, ph) = (width / p, height / p);
        let n = pw * ph;
        let pd = 3 * p * p;
        // Patches in merge order (cells row-major, then the 2x2 inside), normalized; their
        // positions (row, column) and position-table rows in the same order.
        let table = self.resized_positions(ph, pw);
        let mut patches = vec![0f32; n * pd];
        let mut pos_rows = vec![0f32; n * w];
        let mut rc = vec![0i32; 2 * n];
        let mut k = 0;
        for y2 in 0..ph / m {
            for x2 in 0..pw / m {
                for dy in 0..m {
                    for dx in 0..m {
                        let (py, px) = (y2 * m + dy, x2 * m + dx);
                        let dst = &mut patches[k * pd..][..pd];
                        for c in 0..3 {
                            for ky in 0..p {
                                for kx in 0..p {
                                    let v = rgb[((py * p + ky) * width + px * p + kx) * 3 + c] as f32 / 255.0;
                                    dst[(c * p + ky) * p + kx] = (v - self.mean[c]) / self.std[c];
                                }
                            }
                        }
                        pos_rows[k * w..][..w].copy_from_slice(&table[(py * pw + px) * w..][..w]);
                        rc[2 * k] = py as i32;
                        rc[2 * k + 1] = px as i32;
                        k += 1;
                    }
                }
            }
        }
        let gpu = &self.gpu;
        let pad = n + 64;
        let ff = self.ffp;
        let xp = floats(gpu, &patches)?;
        let posb = floats(gpu, &pos_rows)?;
        let rcb = upload(gpu, bytes_of(&rc))?;
        let h = zeros(gpu, pad * w)?;
        let xn = zeros(gpu, pad * w)?;
        let qkv = zeros(gpu, pad * 3 * w)?;
        let kb = zeros(gpu, pad * w)?;
        let vb = zeros(gpu, pad * w)?;
        let att = zeros(gpu, pad * w)?;
        let tmp = zeros(gpu, pad * w)?;
        let up = zeros(gpu, pad * ff.max(m * m * w))?;
        let cells = n / (m * m);
        let out = zeros(gpu, (cells + 64) * self.out_width)?;
        let dim = w / self.heads;
        let mut pass = Pass::new(&self.o);
        let pa = &mut pass;
        // Patch embedding (an f32 product on matrices), its bias, the positions.
        if !pa.mm_f32(&self.patch_w, w, pd, &xp, 0, pd, &h, 0, w, n) {
            return Err("gpu_unsupported");
        }
        pa.ew(13, n * w, &h, 0, &self.patch_b, 0, &h, 0, f32::from_bits(w as u32));
        pa.ew(6, n * w, &posb, 0, &posb, 0, &h, 0, 1.0);
        for b in &self.blocks {
            pa.layernorm(&h, &xn, &b.ln1.0, &b.ln1.1, w, n, self.eps);
            pa.mvt(&b.qkv, &xn, 0, w, &qkv, 0, 3 * w, n);
            pa.ew(13, n * 3 * w, &qkv, 0, &b.qkv_b, 0, &qkv, 0, f32::from_bits((3 * w) as u32));
            pa.rope_vision(&qkv, 0, 3 * w, &rcb, self.heads, dim, n, 10000.0);
            pa.indep();
            pa.rope_vision(&qkv, w, 3 * w, &rcb, self.heads, dim, n, 10000.0);
            pa.copy(w, n, &qkv, w, 3 * w, &kb, 0, w);
            pa.indep();
            pa.copy(w, n, &qkv, 2 * w, 3 * w, &vb, 0, w);
            pa.attend_all(&qkv, 3 * w, &kb, &vb, &att, w, self.heads, dim, n);
            pa.mvt(&b.o, &att, 0, w, &tmp, 0, w, n);
            pa.ew(13, n * w, &tmp, 0, &b.o_b, 0, &tmp, 0, f32::from_bits(w as u32));
            pa.ew(6, n * w, &tmp, 0, &tmp, 0, &h, 0, 1.0);
            pa.layernorm(&h, &xn, &b.ln2.0, &b.ln2.1, w, n, self.eps);
            pa.mvt(&b.up, &xn, 0, w, &up, 0, ff, n);
            // (Columns past the up rows stay zero: their bias is zero, gelu(0) = 0.)
            pa.ew(13, n * ff, &up, 0, &b.up_b, 0, &up, 0, f32::from_bits(ff as u32));
            pa.ew(14, n * ff, &up, 0, &up, 0, &up, 0, 0.0);
            pa.mvt(&b.down, &up, 0, ff, &tmp, 0, w, n);
            pa.ew(13, n * w, &tmp, 0, &b.down_b, 0, &tmp, 0, f32::from_bits(w as u32));
            pa.ew(6, n * w, &tmp, 0, &tmp, 0, &h, 0, 1.0);
        }
        pa.layernorm(&h, &xn, &self.post_ln.0, &self.post_ln.1, w, n, self.eps);
        // The merger: each cell's m*m consecutive rows as one row.
        let mw = m * m * w;
        pa.mvt(&self.mm0, &xn, 0, mw, &up, 0, mw, cells);
        pa.ew(13, cells * mw, &up, 0, &self.mm0_b, 0, &up, 0, f32::from_bits(mw as u32));
        pa.ew(14, cells * mw, &up, 0, &up, 0, &up, 0, 0.0);
        pa.mvt(&self.mm2, &up, 0, mw, &out, 0, self.out_width, cells);
        pa.ew(13, cells * self.out_width, &out, 0, &self.mm2_b, 0, &out, 0, f32::from_bits(self.out_width as u32));
        pass.run(gpu)?;
        drop(pass);
        let rb = gpu.readback((cells * self.out_width * 4) as u64)?;
        let mut rows = vec![0f32; cells * self.out_width];
        gpu.read_floats(&out, 0, &rb, &mut rows)?;
        Ok(Encoded { rows, nx: pw / m, ny: ph / m })
    }
}
