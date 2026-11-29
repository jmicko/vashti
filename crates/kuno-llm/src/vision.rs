//! Vision encoders (mmproj GGUF): an image becomes rows the language model reads in place of
//! its image tokens. Two kinds:
//! - Qwen-VL (`clip.projector_type = qwen3vl_merger`), as llama.cpp's
//!   tools/mtmd/models/qwen3vl.cpp: patches (the two temporal kernels summed for a still image)
//!   in 2x2-merge order, a learned position table resized bilinearly (align corners), blocks of
//!   LN / attention with 2-D rotary / LN / GELU MLP, a final LN, and the merger (4 tokens ->
//!   one, GELU MLP) into the language model's width.
//! - GLM 5.3 Flash (`glm5v`, llama.cpp's `glm5next`), as transformers' modeling_glm5_next.py:
//!   the same patches (14 px) without a position table, blocks of RMS norm / attention (per-head
//!   RMS norms on q and k, then the 2-D rotary) / RMS norm / clamped SwiGLU, a final RMS norm,
//!   a 2x2 convolution (one product over each cell's four rows), and the merger: linear,
//!   LayerNorm, GELU (erf), clamped SwiGLU.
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

/// A normalization: LayerNorm (weight, bias) or RMS norm (weight).
enum Norm {
    Layer(Buffer, Buffer),
    Rms(Buffer),
}

/// A block's MLP: GELU (tanh) up/down, or clamped SwiGLU (gate and up rows written side by
/// side, their biases as one [gate | up] row).
enum Mlp {
    Gelu { up: QMat, up_b: Buffer, down: QMat, down_b: Buffer },
    Swiglu { gate: QMat, up: QMat, gu_b: Buffer, down: QMat, down_b: Buffer },
}

struct Block {
    ln1: Norm,
    qkv: QMat,
    qkv_b: Buffer,
    /// Per-head RMS norms of q and k (GLM).
    qk_norm: Option<(Buffer, Buffer)>,
    o: QMat,
    o_b: Buffer,
    ln2: Norm,
    mlp: Mlp,
}

/// What follows the blocks (and the kind's own inputs).
enum Kind {
    Qwen {
        /// The learned position table [grid][grid][width] (host: resized per image).
        positions: Vec<f32>,
        grid: usize,
        mm0: QMat,
        mm0_b: Buffer,
        mm2: QMat,
        mm2_b: Buffer,
    },
    Glm {
        /// The 2x2 convolution as rows over a cell's four rows ([dy][dx][width]), its bias.
        down: QMat,
        down_b: Buffer,
        fc: QMat,
        norm: (Buffer, Buffer),
        gate: QMat,
        up: QMat,
        mdown: QMat,
    },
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
    /// The patch length (3 * patch * patch) padded to a multiple of 128 (the f32 product's tile).
    pdp: usize,
    /// Patch kernel (both temporal kernels summed) [width][pdp] and bias.
    patch_w: Buffer,
    patch_b: Buffer,
    blocks: Vec<Block>,
    post_ln: Norm,
    kind: Kind,
    /// The SwiGLU clamp (GLM's), and the model's own image token bounds.
    limit: f32,
    min_tokens: usize,
    max_tokens: usize,
}

/// An image's encoder output: rows of `out_width`, row i at merged cell (x = i % nx, y = i / nx).
pub struct Encoded {
    pub rows: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
}

/// The sizes a picture is encoded at: the canvas (sides multiples of patch * merge) and the
/// picture's own resized size within it (the rest padded black, at the right and bottom).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub canvas: (usize, usize),
    pub content: (usize, usize),
}

impl Encoder {
    pub fn new(g: &Gguf, gpu: Gpu) -> Result<Self> {
        let u = |k: &str| g.meta(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or("model_file_invalid");
        let fl = |k: &str| match g.meta(k) {
            Some(kuno_text::MetadataValue::Float(f)) => Some(*f as f32),
            _ => None,
        };
        let proj = match g.meta("clip.projector_type") {
            Some(kuno_text::MetadataValue::String(s)) => s.clone(),
            _ => String::new(),
        };
        let glm = match proj.as_str() {
            "qwen3vl_merger" => false,
            "glm5v" | "glm5next" => true,
            _ => return Err("vision_projector_unsupported"),
        };
        let width = u("clip.vision.embedding_length")?;
        let heads = u("clip.vision.attention.head_count")?;
        let patch = u("clip.vision.patch_size")?;
        let merge = u("clip.vision.spatial_merge_size").unwrap_or(2);
        let out_width = u("clip.vision.projection_dim")?;
        let layers = u("clip.vision.block_count")?;
        let eps = fl("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6);
        let limit = if glm { fl("clip.vision.swiglu_clamp").or_else(|| fl("clip.vision.swiglu_limit")).ok_or("model_file_invalid")? } else { 0.0 };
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
        let dim = width / heads.max(1);
        if width % heads != 0 || dim % 4 != 0 || (glm && dim % 32 != 0) {
            return Err("vision_projector_unsupported");
        }
        // The model's own bounds (pixels per frame), in image tokens.
        let area = (patch * merge).pow(2);
        let min_tokens = u("clip.vision.image_min_pixels").map(|p| p.div_ceil(area)).unwrap_or(1);
        let max_tokens = u("clip.vision.image_max_pixels").map(|p| p / area).unwrap_or(usize::MAX);
        let o = Ops::new(&gpu)?;
        let mat = |name: &str| -> Result<QMat> { QMat::upload(&gpu, &g.matrix(name)?, 1) };
        let vec = |name: &str| -> Result<Buffer> { floats(&gpu, &g.vector(name)?) };
        // Patch kernels [out][c][ky][kx] (ggml ne: kx, ky, c, out), the temporal pair summed,
        // rows padded to a multiple of 128.
        let pd = 3 * patch * patch;
        let pdp = pd.next_multiple_of(128);
        let k0 = g.vector("v.patch_embd.weight")?;
        let k1 = if g.has("v.patch_embd.weight.1") { g.vector("v.patch_embd.weight.1")? } else { vec![0.0; k0.len()] };
        if k0.len() != width * pd || k1.len() != k0.len() {
            return Err("model_file_invalid");
        }
        let mut pw = vec![0f32; width * pdp];
        for r in 0..width {
            for i in 0..pd {
                pw[r * pdp + i] = k0[r * pd + i] + k1[r * pd + i];
            }
        }
        // The feed-forward width padded to a multiple of 64 (zero columns and bias).
        let ff = g.matrix("v.blk.0.ffn_up.weight")?.rows;
        let ffp = if glm { ff } else { ff.next_multiple_of(64) };
        if glm && ff % 32 != 0 {
            return Err("vision_projector_unsupported");
        }
        let norm = |name: &str| -> Result<Norm> {
            let b = name.replace(".weight", ".bias");
            if g.has(&b) { Ok(Norm::Layer(vec(name)?, vec(&b)?)) } else { Ok(Norm::Rms(vec(name)?)) }
        };
        let blocks = (0..layers)
            .map(|l| {
                let b = |s: &str| format!("v.blk.{l}.{s}");
                let mlp = if glm {
                    let mut gu = g.vector(&b("ffn_gate.bias"))?;
                    gu.extend(g.vector(&b("ffn_up.bias"))?);
                    Mlp::Swiglu { gate: mat(&b("ffn_gate.weight"))?, up: mat(&b("ffn_up.weight"))?, gu_b: floats(&gpu, &gu)?, down: mat(&b("ffn_down.weight"))?, down_b: vec(&b("ffn_down.bias"))? }
                } else {
                    let mut up_b = g.vector(&b("ffn_up.bias"))?;
                    up_b.resize(ffp, 0.0);
                    Mlp::Gelu {
                        up: mat(&b("ffn_up.weight"))?,
                        up_b: floats(&gpu, &up_b)?,
                        down: QMat::upload(&gpu, &pad_cols(g.matrix(&b("ffn_down.weight"))?, ffp)?, 1)?,
                        down_b: vec(&b("ffn_down.bias"))?,
                    }
                };
                Ok(Block {
                    ln1: norm(&b("ln1.weight"))?,
                    qkv: mat(&b("attn_qkv.weight"))?,
                    qkv_b: vec(&b("attn_qkv.bias"))?,
                    qk_norm: if g.has(&b("attn_q_norm.weight")) { Some((vec(&b("attn_q_norm.weight"))?, vec(&b("attn_k_norm.weight"))?)) } else { None },
                    o: mat(&b("attn_out.weight"))?,
                    o_b: vec(&b("attn_out.bias"))?,
                    ln2: norm(&b("ln2.weight"))?,
                    mlp,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if blocks.iter().any(|b| b.qk_norm.is_some() != glm) {
            return Err("vision_projector_unsupported");
        }
        let kind = if glm {
            // The convolution's kernel (ggml ne: kx, ky, width, out) as rows over a cell's four
            // rows in merge order: column (ky * m + kx) * width + c.
            let k = g.vector("mm.patch_merger.weight")?;
            let mw = merge * merge * width;
            if k.len() != mw * out_width {
                return Err("model_file_invalid");
            }
            let mut rows = vec![0f32; out_width * mw];
            for o in 0..out_width {
                for c in 0..width {
                    for ky in 0..merge {
                        for kx in 0..merge {
                            rows[o * mw + (ky * merge + kx) * width + c] = k[o * mw + (c * merge + ky) * merge + kx];
                        }
                    }
                }
            }
            let down = crate::Matrix { dtype: kuno_text::TensorType::F32, rows: out_width, cols: mw, row_bytes: mw * 4, bytes: bytes_of(&rows).to_vec() };
            Kind::Glm {
                down: QMat::upload(&gpu, &down, 1)?,
                down_b: vec("mm.patch_merger.bias")?,
                fc: mat("mm.model.fc.weight")?,
                norm: (vec("mm.post_norm.weight")?, vec("mm.post_norm.bias")?),
                gate: mat("mm.gate.weight")?,
                up: mat("mm.up.weight")?,
                mdown: mat("mm.down.weight")?,
            }
        } else {
            let positions = g.vector("v.position_embd.weight")?;
            let grid = ((positions.len() / width) as f64).sqrt() as usize;
            if grid * grid * width != positions.len() {
                return Err("model_file_invalid");
            }
            Kind::Qwen { positions, grid, mm0: mat("mm.0.weight")?, mm0_b: vec("mm.0.bias")?, mm2: mat("mm.2.weight")?, mm2_b: vec("mm.2.bias")? }
        };
        Ok(Self {
            patch_w: floats(&gpu, &pw)?,
            patch_b: vec("v.patch_embd.bias")?,
            post_ln: norm("v.post_ln.weight")?,
            kind,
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
            pdp,
            limit,
            min_tokens,
            max_tokens,
        })
    }

    /// The image token text of the language models this encoder serves.
    pub fn image_token_text(&self) -> &'static str {
        match self.kind {
            Kind::Qwen { .. } => "<|image_pad|>",
            Kind::Glm { .. } => "<|image|>",
        }
    }

    /// The position table resized bilinearly (align corners) to ph x pw: [ph][pw][width].
    fn resized_positions(&self, ph: usize, pw: usize) -> Vec<f32> {
        let Kind::Qwen { positions, grid, .. } = &self.kind else { return Vec::new() };
        let (g, w) = (*grid, self.width);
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
                let at = |yy: usize, xx: usize| &positions[(yy * g + xx) * w..][..w];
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

    fn norm<'a>(&self, pa: &mut Pass<'a>, nm: &'a Norm, x: &'a Buffer, y: &'a Buffer, w: usize, n: usize) {
        match nm {
            Norm::Layer(g, b) => pa.layernorm(x, y, g, b, w, n, self.eps),
            Norm::Rms(g) => pa.rmsnorm(x, 0, w, y, 0, w, g, w, n, 0, self.eps, 1),
        }
    }

    /// Encodes an RGB image (rows of width*3 bytes; width and height multiples of patch*merge).
    pub fn encode(&self, rgb: &[u8], width: usize, height: usize) -> Result<Encoded> {
        let (p, m, w) = (self.patch, self.merge, self.width);
        if width % (p * m) != 0 || height % (p * m) != 0 || rgb.len() != width * height * 3 || width == 0 || height == 0 {
            return Err("vision_image_invalid");
        }
        let (pw, ph) = (width / p, height / p);
        let n = pw * ph;
        let (pd, pdp) = (3 * p * p, self.pdp);
        let qwen = matches!(self.kind, Kind::Qwen { .. });
        // Patches in merge order (cells row-major, then the 2x2 inside), normalized; their
        // positions (row, column) and position-table rows in the same order.
        let table = self.resized_positions(ph, pw);
        let mut patches = vec![0f32; n * pdp];
        let mut pos_rows = vec![0f32; if qwen { n * w } else { 0 }];
        let mut rc = vec![0i32; 2 * n];
        let mut k = 0;
        for y2 in 0..ph / m {
            for x2 in 0..pw / m {
                for dy in 0..m {
                    for dx in 0..m {
                        let (py, px) = (y2 * m + dy, x2 * m + dx);
                        let dst = &mut patches[k * pdp..][..pd];
                        for c in 0..3 {
                            for ky in 0..p {
                                for kx in 0..p {
                                    let v = rgb[((py * p + ky) * width + px * p + kx) * 3 + c] as f32 / 255.0;
                                    dst[(c * p + ky) * p + kx] = (v - self.mean[c]) / self.std[c];
                                }
                            }
                        }
                        if qwen {
                            pos_rows[k * w..][..w].copy_from_slice(&table[(py * pw + px) * w..][..w]);
                        }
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
        // Heads padded to a multiple of 32 (zeros: the same products) for flash2's matrices.
        let dim = w / self.heads;
        let dp = dim.next_multiple_of(32);
        let wp = self.heads * dp;
        let qb = zeros(gpu, pad * wp)?;
        let kb = zeros(gpu, pad * wp)?;
        let vb = zeros(gpu, pad * wp)?;
        // (GLM: keys normed and rotated in f32 first, then their halves here.)
        let kh = if qwen { zeros(gpu, 4)? } else { zeros(gpu, pad * wp)? };
        let attp = zeros(gpu, pad * wp)?;
        let att = zeros(gpu, pad * w)?;
        let tmp = zeros(gpu, pad * w)?;
        let up = zeros(gpu, pad * if qwen { ff.max(m * m * w) } else { 2 * ff })?;
        let act = zeros(gpu, if qwen { 4 } else { pad * ff })?;
        let cells = n / (m * m);
        let out = zeros(gpu, (cells + 64) * self.out_width)?;
        let mut pass = Pass::new(&self.o);
        let pa = &mut pass;
        // Patch embedding (an f32 product on matrices), its bias, the positions.
        pa.label("patches");
        if !pa.mm_f32(&self.patch_w, w, pdp, &xp, 0, pdp, &h, 0, w, n) {
            return Err("gpu_unsupported");
        }
        pa.ew(13, n * w, &h, 0, &self.patch_b, 0, &h, 0, f32::from_bits(w as u32));
        if qwen {
            pa.ew(6, n * w, &posb, 0, &posb, 0, &h, 0, 1.0);
        }
        // (Keys and values as halves on flash2: half the reads.)
        let kv16 = self.o.flash2.is_some() && std::env::var_os("KUNO_LLM_VISION_KV32").is_none();
        // (KUNO_LLM_VISION_LAYERS: the first blocks only, a reference check's bisection.)
        let used = std::env::var("KUNO_LLM_VISION_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(self.blocks.len());
        for b in self.blocks.iter().take(used) {
            pa.label("norms");
            self.norm(pa, &b.ln1, &h, &xn, w, n);
            pa.label("qkv");
            pa.mvt(&b.qkv, &xn, 0, w, &qkv, 0, 3 * w, n);
            pa.ew(13, n * 3 * w, &qkv, 0, &b.qkv_b, 0, &qkv, 0, f32::from_bits((3 * w) as u32));
            pa.label("rope + copies");
            let keys = if let Some((qn, kn)) = &b.qk_norm {
                // (dim == dp here.) q and k to their own rows, RMS-normed per head, rotated.
                pa.copy(w, n, &qkv, 0, 3 * w, &qb, 0, w);
                pa.indep();
                pa.copy(w, n, &qkv, w, 3 * w, &kb, 0, w);
                pa.indep();
                if kv16 {
                    pa.copy_half(w, n, &qkv, 2 * w, 3 * w, &vb, 0, w);
                } else {
                    pa.copy(w, n, &qkv, 2 * w, 3 * w, &vb, 0, w);
                }
                pa.rmsnorm(&qb, 0, dim, &qb, 0, dim, qn, dim, n * self.heads, 0, self.eps, 1);
                pa.indep();
                pa.rmsnorm(&kb, 0, dim, &kb, 0, dim, kn, dim, n * self.heads, 0, self.eps, 1);
                pa.rope_vision(&qb, 0, w, &rcb, self.heads, dim, n, 10000.0);
                pa.indep();
                pa.rope_vision(&kb, 0, w, &rcb, self.heads, dim, n, 10000.0);
                if kv16 {
                    pa.copy_half(w, n, &kb, 0, w, &kh, 0, w);
                    &kh
                } else {
                    &kb
                }
            } else {
                pa.rope_vision(&qkv, 0, 3 * w, &rcb, self.heads, dim, n, 10000.0);
                pa.indep();
                pa.rope_vision(&qkv, w, 3 * w, &rcb, self.heads, dim, n, 10000.0);
                // (Copies of one group run together; the step after waits for all of them.)
                for (i, dst) in [&qb, &kb, &vb].into_iter().enumerate() {
                    for hd in 0..self.heads {
                        if i + hd > 0 {
                            pa.indep();
                        }
                        if i > 0 && kv16 {
                            pa.copy_half(dim, n, &qkv, i * w + hd * dim, 3 * w, dst, hd * dp, wp);
                        } else {
                            pa.copy(dim, n, &qkv, i * w + hd * dim, 3 * w, dst, hd * dp, wp);
                        }
                    }
                }
                &kb
            };
            pa.label("attention");
            pa.attend_all(&qb, wp, keys, &vb, &attp, wp, self.heads, dp, dim, n, kv16);
            if dp == dim {
                pa.copy(w, n, &attp, 0, wp, &att, 0, w);
            } else {
                for hd in 0..self.heads {
                    if hd > 0 {
                        pa.indep();
                    }
                    pa.copy(dim, n, &attp, hd * dp, wp, &att, hd * dim, w);
                }
            }
            pa.label("o");
            pa.mvt(&b.o, &att, 0, w, &tmp, 0, w, n);
            pa.ew(13, n * w, &tmp, 0, &b.o_b, 0, &tmp, 0, f32::from_bits(w as u32));
            pa.ew(6, n * w, &tmp, 0, &tmp, 0, &h, 0, 1.0);
            pa.label("norms");
            self.norm(pa, &b.ln2, &h, &xn, w, n);
            pa.label("mlp");
            match &b.mlp {
                Mlp::Gelu { up: upm, up_b, down, down_b } => {
                    pa.mvt(upm, &xn, 0, w, &up, 0, ff, n);
                    // (Columns past the up rows stay zero: their bias is zero, gelu(0) = 0.)
                    pa.ew(13, n * ff, &up, 0, up_b, 0, &up, 0, f32::from_bits(ff as u32));
                    pa.ew(14, n * ff, &up, 0, &up, 0, &up, 0, 0.0);
                    pa.mvt(down, &up, 0, ff, &tmp, 0, w, n);
                    pa.ew(13, n * w, &tmp, 0, down_b, 0, &tmp, 0, f32::from_bits(w as u32));
                }
                Mlp::Swiglu { gate, up: upm, gu_b, down, down_b } => {
                    pa.mvt(gate, &xn, 0, w, &up, 0, 2 * ff, n);
                    pa.indep();
                    pa.mvt(upm, &xn, 0, w, &up, ff, 2 * ff, n);
                    pa.ew(13, n * 2 * ff, &up, 0, gu_b, 0, &up, 0, f32::from_bits((2 * ff) as u32));
                    pa.glu(&up, &act, ff, n, self.limit);
                    pa.mvt(down, &act, 0, ff, &tmp, 0, w, n);
                    pa.ew(13, n * w, &tmp, 0, down_b, 0, &tmp, 0, f32::from_bits(w as u32));
                }
            }
            pa.ew(6, n * w, &tmp, 0, &tmp, 0, &h, 0, 1.0);
        }
        self.norm(pa, &self.post_ln, &h, &xn, w, n);
        // The merger: each cell's m*m consecutive rows as one row.
        pa.label("merger");
        let mw = m * m * w;
        let ow = self.out_width;
        // (Merger scratch for GLM: the cell rows and the SwiGLU's.)
        let glm_bufs = match &self.kind {
            Kind::Glm { gate, .. } => {
                let mff = gate.rows;
                Some((zeros(gpu, (cells + 64) * ow)?, zeros(gpu, (cells + 64) * ow)?, zeros(gpu, (cells + 64) * 2 * mff)?, zeros(gpu, (cells + 64) * mff)?, mff))
            }
            _ => None,
        };
        match (&self.kind, &glm_bufs) {
            (Kind::Qwen { mm0, mm0_b, mm2, mm2_b, .. }, _) => {
                pa.mvt(mm0, &xn, 0, mw, &up, 0, mw, cells);
                pa.ew(13, cells * mw, &up, 0, mm0_b, 0, &up, 0, f32::from_bits(mw as u32));
                pa.ew(14, cells * mw, &up, 0, &up, 0, &up, 0, 0.0);
                pa.mvt(mm2, &up, 0, mw, &out, 0, ow, cells);
                pa.ew(13, cells * ow, &out, 0, mm2_b, 0, &out, 0, f32::from_bits(ow as u32));
            }
            (Kind::Glm { down, down_b, fc, norm, gate, up: upm, mdown }, Some((t1, t2, gu, mact, mff))) => {
                let mff = *mff;
                pa.mvt(down, &xn, 0, mw, t1, 0, ow, cells);
                pa.ew(13, cells * ow, t1, 0, down_b, 0, t1, 0, f32::from_bits(ow as u32));
                pa.mvt(fc, t1, 0, ow, t2, 0, ow, cells);
                pa.layernorm(t2, t1, &norm.0, &norm.1, ow, cells, 1e-5);
                pa.ew(15, cells * ow, t1, 0, t1, 0, t1, 0, 0.0);
                pa.mvt(gate, t1, 0, ow, gu, 0, 2 * mff, cells);
                pa.indep();
                pa.mvt(upm, t1, 0, ow, gu, mff, 2 * mff, cells);
                pa.glu(gu, mact, mff, cells, self.limit);
                pa.mvt(mdown, mact, 0, mff, &out, 0, ow, cells);
            }
            _ => return Err("vision_projector_unsupported"),
        }
        pass.run(gpu)?;
        drop(pass);
        let rb = gpu.readback((cells * ow * 4) as u64)?;
        let mut rows = vec![0f32; cells * ow];
        gpu.read_floats(&out, 0, &rb, &mut rows)?;
        Ok(Encoded { rows, nx: pw / m, ny: ph / m })
    }
}

/// Decodes a picture (JPEG, PNG, WebP, GIF, BMP) to RGB (rows of width*3 bytes), within limits
/// (at most `max_side` pixels a side, decoded size bounded).
pub fn decode_image(bytes: &[u8], max_side: u32) -> Result<(Vec<u8>, usize, usize)> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().map_err(|_| "vision_image_invalid")?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(max_side);
    limits.max_image_height = Some(max_side);
    limits.max_alloc = Some(512 << 20);
    reader.limits(limits);
    let img = reader.decode().map_err(|_| "vision_image_invalid")?.to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok((img.into_raw(), w, h))
}

/// The size a picture is encoded at (transformers' smart_resize, as llama.cpp's
/// calc_size_preserved_ratio): sides rounded to multiples of `align`, then scaled to keep the
/// pixel count within [min_pixels, max_pixels].
pub fn target_size(width: usize, height: usize, align: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    let a = align as f32;
    let round = |x: f32| ((x / a).round() as usize) * align;
    let ceil = |x: f32| ((x / a).ceil() as usize) * align;
    let floor = |x: f32| ((x / a).floor() as usize) * align;
    let (w, h) = (width as f32, height as f32);
    let (mut wb, mut hb) = (round(w).max(align), round(h).max(align));
    if wb * hb > max_pixels {
        let beta = (h * w / max_pixels as f32).sqrt();
        hb = floor(h / beta).max(align);
        wb = floor(w / beta).max(align);
    } else if wb * hb < min_pixels {
        let beta = (min_pixels as f32 / (h * w)).sqrt();
        hb = ceil(h * beta);
        wb = ceil(w * beta);
    }
    (wb, hb)
}

/// Pillow's bicubic resampling (a = -0.5, separable, 22-bit fixed point), as llama.cpp's
/// mtmd-image.cpp resize_pillow: what the models' image processors use.
pub fn resize_bicubic(src: &[u8], width: usize, height: usize, out_w: usize, out_h: usize) -> Vec<u8> {
    const PRECISION: u32 = 32 - 8 - 2;
    fn filter(x: f64) -> f64 {
        let x = x.abs();
        let a = -0.5;
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    }
    // Per output pixel: first input index, count, fixed-point weights (ksize each).
    fn weights(insize: usize, outsize: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
        let scale = insize as f64 / outsize as f64;
        let filterscale = scale.max(1.0);
        let support = 2.0 * filterscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let mut bounds = Vec::with_capacity(outsize);
        let mut k = vec![0i32; outsize * ksize];
        let mut pre = vec![0f64; ksize];
        for xx in 0..outsize {
            let center = (xx as f64 + 0.5) * scale;
            let ss = 1.0 / filterscale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(insize as i64) as usize - xmin;
            let mut ww = 0.0;
            for x in 0..xmax {
                let w = filter((x as f64 + xmin as f64 - center + 0.5) * ss);
                pre[x] = w;
                ww += w;
            }
            for x in 0..ksize {
                let w = if x < xmax && ww != 0.0 { pre[x] / ww } else if x < xmax { pre[x] } else { 0.0 };
                let f = w * (1u64 << PRECISION) as f64;
                k[xx * ksize + x] = (f + if w < 0.0 { -0.5 } else { 0.5 }) as i32;
            }
            bounds.push((xmin, xmax));
        }
        (ksize, bounds, k)
    }
    let clip = |v: i32| (v >> PRECISION).clamp(0, 255) as u8;
    let half = 1i32 << (PRECISION - 1);
    let mut img = src.to_vec();
    let mut w = width;
    if out_w != width {
        let (ks, b, k) = weights(width, out_w);
        let mut out = vec![0u8; out_w * height * 3];
        for y in 0..height {
            let row = &img[y * w * 3..][..w * 3];
            for (xx, &(xmin, cnt)) in b.iter().enumerate() {
                let mut s = [half; 3];
                for x in 0..cnt {
                    let wgt = k[xx * ks + x];
                    for c in 0..3 {
                        s[c] += row[(xmin + x) * 3 + c] as i32 * wgt;
                    }
                }
                for c in 0..3 {
                    out[(y * out_w + xx) * 3 + c] = clip(s[c]);
                }
            }
        }
        img = out;
        w = out_w;
    }
    if out_h != height {
        let (ks, b, k) = weights(height, out_h);
        let rowe = w * 3;
        let mut out = vec![0u8; rowe * out_h];
        let mut acc = vec![0i32; rowe];
        for (yy, &(ymin, cnt)) in b.iter().enumerate() {
            acc.fill(half);
            for y in 0..cnt {
                let wgt = k[yy * ks + y];
                let row = &img[(ymin + y) * rowe..][..rowe];
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += v as i32 * wgt;
                }
            }
            for (o, &a) in out[yy * rowe..][..rowe].iter_mut().zip(&acc) {
                *o = clip(a);
            }
        }
        img = out;
    }
    img
}

impl Encoder {
    /// The sizes a width x height picture is encoded at, with between `min_tokens` and
    /// `max_tokens` image tokens (within the model's own bounds).
    pub fn plan(&self, width: usize, height: usize, min_tokens: usize, max_tokens: usize) -> Plan {
        let align = self.patch * self.merge;
        let area = align * align;
        let (lo, hi) = (min_tokens.max(self.min_tokens), max_tokens.min(self.max_tokens).max(min_tokens.max(self.min_tokens)));
        match self.kind {
            Kind::Qwen { .. } => {
                let t = target_size(width, height, align, lo * area, hi * area);
                Plan { canvas: t, content: t }
            }
            Kind::Glm { .. } => glm_plan(width, height, align, lo, hi),
        }
    }

    /// The image tokens a width x height picture becomes.
    pub fn cells(&self, width: usize, height: usize, min_tokens: usize, max_tokens: usize) -> usize {
        let a = self.patch * self.merge;
        let p = self.plan(width, height, min_tokens, max_tokens);
        (p.canvas.0 / a) * (p.canvas.1 / a)
    }

    /// A decoded picture brought to its encoding size (`plan`) and encoded.
    pub fn encode_picture(&self, rgb: &[u8], width: usize, height: usize, min_tokens: usize, max_tokens: usize) -> Result<Encoded> {
        let plan = self.plan(width, height, min_tokens, max_tokens);
        let (cw, ch) = plan.content;
        let (tw, th) = plan.canvas;
        let resized = if (cw, ch) == (width, height) { None } else { Some(resize_bicubic(rgb, width, height, cw, ch)) };
        let src = resized.as_deref().unwrap_or(rgb);
        if (cw, ch) == (tw, th) {
            return self.encode(src, tw, th);
        }
        // Padded black at the right and bottom.
        let mut canvas = vec![0u8; tw * th * 3];
        for y in 0..ch {
            canvas[y * tw * 3..][..cw * 3].copy_from_slice(&src[y * cw * 3..][..cw * 3]);
        }
        self.encode(&canvas, tw, th)
    }
}

/// GLM's sizes (transformers' Glm5NextImageProcessor): the canvas from its smart_resize
/// (sides rounded up to `align`, raised to `min_tokens` or searched down to fit `max_tokens`),
/// the picture scaled into it without enlarging (unless below `min_tokens`), the rest padded.
pub fn glm_plan(width: usize, height: usize, align: usize, min_tokens: usize, max_tokens: usize) -> Plan {
    let area = align * align;
    let (minp, maxp) = (min_tokens * area, max_tokens * area);
    let up = |v: usize| v.div_ceil(align) * align;
    let (h, w) = (height.max(1), width.max(1));
    let (mut ah, mut aw) = (up(h), up(w));
    if ah * aw < minp {
        let scale = (minp as f64 / (h * w) as f64).sqrt();
        ah = up(((h as f64 * scale).ceil() as usize).max(1));
        aw = up(((w as f64 * scale).ceil() as usize).max(1));
    }
    if ah * aw > maxp {
        // The tallest content height whose aligned sides fit.
        let (mut lo, mut hi) = (1usize, h);
        let (mut bh, mut bw) = (align, align);
        while lo <= hi {
            let c = (lo + hi) / 2;
            let cw = ((w as f64 * c as f64 / h as f64).floor() as usize).max(1);
            let (ch2, cw2) = (up(c), up(cw));
            if ch2 * cw2 <= maxp {
                (bh, bw) = (ch2, cw2);
                lo = c + 1;
            } else {
                hi = c - 1;
            }
        }
        (ah, aw) = (bh, bw);
    }
    let mut scale = (ah as f64 / h as f64).min(aw as f64 / w as f64);
    if h * w >= minp {
        scale = scale.min(1.0);
    }
    let ch = ((h as f64 * scale).floor() as usize).clamp(1, ah);
    let cw = ((w as f64 * scale).floor() as usize).clamp(1, aw);
    Plan { canvas: (aw, ah), content: (cw, ch) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm_plans_as_its_processor() {
        // A small picture: the canvas rounded up, the picture as it is.
        assert_eq!(glm_plan(300, 200, 28, 16, 8000), Plan { canvas: (308, 224), content: (300, 200) });
        // Too few tokens: enlarged.
        let p = glm_plan(50, 50, 28, 16, 8000);
        assert!(p.canvas.0 * p.canvas.1 >= 16 * 784 && p.content.0 > 50);
        // Too many: the largest aligned canvas within the budget, the picture scaled down.
        let p = glm_plan(4000, 3000, 28, 16, 1024);
        assert!(p.canvas.0 * p.canvas.1 <= 1024 * 784 && p.content.0 <= p.canvas.0 && p.content.1 <= p.canvas.1);
        assert_eq!(p.canvas.0 % 28, 0);
    }
}
