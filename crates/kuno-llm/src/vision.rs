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
        // Heads padded to a multiple of 32 (zeros: the same products) for flash2's matrices.
        let dim = w / self.heads;
        let dp = dim.next_multiple_of(32);
        let wp = self.heads * dp;
        let qb = zeros(gpu, pad * wp)?;
        let kb = zeros(gpu, pad * wp)?;
        let vb = zeros(gpu, pad * wp)?;
        let attp = zeros(gpu, pad * wp)?;
        let att = zeros(gpu, pad * w)?;
        let tmp = zeros(gpu, pad * w)?;
        let up = zeros(gpu, pad * ff.max(m * m * w))?;
        let cells = n / (m * m);
        let out = zeros(gpu, (cells + 64) * self.out_width)?;
        let mut pass = Pass::new(&self.o);
        let pa = &mut pass;
        // Patch embedding (an f32 product on matrices), its bias, the positions.
        pa.label("patches");
        if !pa.mm_f32(&self.patch_w, w, pd, &xp, 0, pd, &h, 0, w, n) {
            return Err("gpu_unsupported");
        }
        pa.ew(13, n * w, &h, 0, &self.patch_b, 0, &h, 0, f32::from_bits(w as u32));
        pa.ew(6, n * w, &posb, 0, &posb, 0, &h, 0, 1.0);
        for b in &self.blocks {
            pa.label("norms");
            pa.layernorm(&h, &xn, &b.ln1.0, &b.ln1.1, w, n, self.eps);
            pa.label("qkv");
            pa.mvt(&b.qkv, &xn, 0, w, &qkv, 0, 3 * w, n);
            pa.ew(13, n * 3 * w, &qkv, 0, &b.qkv_b, 0, &qkv, 0, f32::from_bits((3 * w) as u32));
            pa.label("rope + copies");
            pa.rope_vision(&qkv, 0, 3 * w, &rcb, self.heads, dim, n, 10000.0);
            pa.indep();
            pa.rope_vision(&qkv, w, 3 * w, &rcb, self.heads, dim, n, 10000.0);
            // (Copies of one group run together; the step after waits for all of them.)
            // (Keys and values as halves on flash2: half the reads.)
            let kv16 = self.o.flash2.is_some() && std::env::var_os("KUNO_LLM_VISION_KV32").is_none();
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
            pa.label("attention");
            pa.attend_all(&qb, wp, &kb, &vb, &attp, wp, self.heads, dp, dim, n, kv16);
            for hd in 0..self.heads {
                if hd > 0 {
                    pa.indep();
                }
                pa.copy(dim, n, &attp, hd * dp, wp, &att, hd * dim, w);
            }
            pa.label("o");
            pa.mvt(&b.o, &att, 0, w, &tmp, 0, w, n);
            pa.ew(13, n * w, &tmp, 0, &b.o_b, 0, &tmp, 0, f32::from_bits(w as u32));
            pa.ew(6, n * w, &tmp, 0, &tmp, 0, &h, 0, 1.0);
            pa.label("norms");
            pa.layernorm(&h, &xn, &b.ln2.0, &b.ln2.1, w, n, self.eps);
            pa.label("mlp");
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
        pa.label("merger");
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
    /// A decoded picture brought to its encoding size (aspect kept, sides multiples of
    /// patch * merge, between `min_tokens` and `max_tokens` image tokens) and encoded.
    pub fn encode_picture(&self, rgb: &[u8], width: usize, height: usize, min_tokens: usize, max_tokens: usize) -> Result<Encoded> {
        let align = self.patch * self.merge;
        let area = align * align;
        let (tw, th) = target_size(width, height, align, min_tokens * area, max_tokens * area);
        if (tw, th) == (width, height) {
            return self.encode(rgb, width, height);
        }
        self.encode(&resize_bicubic(rgb, width, height, tw, th), tw, th)
    }
}
