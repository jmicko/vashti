//! DeepSeek-OCR's vision encoder (DeepEncoder) as Unlimited-SVG uses it, on the device: one
//! 2048x2048 view (no tiles) through SAM ViT-B (16-pixel patches: 128x128 tokens; windows of
//! 14 with decomposed relative positions, four global blocks; the neck and two stride-2
//! convolutions to 32x32x1024), then CLIP-L over those features as its patch embeddings (plus
//! the class token), the two concatenated per cell (CLIP's 1024, SAM's 1024) and projected
//! to the language model's width. `rows` lays the cells out as the model takes them: each row
//! of 32 cells then `image_newline`, then `view_seperator` (1057 rows).
//!
//! Position tables are resized on the host as PyTorch does (`F.interpolate`: bicubic with
//! antialias for the absolute positions, linear for the global blocks' relative ones).
use kuno_image::engine::gpu::{Buffer, Gpu, Kernel, bytes_of};

use crate::ops::{Ops, Pass};
use crate::quant::{QMat, upload};
use crate::{Gguf, Result};

/// The input's side, SAM's patch and its grid.
pub const SIDE: usize = 2048;
const PATCH: usize = 16;
const GRID: usize = SIDE / PATCH;
const TOKENS: usize = GRID * GRID;
const SAM_W: usize = 768;
const HEADS_SAM: usize = 12;
const WINDOW: usize = 14;
const WINDOWS: usize = GRID.div_ceil(WINDOW);
const WIN_ROWS: usize = WINDOWS * WINDOWS * WINDOW * WINDOW;
const GLOBAL: [usize; 4] = [2, 5, 8, 11];
const NECK: usize = 256;
/// The features' grid (after two stride-2 convolutions) and width.
pub const CELLS: usize = 32;
const FEAT: usize = 1024;
const CLIP_W: usize = 1024;
const HEADS_CLIP: usize = 16;
const PAD: usize = 64;
const NONE: u32 = u32::MAX;

fn zeros(gpu: &Gpu, n: usize) -> Result<Buffer> {
    upload(gpu, bytes_of(&vec![0f32; n.max(4)]))
}

/// PyTorch's antialiased bicubic taps (`_upsample_bicubic2d_aa`, align_corners false): per
/// output index its first input index and normalized weights.
fn taps_aa(input: usize, output: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = input as f64 / output as f64;
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let inv = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let filter = |x: f64| {
        let (a, x) = (-0.5, x.abs());
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    };
    (0..output)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            let lo = ((center - support + 0.5) as i64).max(0) as usize;
            let hi = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let w: Vec<f64> = (lo..hi).map(|j| filter((j as f64 - center + 0.5) * inv)).collect();
            let total: f64 = w.iter().sum();
            (lo, w.iter().map(|v| (v / total) as f32).collect())
        })
        .collect()
}

/// A [s][s][c] grid resized to [t][t][c] (bicubic, antialias: width first, then height).
pub fn resize_bicubic_aa(src: &[f32], s: usize, t: usize, c: usize) -> Vec<f32> {
    let taps = taps_aa(s, t);
    let mut wide = vec![0f32; s * t * c];
    for y in 0..s {
        for (x, (lo, w)) in taps.iter().enumerate() {
            let out = &mut wide[(y * t + x) * c..][..c];
            for (k, wk) in w.iter().enumerate() {
                let row = &src[(y * s + lo + k) * c..][..c];
                out.iter_mut().zip(row).for_each(|(o, v)| *o += wk * v);
            }
        }
    }
    let mut out = vec![0f32; t * t * c];
    for (y, (lo, w)) in taps.iter().enumerate() {
        for x in 0..t {
            let o = &mut out[(y * t + x) * c..][..c];
            for (k, wk) in w.iter().enumerate() {
                let row = &wide[((lo + k) * t + x) * c..][..c];
                o.iter_mut().zip(row).for_each(|(o, v)| *o += wk * v);
            }
        }
    }
    out
}

/// Rows [n][dim] resized to [m][dim] (linear, align_corners false).
pub fn resize_linear(src: &[f32], n: usize, m: usize, dim: usize) -> Vec<f32> {
    let scale = n as f32 / m as f32;
    let mut out = Vec::with_capacity(m * dim);
    for i in 0..m {
        let x = (scale * (i as f32 + 0.5) - 0.5).max(0.0);
        let i0 = (x as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        let l = x - i0 as f32;
        out.extend((0..dim).map(|d| (1.0 - l) * src[i0 * dim + d] + l * src[i1 * dim + d]));
    }
    out
}

/// A conv weight [out][in][k][k] as rows [out][k][k][in] (the im2col rows' order).
fn conv_rows(w: &[f32], out: usize, inp: usize, k: usize) -> Vec<f32> {
    let mut r = vec![0f32; w.len()];
    for o in 0..out {
        for i in 0..inp {
            for t in 0..k * k {
                r[(o * k * k + t) * inp + i] = w[(o * inp + i) * k * k + t];
            }
        }
    }
    r
}

/// Python's round (halves to even), as Pillow's ImageOps uses it.
fn round_even(x: f64) -> usize {
    let r = x.round();
    (if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }) as usize
}

/// Where a width x height picture lands on the square canvas (Pillow's ImageOps.pad, centered):
/// its resized size and offset, [x, y, width, height].
pub fn content_box(width: usize, height: usize) -> [usize; 4] {
    let (w, h) = if width > height {
        (SIDE, round_even(height as f64 / width as f64 * SIDE as f64).max(1))
    } else if height > width {
        (round_even(width as f64 / height as f64 * SIDE as f64).max(1), SIDE)
    } else {
        (SIDE, SIDE)
    };
    [round_even((SIDE - w) as f64 * 0.5), round_even((SIDE - h) as f64 * 0.5), w, h]
}

/// The gray the canvas is padded with (the normalization's mean, as the reference pads).
const PAD_GRAY: u8 = 127;

/// Image tokens a picture becomes (32 rows of 32 cells and a newline, then the separator).
pub const IMAGE_TOKENS: usize = CELLS * (CELLS + 1) + 1;

fn reader(bytes: &[u8]) -> Result<image::ImageReader<std::io::Cursor<&[u8]>>> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().map_err(|_| "vision_image_invalid")?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    limits.max_alloc = Some(512 << 20);
    reader.limits(limits);
    Ok(reader)
}

/// Where a picture lands on the canvas ([x, y, width, height], canvas pixels), from its
/// header (its size, turned by its EXIF orientation); nothing decoded.
pub fn picture_box(bytes: &[u8]) -> Result<[usize; 4]> {
    use image::ImageDecoder;
    use image::metadata::Orientation::*;
    let mut decoder = reader(bytes)?.into_decoder().map_err(|_| "vision_image_invalid")?;
    let (w, h) = decoder.dimensions();
    let turned = matches!(decoder.orientation().unwrap_or(NoTransforms), Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH);
    let (w, h) = if turned { (h, w) } else { (w, h) };
    if w == 0 || h == 0 {
        return Err("vision_image_invalid");
    }
    Ok(content_box(w as usize, h as usize))
}

/// A picture (PNG, JPEG, WebP, GIF, BMP) on the canvas, as Baidu's recipe prepares it: turned
/// upright by its EXIF orientation, transparency flattened onto white (Pillow's paste
/// arithmetic), fitted into the canvas with Pillow's bicubic resampling and centered on gray.
/// Returns the canvas (RGB bytes, SIDE x SIDE) and where the picture is on it.
pub fn prepare(bytes: &[u8]) -> Result<(Vec<u8>, [usize; 4])> {
    use image::ImageDecoder;
    let mut decoder = reader(bytes)?.into_decoder().map_err(|_| "vision_image_invalid")?;
    let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = image::DynamicImage::from_decoder(decoder).map_err(|_| "vision_image_invalid")?;
    img.apply_orientation(orientation);
    let (w, h) = (img.width() as usize, img.height() as usize);
    let rgb: Vec<u8> = if img.color().has_alpha() {
        // Pillow: out = DIV255(white * (255 - a) + c * a).
        let div255 = |v: u32| {
            let t = v + 128;
            (((t >> 8) + t) >> 8) as u8
        };
        img.to_rgba8().pixels().flat_map(|p| {
            let a = u32::from(p[3]);
            [0, 1, 2].map(|c| div255(255 * (255 - a) + u32::from(p[c]) * a))
        }).collect()
    } else {
        img.to_rgb8().into_raw()
    };
    drop(img);
    let b = content_box(w, h);
    let fitted = if (w, h) == (b[2], b[3]) { rgb } else { crate::vision::resize_bicubic(&rgb, w, h, b[2], b[3]) };
    let mut canvas = vec![PAD_GRAY; SIDE * SIDE * 3];
    for y in 0..b[3] {
        canvas[((b[1] + y) * SIDE + b[0]) * 3..][..b[2] * 3].copy_from_slice(&fitted[y * b[2] * 3..][..b[2] * 3]);
    }
    Ok((canvas, b))
}

/// A canvas's pixels as the encoder takes them: [3][SIDE][SIDE], normalized to [-1, 1].
pub fn normalize(canvas: &[u8]) -> Vec<f32> {
    let mut pixels = vec![0f32; 3 * SIDE * SIDE];
    for (i, px) in canvas.chunks_exact(3).enumerate().take(SIDE * SIDE) {
        for c in 0..3 {
            pixels[c * SIDE * SIDE + i] = (f32::from(px[c]) / 255.0 - 0.5) / 0.5;
        }
    }
    pixels
}

/// The im2col source rows of a 3x3 convolution (padding 1) of a side x side grid at `stride`:
/// per output cell its nine taps (row-major), NONE outside.
fn im2col(side: usize, stride: usize) -> Vec<u32> {
    let out = side / stride;
    let mut idx = Vec::with_capacity(out * out * 9);
    for oy in 0..out {
        for ox in 0..out {
            for ky in 0..3 {
                for kx in 0..3 {
                    let (iy, ix) = ((oy * stride + ky) as i64 - 1, (ox * stride + kx) as i64 - 1);
                    let inside = iy >= 0 && ix >= 0 && (iy as usize) < side && (ix as usize) < side;
                    idx.push(if inside { (iy as usize * side + ix as usize) as u32 } else { NONE });
                }
            }
        }
    }
    idx
}

struct Lin {
    w: QMat,
    b: Buffer,
}

struct Norm {
    g: Buffer,
    b: Buffer,
}

struct SamBlock {
    n1: Norm,
    qkv: Lin,
    proj: Lin,
    n2: Norm,
    lin1: Lin,
    lin2: Lin,
    /// Relative position tables [2g - 1][64] (resized to the grid for the global blocks).
    rh: Buffer,
    rw: Buffer,
    global: bool,
}

struct ClipBlock {
    n1: Norm,
    qkv: Lin,
    out: Lin,
    n2: Norm,
    fc1: Lin,
    fc2: Lin,
}

/// The encoder's stages for one image (the projected cells; SAM's and CLIP's outputs).
pub struct Stages {
    pub sam: Vec<f32>,
    pub clip: Vec<f32>,
    pub proj: Vec<f32>,
}

pub struct SvgVision {
    gpu: Gpu,
    o: Ops,
    gather: Kernel,
    relpos: Kernel,
    relattn: Kernel,
    patch_w: QMat,
    patch_b: Buffer,
    pos: Buffer,
    sam: Vec<SamBlock>,
    neck0: QMat,
    neck1: Norm,
    neck2: QMat,
    neck3: Norm,
    net2: QMat,
    net3: QMat,
    cls: Buffer,
    clip_pos: Buffer,
    pre: Norm,
    clip: Vec<ClipBlock>,
    proj: Lin,
    pub newline: Vec<f32>,
    pub separator: Vec<f32>,
    pub width: usize,
    win_in: Buffer,
    win_out: Buffer,
    col1: Buffer,
    col2: Buffer,
    col3: Buffer,
}

impl SvgVision {
    pub fn new(g: &Gguf, gpu: Gpu) -> Result<Self> {
        let o = Ops::new(&gpu)?;
        let k = |spv: &[u8], b, c| gpu.kernel(spv, b, c, None);
        let reader = g.file.positional_reader().map_err(|_| "model_read_failed")?;
        let vec = |name: &str| -> Result<Vec<f32>> { g.vector(name) };
        let buf = |v: &[f32]| upload(&gpu, bytes_of(v));
        // An f32 matrix of `rows` rows (the convolutions, as rows of their kernels).
        let f32_mat = |v: &[f32], rows: usize| -> Result<QMat> { Ok(QMat { kind: 0, rows, cols: v.len() / rows, experts: 1, buffer: upload(&gpu, bytes_of(v))? }) };
        let lin = |name: &str| -> Result<Lin> {
            Ok(Lin { w: QMat::load(&gpu, g, &reader, &[&format!("{name}.weight")])?, b: buf(&vec(&format!("{name}.bias"))?)? })
        };
        let norm = |name: &str| -> Result<Norm> { Ok(Norm { g: buf(&vec(&format!("{name}.weight"))?)?, b: buf(&vec(&format!("{name}.bias"))?)? }) };
        let pos = vec("sam.pos_embed")?;
        let src = ((pos.len() / SAM_W) as f64).sqrt() as usize;
        let pos = if src == GRID { pos } else { resize_bicubic_aa(&pos, src, GRID, SAM_W) };
        let mut sam = Vec::new();
        for i in 0..12 {
            let p = format!("sam.blocks.{i}");
            let global = GLOBAL.contains(&i);
            let side = if global { GRID } else { WINDOW };
            let table = |which: &str| -> Result<Buffer> {
                let t = vec(&format!("{p}.attn.rel_pos_{which}"))?;
                let n = t.len() / 64;
                buf(&if n == 2 * side - 1 { t } else { resize_linear(&t, n, 2 * side - 1, 64) })
            };
            sam.push(SamBlock {
                n1: norm(&format!("{p}.norm1"))?,
                qkv: lin(&format!("{p}.attn.qkv"))?,
                proj: lin(&format!("{p}.attn.proj"))?,
                n2: norm(&format!("{p}.norm2"))?,
                lin1: lin(&format!("{p}.mlp.lin1"))?,
                lin2: lin(&format!("{p}.mlp.lin2"))?,
                rh: table("h")?,
                rw: table("w")?,
                global,
            });
        }
        let cpos = vec("clip.embeddings.position_embedding.weight")?;
        let csrc = ((cpos.len() / CLIP_W - 1) as f64).sqrt() as usize;
        let mut clip_pos = cpos[..CLIP_W].to_vec();
        clip_pos.extend(resize_bicubic_aa(&cpos[CLIP_W..], csrc, CELLS, CLIP_W));
        let clip = (0..24)
            .map(|i| {
                let p = format!("clip.blk.{i}");
                Ok(ClipBlock {
                    n1: norm(&format!("{p}.layer_norm1"))?,
                    qkv: lin(&format!("{p}.self_attn.qkv_proj"))?,
                    out: lin(&format!("{p}.self_attn.out_proj"))?,
                    n2: norm(&format!("{p}.layer_norm2"))?,
                    fc1: lin(&format!("{p}.mlp.fc1"))?,
                    fc2: lin(&format!("{p}.mlp.fc2"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // Window partition (with the padding's zero rows) and back.
        let mut win_in = Vec::with_capacity(WIN_ROWS);
        let mut win_out = vec![0u32; TOKENS];
        for wy in 0..WINDOWS {
            for wx in 0..WINDOWS {
                for y in 0..WINDOW {
                    for x in 0..WINDOW {
                        let (gy, gx) = (wy * WINDOW + y, wx * WINDOW + x);
                        if gy < GRID && gx < GRID {
                            win_out[gy * GRID + gx] = win_in.len() as u32;
                            win_in.push((gy * GRID + gx) as u32);
                        } else {
                            win_in.push(NONE);
                        }
                    }
                }
            }
        }
        let u = |v: &[u32]| upload(&gpu, bytes_of(v));
        let proj = lin("proj")?;
        Ok(Self {
            gather: k(include_bytes!("../shaders/svg/gather.spv"), 3, 2)?,
            relpos: k(include_bytes!("../shaders/svg/relpos.spv"), 4, 5)?,
            relattn: k(include_bytes!("../shaders/svg/relattn.spv"), 3, 8)?,
            patch_w: f32_mat(&vec("sam.patch_embed.proj.weight")?, SAM_W)?,
            patch_b: buf(&vec("sam.patch_embed.proj.bias")?)?,
            pos: buf(&pos)?,
            sam,
            neck0: f32_mat(&vec("sam.neck.0.weight")?, NECK)?,
            neck1: norm("sam.neck.1")?,
            neck2: f32_mat(&conv_rows(&vec("sam.neck.2.weight")?, NECK, NECK, 3), NECK)?,
            neck3: norm("sam.neck.3")?,
            net2: f32_mat(&conv_rows(&vec("sam.net_2.weight")?, 512, NECK, 3), 512)?,
            net3: f32_mat(&conv_rows(&vec("sam.net_3.weight")?, FEAT, 512, 3), FEAT)?,
            cls: buf(&vec("clip.embeddings.class_embedding")?)?,
            clip_pos: buf(&clip_pos)?,
            pre: norm("clip.pre_layrnorm")?,
            clip,
            width: proj.w.rows,
            proj,
            newline: vec("image_newline")?,
            separator: vec("view_seperator")?,
            win_in: u(&win_in)?,
            win_out: u(&win_out)?,
            col1: u(&im2col(GRID, 1))?,
            col2: u(&im2col(GRID, 2))?,
            col3: u(&im2col(GRID / 2, 2))?,
            o,
            gpu,
        })
    }

    /// Rows of `idx` gathered from x (width values each) into y.
    fn gather<'a>(&'a self, p: &mut Pass<'a>, x: &'a Buffer, idx: &'a Buffer, y: &'a Buffer, width: usize, rows: usize) {
        let g = (rows * width).div_ceil(256) as u32;
        p.op(&self.gather, vec![x, idx, y], vec![width as u32, (rows * width) as u32], [g.min(65535), g.div_ceil(65535), 1]);
    }

    /// y = W x + b for `t` rows.
    fn linear<'a>(p: &mut Pass<'a>, l: &'a Lin, x: &'a Buffer, y: &'a Buffer, t: usize) {
        p.mvt(&l.w, x, 0, l.w.cols, y, 0, l.w.rows, t);
        p.ew(13, l.w.rows * t, y, 0, &l.b, 0, y, 0, f32::from_bits(l.w.rows as u32));
    }

    /// Attention of `batch` sequences of gh x gw tokens (q|k|v rows in `qkv`) into `out`,
    /// with the relative positions (tables rh, rw) when given.
    #[allow(clippy::too_many_arguments)]
    fn attend<'a>(&'a self, p: &mut Pass<'a>, qkv: &'a Buffer, rel: Option<(&'a Buffer, &'a Buffer, &'a Buffer)>, out: &'a Buffer, heads: usize, batch: usize, gh: usize, gw: usize) {
        let l = gh * gw;
        let stride = 3 * heads * 64;
        if let Some((rh, rw, r)) = rel {
            let n = batch * heads * l * (gh + gw);
            let g = n.div_ceil(256) as u32;
            p.op(&self.relpos, vec![qkv, rh, rw, r], vec![gh as u32, gw as u32, heads as u32, stride as u32, n as u32], [g.min(65535), g.div_ceil(65535), 1]);
        }
        let r = rel.map_or(qkv, |x| x.2);
        p.op(
            &self.relattn,
            vec![qkv, r, out],
            vec![l as u32, gh as u32, gw as u32, heads as u32, stride as u32, (heads * 64) as u32, rel.is_some() as u32, 0.125f32.to_bits()],
            [l.div_ceil(64) as u32, heads as u32, batch as u32],
        );
    }

    /// The encoder's stages for `pixels` ([3][SIDE][SIDE], normalized to [-1, 1]).
    pub fn stages(&self, pixels: &[f32]) -> Result<Stages> {
        if pixels.len() != 3 * SIDE * SIDE {
            return Err("native_image_invalid");
        }
        let gpu = &self.gpu;
        // Patches as rows (channel, y, x: the patch weight's order).
        let pd = 3 * PATCH * PATCH;
        let mut patches = vec![0f32; TOKENS * pd];
        for (t, row) in patches.chunks_exact_mut(pd).enumerate() {
            let (py, px) = (t / GRID * PATCH, t % GRID * PATCH);
            for c in 0..3 {
                for ky in 0..PATCH {
                    let src = &pixels[(c * SIDE + py + ky) * SIDE + px..][..PATCH];
                    row[(c * PATCH + ky) * PATCH..][..PATCH].copy_from_slice(src);
                }
            }
        }
        let xp = upload(gpu, bytes_of(&patches))?;
        drop(patches);
        let rows = WIN_ROWS + PAD;
        let h = zeros(gpu, (TOKENS + PAD) * SAM_W)?;
        let xn = zeros(gpu, (TOKENS + PAD) * SAM_W)?;
        let xw = zeros(gpu, rows * SAM_W)?;
        let qkv = zeros(gpu, rows * 3 * SAM_W)?;
        let att = zeros(gpu, rows * SAM_W)?;
        let att2 = zeros(gpu, (TOKENS + PAD) * SAM_W)?;
        let tmp = zeros(gpu, (TOKENS + PAD) * SAM_W)?;
        let up = zeros(gpu, (TOKENS + PAD) * 4 * SAM_W)?;
        let rel = zeros(gpu, (HEADS_SAM * TOKENS * 2 * GRID).max(WINDOWS * WINDOWS * HEADS_SAM * WINDOW * WINDOW * 2 * WINDOW))?;
        let col = zeros(gpu, (TOKENS + PAD) * 9 * NECK)?;
        let n0 = zeros(gpu, (TOKENS + PAD) * NECK)?;
        let n1 = zeros(gpu, (TOKENS + PAD) * NECK)?;
        let s2 = zeros(gpu, (TOKENS / 4 + PAD) * 512)?;
        let sam = zeros(gpu, (CELLS * CELLS + PAD) * FEAT)?;
        let c0 = zeros(gpu, (CELLS * CELLS + 1 + PAD) * CLIP_W)?;
        let c1 = zeros(gpu, (CELLS * CELLS + 1 + PAD) * CLIP_W)?;
        let cq = zeros(gpu, (CELLS * CELLS + 1 + PAD) * 3 * CLIP_W)?;
        let ca = zeros(gpu, (CELLS * CELLS + 1 + PAD) * CLIP_W)?;
        let cu = zeros(gpu, (CELLS * CELLS + 1 + PAD) * 4 * CLIP_W)?;
        let feat = zeros(gpu, (CELLS * CELLS + PAD) * (CLIP_W + FEAT))?;
        let out = zeros(gpu, (CELLS * CELLS + PAD) * self.width)?;
        let mut pass = Pass::new(&self.o);
        let p = &mut pass;
        p.label("sam patches");
        p.mvt(&self.patch_w, &xp, 0, pd, &h, 0, SAM_W, TOKENS);
        p.ew(13, TOKENS * SAM_W, &h, 0, &self.patch_b, 0, &h, 0, f32::from_bits(SAM_W as u32));
        p.ew(6, TOKENS * SAM_W, &self.pos, 0, &self.pos, 0, &h, 0, 1.0);
        for b in &self.sam {
            p.label("sam attention");
            p.layernorm(&h, &xn, &b.n1.g, &b.n1.b, SAM_W, TOKENS, 1e-6);
            if b.global {
                Self::linear(p, &b.qkv, &xn, &qkv, TOKENS);
                self.attend(p, &qkv, Some((&b.rh, &b.rw, &rel)), &att2, HEADS_SAM, 1, GRID, GRID);
            } else {
                self.gather(p, &xn, &self.win_in, &xw, SAM_W, WIN_ROWS);
                Self::linear(p, &b.qkv, &xw, &qkv, WIN_ROWS);
                self.attend(p, &qkv, Some((&b.rh, &b.rw, &rel)), &att, HEADS_SAM, WINDOWS * WINDOWS, WINDOW, WINDOW);
                self.gather(p, &att, &self.win_out, &att2, SAM_W, TOKENS);
            }
            Self::linear(p, &b.proj, &att2, &tmp, TOKENS);
            p.ew(6, TOKENS * SAM_W, &tmp, 0, &tmp, 0, &h, 0, 1.0);
            p.label("sam mlp");
            p.layernorm(&h, &xn, &b.n2.g, &b.n2.b, SAM_W, TOKENS, 1e-6);
            Self::linear(p, &b.lin1, &xn, &up, TOKENS);
            p.ew(15, TOKENS * 4 * SAM_W, &up, 0, &up, 0, &up, 0, 0.0);
            Self::linear(p, &b.lin2, &up, &tmp, TOKENS);
            p.ew(6, TOKENS * SAM_W, &tmp, 0, &tmp, 0, &h, 0, 1.0);
        }
        p.label("sam neck");
        p.mvt(&self.neck0, &h, 0, SAM_W, &n0, 0, NECK, TOKENS);
        p.layernorm(&n0, &n1, &self.neck1.g, &self.neck1.b, NECK, TOKENS, 1e-6);
        self.gather(p, &n1, &self.col1, &col, NECK, TOKENS * 9);
        p.mvt(&self.neck2, &col, 0, 9 * NECK, &n0, 0, NECK, TOKENS);
        p.layernorm(&n0, &n1, &self.neck3.g, &self.neck3.b, NECK, TOKENS, 1e-6);
        self.gather(p, &n1, &self.col2, &col, NECK, TOKENS / 4 * 9);
        p.mvt(&self.net2, &col, 0, 9 * NECK, &s2, 0, 512, TOKENS / 4);
        self.gather(p, &s2, &self.col3, &col, 512, CELLS * CELLS * 9);
        p.mvt(&self.net3, &col, 0, 9 * 512, &sam, 0, FEAT, CELLS * CELLS);
        // CLIP over SAM's cells (after its class token), the positions, its pre-norm.
        p.label("clip");
        let ct = CELLS * CELLS + 1;
        p.copy(CLIP_W, 1, &self.cls, 0, 0, &c0, 0, 0);
        p.copy(FEAT, CELLS * CELLS, &sam, 0, FEAT, &c0, CLIP_W, CLIP_W);
        p.ew(6, ct * CLIP_W, &self.clip_pos, 0, &self.clip_pos, 0, &c0, 0, 1.0);
        p.layernorm(&c0, &c1, &self.pre.g, &self.pre.b, CLIP_W, ct, 1e-5);
        for b in &self.clip {
            p.layernorm(&c1, &ca, &b.n1.g, &b.n1.b, CLIP_W, ct, 1e-5);
            Self::linear(p, &b.qkv, &ca, &cq, ct);
            self.attend(p, &cq, None, &ca, HEADS_CLIP, 1, 1, ct);
            Self::linear(p, &b.out, &ca, &c0, ct);
            p.ew(6, ct * CLIP_W, &c0, 0, &c0, 0, &c1, 0, 1.0);
            p.layernorm(&c1, &ca, &b.n2.g, &b.n2.b, CLIP_W, ct, 1e-5);
            Self::linear(p, &b.fc1, &ca, &cu, ct);
            p.ew(16, ct * 4 * CLIP_W, &cu, 0, &cu, 0, &cu, 0, 0.0);
            Self::linear(p, &b.fc2, &cu, &c0, ct);
            p.ew(6, ct * CLIP_W, &c0, 0, &c0, 0, &c1, 0, 1.0);
        }
        p.label("projector");
        let w2 = CLIP_W + FEAT;
        p.copy(CLIP_W, CELLS * CELLS, &c1, CLIP_W, CLIP_W, &feat, 0, w2);
        p.copy(FEAT, CELLS * CELLS, &sam, 0, FEAT, &feat, CLIP_W, w2);
        Self::linear(p, &self.proj, &feat, &out, CELLS * CELLS);
        pass.run(gpu)?;
        let read = |b: &Buffer, n: usize| -> Result<Vec<f32>> {
            let rb = gpu.readback((n * 4) as u64)?;
            let mut v = vec![0f32; n];
            gpu.read_floats(b, 0, &rb, &mut v)?;
            Ok(v)
        };
        Ok(Stages { sam: read(&sam, CELLS * CELLS * FEAT)?, clip: read(&c1, ct * CLIP_W)?, proj: read(&out, CELLS * CELLS * self.width)? })
    }

    /// A prepared canvas (`prepare`) as the language model's image rows.
    pub fn encode_canvas(&self, canvas: &[u8]) -> Result<crate::vision::Encoded> {
        if canvas.len() != SIDE * SIDE * 3 {
            return Err("vision_image_invalid");
        }
        let s = self.stages(&normalize(canvas))?;
        Ok(crate::vision::Encoded { rows: self.rows(&s.proj), nx: IMAGE_TOKENS, ny: 1 })
    }

    /// The language model's image rows from the projected cells: each row of cells, then
    /// the newline; the separator last.
    pub fn rows(&self, proj: &[f32]) -> Vec<f32> {
        let w = self.width;
        let mut rows = Vec::with_capacity((CELLS * (CELLS + 1) + 1) * w);
        for y in 0..CELLS {
            rows.extend_from_slice(&proj[y * CELLS * w..][..CELLS * w]);
            rows.extend_from_slice(&self.newline);
        }
        rows.extend_from_slice(&self.separator);
        rows
    }
}
