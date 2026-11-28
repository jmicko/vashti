//! Weights on the device in their GGUF formats (`shaders/quant.glsl` reads them): each block
//! as stored, padded at its end to whole words.
use kuno_image::engine::gpu::{Buffer, Gpu, Kernel, Step, bytes_of};
use kuno_text::TensorType;

use crate::{Matrix, Result};

/// Values per block, and words per padded block (f32, f16 and bf16 in blocks of 32).
pub fn block(dtype: TensorType) -> (usize, usize) {
    let values = match dtype {
        TensorType::F32 | TensorType::F16 | TensorType::Bf16 => 32,
        other => other.block_elements() as usize,
    };
    let bytes = match dtype {
        TensorType::F32 => 128,
        TensorType::F16 | TensorType::Bf16 => 64,
        other => other.block_bytes() as usize,
    };
    (values, bytes.div_ceil(4))
}


/// `m`'s bytes with each block padded to whole words.
pub fn padded(m: &Matrix) -> Vec<u8> {
    let (values, words) = block(m.dtype);
    let src = match m.dtype {
        TensorType::F32 => 128,
        TensorType::F16 | TensorType::Bf16 => 64,
        other => other.block_bytes() as usize,
    };
    assert!(m.cols.is_multiple_of(values));
    if src == words * 4 {
        return m.bytes.clone();
    }
    let blocks = m.bytes.len() / src;
    let mut out = vec![0u8; blocks * words * 4];
    for (b, chunk) in m.bytes.chunks_exact(src).enumerate() {
        out[b * words * 4..][..src].copy_from_slice(chunk);
    }
    out
}

/// The inverse of `padded`: padded rows of `dtype` back to GGUF bytes.
pub fn unpadded(dtype: TensorType, bytes: &[u8]) -> Vec<u8> {
    let (_, words) = block(dtype);
    let src = match dtype {
        TensorType::F32 => 128,
        TensorType::F16 | TensorType::Bf16 => 64,
        other => other.block_bytes() as usize,
    };
    if src == words * 4 {
        return bytes.to_vec();
    }
    let mut out = Vec::with_capacity(bytes.len() / (words * 4) * src);
    for b in bytes.chunks_exact(words * 4) {
        out.extend_from_slice(&b[..src]);
    }
    out
}

/// The magnitude grids of IQ2_S, IQ3_S and IQ3_XXS, as quant.glsl's tables.
pub fn tables(gpu: &Gpu) -> Result<Buffer> {
    let mut t: Vec<u32> = Vec::with_capacity(2048 + 512 + 256);
    for g in kuno_text::quant::IQ2_S_GRID {
        t.push(g as u32);
        t.push((g >> 32) as u32);
    }
    t.extend_from_slice(&kuno_text::quant::IQ3_S_GRID);
    t.extend_from_slice(&kuno_text::quant::IQ3_XXS_GRID);
    upload(gpu, bytes_of(&t))
}

pub fn upload(gpu: &Gpu, bytes: &[u8]) -> Result<Buffer> {
    let size = bytes.len().max(4).next_multiple_of(4);
    gpu.filled(size as u64, |out| {
        out[..bytes.len()].copy_from_slice(bytes);
        out[bytes.len()..].fill(0);
        Ok(())
    })
}

/// A weight on the device (`experts` stacked matrices of `rows` rows each).
pub struct QMat {
    pub kind: u32,
    pub rows: usize,
    pub cols: usize,
    pub experts: usize,
    pub buffer: Buffer,
}

impl QMat {
    pub fn upload(gpu: &Gpu, m: &Matrix, experts: usize) -> Result<Self> {
        Ok(Self {
            kind: m.dtype.gguf_id(),
            rows: m.rows / experts,
            cols: m.cols,
            experts,
            buffer: upload(gpu, &padded(m))?,
        })
    }
    /// Words per row.
    pub fn row_words(&self) -> usize {
        let (values, words) = block(TensorType::from_gguf_id(self.kind).unwrap());
        self.cols / values * words
    }
    /// `qmv`'s constants: rows `rows` of expert `expert`, x at float `x_off`, y at `y_off`.
    pub fn constants(&self, expert: usize, x_off: usize, y_off: usize, add: bool) -> [u32; 9] {
        [
            self.rows as u32,
            self.cols as u32,
            self.kind,
            x_off as u32,
            y_off as u32,
            (expert * self.rows * self.row_words()) as u32,
            add as u32 | if self.rows < WIDE_ROWS { 2 } else { 0 },
            0,
            0,
        ]
    }
}

/// Tokens a qmm workgroup takes (qmm.comp's TILE).
pub const QMM_TILE: usize = 32;

/// Matrices of fewer rows give each row a whole workgroup.
pub const WIDE_ROWS: usize = 256;

/// The product kernels.
pub struct Kernels {
    pub lanes: u32,
    pub qmv: Kernel,
    pub qmm: Kernel,
    /// Cooperative-matrix products (Intel Xe2's half-precision 8x16x16 shape), when the
    /// device has them.
    pub qmmc: Option<Kernel>,
    pub tables: Buffer,
}

impl Kernels {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let lanes = gpu.subgroup().unwrap_or(32).clamp(8, 128);
        Ok(Self {
            lanes,
            qmv: gpu.kernel(include_bytes!("../shaders/qmv.spv"), 4, 9, Some(lanes))?,
            qmm: gpu.kernel(include_bytes!("../shaders/qmm.spv"), 4, 10, Some(lanes))?,
            qmmc: if gpu.has_half8() && lanes == 16 && std::env::var("KUNO_LLM_NO_MMC").is_err() {
                Some(gpu.kernel(include_bytes!("../shaders/qmmc.spv"), 4, 9, Some(lanes))?)
            } else {
                None
            },
            tables: tables(gpu)?,
        })
    }
    /// qmm's constants: `qmv`'s for `tokens` inputs `x_stride` floats apart, outputs
    /// `y_stride` apart.
    pub fn batch(c: [u32; 9], tokens: usize, x_stride: usize, y_stride: usize) -> [u32; 10] {
        [c[0], c[1], c[2], c[3], c[4], c[5], c[6] & 1, tokens as u32, x_stride as u32, y_stride as u32]
    }
    /// A qmm step over `constants` (from `batch`).
    pub fn qmm<'a>(&'a self, buffers: &'a [&'a Buffer; 4], constants: &'a [u32; 10]) -> Step<'a> {
        let groups = constants[0].div_ceil(128 / self.lanes);
        Step {
            kernel: &self.qmm,
            buffers,
            constants,
            groups: [groups.min(65535), groups.div_ceil(65535), constants[7].div_ceil(QMM_TILE as u32)],
        }
    }
    /// Rows a qmv workgroup takes (qmv.comp's lanes per row).
    pub fn rows_per_group(&self, constants: &[u32; 9]) -> usize {
        if constants[6] & 2 != 0 {
            return 1;
        }
        let tasks = (constants[1] / 32).max(1);
        let lpr = tasks.next_power_of_two().min(self.lanes);
        (128 / lpr) as usize
    }
    /// A qmv step over `constants` (from `QMat::constants`).
    pub fn qmv<'a>(&'a self, buffers: &'a [&'a Buffer; 4], constants: &'a [u32; 9]) -> Step<'a> {
        let groups = constants[0].div_ceil(self.rows_per_group(constants) as u32);
        Step {
            kernel: &self.qmv,
            buffers,
            constants,
            groups: [groups.min(65535), groups.div_ceil(65535), 1],
        }
    }
}
