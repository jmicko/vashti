//! Weights on the device in their GGUF formats, exactly as stored (`shaders/quant.glsl`
//! reads any block at any 2-byte alignment; llama.cpp's kernels read the same bytes).
use kuno_image::engine::gpu::{Buffer, Gpu, Kernel, Step, bytes_of};
use kuno_text::TensorType;

use crate::{Matrix, Result};

/// Values per block, and bytes per block (f32, f16 and bf16 in blocks of 32).
pub fn block(dtype: TensorType) -> (usize, usize) {
    match dtype {
        TensorType::F32 => (32, 128),
        TensorType::F16 | TensorType::Bf16 => (32, 64),
        other => (other.block_elements() as usize, other.block_bytes() as usize),
    }
}

/// Bytes per row of `cols` values.
pub fn row_bytes(dtype: TensorType, cols: usize) -> usize {
    let (values, bytes) = block(dtype);
    cols / values * bytes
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
    /// The tensors `names` (rows stacked; one format and width) read from the file straight
    /// into the upload's staging memory (positional reads: callers may load in parallel).
    pub fn load(gpu: &Gpu, g: &crate::Gguf, reader: &kuno_text::gguf::PositionalReader<'_>, names: &[&str]) -> Result<Self> {
        let views = names.iter().map(|n| g.file.tensor(n).ok_or("model_tensor_missing")).collect::<Result<Vec<_>>>()?;
        let first = views.first().ok_or("model_tensor_missing")?.info();
        let (dtype, cols) = (first.dtype(), first.row_len() as usize);
        let mut rows = 0;
        let mut total = 0;
        for v in &views {
            let i = v.info();
            if i.dtype() != dtype || i.row_len() as usize != cols {
                return Err("model_file_invalid");
            }
            rows += i.row_count() as usize;
            total += i.byte_len() as usize;
        }
        let buffer = gpu.filled(total.max(4).next_multiple_of(4) as u64, |out| {
            let mut at = 0;
            for v in &views {
                let n = v.info().byte_len() as usize;
                reader.read_range_direct(*v, 0, &mut out[at..at + n]).map_err(|_| "model_read_failed")?;
                at += n;
            }
            out[at..].fill(0);
            Ok(())
        })?;
        Ok(Self { kind: dtype.gguf_id(), rows, cols, experts: 1, buffer })
    }
    pub fn upload(gpu: &Gpu, m: &Matrix, experts: usize) -> Result<Self> {
        Ok(Self {
            kind: m.dtype.gguf_id(),
            rows: m.rows / experts,
            cols: m.cols,
            experts,
            buffer: upload(gpu, &m.bytes)?,
        })
    }
    /// qmv's split flags: a whole workgroup per row for few rows; 2 or 4 subgroups per row
    /// while the matrix would give the device few workgroups.
    fn split(&self) -> u32 {
        let tasks = self.cols / 32;
        if self.rows < WIDE_ROWS {
            2
        } else if self.rows < 2048 && tasks >= 64 {
            4 << 16
        } else if self.rows < 4096 && tasks >= 32 {
            2 << 16
        } else {
            0
        }
    }
    /// Bytes per row.
    pub fn row_bytes(&self) -> usize {
        row_bytes(TensorType::from_gguf_id(self.kind).unwrap(), self.cols)
    }
    /// `qmv`'s constants: rows `rows` of expert `expert`, x at float `x_off`, y at `y_off`.
    pub fn constants(&self, expert: usize, x_off: usize, y_off: usize, add: bool) -> [u32; 9] {
        [
            self.rows as u32,
            self.cols as u32,
            self.kind,
            x_off as u32,
            y_off as u32,
            (expert * self.rows * self.row_bytes() / 4) as u32,
            add as u32 | self.split(),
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
        let spr = (constants[6] >> 16) & 15;
        if spr > 1 {
            return (128 / self.lanes / spr) as usize;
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
