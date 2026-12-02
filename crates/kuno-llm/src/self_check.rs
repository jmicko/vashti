//! The startup known-answer check of the device and its driver for the language engine:
//! the products every model leans on, for the weight formats Kuno's models use, against the
//! CPU's exact answer. A driver that computes wrongly (as Mesa 26.3 once did for the image
//! engine) then stops the worker with `gpu_driver_check_failed` instead of writing nonsense.
use kuno_image::engine::gpu::{Buffer, Gpu, bytes_of};
use kuno_text::TensorType;

use crate::ops::{Ops, Pass};
use crate::quant::{self, QMat};
use crate::{Matrix, Result};

const ROWS: usize = 256;
const COLS: usize = 512;
/// Tokens of the batched products (cooperative matrices take 16 or more).
const BATCH: usize = 32;

/// Deterministic noise.
struct Noise(u64);
impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

/// A `ROWS` x `COLS` matrix of format `dtype`: noise, with each block's scales set to small
/// finite values (so every bit pattern of the rest is a valid weight).
fn matrix(dtype: TensorType, noise: &mut Noise) -> Matrix {
    let (values, bytes) = quant::block(dtype);
    let row_bytes = COLS / values * bytes;
    let mut data: Vec<u8> = (0..ROWS * row_bytes).map(|_| noise.next() as u8).collect();
    // The f16 scale fields (0x2118 ~ 0.0026, 0x1C00 ~ 0.0039).
    let scales: &[usize] = match dtype {
        TensorType::Q4K => &[0, 2],
        TensorType::Q6K => &[208],
        _ => &[0],
    };
    for block in data.chunks_mut(bytes) {
        for (i, &at) in scales.iter().enumerate() {
            block[at..at + 2].copy_from_slice(&if i == 0 { 0x2118u16 } else { 0x1C00 }.to_le_bytes());
        }
    }
    Matrix { dtype, rows: ROWS, cols: COLS, row_bytes, bytes: data }
}

/// The largest difference from `want`, relative to its largest magnitude.
fn error(got: &[f32], want: &[f32]) -> f64 {
    let scale = want.iter().map(|v| v.abs() as f64).fold(0.0, f64::max).max(1e-9);
    got.iter()
        .zip(want)
        .map(|(a, b)| if a.is_finite() { ((a - b) as f64).abs() / scale } else { f64::INFINITY })
        .fold(0.0, f64::max)
}

/// Runs the check on `gpu` (`ops` made for it): Q8_0, Q4_K, Q6_K and IQ3_S products for one
/// token, a few tokens, and a batch (cooperative matrices, and llama.cpp's kernels where the
/// device has them).
pub fn self_check(gpu: &Gpu, ops: &Ops) -> Result<()> {
    if measure(gpu, ops)? <= 1.0 { Ok(()) } else { Err("gpu_driver_check_failed") }
}

/// The check's worst error as a fraction of what it allows (above 1 fails; NaN as infinity).
pub fn measure(gpu: &Gpu, ops: &Ops) -> Result<f64> {
    measure_with(gpu, ops, false)
}

/// `measure`; with `corrupt`, the device's copy of each matrix has one byte changed (the
/// check must then fail).
fn measure_with(gpu: &Gpu, ops: &Ops, corrupt: bool) -> Result<f64> {
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    let x: Vec<f32> = (0..BATCH * COLS).map(|_| noise.unit()).collect();
    let xb = quant::upload(gpu, bytes_of(&x))?;
    // q8_1 copies of the inputs (144 bytes per 128 values).
    let xq = gpu.buffer((BATCH * COLS / 128 * 144) as u64)?;
    let readback = gpu.readback((BATCH.next_multiple_of(64) * ROWS * 4) as u64)?;
    let mut worst: f64 = 0.0;
    for dtype in [TensorType::Q8_0, TensorType::Q4K, TensorType::Q6K, TensorType::Iq3S] {
        let m = matrix(dtype, &mut noise);
        let want: Vec<Vec<f32>> = (0..BATCH).map(|t| m.matvec(&x[t * COLS..][..COLS])).collect();
        let qm = if corrupt {
            let mut bad = Matrix { bytes: m.bytes.clone(), ..m };
            bad.bytes[m.row_bytes * 7 + 40] ^= 0x5a;
            QMat::upload(gpu, &bad, 1)?
        } else {
            QMat::upload(gpu, &m, 1)?
        };
        let out = |tokens: usize| gpu.buffer((tokens.next_multiple_of(64) * ROWS * 4) as u64);
        let (one, few, many, int8, coop) = (out(1)?, out(4)?, out(BATCH)?, out(1)?, out(BATCH)?);
        let mut p = Pass::new(ops);
        p.mv(&qm, 0, &xb, 0, &one, 0, false);
        p.mvt(&qm, &xb, 0, COLS, &few, 0, ROWS, 4);
        p.mvt(&qm, &xb, 0, COLS, &many, 0, ROWS, BATCH);
        p.quantize_q8(&xb, &xq, BATCH * COLS);
        let has_int8 = p.mv_q8(&qm, &xq, &int8, 0, false);
        let has_coop = p.mm_cm(&qm, &xb, &coop, ROWS, BATCH);
        p.run(gpu)?;
        let read = |b: &Buffer, tokens: usize| -> Result<Vec<f32>> {
            let mut v = vec![0f32; tokens * ROWS];
            gpu.read_floats(b, 0, &readback, &mut v)?;
            Ok(v)
        };
        let all = |got: &[f32], tokens: usize| (0..tokens).map(|t| error(&got[t * ROWS..][..ROWS], &want[t])).fold(0.0, f64::max);
        // Full-precision paths: tight. Half-precision or 8-bit inputs: looser, still far from
        // what a broken product gives (errors of order 1).
        worst = worst.max(error(&read(&one, 1)?, &want[0]) / 1e-3);
        worst = worst.max(all(&read(&few, 4)?, 4) / 1e-3);
        worst = worst.max(all(&read(&many, BATCH)?, BATCH) / 3e-2);
        if has_int8 {
            worst = worst.max(error(&read(&int8, 1)?, &want[0]) / 3e-2);
        }
        if has_coop {
            worst = worst.max(all(&read(&coop, BATCH)?, BATCH) / 3e-2);
        }
        if worst.is_nan() {
            worst = f64::INFINITY;
        }
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    /// Needs an Intel GPU: `cargo test -p kuno-llm --release self_check -- --ignored`.
    #[test]
    #[ignore]
    fn passes_and_catches_corruption() {
        let gpu = kuno_image::engine::gpu::Gpu::open(kuno_image::engine::gpu::Select::Vendor(0x8086)).unwrap();
        let ops = crate::ops::Ops::new(&gpu).unwrap();
        assert!(super::measure_with(&gpu, &ops, false).unwrap() <= 1.0);
        assert!(super::measure_with(&gpu, &ops, true).unwrap() > 1.0);
    }
}
