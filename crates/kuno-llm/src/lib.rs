//! Kuno's language-model engine: GGUF models of any supported architecture, on Vulkan
//! devices and the CPU. The weights' formats (`quant`) and the operations are shared; each
//! architecture (`arch`) describes how its blocks connect.
use std::path::Path;

use kuno_text::{GgufFile, GgufLimits, MetadataValue, TensorType};

pub mod arch {
    pub mod deepseek_ocr;
    pub mod glm5next;
    pub mod llama;
    pub mod qwen4exp;
}
pub mod cpu;
pub mod experts;
pub mod model;
pub mod ops;
pub mod quant;
pub mod sample;
pub mod svg_vision;
pub mod self_check;
pub mod vision;

pub type Result<T> = std::result::Result<T, &'static str>;

/// An opened GGUF model (one file or its shards).
pub struct Gguf {
    pub file: GgufFile,
    /// `general.architecture`: the prefix of the architecture's own metadata keys.
    pub arch: String,
}

impl Gguf {
    pub fn open<P: AsRef<Path>>(shards: &[P]) -> Result<Self> {
        let limits = GgufLimits {
            max_tensor_read_bytes: 1 << 36,
            ..GgufLimits::default()
        };
        let opened = if shards.len() == 1 { GgufFile::open(&shards[0], limits) } else { GgufFile::open_shards(shards, limits) };
        let file = opened.map_err(|e| {
            eprintln!("gguf: {e:?}");
            "model_file_invalid"
        })?;
        let arch = file
            .metadata()
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
            .ok_or("model_file_invalid")?
            .to_string();
        Ok(Self { file, arch })
    }
    /// Metadata `key`, or the architecture's `<arch>.key` when it starts with a dot.
    pub fn meta(&self, key: &str) -> Option<&MetadataValue> {
        if let Some(own) = key.strip_prefix('.') {
            self.file.metadata().get(&format!("{}.{own}", self.arch))
        } else {
            self.file.metadata().get(key)
        }
    }
    pub fn uint(&self, key: &str) -> Result<usize> {
        self.meta(key)
            .and_then(MetadataValue::as_u64)
            .map(|v| v as usize)
            .ok_or("model_metadata_invalid")
    }
    pub fn float(&self, key: &str) -> Result<f32> {
        self.meta(key)
            .and_then(MetadataValue::as_f64)
            .map(|v| v as f32)
            .ok_or("model_metadata_invalid")
    }
    /// An integer array (or one integer, as a list of one).
    pub fn uints(&self, key: &str) -> Result<Vec<usize>> {
        let value = self.meta(key).ok_or("model_metadata_invalid")?;
        if let Some(v) = value.as_u64() {
            return Ok(vec![v as usize]);
        }
        value
            .as_array()
            .ok_or("model_metadata_invalid")?
            .iter()
            .map(|v| v.as_u64().map(|v| v as usize).ok_or("model_metadata_invalid"))
            .collect()
    }
    pub fn has(&self, name: &str) -> bool {
        self.file.tensor(name).is_some()
    }
    /// A weight's packed bytes (all of it: every expert of a stacked tensor).
    pub fn matrix(&self, name: &str) -> Result<Matrix> {
        let view = self.file.tensor(name).ok_or("model_tensor_missing")?;
        let info = view.info();
        let mut bytes = vec![0u8; info.byte_len() as usize];
        view.read_range(0, &mut bytes)
            .map_err(|_| "model_read_failed")?;
        Ok(Matrix {
            dtype: info.dtype(),
            rows: info.row_count() as usize,
            cols: info.row_len() as usize,
            row_bytes: info.row_bytes() as usize,
            bytes,
        })
    }
    /// Rows `first..first + count` of a weight (an expert of a stacked tensor).
    pub fn rows(&self, name: &str, first: usize, count: usize) -> Result<Matrix> {
        let view = self.file.tensor(name).ok_or("model_tensor_missing")?;
        let info = view.info();
        let row_bytes = info.row_bytes() as usize;
        let mut bytes = vec![0u8; row_bytes * count];
        view.read_range((first * row_bytes) as u64, &mut bytes)
            .map_err(|_| "model_read_failed")?;
        Ok(Matrix {
            dtype: info.dtype(),
            rows: count,
            cols: info.row_len() as usize,
            row_bytes,
            bytes,
        })
    }
    /// Weights of one type and width stacked (their rows one after another).
    pub fn concat(&self, names: &[&str]) -> Result<Matrix> {
        let mut m = self.matrix(names[0])?;
        for n in &names[1..] {
            let o = self.matrix(n)?;
            if o.dtype != m.dtype || o.cols != m.cols {
                return Err("model_file_invalid");
            }
            m.rows += o.rows;
            m.bytes.extend_from_slice(&o.bytes);
        }
        Ok(m)
    }
    /// A small weight decoded to f32 (norms, biases).
    pub fn vector(&self, name: &str) -> Result<Vec<f32>> {
        self.matrix(name)?.decode_all()
    }
}

/// A packed GGUF weight: `rows` rows of `cols` values, one output per row.
pub struct Matrix {
    pub dtype: TensorType,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub bytes: Vec<u8>,
}

impl Matrix {
    pub fn decode_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        self.dtype
            .decode(&self.bytes[row * self.row_bytes..][..self.row_bytes], out)
            .map_err(|_| "model_decode_failed")
    }
    pub fn decode_all(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.rows * self.cols];
        for (r, row) in out.chunks_exact_mut(self.cols.max(1)).enumerate() {
            self.decode_row(r, row)?;
        }
        Ok(out)
    }
    /// `out[r] = row r . x` in f64, the rows decoded in parallel (a reference).
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        use rayon::prelude::*;
        assert_eq!(x.len(), self.cols);
        (0..self.rows)
            .into_par_iter()
            .map_init(
                || vec![0f32; self.cols],
                |row, r| {
                    self.decode_row(r, row).expect("decode");
                    row.iter().zip(x).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32
                },
            )
            .collect()
    }
}
