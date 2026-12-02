//! Compiled kernels. The SPIR-V is checked in so building needs no shader compiler; the test
//! below recompiles every source with `glslangValidator` when it is installed and fails if a
//! checked-in binary is stale (`KUNO_UPDATE_SHADERS=1` rewrites them).
pub const GEMM: &[u8] = include_bytes!("shaders/gemm.spv");
pub const GEMM16: &[u8] = include_bytes!("shaders/gemm16.spv");
pub const GEMM8: &[u8] = include_bytes!("shaders/gemm8.spv");
/// `gemm8` for 32-lane subgroups and 16 x 32 int8 matrices (NVIDIA).
pub const GEMM8_NV: &[u8] = include_bytes!("shaders/gemm8nv.spv");
/// `tattend` for subgroups wider than 16 lanes.
/// `gemm16` for 32-lane subgroups and 16 x 16 half-precision matrices (NVIDIA).
pub const GEMM16_NV: &[u8] = include_bytes!("shaders/gemm16nv.spv");
/// Fused attention on 16 x 16 x 16 half-precision matrices, 32-lane subgroups.
pub const FATTEND16: &[u8] = include_bytes!("shaders/fattend16.spv");
/// Template for machine-code kernels (`gpu::native`), never run.
pub const NATIVE: &[u8] = include_bytes!("shaders/native.spv");
/// `fattend16` on VK_NV_cooperative_matrix2 workgroup-scope matrices (64-query blocks).
pub const FATTEND16_NV: &[u8] = include_bytes!("shaders/fattend16nv.spv");
/// `fattend16nv` with int8 queries and keys, each row with a scale (fast attention).
pub const FATTEND8_NV: &[u8] = include_bytes!("shaders/fattend8nv.spv");
/// Qwen Image 2.1 queries, keys and values for `fattend16` from the INT8 product.
pub const QKV16: &[u8] = include_bytes!("shaders/qkv16.spv");
/// Qwen Image 2.1 feed-forward activation from the INT8 product, bf16 rows for `qhidq8`.
pub const QGATE16: &[u8] = include_bytes!("shaders/qgate16.spv");
/// Qwen Image 2512 glue for `qwen2512_vk.rs`: residual, norm, modulation and quantizer; the
/// last residual; queries, keys and values; feed-forward activation; embedding; output head.
pub const Q25NORM: &[u8] = include_bytes!("shaders/q25norm.spv");
pub const Q25RESID: &[u8] = include_bytes!("shaders/q25resid.spv");
pub const Q25QKV: &[u8] = include_bytes!("shaders/q25qkv.spv");
pub const Q25GELU: &[u8] = include_bytes!("shaders/q25gelu.spv");
pub const Q25EMBED: &[u8] = include_bytes!("shaders/q25embed.spv");
pub const Q25FINAL: &[u8] = include_bytes!("shaders/q25final.spv");
/// Cached prefix keys and values into `fattend16`'s rows.
pub const QCOPY16: &[u8] = include_bytes!("shaders/qcopy16.spv");
pub const TATTEND32: &[u8] = include_bytes!("shaders/tattend32.spv");
pub const MIX: &[u8] = include_bytes!("shaders/mix.spv");
pub const NORM: &[u8] = include_bytes!("shaders/norm.spv");
pub const HEADS: &[u8] = include_bytes!("shaders/heads.spv");
pub const MERGE: &[u8] = include_bytes!("shaders/merge.spv");
pub const NORMQ8: &[u8] = include_bytes!("shaders/normq8.spv");
pub const QK8: &[u8] = include_bytes!("shaders/qk8.spv");
pub const VALUE8: &[u8] = include_bytes!("shaders/value8.spv");
pub const SCOREMAX: &[u8] = include_bytes!("shaders/scoremax.spv");
pub const ROWMAX: &[u8] = include_bytes!("shaders/rowmax.spv");
pub const MIXTOP: &[u8] = include_bytes!("shaders/mixtop.spv");
pub const MERGE8: &[u8] = include_bytes!("shaders/merge8.spv");
pub const QK8S: &[u8] = include_bytes!("shaders/qk8s.spv");
pub const VALUE8S: &[u8] = include_bytes!("shaders/value8s.spv");
pub const MERGEQ8: &[u8] = include_bytes!("shaders/mergeq8.spv");
pub const RESID8: &[u8] = include_bytes!("shaders/resid8.spv");
pub const EMBED8: &[u8] = include_bytes!("shaders/embed8.spv");
pub const PARTS8: &[u8] = include_bytes!("shaders/parts8.spv");
pub const NORM16: &[u8] = include_bytes!("shaders/norm16.spv");
pub const MERGE16S: &[u8] = include_bytes!("shaders/merge16s.spv");
pub const GATE16: &[u8] = include_bytes!("shaders/gate16.spv");
pub const ADD: &[u8] = include_bytes!("shaders/add.spv");
pub const FINAL8: &[u8] = include_bytes!("shaders/final8.spv");
pub const GATEQ8: &[u8] = include_bytes!("shaders/gateq8.spv");
pub const ROTATE8: &[u8] = include_bytes!("shaders/rotate8.spv");
pub const TNORM: &[u8] = include_bytes!("shaders/tnorm.spv");
pub const TQKV: &[u8] = include_bytes!("shaders/tqkv.spv");
pub const TATTEND: &[u8] = include_bytes!("shaders/tattend.spv");
pub const TRESID: &[u8] = include_bytes!("shaders/tresid.spv");
pub const TGATE: &[u8] = include_bytes!("shaders/tgate.spv");
pub const TADD: &[u8] = include_bytes!("shaders/tadd.spv");
pub const RESIDUAL: &[u8] = include_bytes!("shaders/residual.spv");
pub const GATE: &[u8] = include_bytes!("shaders/gate.spv");
pub const ECOL: &[u8] = include_bytes!("shaders/ecol.spv");
pub const ESTATS: &[u8] = include_bytes!("shaders/estats.spv");
pub const ESTATSEND: &[u8] = include_bytes!("shaders/estatsend.spv");
pub const EBIAS: &[u8] = include_bytes!("shaders/ebias.spv");
pub const VNORM: &[u8] = include_bytes!("shaders/vnorm.spv");
pub const VBIAS: &[u8] = include_bytes!("shaders/vbias.spv");
pub const VHEADS: &[u8] = include_bytes!("shaders/vheads.spv");
pub const VSOFT: &[u8] = include_bytes!("shaders/vsoft.spv");
pub const VGATHER: &[u8] = include_bytes!("shaders/vgather.spv");
pub const QNORMQ8: &[u8] = include_bytes!("shaders/qnormq8.spv");
pub const QMERGEQ8: &[u8] = include_bytes!("shaders/qmergeq8.spv");
pub const QRESID8: &[u8] = include_bytes!("shaders/qresid8.spv");
pub const QQK: &[u8] = include_bytes!("shaders/qqk.spv");
pub const QVALUE: &[u8] = include_bytes!("shaders/qvalue.spv");
pub const QPREFIX: &[u8] = include_bytes!("shaders/qprefix.spv");
/// `qprefix` with the keys as bytes for the int8 attention.
pub const QPREFIX8: &[u8] = include_bytes!("shaders/qprefix8.spv");
/// Queries or keys as bytes for the int8 attention (`qqk` before it).
pub const QQK8: &[u8] = include_bytes!("shaders/qqk8.spv");
pub const QMASK: &[u8] = include_bytes!("shaders/qmask.spv");
pub const QEMBED: &[u8] = include_bytes!("shaders/qembed.spv");
pub const QFINAL: &[u8] = include_bytes!("shaders/qfinal.spv");

pub const QVSOFT: &[u8] = include_bytes!("shaders/qvsoft.spv");
pub const QVRMS: &[u8] = include_bytes!("shaders/qvrms.spv");
pub const QVCOL: &[u8] = include_bytes!("shaders/qvcol.spv");
pub const QVDUP: &[u8] = include_bytes!("shaders/qvdup.spv");
pub const QVQKV: &[u8] = include_bytes!("shaders/qvqkv.spv");
pub const QVBIAS: &[u8] = include_bytes!("shaders/qvbias.spv");

pub const QVAVG: &[u8] = include_bytes!("shaders/qvavg.spv");

pub const QRESNORM8: &[u8] = include_bytes!("shaders/qresnorm8.spv");

pub const QHIDQ8: &[u8] = include_bytes!("shaders/qhidq8.spv");

/// Qwen Image 2512 glue (`qwen2512_gpu.rs`), ports of the former `xe2/qwen2512.cl`.
pub const X25NORM: &[u8] = include_bytes!("shaders/x25norm.spv");
pub const X25RESID: &[u8] = include_bytes!("shaders/x25resid.spv");
pub const X25QK: &[u8] = include_bytes!("shaders/x25qk.spv");
pub const X25VALUE: &[u8] = include_bytes!("shaders/x25value.spv");
pub const X25MERGE: &[u8] = include_bytes!("shaders/x25merge.spv");
pub const X25HIDDEN: &[u8] = include_bytes!("shaders/x25hidden.spv");
pub const X25EMBED: &[u8] = include_bytes!("shaders/x25embed.spv");
pub const X25COPY: &[u8] = include_bytes!("shaders/x25copy.spv");
pub const X25FINAL: &[u8] = include_bytes!("shaders/x25final.spv");
pub const X25MOD: &[u8] = include_bytes!("shaders/x25mod.spv");
pub const X25MOD8: &[u8] = include_bytes!("shaders/x25mod8.spv");

#[cfg(test)]
mod tests {
    use std::{path::Path, process::Command};

    #[test]
    fn checked_in_spirv_matches_sources() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine/gpu/shaders");
        let out = std::env::temp_dir().join(format!("kuno-shader-{}.spv", std::process::id()));
        if Command::new("glslangValidator")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("glslangValidator not installed; skipping");
            return;
        }
        let mut sources = 0;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let source = entry.unwrap().path();
            if source.extension().is_none_or(|e| e != "comp") {
                continue;
            }
            sources += 1;
            let status = Command::new("glslangValidator")
                .args(["-V", "--target-env", "vulkan1.3", "--quiet", "-o"])
                .arg(&out)
                .arg(&source)
                .status()
                .unwrap();
            assert!(status.success(), "{} does not compile", source.display());
            let fresh = std::fs::read(&out).unwrap();
            let binary = source.with_extension("spv");
            if std::env::var_os("KUNO_UPDATE_SHADERS").is_some() {
                std::fs::write(&binary, &fresh).unwrap();
            }
            assert!(
                std::fs::read(&binary).ok().as_deref() == Some(&fresh[..]),
                "{} is stale; rerun with KUNO_UPDATE_SHADERS=1",
                binary.display()
            );
        }
        let _ = std::fs::remove_file(&out);
        assert!(sources > 0);
    }
}
