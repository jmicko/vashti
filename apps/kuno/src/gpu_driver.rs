//! Kuno's own Intel Vulkan driver. GPU workers on Intel cards load the driver installed beside
//! the executable (`driver/intel_icd.x86_64.json`, a Mesa build Kuno tested) instead of the
//! system's, so an operating-system update cannot change the code our kernels compile to
//! (Mesa 26.3's update broke images on 2026-11-29). Other vendors' drivers stay the
//! system's: NVIDIA's must match its kernel module. Without the bundle, the system's is used.
//!
//! The driver travels inside the executable (`build.rs`, `driver/build-mesa.sh`): installing
//! and upgrading write it out (`artifacts`), so nothing is fetched from outside.
use std::path::Path;
use tokio::process::Command;

/// A driver embedded at build time.
pub struct Bundled {
    pub version: &'static str,
    pub api_version: &'static str,
    pub source: &'static str,
    /// Of the library, uncompressed.
    pub sha256: &'static str,
    pub size: usize,
    /// The library, deflated.
    pub packed: &'static [u8],
}

include!(concat!(env!("OUT_DIR"), "/driver.rs"));

/// The installed driver's directory, relative to the root (beside the executable).
const DIR: &str = "usr/local/lib/kuno/driver";

/// The files `kuno install` and `upgrade` own for the embedded driver (none without one):
/// the library (checked against its digest), its loader manifest and where it came from.
pub fn artifacts() -> Result<Vec<(String, Vec<u8>, u32)>, &'static str> {
    let Some(b) = BUNDLED else { return Ok(Vec::new()) };
    let library = miniz_oxide::inflate::decompress_to_vec_with_limit(b.packed, b.size)
        .map_err(|_| "bundled_driver_corrupt")?;
    use sha2::Digest;
    let digest: String = sha2::Sha256::digest(&library).iter().map(|x| format!("{x:02x}")).collect();
    if library.len() != b.size || digest != b.sha256 {
        return Err("bundled_driver_corrupt");
    }
    let manifest = serde_json::json!({
        "file_format_version": "1.0.1",
        "ICD": {
            "library_path": format!("/{DIR}/libvulkan_intel.so"),
            "library_arch": "64",
            "api_version": b.api_version,
        }
    });
    Ok(vec![
        (format!("{DIR}/libvulkan_intel.so"), library, 0o644),
        (
            format!("{DIR}/intel_icd.x86_64.json"),
            serde_json::to_vec(&manifest).map_err(|_| "bundled_driver_corrupt")?,
            0o644,
        ),
        (format!("{DIR}/SOURCE.txt"), format!("{}\n", b.source).into_bytes(), 0o644),
    ])
}

/// The manifest of the bundled driver beside `executable`, when installed.
pub fn manifest(executable: &Path) -> Option<std::path::PathBuf> {
    executable.parent().map(|d| d.join("driver").join("intel_icd.x86_64.json")).filter(|p| p.is_file())
}

/// Points the worker's Vulkan loader at Kuno's Intel driver plus the system's non-Intel ones.
pub fn apply(command: &mut Command, executable: &Path) {
    let Some(intel) = manifest(executable) else { return };
    let mut files = vec![intel];
    for dir in ["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"] {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("nvidia") && name.ends_with(".json") {
                files.push(entry.path());
            }
        }
    }
    let list = std::env::join_paths(&files).unwrap_or_default();
    command.env("VK_DRIVER_FILES", &list).env("VK_ICD_FILENAMES", &list);
}

#[cfg(test)]
mod tests {
    #[test]
    fn embedded_driver_unpacks() {
        let files = super::artifacts().unwrap();
        if super::BUNDLED.is_some() {
            assert_eq!(files.len(), 3);
            assert!(files[0].1.starts_with(b"\x7fELF"));
        } else {
            assert!(files.is_empty());
        }
    }
}
