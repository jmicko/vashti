//! Kuno's own Intel Vulkan driver. GPU workers on Intel cards load the driver installed beside
//! the executable (`driver/intel_icd.x86_64.json`, a Mesa build Kuno tested) instead of the
//! system's, so an operating-system update cannot change the code our kernels compile to
//! (Mesa 26.3's update broke images on 2026-11-29). Other vendors' drivers stay the
//! system's: NVIDIA's must match its kernel module. Without the bundle, the system's is used.
use std::path::Path;
use tokio::process::Command;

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
