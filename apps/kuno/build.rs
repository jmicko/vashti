//! Kuno's own Intel Vulkan driver, embedded in the executable.
//!
//! With `KUNO_INTEL_DRIVER=<dir>` (a build staged by `driver/build-mesa.sh`, the release pinned
//! in `driver/mesa.txt`), the driver is compressed into the executable and `kuno install` /
//! `upgrade` writes it beside it, so installation needs nothing from outside. Release builds
//! without it warn.
//!
//! Every build also compares the system's Mesa with the pinned release and warns when the
//! system's is newer: a reminder to try the newer one (build, run the acceptance checks,
//! update `driver/mesa.txt`). The check reruns after any package change and source change.
use std::io::Write;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=KUNO_INTEL_DRIVER");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=driver/mesa.txt");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=/var/lib/dpkg/status");
    let pinned = pinned_version();
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let code = match std::env::var_os("KUNO_INTEL_DRIVER") {
        Some(dir) => embed(Path::new(&dir), &out, &pinned),
        None => {
            if std::env::var("PROFILE").as_deref() == Ok("release") {
                println!(
                    "cargo:warning=No bundled Intel driver: set KUNO_INTEL_DRIVER to a build of apps/kuno/driver/build-mesa.sh (installs would use the system's Mesa)"
                );
            }
            "pub const BUNDLED: Option<Bundled> = None;\n".to_owned()
        }
    };
    std::fs::write(out.join("driver.rs"), code).expect("driver.rs");
    if let Some(system) = system_mesa()
        && newer(&system, &pinned)
    {
        println!(
            "cargo:warning=The system's Mesa ({system}) is newer than Kuno's bundled driver ({pinned}). Consider updating it: apps/kuno/driver/build-mesa.sh with the new release, the acceptance checks, then driver/mesa.txt."
        );
    }
}

/// The release pinned in driver/mesa.txt.
fn pinned_version() -> String {
    let text = std::fs::read_to_string("driver/mesa.txt").expect("driver/mesa.txt");
    text.lines()
        .find_map(|l| l.strip_prefix("version "))
        .map(|v| v.trim().to_owned())
        .expect("driver/mesa.txt names a version")
}

/// The staged driver in `dir`, compressed into OUT_DIR, and the code naming it.
fn embed(dir: &Path, out: &Path, pinned: &str) -> String {
    println!("cargo:rerun-if-changed={}", dir.display());
    let read = |name: &str| {
        std::fs::read_to_string(dir.join(name))
            .unwrap_or_else(|_| panic!("KUNO_INTEL_DRIVER has no {name}"))
            .trim()
            .to_owned()
    };
    let version = read("VERSION");
    assert_eq!(version, pinned, "KUNO_INTEL_DRIVER is Mesa {version}, driver/mesa.txt pins {pinned}");
    let api = read("API_VERSION");
    let source = read("SOURCE.txt");
    let library = std::fs::read(dir.join("libvulkan_intel.so")).expect("libvulkan_intel.so");
    use sha2::Digest;
    let digest: String = sha2::Sha256::digest(&library).iter().map(|b| format!("{b:02x}")).collect();
    let packed = miniz_oxide::deflate::compress_to_vec(&library, 9);
    std::fs::File::create(out.join("libvulkan_intel.so.deflate"))
        .and_then(|mut f| f.write_all(&packed))
        .expect("compressed driver");
    format!(
        "pub const BUNDLED: Option<Bundled> = Some(Bundled {{\n    version: {version:?},\n    api_version: {api:?},\n    source: {source:?},\n    sha256: {digest:?},\n    size: {},\n    packed: include_bytes!(concat!(env!(\"OUT_DIR\"), \"/libvulkan_intel.so.deflate\")),\n}});\n",
        library.len()
    )
}

/// The system's Mesa version (Debian and Ubuntu packaging), as `X.Y.Z`.
fn system_mesa() -> Option<String> {
    let out = std::process::Command::new("dpkg-query")
        .args(["-W", "-f=${Version}\n", "mesa-vulkan-drivers"])
        .output()
        .ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    let first = text.lines().next()?;
    // "1:26.3.1-1ubuntu1", "26.3.1~kisak3~n": the upstream release.
    let upstream = first.rsplit(':').next()?;
    let release: String = upstream.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    (!release.is_empty()).then_some(release.trim_end_matches('.').to_owned())
}

fn newer(a: &str, b: &str) -> bool {
    let parts = |v: &str| v.split('.').map(|p| p.parse::<u64>().unwrap_or(0)).collect::<Vec<_>>();
    parts(a) > parts(b)
}
