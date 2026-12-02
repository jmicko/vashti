#!/bin/bash
# Builds Kuno's own Intel Vulkan driver (Mesa's anv) from a verified Mesa release tarball and
# stages it for embedding: `KUNO_INTEL_DRIVER=<out> cargo build --release -p kuno`.
#
# Usage: build-mesa.sh <mesa-X.Y.Z.tar.xz> <work dir> <out dir>
# The release and its sha256 are the ones pinned in mesa.txt beside this script.
# Needs meson, ninja, a C/C++ toolchain, glslang, libdrm and Python with mako/pyyaml/packaging
# (PYTHON=<venv python> to choose it). The tarball comes from archive.mesa3d.org; its sha256 is
# the one Mesa publishes in the release notes (docs.mesa3d.org/relnotes/X.Y.Z.html).
#
# Options: Intel Vulkan only; no GL, window systems, tools or layers. xmlconfig is off so the
# driver never reads the system's drirc files (an OS update must not change its behaviour);
# libunwind and valgrind are off (fewer system libraries). LLVM is used only at build time
# (Mesa compiles its internal kernels with it); the driver does not link it.
set -euo pipefail
tarball=$1 work=$2 out=$3
here=$(cd "$(dirname "$0")" && pwd)
version=$(awk '$1 == "version" {print $2}' "$here/mesa.txt")
sha=$(awk '$1 == "sha256" {print $2}' "$here/mesa.txt")
name=mesa-$version
[ "$(basename "$tarball")" = "$name.tar.xz" ] || { echo "expected $name.tar.xz (mesa.txt)" >&2; exit 1; }
echo "$sha  $tarball" | sha256sum -c -
mkdir -p "$work" "$out"
rm -rf "${work:?}/$name"
tar -xf "$tarball" -C "$work"
cd "$work/$name"
# Kuno's changes (patches/): the large register file for Kuno's machine-code kernels.
for p in "$here"/patches/*.patch; do patch -p1 --forward < "$p"; done
PY=${PYTHON:-python3}
"$PY" -m mesonbuild.mesonmain setup build-kuno \
  -Dbuildtype=release -Db_ndebug=true -Dprefix="$work/$name/out" \
  -Dvulkan-drivers=intel -Dgallium-drivers= -Dplatforms= -Dglx=disabled -Degl=disabled \
  -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dllvm=enabled \
  -Dintel-rt=disabled -Dintel-elk=false -Dvideo-codecs= -Dvulkan-layers= -Dtools= \
  -Dbuild-tests=false -Dxmlconfig=disabled -Dlibunwind=disabled -Dvalgrind=disabled
ninja -C build-kuno src/intel/vulkan/libvulkan_intel.so src/intel/vulkan/intel_icd.x86_64.json
strip -o "$out/libvulkan_intel.so" build-kuno/src/intel/vulkan/libvulkan_intel.so
api=$(sed -n 's/.*"api_version": *"\([0-9.]*\)".*/\1/p' build-kuno/src/intel/vulkan/intel_icd.x86_64.json)
echo "$version" > "$out/VERSION"
echo "$api" > "$out/API_VERSION"
patches=$(cd "$here/patches" && ls *.patch | tr '\n' ' ')
echo "Mesa $version (archive.mesa3d.org, sha256 $sha) with Kuno's patches ($patches), Intel Vulkan only, built for Kuno by apps/kuno/driver/build-mesa.sh" > "$out/SOURCE.txt"
ldd "$out/libvulkan_intel.so" | awk '{print $1}' > "$out/LIBRARIES"
echo "staged Mesa $version (Vulkan $api) in $out"
