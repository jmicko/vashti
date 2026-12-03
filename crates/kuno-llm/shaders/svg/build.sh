#!/bin/sh
# The image->SVG encoder's kernels (svg_vision.rs).
set -e
cd "$(dirname "$0")"
for f in *.comp; do
    glslangValidator -V --target-env vulkan1.3 --quiet -o "${f%.comp}.spv" "$f"
done
