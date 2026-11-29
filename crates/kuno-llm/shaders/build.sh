#!/bin/sh
# Compiles every kernel to SPIR-V (quant.glsl is included, not compiled alone).
set -e
cd "$(dirname "$0")"
for f in *.comp; do
    glslangValidator -V --target-env vulkan1.3 --quiet -o "${f%.comp}.spv" "$f"
done
sh glm/build.sh
