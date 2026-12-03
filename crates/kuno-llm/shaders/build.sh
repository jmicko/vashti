#!/bin/sh
# Compiles every kernel to SPIR-V (quant.glsl is included, not compiled alone).
set -e
cd "$(dirname "$0")"
for f in *.comp; do
    glslangValidator -V --target-env vulkan1.3 --quiet -o "${f%.comp}.spv" "$f"
done
# flashd with phase 3 for at most 4 query heads per kv head (less shared memory).
glslangValidator -V --target-env vulkan1.3 --quiet -DMAXG=4u -o flashd4.spv flashd.comp
sh glm/build.sh
sh svg/build.sh
