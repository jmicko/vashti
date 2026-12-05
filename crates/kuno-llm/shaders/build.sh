#!/bin/sh
# Compiles every kernel to SPIR-V (quant.glsl is included, not compiled alone).
set -e
cd "$(dirname "$0")"
for f in *.comp; do
    glslangValidator -V --target-env vulkan1.3 --quiet -o "${f%.comp}.spv" "$f"
done
# flashd with phase 3 for at most 4 query heads per kv head (less shared memory).
glslangValidator -V --target-env vulkan1.3 --quiet -DMAXG=4u -o flashd4.spv flashd.comp
# Their forms for devices without 16-lane subgroups (NVIDIA): 16-lane clusters instead.
glslangValidator -V --target-env vulkan1.3 --quiet -DWIDE -o flashd_w.spv flashd.comp
glslangValidator -V --target-env vulkan1.3 --quiet -DWIDE -DMAXG=4u -o flashd4_w.spv flashd.comp
glslangValidator -V --target-env vulkan1.3 --quiet -DWIDE -o gdn2_w.spv gdn2.comp
glslangValidator -V --target-env vulkan1.3 --quiet -DKV16 -o flash_h.spv flash.comp
sh glm/build.sh
sh svg/build.sh
