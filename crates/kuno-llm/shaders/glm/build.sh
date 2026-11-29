#!/bin/sh
# GLM's kernels (and the batched variants of the per-token ones).
set -e
cd "$(dirname "$0")"
for f in *.comp; do
    glslangValidator -V --target-env vulkan1.3 --quiet -o "${f%.comp}.spv" "$f"
done
for f in dsanorm idxstore idxscore idxselect; do
    glslangValidator -V --target-env vulkan1.3 --quiet -DBATCHED -o "${f}_b.spv" "$f.comp"
done
