#!/bin/sh
# llama.cpp's mat-vec kernels (ggml/), one per weight format: f32 inputs and outputs,
# subgroup reductions. Run after changing anything in ggml/.
set -e
cd "$(dirname "$0")"
for t in f32 f16 bf16 q4_0 q4_1 q5_0 q5_1 q8_0 q2_0 q2_k q3_k q4_k q5_k q6_k iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs iq4_nl mxfp4; do
    case $t in
        *_k|iq1_*|iq2_*|iq3_*) src=ggml/mul_mat_vec_$t.comp ;;
        *) src=ggml/mul_mat_vec.comp ;;
    esac
    up=$(echo $t | tr a-z A-Z)
    glslc -fshader-stage=compute --target-env=vulkan1.2 -O -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 \
        -DDATA_A_$up=1 -DB_TYPE=float -DB_TYPEV2=vec2 -DB_TYPEV4=vec4 -DD_TYPE=float -DUSE_SUBGROUP_ADD=1 \
        -o ggml-spv/mv_$t.spv $src || echo "FAILED $t"
done
