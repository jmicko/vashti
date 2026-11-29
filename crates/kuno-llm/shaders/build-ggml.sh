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

# llama.cpp's integer-dot mat-vec and matrix kernels and the q8_1 quantizer, through
# GL_EXT_spirv_intrinsics (mul_mat_vecq_kuno.comp / mul_mmq_kuno.comp: OpSDotKHR).
for t in q8_0 q4_k q5_k q6_k q4_0; do
    up=$(echo $t | tr a-z A-Z)
    glslc -fshader-stage=compute --target-env=vulkan1.3 -O -DDATA_A_$up=1 -DD_TYPE=float -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 -DACC_TYPE=float -DUSE_SUBGROUP_ADD=1 \
        -o ggml-spv/mvq_$t.spv ggml/mul_mat_vecq_kuno.comp
done
for t in q8_0 q4_k q6_k; do
    up=$(echo $t | tr a-z A-Z)
    glslc -fshader-stage=compute --target-env=vulkan1.3 -O -DDATA_A_$up=1 -DD_TYPE=float -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 -DFLOAT_TYPEV4=vec4 -DACC_TYPE=float -DACC_TYPEV2=vec2 \
        -o ggml-spv/mmq_$t.spv ggml/mul_mmq_kuno.comp
done
glslc -fshader-stage=compute --target-env=vulkan1.3 -O -DQBLOCK_X4=1 -DUSE_SUBGROUPS=1 -o ggml-spv/quantize_q8_1_x4.spv ggml/quantize_q8_1.comp
# The newer ggml's quantized mul_mm on cooperative matrices, half-precision sums (ggml-new: llama.cpp
# f917d161b's vulkan-shaders; MmTypeA picks the format).
glslc -fshader-stage=compute --target-env=vulkan1.3 -O -DCOOPMAT=1 -DFLOAT16=1 -DFLOAT_TYPE=float16_t -DFLOAT_TYPEV2=f16vec2 -DFLOAT_TYPEV4=f16vec4 \
    -DFLOAT_TYPEV8=f16mat2x4 -DACC_TYPE=float16_t -DACC_TYPEV2=f16vec2 "-DACC_TYPE_MAX=float16_t(65504.0)" -DMULMAT_QUANT=1 -DLOAD_VEC_B=8 \
    -DB_TYPE=mat2x4 -DB_TYPE_SCALAR=float -DB_TYPEV4=vec4 -DD_TYPE=float -o ggml-spv/mmn_quant.spv ggml-new/mul_mm.comp
