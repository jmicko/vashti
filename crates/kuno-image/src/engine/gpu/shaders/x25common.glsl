// Shared parts of the Qwen Image 2512 glue (`x25*.comp`, GLSL ports of the former
// `xe2/qwen2512.cl`): the ConvRot rotation and INT8 rounding of one 3072-wide row held in
// shared memory, block sums. Workgroups of 256 in subgroups of exactly 16 (the kernels are
// created with a required subgroup size of 16).
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

const uint DIM = 3072;
const uint DIM4 = 768;
const uint GROUPS = 12;
const uint HIDDEN = 12288;
const uint HIDDEN_GROUPS = 48;

void quad(inout float v[16], uint a, uint b, uint c, uint d) {
    float va = v[a], vb = v[b], vc = v[c], vd = v[d];
    v[a] = va + vb + vc - vd;
    v[b] = va + vb - vc + vd;
    v[c] = va - vb + vc + vd;
    v[d] = -va + vb + vc + vd;
}
void stages(inout float v[16]) {
    for (uint m = 0; m < 4; m++) quad(v, 4 * m, 4 * m + 1, 4 * m + 2, 4 * m + 3);
    for (uint m = 0; m < 4; m++) quad(v, m, m + 4, m + 8, m + 12);
}
vec4 widen(uvec2 b) {
    return vec4(uintBitsToFloat(b.x << 16), uintBitsToFloat(b.x & 0xffff0000u),
                uintBitsToFloat(b.y << 16), uintBitsToFloat(b.y & 0xffff0000u));
}
float gelu(float v) {
    return 0.5 * v * (1.0 + tanh(0.7978846 * (v + 0.044715 * v * v * v)));
}
uint pack_bytes(vec4 x) {
    ivec4 c = ivec4(clamp(roundEven(x), -128.0, 127.0));
    return uint(c.x & 255) | uint(c.y & 255) << 8 | uint(c.z & 255) << 16 | uint(c.w & 255) << 24;
}
// 16 values (one lane's) to INT8 with `inverse`, packed little-endian four to a word.
uvec4 round16(float v[16], float scale, float inverse) {
    uvec4 word = uvec4(0);
    for (uint b = 0; b < 16; b++) {
        int value = scale == 0.0 ? 0 : int(clamp(roundEven(v[b] * inverse), -127.0, 127.0));
        word[b >> 2] |= (uint(value) & 255u) << ((b & 3) * 8);
    }
    return word;
}

#ifdef ROW_MEMORY
shared float mem[DIM];
shared float part[16];

float reduce256(float value) {
    float sum = subgroupAdd(value);
    barrier();
    if (gl_SubgroupInvocationID == 0) part[gl_SubgroupID] = sum;
    barrier();
    sum = 0.0;
    for (uint i = 0; i < 16; i++) sum += part[i];
    return sum;
}
// Rotates the row's GROUPS groups of 256 in `mem`; returns the row's largest magnitude.
float rotate_row() {
    uint sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    float top = 0.0;
    float v[16];
    bool used = sg < GROUPS;
    if (used) {
        for (uint j = 0; j < 16; j++) v[j] = mem[sg * 256 + lane * 16 + j] * 0.0625;
        stages(v);
        for (uint j = 0; j < 16; j++) mem[sg * 256 + lane * 16 + j] = v[j];
    }
    barrier();
    if (used) {
        for (uint j = 0; j < 16; j++) v[j] = mem[sg * 256 + j * 16 + lane];
    }
    barrier();
    if (used) {
        stages(v);
        for (uint j = 0; j < 16; j++) {
            top = max(top, abs(v[j]));
            mem[sg * 256 + j * 16 + lane] = v[j];
        }
    }
    top = subgroupMax(top);
    if (lane == 0) part[sg] = top;
    barrier();
    for (uint i = 0; i < 16; i++) top = max(top, part[i]);
    return top;
}
// The rotated row to INT8 with one scale (s[row]) in the product's token stream layout.
#define ROUND_ROW(q, s, row, top)                                                            \
    {                                                                                        \
        uint sg_ = gl_SubgroupID, lane_ = gl_SubgroupInvocationID;                           \
        float scale_ = (top) / 127.0;                                                        \
        float inverse_ = 1.0 / scale_;                                                       \
        if (gl_LocalInvocationIndex == 0) s[row] = scale_;                                   \
        if (sg_ < GROUPS) {                                                                  \
            float v_[16];                                                                    \
            for (uint b = 0; b < 16; b++) v_[b] = mem[sg_ * 256 + lane_ * 16 + b];           \
            uint w16 = sg_ * 16 + lane_;                                                     \
            q[(((row >> 5) * (GROUPS * 8) + (w16 >> 1)) * 32 + (row & 31)) * 2 + (w16 & 1)] = \
                round16(v_, scale_, inverse_);                                               \
        }                                                                                    \
    }
#endif
