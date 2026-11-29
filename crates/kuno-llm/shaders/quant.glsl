// Dot products of GGUF weights with f32 inputs, every format Kuno reads, 32 values at a time.
//
// Weights are uploaded as GGUF stores them (blocks back to back, any 2-byte alignment). The
// including shader declares `uint w[]` and, aliased on the same binding, `uvec4 w4[]`
// (weights), `vec4 x[]` (inputs) and the tables buffer
// (`uint grid2[2048]; uint grid3s[512]; uint grid3x[256];`: IQ2_S's, IQ3_S's and IQ3_XXS's
// magnitude grids, little-endian bytes).
//
// `kind` is the GGUF type id. `wb` is the block's first word, `ib` the 32 values within the
// block (0 for blocks of 32), `xv` the vec4 index of the first input. `wb` is the block's
// first BYTE. Inputs are read through
// XV(i) (the includer may define it; by default x[i]).
#ifndef XV
#define XV(i) x[i]
#endif
// Weights are read through WRD(word) and WRD4(uvec4 index) (by default the buffers w, w4).
#ifndef WRD
#define WRD(i) w[i]
#endif
#ifndef WRD4
#define WRD4(i) w4[i]
#endif

const uint K_F32 = 0u, K_F16 = 1u, K_Q4_0 = 2u, K_Q4_1 = 3u, K_Q5_0 = 6u, K_Q5_1 = 7u,
    K_Q8_0 = 8u, K_Q2_K = 10u, K_Q3_K = 11u, K_Q4_K = 12u, K_Q5_K = 13u, K_Q6_K = 14u,
    K_IQ3_XXS = 18u, K_IQ4_NL = 20u, K_IQ3_S = 21u, K_IQ2_S = 22u, K_IQ4_XS = 23u,
    K_BF16 = 30u, K_Q2_0 = 42u;

const float IQ4NL[16] = float[16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

// Values per block, and 32-value parts per block.
uint block_values(uint kind) {
    switch (kind) {
        case K_Q2_K: case K_Q3_K: case K_Q4_K: case K_Q5_K: case K_Q6_K:
        case K_IQ3_XXS: case K_IQ3_S: case K_IQ2_S: case K_IQ4_XS: return 256u;
        case K_Q2_0: return 64u;
        default: return 32u;
    }
}
// Bytes per block (blocks of 32 values for f32, f16 and bf16).
uint block_bytes(uint kind) {
    switch (kind) {
        case K_F32: return 128u;
        case K_F16: case K_BF16: return 64u;
        case K_Q4_0: return 18u;
        case K_Q4_1: return 20u;
        case K_Q5_0: return 22u;
        case K_Q5_1: return 24u;
        case K_Q8_0: return 34u;
        case K_Q2_K: return 84u;
        case K_Q3_K: return 110u;
        case K_Q4_K: return 144u;
        case K_Q5_K: return 176u;
        case K_Q6_K: return 210u;
        case K_IQ3_XXS: return 98u;
        case K_IQ4_NL: return 18u;
        case K_IQ3_S: return 110u;
        case K_IQ2_S: return 82u;
        case K_IQ4_XS: return 136u;
        case K_Q2_0: return 18u;
    }
    return 0u;
}

uint u8at(uint wb, uint off) { uint b = wb + off; return (WRD(b >> 2) >> ((b & 3u) * 8u)) & 255u; }
uint u16at(uint wb, uint off) { uint b = wb + off; return (WRD(b >> 2) >> ((b & 2u) * 8u)) & 0xffffu; }
float h16(uint wb, uint off) { return unpackHalf2x16(u16at(wb, off)).x; }
// Four bytes from any byte address (blocks are only 2-byte aligned).
uint u32at(uint wb, uint off) {
    uint b = wb + off, s = (b & 3u) * 8u, a = WRD(b >> 2);
    if (s == 0u) return a;
    return (a >> s) | (WRD((b >> 2) + 1u) << (32u - s));
}
uint byte_of(uint v, uint i) { return (v >> (8u * i)) & 255u; }
vec4 bytes4(uint v) { return vec4(v & 255u, (v >> 8) & 255u, (v >> 16) & 255u, v >> 24); }
vec4 sbytes4(uint v) {
    int i = int(v);
    return vec4(bitfieldExtract(i, 0, 8), bitfieldExtract(i, 8, 8), bitfieldExtract(i, 16, 8),
                bitfieldExtract(i, 24, 8));
}
vec4 nib_lo(uint v) { return vec4(v & 15u, (v >> 8) & 15u, (v >> 16) & 15u, (v >> 24) & 15u); }
vec4 nib_hi(uint v) { return vec4((v >> 4) & 15u, (v >> 12) & 15u, (v >> 20) & 15u, v >> 28); }
// Bit `b` of each byte of v, as 0 or 1.
vec4 bit4(uint v, uint b) {
    return vec4((v >> b) & 1u, (v >> (b + 8u)) & 1u, (v >> (b + 16u)) & 1u, (v >> (b + 24u)) & 1u);
}
vec4 signs4(uint s) {
    return vec4((s & 1u) != 0u ? -1.0 : 1.0, (s & 2u) != 0u ? -1.0 : 1.0,
                (s & 4u) != 0u ? -1.0 : 1.0, (s & 8u) != 0u ? -1.0 : 1.0);
}
float xsum(uint xv) { // the sum of 32 inputs
    vec4 a = XV(xv) + XV(xv + 1u) + XV(xv + 2u) + XV(xv + 3u);
    vec4 b = XV(xv + 4u) + XV(xv + 5u) + XV(xv + 6u) + XV(xv + 7u);
    return dot(a + b, vec4(1.0));
}
// Q4_K's and Q5_K's 6-bit scale and minimum `j` (scales at byte 4).
uvec2 scale_min(uint wb, uint j) {
    if (j < 4u) return uvec2(u8at(wb, 4u + j) & 63u, u8at(wb, 8u + j) & 63u);
    uint a = u8at(wb, 8u + j);
    return uvec2((a & 15u) | ((u8at(wb, j) >> 6) << 4), (a >> 4) | ((u8at(wb, 4u + j) >> 6) << 4));
}

float dot32(uint kind, uint wb, uint ib, uint xv) {
    float sum = 0.0;
    switch (kind) {
    // f32, f16 and bf16 blocks start on 16 bytes: read whole uvec4s.
    case K_F32:
        for (uint k = 0u; k < 8u; k++) sum += dot(uintBitsToFloat(WRD4((wb >> 4) + k)), XV(xv + k));
        return sum;
    case K_F16:
        for (uint k = 0u; k < 4u; k++) {
            uvec4 v = WRD4((wb >> 4) + k);
            sum += dot(vec4(unpackHalf2x16(v.x), unpackHalf2x16(v.y)), XV(xv + 2u * k))
                + dot(vec4(unpackHalf2x16(v.z), unpackHalf2x16(v.w)), XV(xv + 2u * k + 1u));
        }
        return sum;
    case K_BF16:
        for (uint k = 0u; k < 4u; k++) {
            uvec4 v = WRD4((wb >> 4) + k);
            sum += dot(vec4(uintBitsToFloat(v.x << 16), uintBitsToFloat(v.x & 0xffff0000u),
                            uintBitsToFloat(v.y << 16), uintBitsToFloat(v.y & 0xffff0000u)), XV(xv + 2u * k))
                + dot(vec4(uintBitsToFloat(v.z << 16), uintBitsToFloat(v.z & 0xffff0000u),
                           uintBitsToFloat(v.w << 16), uintBitsToFloat(v.w & 0xffff0000u)), XV(xv + 2u * k + 1u));
        }
        return sum;
    case K_Q8_0:
        for (uint k = 0u; k < 8u; k++) sum += dot(sbytes4(u32at(wb, 2u + 4u * k)), XV(xv + k));
        return sum * h16(wb, 0u);
    case K_Q4_0:
    case K_IQ4_NL: {
        float lo = 0.0, hi = 0.0;
        for (uint k = 0u; k < 4u; k++) {
            uint v = u32at(wb, 2u + 4u * k);
            vec4 a = nib_lo(v), b = nib_hi(v);
            if (kind == K_IQ4_NL) {
                a = vec4(IQ4NL[uint(a.x)], IQ4NL[uint(a.y)], IQ4NL[uint(a.z)], IQ4NL[uint(a.w)]);
                b = vec4(IQ4NL[uint(b.x)], IQ4NL[uint(b.y)], IQ4NL[uint(b.z)], IQ4NL[uint(b.w)]);
            } else {
                a -= 8.0;
                b -= 8.0;
            }
            lo += dot(a, XV(xv + k));
            hi += dot(b, XV(xv + 4u + k));
        }
        return (lo + hi) * h16(wb, 0u);
    }
    case K_Q4_1: {
        for (uint k = 0u; k < 4u; k++) {
            uint v = u32at(wb, 4u * (1u + k));
            sum += dot(nib_lo(v), XV(xv + k)) + dot(nib_hi(v), XV(xv + 4u + k));
        }
        return sum * h16(wb, 0u) + h16(wb, 2u) * xsum(xv);
    }
    case K_Q5_0:
    case K_Q5_1: {
        bool one = kind == K_Q5_1;
        uint qh = one ? u32at(wb, 4u * (1u)) : u32at(wb, 2u);
        for (uint k = 0u; k < 4u; k++) {
            uint v = one ? u32at(wb, 4u * (2u + k)) : u32at(wb, 6u + 4u * k);
            vec4 hl = vec4((qh >> (4u * k)) & 1u, (qh >> (4u * k + 1u)) & 1u,
                           (qh >> (4u * k + 2u)) & 1u, (qh >> (4u * k + 3u)) & 1u);
            vec4 hh = vec4((qh >> (16u + 4u * k)) & 1u, (qh >> (17u + 4u * k)) & 1u,
                           (qh >> (18u + 4u * k)) & 1u, (qh >> (19u + 4u * k)) & 1u);
            vec4 a = nib_lo(v) + 16.0 * hl, b = nib_hi(v) + 16.0 * hh;
            if (!one) { a -= 16.0; b -= 16.0; }
            sum += dot(a, XV(xv + k)) + dot(b, XV(xv + 4u + k));
        }
        if (one) return sum * h16(wb, 0u) + h16(wb, 2u) * xsum(xv);
        return sum * h16(wb, 0u);
    }
    case K_Q2_0: {
        // 64 values: 2-bit codes, value = code - 1.
        for (uint k = 0u; k < 2u; k++) {
            uint v = u32at(wb, 2u + ib * 8u + 4u * k);
            for (uint b = 0u; b < 4u; b++) {
                uint c = byte_of(v, b);
                vec4 q = vec4(c & 3u, (c >> 2) & 3u, (c >> 4) & 3u, c >> 6) - 1.0;
                sum += dot(q, XV(xv + 4u * k + b));
            }
        }
        return sum * h16(wb, 0u);
    }
    case K_Q2_K: {
        // scales 0..15, qs 16..79, d 80, dmin 82. Part ib: half ib/4, shift 2*(ib%4).
        uint half_ = ib / 4u, j = ib % 4u;
        float d = h16(wb, 80u), dmin = h16(wb, 82u), total = 0.0;
        for (uint part = 0u; part < 2u; part++) {
            uint sc = u8at(wb, half_ * 8u + j * 2u + part);
            float s = 0.0;
            for (uint k = 0u; k < 4u; k++) {
                uint v = u32at(wb, 4u * (4u + half_ * 8u + part * 4u + k));
                vec4 q = vec4((v >> (2u * j)) & 3u, (v >> (8u + 2u * j)) & 3u,
                              (v >> (16u + 2u * j)) & 3u, (v >> (24u + 2u * j)) & 3u);
                s += dot(q, XV(xv + part * 4u + k));
            }
            float xs = dot(XV(xv + part * 4u) + XV(xv + part * 4u + 1u) + XV(xv + part * 4u + 2u)
                           + XV(xv + part * 4u + 3u), vec4(1.0));
            total += d * float(sc & 15u) * s - dmin * float(sc >> 4) * xs;
        }
        return total;
    }
    case K_Q3_K: {
        // hmask 0..31, qs 32..95, scales 96..107, d 108.
        uint half_ = ib / 4u, j = ib % 4u, m = half_ * 4u + j;
        float d = h16(wb, 108u), total = 0.0;
        for (uint part = 0u; part < 2u; part++) {
            uint is = half_ * 8u + j * 2u + part, wi = is / 4u, b = is % 4u;
            uint low = (u8at(wb, 96u + ((wi & 1u) != 0u ? 4u : 0u) + b) >> (wi >= 2u ? 4u : 0u)) & 15u;
            uint high = (u8at(wb, 104u + b) >> (2u * wi)) & 3u;
            float sc = float(int(low | (high << 4)) - 32);
            float s = 0.0;
            for (uint k = 0u; k < 4u; k++) {
                uint v = u32at(wb, 4u * (8u + half_ * 8u + part * 4u + k));
                uint hm = u32at(wb, 4u * (part * 4u + k));
                vec4 q = vec4((v >> (2u * j)) & 3u, (v >> (8u + 2u * j)) & 3u,
                              (v >> (16u + 2u * j)) & 3u, (v >> (24u + 2u * j)) & 3u);
                q -= 4.0 * (1.0 - bit4(hm, m));
                s += dot(q, XV(xv + part * 4u + k));
            }
            total += sc * s;
        }
        return total * d;
    }
    case K_Q4_K: {
        uint group = ib / 2u, shift = 4u * (ib % 2u);
        uvec2 sm = scale_min(wb, ib);
        for (uint k = 0u; k < 8u; k++) {
            uint v = u32at(wb, 4u * (4u + group * 8u + k)) >> shift;
            sum += dot(nib_lo(v), XV(xv + k));
        }
        return h16(wb, 0u) * float(sm.x) * sum - h16(wb, 2u) * float(sm.y) * xsum(xv);
    }
    case K_Q5_K: {
        uint group = ib / 2u, nib = ib % 2u, hb = 2u * group + nib;
        uvec2 sm = scale_min(wb, ib);
        for (uint k = 0u; k < 8u; k++) {
            uint v = u32at(wb, 4u * (12u + group * 8u + k)) >> (4u * nib);
            uint h = u32at(wb, 4u * (4u + k));
            sum += dot(nib_lo(v) + 16.0 * bit4(h, hb), XV(xv + k));
        }
        return h16(wb, 0u) * float(sm.x) * sum - h16(wb, 2u) * float(sm.y) * xsum(xv);
    }
    case K_Q6_K: {
        // ql 0..127, qh 128..191, scales 192..207 (int8), d 208.
        uint half_ = ib / 4u, quarter = ib % 4u;
        float s0 = 0.0, s1 = 0.0;
        for (uint k = 0u; k < 8u; k++) {
            uint lo = u32at(wb, 4u * (half_ * 16u + (quarter & 1u) * 8u + k)) >> (4u * (quarter >> 1));
            uint hi = u32at(wb, 4u * (32u + half_ * 8u + k)) >> (2u * quarter);
            vec4 q = nib_lo(lo) + 16.0 * vec4(hi & 3u, (hi >> 8) & 3u, (hi >> 16) & 3u, (hi >> 24) & 3u) - 32.0;
            float v = dot(q, XV(xv + k));
            if (k < 4u) s0 += v; else s1 += v;
        }
        uint sc = u16at(wb, 192u + half_ * 8u + quarter * 2u);
        float a = float(bitfieldExtract(int(sc), 0, 8)), b = float(bitfieldExtract(int(sc), 8, 8));
        return (a * s0 + b * s1) * h16(wb, 208u);
    }
    case K_IQ4_XS: {
        uint sh = u16at(wb, 2u);
        uint sl = (u8at(wb, 4u + ib / 2u) >> (4u * (ib % 2u))) & 15u;
        int ls = int(sl | (((sh >> (2u * ib)) & 3u) << 4)) - 32;
        for (uint q = 0u; q < 4u; q++) {
            uint v = u32at(wb, 4u * (2u + ib * 4u + q));
            vec4 lo = vec4(IQ4NL[v & 15u], IQ4NL[(v >> 8) & 15u], IQ4NL[(v >> 16) & 15u], IQ4NL[(v >> 24) & 15u]);
            vec4 hi = vec4(IQ4NL[(v >> 4) & 15u], IQ4NL[(v >> 12) & 15u], IQ4NL[(v >> 20) & 15u], IQ4NL[v >> 28]);
            sum += dot(lo, XV(xv + q)) + dot(hi, XV(xv + 4u + q));
        }
        return sum * h16(wb, 0u) * float(ls);
    }
    case K_IQ3_XXS: {
        // grid indices 2..65, scale|sign words 66..97.
        uint word = u32at(wb, 66u + 4u * ib);
        for (uint l = 0u; l < 4u; l++) {
            uint code = (word >> (7u * l)) & 127u;
            uint sg = code | ((bitCount(code) & 1u) << 7);
            uint g0 = grid3x[u8at(wb, 2u + ib * 8u + 2u * l)];
            uint g1 = grid3x[u8at(wb, 3u + ib * 8u + 2u * l)];
            sum += dot(bytes4(g0) * signs4(sg), XV(xv + 2u * l)) + dot(bytes4(g1) * signs4(sg >> 4), XV(xv + 2u * l + 1u));
        }
        return sum * h16(wb, 0u) * (0.5 + float(word >> 28)) * 0.5;
    }
    case K_IQ3_S: {
        // qs 2..65, qh 66..73, signs 74..105, scales 106..109.
        uint high = u8at(wb, 66u + ib);
        uint sub = (u8at(wb, 106u + ib / 2u) >> (4u * (ib % 2u))) & 15u;
        for (uint o = 0u; o < 4u; o++) {
            uint first = 2u + ib * 8u + o * 2u;
            uint a = grid3s[u8at(wb, first) | ((high << (8u - 2u * o)) & 256u)];
            uint b = grid3s[u8at(wb, first + 1u) | ((high << (7u - 2u * o)) & 256u)];
            uint sg = u8at(wb, 74u + ib * 4u + o);
            sum += dot(bytes4(a) * signs4(sg), XV(xv + 2u * o)) + dot(bytes4(b) * signs4(sg >> 4), XV(xv + 2u * o + 1u));
        }
        return sum * h16(wb, 0u) * float(1u + 2u * sub);
    }
    case K_IQ2_S: {
        // qs 2..33, signs 34..65, qh 66..73, scales 74..81.
        uint sc = u8at(wb, 74u + ib), qh = u8at(wb, 66u + ib);
        float s0 = 0.0, s1 = 0.0;
        for (uint o = 0u; o < 4u; o++) {
            uint idx = u8at(wb, 2u + ib * 4u + o) | ((qh << (8u - 2u * o)) & 0x300u);
            uint sg = u8at(wb, 34u + ib * 4u + o);
            float v = dot(bytes4(grid2[2u * idx]) * signs4(sg), XV(xv + 2u * o))
                + dot(bytes4(grid2[2u * idx + 1u]) * signs4(sg >> 4), XV(xv + 2u * o + 1u));
            if (o < 2u) s0 += v; else s1 += v;
        }
        return h16(wb, 0u) * 0.25 * ((0.5 + float(sc & 15u)) * s0 + (0.5 + float(sc >> 4)) * s1);
    }
    }
    return 0.0;
}

// The 32 values of part `ib` of the block at `wb`, as eight vec4s (for products with several
// inputs: decoded once, used for each).
void dequant32(uint kind, uint wb, uint ib, out vec4 v[8]) {
    switch (kind) {
    case K_F32:
        for (uint k = 0u; k < 8u; k++) v[k] = uintBitsToFloat(WRD4((wb >> 4) + k));
        return;
    case K_F16:
        for (uint k = 0u; k < 4u; k++) {
            uvec4 u = WRD4((wb >> 4) + k);
            v[2u * k] = vec4(unpackHalf2x16(u.x), unpackHalf2x16(u.y));
            v[2u * k + 1u] = vec4(unpackHalf2x16(u.z), unpackHalf2x16(u.w));
        }
        return;
    case K_BF16:
        for (uint k = 0u; k < 4u; k++) {
            uvec4 u = WRD4((wb >> 4) + k);
            v[2u * k] = vec4(uintBitsToFloat(u.x << 16), uintBitsToFloat(u.x & 0xffff0000u),
                             uintBitsToFloat(u.y << 16), uintBitsToFloat(u.y & 0xffff0000u));
            v[2u * k + 1u] = vec4(uintBitsToFloat(u.z << 16), uintBitsToFloat(u.z & 0xffff0000u),
                                  uintBitsToFloat(u.w << 16), uintBitsToFloat(u.w & 0xffff0000u));
        }
        return;
    case K_Q8_0: {
        float d = h16(wb, 0u);
        for (uint k = 0u; k < 8u; k++) v[k] = sbytes4(u32at(wb, 2u + 4u * k)) * d;
        return;
    }
    case K_Q4_0:
    case K_IQ4_NL: {
        float d = h16(wb, 0u);
        for (uint k = 0u; k < 4u; k++) {
            uint u = u32at(wb, 2u + 4u * k);
            vec4 a = nib_lo(u), b = nib_hi(u);
            if (kind == K_IQ4_NL) {
                a = vec4(IQ4NL[uint(a.x)], IQ4NL[uint(a.y)], IQ4NL[uint(a.z)], IQ4NL[uint(a.w)]);
                b = vec4(IQ4NL[uint(b.x)], IQ4NL[uint(b.y)], IQ4NL[uint(b.z)], IQ4NL[uint(b.w)]);
            } else {
                a -= 8.0;
                b -= 8.0;
            }
            v[k] = a * d;
            v[4u + k] = b * d;
        }
        return;
    }
    case K_Q4_1: {
        float d = h16(wb, 0u), m = h16(wb, 2u);
        for (uint k = 0u; k < 4u; k++) {
            uint u = u32at(wb, 4u * (1u + k));
            v[k] = nib_lo(u) * d + m;
            v[4u + k] = nib_hi(u) * d + m;
        }
        return;
    }
    case K_Q5_0:
    case K_Q5_1: {
        bool one = kind == K_Q5_1;
        uint qh = one ? u32at(wb, 4u * (1u)) : u32at(wb, 2u);
        float d = h16(wb, 0u), m = one ? h16(wb, 2u) : -16.0 * d;
        for (uint k = 0u; k < 4u; k++) {
            uint u = one ? u32at(wb, 4u * (2u + k)) : u32at(wb, 6u + 4u * k);
            vec4 hl = vec4((qh >> (4u * k)) & 1u, (qh >> (4u * k + 1u)) & 1u,
                           (qh >> (4u * k + 2u)) & 1u, (qh >> (4u * k + 3u)) & 1u);
            vec4 hh = vec4((qh >> (16u + 4u * k)) & 1u, (qh >> (17u + 4u * k)) & 1u,
                           (qh >> (18u + 4u * k)) & 1u, (qh >> (19u + 4u * k)) & 1u);
            v[k] = (nib_lo(u) + 16.0 * hl) * d + m;
            v[4u + k] = (nib_hi(u) + 16.0 * hh) * d + m;
        }
        return;
    }
    case K_Q2_0: {
        float d = h16(wb, 0u);
        for (uint k = 0u; k < 2u; k++) {
            uint u = u32at(wb, 2u + ib * 8u + 4u * k);
            for (uint b = 0u; b < 4u; b++) {
                uint c = byte_of(u, b);
                v[4u * k + b] = (vec4(c & 3u, (c >> 2) & 3u, (c >> 4) & 3u, c >> 6) - 1.0) * d;
            }
        }
        return;
    }
    case K_Q2_K: {
        uint half_ = ib / 4u, j = ib % 4u;
        float d = h16(wb, 80u), dmin = h16(wb, 82u);
        for (uint part = 0u; part < 2u; part++) {
            uint sc = u8at(wb, half_ * 8u + j * 2u + part);
            float a = d * float(sc & 15u), m = dmin * float(sc >> 4);
            for (uint k = 0u; k < 4u; k++) {
                uint u = u32at(wb, 4u * (4u + half_ * 8u + part * 4u + k));
                vec4 q = vec4((u >> (2u * j)) & 3u, (u >> (8u + 2u * j)) & 3u,
                              (u >> (16u + 2u * j)) & 3u, (u >> (24u + 2u * j)) & 3u);
                v[part * 4u + k] = q * a - m;
            }
        }
        return;
    }
    case K_Q3_K: {
        uint half_ = ib / 4u, j = ib % 4u, m = half_ * 4u + j;
        float d = h16(wb, 108u);
        for (uint part = 0u; part < 2u; part++) {
            uint is = half_ * 8u + j * 2u + part, wi = is / 4u, b = is % 4u;
            uint low = (u8at(wb, 96u + ((wi & 1u) != 0u ? 4u : 0u) + b) >> (wi >= 2u ? 4u : 0u)) & 15u;
            uint high = (u8at(wb, 104u + b) >> (2u * wi)) & 3u;
            float sc = d * float(int(low | (high << 4)) - 32);
            for (uint k = 0u; k < 4u; k++) {
                uint u = u32at(wb, 4u * (8u + half_ * 8u + part * 4u + k));
                uint hm = u32at(wb, 4u * (part * 4u + k));
                vec4 q = vec4((u >> (2u * j)) & 3u, (u >> (8u + 2u * j)) & 3u,
                              (u >> (16u + 2u * j)) & 3u, (u >> (24u + 2u * j)) & 3u);
                v[part * 4u + k] = (q - 4.0 * (1.0 - bit4(hm, m))) * sc;
            }
        }
        return;
    }
    case K_Q4_K: {
        uint group = ib / 2u, shift = 4u * (ib % 2u);
        uvec2 sm = scale_min(wb, ib);
        float a = h16(wb, 0u) * float(sm.x), m = h16(wb, 2u) * float(sm.y);
        for (uint k = 0u; k < 8u; k++) v[k] = nib_lo(u32at(wb, 4u * (4u + group * 8u + k)) >> shift) * a - m;
        return;
    }
    case K_Q5_K: {
        uint group = ib / 2u, nib = ib % 2u, hb = 2u * group + nib;
        uvec2 sm = scale_min(wb, ib);
        float a = h16(wb, 0u) * float(sm.x), m = h16(wb, 2u) * float(sm.y);
        for (uint k = 0u; k < 8u; k++) {
            uint u = u32at(wb, 4u * (12u + group * 8u + k)) >> (4u * nib);
            v[k] = (nib_lo(u) + 16.0 * bit4(u32at(wb, 4u * (4u + k)), hb)) * a - m;
        }
        return;
    }
    case K_Q6_K: {
        uint half_ = ib / 4u, quarter = ib % 4u;
        uint sc = u16at(wb, 192u + half_ * 8u + quarter * 2u);
        float d = h16(wb, 208u);
        float a = d * float(bitfieldExtract(int(sc), 0, 8)), b = d * float(bitfieldExtract(int(sc), 8, 8));
        for (uint k = 0u; k < 8u; k++) {
            uint lo = u32at(wb, 4u * (half_ * 16u + (quarter & 1u) * 8u + k)) >> (4u * (quarter >> 1));
            uint hi = u32at(wb, 4u * (32u + half_ * 8u + k)) >> (2u * quarter);
            vec4 q = nib_lo(lo) + 16.0 * vec4(hi & 3u, (hi >> 8) & 3u, (hi >> 16) & 3u, (hi >> 24) & 3u) - 32.0;
            v[k] = q * (k < 4u ? a : b);
        }
        return;
    }
    case K_IQ4_XS: {
        uint sh = u16at(wb, 2u);
        uint sl = (u8at(wb, 4u + ib / 2u) >> (4u * (ib % 2u))) & 15u;
        float d = h16(wb, 0u) * float(int(sl | (((sh >> (2u * ib)) & 3u) << 4)) - 32);
        for (uint q = 0u; q < 4u; q++) {
            uint u = u32at(wb, 4u * (2u + ib * 4u + q));
            v[q] = vec4(IQ4NL[u & 15u], IQ4NL[(u >> 8) & 15u], IQ4NL[(u >> 16) & 15u], IQ4NL[(u >> 24) & 15u]) * d;
            v[4u + q] = vec4(IQ4NL[(u >> 4) & 15u], IQ4NL[(u >> 12) & 15u], IQ4NL[(u >> 20) & 15u], IQ4NL[u >> 28]) * d;
        }
        return;
    }
    case K_IQ3_XXS: {
        uint word = u32at(wb, 66u + 4u * ib);
        float d = h16(wb, 0u) * (0.5 + float(word >> 28)) * 0.5;
        for (uint l = 0u; l < 4u; l++) {
            uint code = (word >> (7u * l)) & 127u;
            uint sg = code | ((bitCount(code) & 1u) << 7);
            v[2u * l] = bytes4(grid3x[u8at(wb, 2u + ib * 8u + 2u * l)]) * signs4(sg) * d;
            v[2u * l + 1u] = bytes4(grid3x[u8at(wb, 3u + ib * 8u + 2u * l)]) * signs4(sg >> 4) * d;
        }
        return;
    }
    case K_IQ3_S: {
        uint high = u8at(wb, 66u + ib);
        uint sub = (u8at(wb, 106u + ib / 2u) >> (4u * (ib % 2u))) & 15u;
        float d = h16(wb, 0u) * float(1u + 2u * sub);
        for (uint o = 0u; o < 4u; o++) {
            uint first = 2u + ib * 8u + o * 2u;
            uint a = grid3s[u8at(wb, first) | ((high << (8u - 2u * o)) & 256u)];
            uint b = grid3s[u8at(wb, first + 1u) | ((high << (7u - 2u * o)) & 256u)];
            uint sg = u8at(wb, 74u + ib * 4u + o);
            v[2u * o] = bytes4(a) * signs4(sg) * d;
            v[2u * o + 1u] = bytes4(b) * signs4(sg >> 4) * d;
        }
        return;
    }
    case K_IQ2_S: {
        uint sc = u8at(wb, 74u + ib), qh = u8at(wb, 66u + ib);
        float d = h16(wb, 0u) * 0.25;
        for (uint o = 0u; o < 4u; o++) {
            uint idx = u8at(wb, 2u + ib * 4u + o) | ((qh << (8u - 2u * o)) & 0x300u);
            uint sg = u8at(wb, 34u + ib * 4u + o);
            float f = d * (0.5 + float(o < 2u ? (sc & 15u) : (sc >> 4)));
            v[2u * o] = bytes4(grid2[2u * idx]) * signs4(sg) * f;
            v[2u * o + 1u] = bytes4(grid2[2u * idx + 1u]) * signs4(sg >> 4) * f;
        }
        return;
    }
    }
    for (uint k = 0u; k < 8u; k++) v[k] = vec4(0.0);
}

// Values [8j, 8j + 8) of the block at byte wb, as two vec4s: one group a lane decodes beside
// its neighbours' (lanes reading one block's bytes together). IQ4NLV: the IQ4_NL table (a
// kernel may define it in shared memory).
#ifndef IQ4NLV
#define IQ4NLV IQ4NL
#endif
vec4 iq4(uint u) { return vec4(IQ4NLV[u & 15u], IQ4NLV[(u >> 8) & 15u], IQ4NLV[(u >> 16) & 15u], IQ4NLV[(u >> 24) & 15u]); }
void dequant8(uint kind, uint wb, uint j, out vec4 v0, out vec4 v1) {
    switch (kind) {
    case K_IQ2_S: {
        uint ib = j / 4u, o = j % 4u;
        uint sc = u8at(wb, 74u + ib), qh = u8at(wb, 66u + ib);
        uint idx = u8at(wb, 2u + ib * 4u + o) | ((qh << (8u - 2u * o)) & 0x300u);
        uint sg = u8at(wb, 34u + ib * 4u + o);
        float f = h16(wb, 0u) * 0.25 * (0.5 + float(o < 2u ? (sc & 15u) : (sc >> 4)));
        v0 = bytes4(grid2[2u * idx]) * signs4(sg) * f;
        v1 = bytes4(grid2[2u * idx + 1u]) * signs4(sg >> 4) * f;
        return;
    }
    case K_IQ3_S: {
        uint ib = j / 4u, o = j % 4u;
        uint high = u8at(wb, 66u + ib);
        uint sub = (u8at(wb, 106u + ib / 2u) >> (4u * (ib % 2u))) & 15u;
        float d = h16(wb, 0u) * float(1u + 2u * sub);
        uint first = 2u + ib * 8u + o * 2u;
        uint a = grid3s[u8at(wb, first) | ((high << (8u - 2u * o)) & 256u)];
        uint b = grid3s[u8at(wb, first + 1u) | ((high << (7u - 2u * o)) & 256u)];
        uint sg = u8at(wb, 74u + ib * 4u + o);
        v0 = bytes4(a) * signs4(sg) * d;
        v1 = bytes4(b) * signs4(sg >> 4) * d;
        return;
    }
    case K_IQ3_XXS: {
        uint ib = j / 4u, l = j % 4u;
        uint word = u32at(wb, 66u + 4u * ib);
        float d = h16(wb, 0u) * (0.5 + float(word >> 28)) * 0.5;
        uint code = (word >> (7u * l)) & 127u;
        uint sg = code | ((bitCount(code) & 1u) << 7);
        v0 = bytes4(grid3x[u8at(wb, 2u + ib * 8u + 2u * l)]) * signs4(sg) * d;
        v1 = bytes4(grid3x[u8at(wb, 3u + ib * 8u + 2u * l)]) * signs4(sg >> 4) * d;
        return;
    }
    case K_IQ4_XS: {
        uint ib = j / 4u, g = j % 4u;
        uint sh = u16at(wb, 2u);
        uint sl = (u8at(wb, 4u + ib / 2u) >> (4u * (ib % 2u))) & 15u;
        float d = h16(wb, 0u) * float(int(sl | (((sh >> (2u * ib)) & 3u) << 4)) - 32);
        uint q = 2u * (g % 2u), s = g < 2u ? 0u : 4u;
        v0 = iq4(u32at(wb, 4u * (2u + ib * 4u + q)) >> s) * d;
        v1 = iq4(u32at(wb, 4u * (2u + ib * 4u + q + 1u)) >> s) * d;
        return;
    }
    case K_IQ4_NL: {
        float d = h16(wb, 0u);
        uint q = 2u * (j % 2u), s = j < 2u ? 0u : 4u;
        v0 = iq4(u32at(wb, 2u + 4u * q) >> s) * d;
        v1 = iq4(u32at(wb, 2u + 4u * (q + 1u)) >> s) * d;
        return;
    }
    case K_Q4_K: {
        uint ib = j / 4u, k = 2u * (j % 4u);
        uint group = ib / 2u, shift = 4u * (ib % 2u);
        uvec2 sm = scale_min(wb, ib);
        float a = h16(wb, 0u) * float(sm.x), m = h16(wb, 2u) * float(sm.y);
        v0 = nib_lo(u32at(wb, 4u * (4u + group * 8u + k)) >> shift) * a - m;
        v1 = nib_lo(u32at(wb, 4u * (5u + group * 8u + k)) >> shift) * a - m;
        return;
    }
    case K_Q5_K: {
        uint ib = j / 4u, k = 2u * (j % 4u);
        uint group = ib / 2u, nib = ib % 2u, hb = 2u * group + nib;
        uvec2 sm = scale_min(wb, ib);
        float a = h16(wb, 0u) * float(sm.x), m = h16(wb, 2u) * float(sm.y);
        uint u0 = u32at(wb, 4u * (12u + group * 8u + k)) >> (4u * nib);
        uint u1 = u32at(wb, 4u * (13u + group * 8u + k)) >> (4u * nib);
        v0 = (nib_lo(u0) + 16.0 * bit4(u32at(wb, 4u * (4u + k)), hb)) * a - m;
        v1 = (nib_lo(u1) + 16.0 * bit4(u32at(wb, 4u * (5u + k)), hb)) * a - m;
        return;
    }
    case K_Q6_K: {
        uint ib = j / 4u, sub = j % 4u, k = 2u * sub;
        uint half_ = ib / 4u, quarter = ib % 4u;
        uint sc = u16at(wb, 192u + half_ * 8u + quarter * 2u);
        float d = h16(wb, 208u);
        float f = d * float(sub < 2u ? bitfieldExtract(int(sc), 0, 8) : bitfieldExtract(int(sc), 8, 8));
        uint lo0 = u32at(wb, 4u * (half_ * 16u + (quarter & 1u) * 8u + k)) >> (4u * (quarter >> 1));
        uint lo1 = u32at(wb, 4u * (half_ * 16u + (quarter & 1u) * 8u + k + 1u)) >> (4u * (quarter >> 1));
        uint hi0 = u32at(wb, 4u * (32u + half_ * 8u + k)) >> (2u * quarter);
        uint hi1 = u32at(wb, 4u * (33u + half_ * 8u + k)) >> (2u * quarter);
        v0 = (nib_lo(lo0) + 16.0 * vec4(hi0 & 3u, (hi0 >> 8) & 3u, (hi0 >> 16) & 3u, (hi0 >> 24) & 3u) - 32.0) * f;
        v1 = (nib_lo(lo1) + 16.0 * vec4(hi1 & 3u, (hi1 >> 8) & 3u, (hi1 >> 16) & 3u, (hi1 >> 24) & 3u) - 32.0) * f;
        return;
    }
    case K_Q8_0: {
        float d = h16(wb, 0u);
        v0 = sbytes4(u32at(wb, 2u + 8u * j)) * d;
        v1 = sbytes4(u32at(wb, 6u + 8u * j)) * d;
        return;
    }
    case K_F32: {
        uint o = 32u * j;
        v0 = uintBitsToFloat(uvec4(u32at(wb, o), u32at(wb, o + 4u), u32at(wb, o + 8u), u32at(wb, o + 12u)));
        v1 = uintBitsToFloat(uvec4(u32at(wb, o + 16u), u32at(wb, o + 20u), u32at(wb, o + 24u), u32at(wb, o + 28u)));
        return;
    }
    case K_F16: {
        uint o = 16u * j;
        uvec4 u = uvec4(u32at(wb, o), u32at(wb, o + 4u), u32at(wb, o + 8u), u32at(wb, o + 12u));
        v0 = vec4(unpackHalf2x16(u.x), unpackHalf2x16(u.y));
        v1 = vec4(unpackHalf2x16(u.z), unpackHalf2x16(u.w));
        return;
    }
    case K_BF16: {
        uint o = 16u * j;
        uvec4 u = uvec4(u32at(wb, o), u32at(wb, o + 4u), u32at(wb, o + 8u), u32at(wb, o + 12u));
        v0 = vec4(uintBitsToFloat(u.x << 16), uintBitsToFloat(u.x & 0xffff0000u), uintBitsToFloat(u.y << 16), uintBitsToFloat(u.y & 0xffff0000u));
        v1 = vec4(uintBitsToFloat(u.z << 16), uintBitsToFloat(u.z & 0xffff0000u), uintBitsToFloat(u.w << 16), uintBitsToFloat(u.w & 0xffff0000u));
        return;
    }
    case K_Q2_0: {
        float d = h16(wb, 0u);
        uint c0 = u8at(wb, 2u + 2u * j), c1 = u8at(wb, 3u + 2u * j);
        v0 = (vec4(c0 & 3u, (c0 >> 2) & 3u, (c0 >> 4) & 3u, c0 >> 6) - 1.0) * d;
        v1 = (vec4(c1 & 3u, (c1 >> 2) & 3u, (c1 >> 4) & 3u, c1 >> 6) - 1.0) * d;
        return;
    }
    }
    vec4 v[8];
    dequant32(kind, wb, j / 4u, v);
    v0 = v[2u * (j % 4u)];
    v1 = v[2u * (j % 4u) + 1u];
}
