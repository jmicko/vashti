//! Products of GGUF rows with an input on the CPU, the input quantized to 8 bits as GGML's
//! CPU path does it: per 256 values (Q8_K) for the formats of 256-value blocks, per 32 (Q8_0)
//! for those of 32 or 64. The AVX2 kernels follow GGML's x86 ones (`ggml_vec_dot_*`; MIT);
//! formats without one decode each row to f32.
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use kuno_text::TensorType;
use kuno_text::quant::{IQ2_S_GRID, IQ3_S_GRID, IQ3_XXS_GRID, IQ4_NL_VALUES};

/// An input quantized per `block` values: `x[i] ~ d[i / block] * q[i]`; `sums[b]`: the sum
/// of block b's q.
pub struct Q8 {
    pub block: usize,
    pub d: Vec<f32>,
    pub q: Vec<i8>,
    pub sums: Vec<i32>,
    /// The input itself (for the formats decoded to f32).
    pub x: Vec<f32>,
}

impl Q8 {
    /// GGML's `quantize_row_q8_K_ref` (block 256) / `quantize_row_q8_0_ref` (block 32).
    /// `block` 0 keeps only the input (formats decoded to f32).
    pub fn new(x: &[f32], block: usize) -> Self {
        if block == 0 {
            return Self { block, d: Vec::new(), q: Vec::new(), sums: Vec::new(), x: x.to_vec() };
        }
        assert!(x.len().is_multiple_of(block));
        let n = x.len() / block;
        let (mut d, mut q, mut sums) = (Vec::with_capacity(n), vec![0i8; x.len()], Vec::with_capacity(n));
        for (b, out) in x.chunks_exact(block).zip(q.chunks_exact_mut(block)) {
            if block == 256 {
                let (mut amax, mut max) = (0f32, 0f32);
                for &v in b {
                    if v.abs() > amax {
                        amax = v.abs();
                        max = v;
                    }
                }
                if amax == 0.0 {
                    d.push(0.0);
                    sums.push(0);
                    continue;
                }
                let iscale = -127.0 / max;
                for (o, &v) in out.iter_mut().zip(b) {
                    *o = ((iscale * v).round_ties_even() as i32).min(127) as i8;
                }
                d.push(1.0 / iscale);
            } else {
                let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let dd = amax / 127.0;
                let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
                for (o, &v) in out.iter_mut().zip(b) {
                    *o = (v * id).round() as i8;
                }
                // GGML stores the Q8_0 scale as f16.
                d.push(kuno_text::quant::f16_to_f32(f32_to_f16(dd)));
            }
            sums.push(out.iter().map(|&v| i32::from(v)).sum());
        }
        Self { block, d, q, sums, x: x.to_vec() }
    }
}

/// Round-to-nearest-even f32 to f16 bits (finite inputs).
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - exp) as u32;
        let half = 1 << (shift - 1);
        let rounded = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let rounded = mant + 0xfff + ((mant >> 13) & 1);
    if rounded & 0x80_0000 != 0 {
        let e = exp + 1;
        if e >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((exp as u16) << 10) | (rounded >> 13) as u16
}

fn half(b: &[u8]) -> f32 {
    kuno_text::quant::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// The input block size a format's kernel takes (256: Q8_K, 32: Q8_0; 0: f32 input).
pub fn input_block(kind: TensorType) -> usize {
    if !avx2() {
        return 0;
    }
    match kind {
        TensorType::Iq2S | TensorType::Iq3S | TensorType::Iq4Xs | TensorType::Iq3Xxs => 256,
        TensorType::Iq4Nl | TensorType::Q2_0 => 32,
        _ => 0,
    }
}

fn avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// One raw GGUF row dotted with the input (quantized as `input_block(kind)` says).
pub fn dot(kind: TensorType, row: &[u8], x: &Q8, scratch: &mut Vec<f32>) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x.block == input_block(kind) && x.block != 0 {
        // SAFETY: AVX2 and FMA were detected (input_block); the kernels read only within
        // `row` and `x`, whose lengths are checked against each other.
        unsafe {
            return match kind {
                TensorType::Iq2S => dot_iq2_s(row, x),
                TensorType::Iq3S => dot_iq3_s(row, x),
                TensorType::Iq4Xs => dot_iq4_xs(row, x),
                TensorType::Iq3Xxs => dot_iq3_xxs(row, x),
                TensorType::Iq4Nl => dot_iq4_nl(row, x),
                TensorType::Q2_0 => dot_q2_0(row, x),
                _ => unreachable!(),
            };
        }
    }
    scratch.resize(x.x.len(), 0.0);
    kind.decode(row, scratch).expect("row");
    scratch.iter().zip(&x.x).map(|(a, b)| a * b).sum()
}

#[cfg(target_arch = "x86_64")]
const SIGN_SHUFFLE: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
];
#[cfg(target_arch = "x86_64")]
const SIGN_BITS: [u8; 32] = [
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4,
    8, 16, 32, 64, 128,
];

/// GGML's `keven_signs_q2xs`: per 7-bit code the 8 signs (the eighth the parity) as bytes
/// 1 or -1.
fn even_signs() -> &'static [u64; 128] {
    static T: std::sync::OnceLock<[u64; 128]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u64; 128];
        for (c, e) in t.iter_mut().enumerate() {
            let s = c as u32 | ((c as u32).count_ones() & 1) << 7;
            for j in 0..8 {
                let b: u64 = if s >> j & 1 == 1 { 0xff } else { 0x01 };
                *e |= b << (8 * j);
            }
        }
        t
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_signs(signs: u32, q8: __m256i, shuffle: __m256i, bits: __m256i) -> __m256i {
    let s = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(signs as i32), shuffle), bits);
    let s = _mm256_cmpeq_epi8(s, bits);
    _mm256_sub_epi8(_mm256_xor_si256(s, q8), s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_movehdup_ps(s));
    _mm_cvtss_f32(s)
}

const QK: usize = 256;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_s(row: &[u8], x: &Q8) -> f32 {
    let blocks = row.len() / 82;
    assert_eq!(blocks * QK, x.q.len());
    let shuffle = unsafe { _mm256_loadu_si256(SIGN_SHUFFLE.as_ptr().cast()) };
    let bits = unsafe { _mm256_loadu_si256(SIGN_BITS.as_ptr().cast()) };
    let mut acc = _mm256_setzero_ps();
    for i in 0..blocks {
        let blk = &row[i * 82..][..82];
        let d = half(blk) * x.d[i];
        let b = &blk[2..];
        let (qs, signs, qh, scales) = (&b[0..32], &b[32..64], &b[64..72], &b[72..80]);
        let q8 = &x.q[i * QK..][..QK];
        let mut sums = _mm256_setzero_si256();
        for ib in (0..8).step_by(2) {
            // SAFETY: each load is 32 bytes within this block's 256 quantized values.
            let (q8a, q8b) = unsafe {
                (
                    _mm256_loadu_si256(q8[ib * 32..].as_ptr().cast()),
                    _mm256_loadu_si256(q8[ib * 32 + 32..].as_ptr().cast()),
                )
            };
            let g = |k: usize, h: usize, shift: usize| {
                IQ2_S_GRID[usize::from(qs[k]) | ((usize::from(qh[h]) << shift) & 0x300)] as i64
            };
            let a = _mm256_set_epi64x(g(ib * 4 + 3, ib, 2), g(ib * 4 + 2, ib, 4), g(ib * 4 + 1, ib, 6), g(ib * 4, ib, 8));
            let c = _mm256_set_epi64x(
                g(ib * 4 + 7, ib + 1, 2),
                g(ib * 4 + 6, ib + 1, 4),
                g(ib * 4 + 5, ib + 1, 6),
                g(ib * 4 + 4, ib + 1, 8),
            );
            let s = |k: usize| u32::from_le_bytes([signs[k], signs[k + 1], signs[k + 2], signs[k + 3]]);
            let xa = unsafe { apply_signs(s(ib * 4), q8a, shuffle, bits) };
            let xc = unsafe { apply_signs(s(ib * 4 + 4), q8b, shuffle, bits) };
            let da = _mm256_maddubs_epi16(a, xa);
            let dc = _mm256_maddubs_epi16(c, xc);
            let sc = |v: u8| 2 * i16::from(v) + 1;
            let (s0, s1, s2, s3) = (sc(scales[ib] & 15), sc(scales[ib] >> 4), sc(scales[ib + 1] & 15), sc(scales[ib + 1] >> 4));
            let ma = _mm256_set_epi16(s1, s1, s1, s1, s1, s1, s1, s1, s0, s0, s0, s0, s0, s0, s0, s0);
            let mc = _mm256_set_epi16(s3, s3, s3, s3, s3, s3, s3, s3, s2, s2, s2, s2, s2, s2, s2, s2);
            sums = _mm256_add_epi32(sums, _mm256_add_epi32(_mm256_madd_epi16(da, ma), _mm256_madd_epi16(dc, mc)));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sums), acc);
    }
    0.125 * unsafe { hsum(acc) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_s(row: &[u8], x: &Q8) -> f32 {
    let blocks = row.len() / 110;
    assert_eq!(blocks * QK, x.q.len());
    let shuffle = unsafe { _mm256_loadu_si256(SIGN_SHUFFLE.as_ptr().cast()) };
    let bits = unsafe { _mm256_loadu_si256(SIGN_BITS.as_ptr().cast()) };
    let mut acc = _mm256_setzero_ps();
    for i in 0..blocks {
        let blk = &row[i * 110..][..110];
        let d = half(blk) * x.d[i];
        let b = &blk[2..];
        let (qs, qh, signs, scales) = (&b[0..64], &b[64..72], &b[72..104], &b[104..108]);
        let q8 = &x.q[i * QK..][..QK];
        let mut sums = _mm256_setzero_si256();
        for ib in (0..8).step_by(2) {
            let (q8a, q8b) = unsafe {
                (
                    _mm256_loadu_si256(q8[ib * 32..].as_ptr().cast()),
                    _mm256_loadu_si256(q8[ib * 32 + 32..].as_ptr().cast()),
                )
            };
            let g = |k: usize, h: usize, l: usize| IQ3_S_GRID[usize::from(qs[k]) | ((usize::from(qh[h]) << (8 - l)) & 256)] as i32;
            let o = ib * 8;
            let a = _mm256_set_epi32(g(o + 7, ib, 7), g(o + 6, ib, 6), g(o + 5, ib, 5), g(o + 4, ib, 4), g(o + 3, ib, 3), g(o + 2, ib, 2), g(o + 1, ib, 1), g(o, ib, 0));
            let o = o + 8;
            let c = _mm256_set_epi32(
                g(o + 7, ib + 1, 7),
                g(o + 6, ib + 1, 6),
                g(o + 5, ib + 1, 5),
                g(o + 4, ib + 1, 4),
                g(o + 3, ib + 1, 3),
                g(o + 2, ib + 1, 2),
                g(o + 1, ib + 1, 1),
                g(o, ib + 1, 0),
            );
            let s = |k: usize| u32::from_le_bytes([signs[k], signs[k + 1], signs[k + 2], signs[k + 3]]);
            let xa = unsafe { apply_signs(s(ib * 4), q8a, shuffle, bits) };
            let xc = unsafe { apply_signs(s(ib * 4 + 4), q8b, shuffle, bits) };
            let da = _mm256_maddubs_epi16(a, xa);
            let dc = _mm256_maddubs_epi16(c, xc);
            let ls1 = 2 * i16::from(scales[ib / 2] & 15) + 1;
            let ls2 = 2 * i16::from(scales[ib / 2] >> 4) + 1;
            sums = _mm256_add_epi32(
                sums,
                _mm256_add_epi32(_mm256_madd_epi16(da, _mm256_set1_epi16(ls1)), _mm256_madd_epi16(dc, _mm256_set1_epi16(ls2))),
            );
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sums), acc);
    }
    unsafe { hsum(acc) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_xs(row: &[u8], x: &Q8) -> f32 {
    let blocks = row.len() / 136;
    assert_eq!(blocks * QK, x.q.len());
    let values = unsafe { _mm_loadu_si128(IQ4_NL_VALUES.as_ptr().cast()) };
    let m4 = _mm_set1_epi8(15);
    let mut acc = _mm256_setzero_ps();
    for i in 0..blocks {
        let b = &row[i * 136..][..136];
        let mut sh = u16::from_le_bytes([b[2], b[3]]);
        let (sl, qs) = (&b[4..8], &b[8..136]);
        let q8 = &x.q[i * QK..][..QK];
        let mut sums = _mm256_setzero_si256();
        for ib in (0..8).step_by(2) {
            let (bits1, bits2, q8a, q8b) = unsafe {
                (
                    _mm_loadu_si128(qs[ib * 16..].as_ptr().cast()),
                    _mm_loadu_si128(qs[ib * 16 + 16..].as_ptr().cast()),
                    _mm256_loadu_si256(q8[ib * 32..].as_ptr().cast()),
                    _mm256_loadu_si256(q8[ib * 32 + 32..].as_ptr().cast()),
                )
            };
            let expand = |v: __m128i| {
                _mm256_set_m128i(
                    _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(v, 4), m4)),
                    _mm_shuffle_epi8(values, _mm_and_si128(v, m4)),
                )
            };
            let (wa, wc) = (expand(bits1), expand(bits2));
            let pa = _mm256_maddubs_epi16(_mm256_sign_epi8(wa, wa), _mm256_sign_epi8(q8a, wa));
            let pc = _mm256_maddubs_epi16(_mm256_sign_epi8(wc, wc), _mm256_sign_epi8(q8b, wc));
            let ls1 = (i16::from(sl[ib / 2] & 15) | ((sh << 4) & 0x30) as i16) - 32;
            let ls2 = (i16::from(sl[ib / 2] >> 4) | ((sh << 2) & 0x30) as i16) - 32;
            sh >>= 4;
            sums = _mm256_add_epi32(
                sums,
                _mm256_add_epi32(_mm256_madd_epi16(pa, _mm256_set1_epi16(ls1)), _mm256_madd_epi16(pc, _mm256_set1_epi16(ls2))),
            );
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(half(b) * x.d[i]), _mm256_cvtepi32_ps(sums), acc);
    }
    unsafe { hsum(acc) }
}

/// GGML's `ggml_vec_dot_iq3_xxs_q8_K`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_xxs(row: &[u8], x: &Q8) -> f32 {
    let blocks = row.len() / 98;
    assert_eq!(blocks * QK, x.q.len());
    let signs = even_signs();
    let mut acc = _mm256_setzero_ps();
    for i in 0..blocks {
        let b = &row[i * 98..][..98];
        let d = half(b) * x.d[i];
        let (qs, gas) = (&b[2..66], &b[66..98]);
        let q8 = &x.q[i * QK..][..QK];
        let mut sums = _mm256_setzero_si256();
        for ib in (0..8).step_by(2) {
            let (q8a, q8b) = unsafe {
                (
                    _mm256_loadu_si256(q8[ib * 32..].as_ptr().cast()),
                    _mm256_loadu_si256(q8[ib * 32 + 32..].as_ptr().cast()),
                )
            };
            let g = |k: usize| IQ3_XXS_GRID[usize::from(qs[k])] as i32;
            let o = ib * 8;
            let a = _mm256_set_epi32(g(o + 7), g(o + 6), g(o + 5), g(o + 4), g(o + 3), g(o + 2), g(o + 1), g(o));
            let o = o + 8;
            let c = _mm256_set_epi32(g(o + 7), g(o + 6), g(o + 5), g(o + 4), g(o + 3), g(o + 2), g(o + 1), g(o));
            let w = |k: usize| u32::from_le_bytes([gas[4 * k], gas[4 * k + 1], gas[4 * k + 2], gas[4 * k + 3]]);
            let (w0, w1) = (w(ib), w(ib + 1));
            let sg = |v: u32| {
                _mm256_set_epi64x(
                    signs[((v >> 21) & 127) as usize] as i64,
                    signs[((v >> 14) & 127) as usize] as i64,
                    signs[((v >> 7) & 127) as usize] as i64,
                    signs[(v & 127) as usize] as i64,
                )
            };
            let xa = _mm256_sign_epi8(q8a, sg(w0));
            let xc = _mm256_sign_epi8(q8b, sg(w1));
            let da = _mm256_maddubs_epi16(a, xa);
            let dc = _mm256_maddubs_epi16(c, xc);
            let ls1 = 2 * (w0 >> 28) as i16 + 1;
            let ls2 = 2 * (w1 >> 28) as i16 + 1;
            sums = _mm256_add_epi32(
                sums,
                _mm256_add_epi32(_mm256_madd_epi16(da, _mm256_set1_epi16(ls1)), _mm256_madd_epi16(dc, _mm256_set1_epi16(ls2))),
            );
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sums), acc);
    }
    0.25 * unsafe { hsum(acc) }
}

/// GGML's `ggml_vec_dot_iq4_nl_q8_0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_nl(row: &[u8], x: &Q8) -> f32 {
    let blocks = row.len() / 18;
    assert_eq!(blocks * 32, x.q.len());
    let values = unsafe { _mm_loadu_si128(IQ4_NL_VALUES.as_ptr().cast()) };
    let m4 = _mm_set1_epi8(15);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for i in 0..blocks {
        let b = &row[i * 18..][..18];
        let (v, q8) = unsafe {
            (
                _mm_loadu_si128(b[2..].as_ptr().cast()),
                _mm256_loadu_si256(x.q[i * 32..].as_ptr().cast()),
            )
        };
        let w = _mm256_set_m128i(
            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(v, 4), m4)),
            _mm_shuffle_epi8(values, _mm_and_si128(v, m4)),
        );
        let p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8, w));
        let s = _mm256_madd_epi16(p, ones);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(half(b) * x.d[i]), _mm256_cvtepi32_ps(s), acc);
    }
    unsafe { hsum(acc) }
}

/// DASLab's Q2_0 (64 values per block: codes c of 2 bits, value d * (c - 1)) against Q8_0.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q2_0(row: &[u8], x: &Q8) -> f32 {
    let blocks = row.len() / 18;
    assert_eq!(blocks * 64, x.q.len());
    let m3 = _mm_set1_epi8(3);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for i in 0..blocks {
        let b = &row[i * 18..][..18];
        let v = unsafe { _mm_loadu_si128(b[2..].as_ptr().cast()) };
        // Codes in order: byte j holds values 4j..4j+3.
        let c0 = _mm_and_si128(v, m3);
        let c1 = _mm_and_si128(_mm_srli_epi16(v, 2), m3);
        let c2 = _mm_and_si128(_mm_srli_epi16(v, 4), m3);
        let c3 = _mm_and_si128(_mm_srli_epi16(v, 6), m3);
        let lo01 = _mm_unpacklo_epi8(c0, c1);
        let hi01 = _mm_unpackhi_epi8(c0, c1);
        let lo23 = _mm_unpacklo_epi8(c2, c3);
        let hi23 = _mm_unpackhi_epi8(c2, c3);
        let first = _mm256_set_m128i(_mm_unpackhi_epi16(lo01, lo23), _mm_unpacklo_epi16(lo01, lo23));
        let second = _mm256_set_m128i(_mm_unpackhi_epi16(hi01, hi23), _mm_unpacklo_epi16(hi01, hi23));
        let d = half(b);
        for (h, codes) in [first, second].into_iter().enumerate() {
            let k = 2 * i + h;
            let q8 = unsafe { _mm256_loadu_si256(x.q[k * 32..].as_ptr().cast()) };
            let s = _mm256_madd_epi16(_mm256_maddubs_epi16(codes, q8), ones);
            let total = _mm256_cvtepi32_ps(s);
            // sum (c - 1) q = sum c q - sum q
            let corr = _mm256_set_ps(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -(x.sums[k] as f32));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * x.d[k]), _mm256_add_ps(total, corr), acc);
        }
    }
    unsafe { hsum(acc) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random rows of each format against the decoded rows' f64 sums with the quantized
    /// input (the kernels must agree with decode-then-dot to rounding).
    #[test]
    fn kernels_match_decoding() {
        if !avx2() {
            return;
        }
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for kind in [TensorType::Iq2S, TensorType::Iq3S, TensorType::Iq4Xs, TensorType::Iq3Xxs, TensorType::Iq4Nl, TensorType::Q2_0] {
            let cols = 2560;
            let blocks = cols / kind.block_elements() as usize;
            let bb = kind.block_bytes() as usize;
            let mut row = vec![0u8; blocks * bb];
            for b in row.iter_mut() {
                *b = next() as u8;
            }
            for blk in row.chunks_exact_mut(bb) {
                // A modest finite f16 scale.
                blk[0..2].copy_from_slice(&0x2c00u16.to_le_bytes());
            }
            let x: Vec<f32> = (0..cols).map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).collect();
            let q = Q8::new(&x, input_block(kind));
            let mut dec = vec![0f32; cols];
            kind.decode(&row, &mut dec).unwrap();
            let want: f64 = dec
                .iter()
                .enumerate()
                .map(|(i, &w)| f64::from(w) * f64::from(q.d[i / q.block]) * f64::from(q.q[i]))
                .sum();
            let got = dot(kind, &row, &q, &mut Vec::new());
            let scale = dec.iter().map(|v| v.abs() as f64).sum::<f64>() * 0.5 / cols as f64 * (cols as f64).sqrt();
            assert!(((got as f64) - want).abs() <= 1e-4 * scale.max(1.0), "{kind:?}: {got} vs {want}");
        }
    }
}
