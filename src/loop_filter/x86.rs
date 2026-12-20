//! §7.14.6. Four lines per half of a vector: p in the low half, q in
//! the high half. Swapping halves reflects a tap across the edge.
use super::{EdgeStrength, Lanes};
use core::arch::x86_64::*;

#[inline(always)]
fn swap(v: __m128i) -> __m128i {
    // SAFETY: the module is built only with SSE2.
    unsafe { _mm_shuffle_epi32::<0x4e>(v) }
}

#[inline(always)]
fn distance(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: SSE2, post-Clip1 samples in 0..=4095.
    unsafe { _mm_max_epi16(_mm_sub_epi16(a, b), _mm_sub_epi16(b, a)) }
}

#[inline(always)]
fn either(v: __m128i) -> __m128i {
    // SAFETY: SSE2. The larger deviation on either side sets the mask.
    unsafe { _mm_max_epi16(v, swap(v)) }
}

/// The outermost tap on each side is repeated past the window. Moving
/// outwards by one adds that tap and drops one from the opposite side.
#[inline(always)]
fn wide<const N: usize>(src: &[__m128i; 7], mask: __m128i, out: &mut [__m128i; 7]) {
    // SAFETY: SSE2. The 12-bit maximum including rounding is
    // 16 * 4095 + 8 = 65528. Shift the unsigned sum, not a signed lane.
    unsafe {
        let mut side = src[0];
        for &v in &src[1..N] {
            side = _mm_add_epi16(side, v);
        }
        let bias = _mm_set1_epi16(if N == 6 { 8 } else { 4 });
        let mut sum = _mm_add_epi16(_mm_add_epi16(side, swap(side)), _mm_add_epi16(src[N], bias));
        for i in 0..N {
            if i > 0 {
                sum = _mm_add_epi16(_mm_sub_epi16(sum, swap(src[N - i])), src[N]);
            }
            let mut v = _mm_add_epi16(sum, src[i]);
            if N != 3 {
                let prev = if i == 0 { swap(src[0]) } else { src[i - 1] };
                v = _mm_add_epi16(v, _mm_add_epi16(prev, src[i + 1]));
            }
            let rounded = if N == 6 {
                _mm_srli_epi16::<4>(v)
            } else {
                _mm_srli_epi16::<3>(v)
            };
            out[i] = _mm_or_si128(_mm_and_si128(mask, rounded), _mm_andnot_si128(mask, out[i]));
        }
    }
}

#[inline(always)]
pub(super) fn filter<const T: usize>(taps: [Lanes; T], st: &EdgeStrength) -> Option<[Lanes; T]> {
    let h = T / 2;
    // SAFETY: enabled only on SSE2. Each load/store spans a whole [i32; 4],
    // unaligned. A signed lane fits the strongest narrow delta: 3*4095+2048.
    unsafe {
        let zero = _mm_setzero_si128();
        let mut pair = [zero; 7];
        let load = |v: &Lanes| _mm_loadu_si128(v.as_ptr().cast());
        for k in 0..h {
            pair[k] = _mm_packs_epi32(load(&taps[h - 1 - k]), load(&taps[h + k]));
        }
        let [a, b, c, d, e, f, g] = pair;
        let inner = distance(a, b);
        let mut gradient = inner;
        if T >= 6 {
            gradient = _mm_max_epi16(gradient, distance(b, c));
        }
        if T >= 8 {
            gradient = _mm_max_epi16(gradient, distance(c, d));
        }
        let jump = _mm_add_epi16(
            _mm_slli_epi16::<1>(distance(a, swap(a))),
            _mm_srli_epi16::<1>(distance(b, swap(b))),
        );
        let splat = |v: i32| _mm_set1_epi16(v as i16);
        let blocked = _mm_or_si128(
            _mm_cmpgt_epi16(either(gradient), splat(st.limit)),
            _mm_cmpgt_epi16(jump, splat(st.blimit)),
        );
        let active = _mm_cmpeq_epi16(blocked, zero);
        if _mm_movemask_epi8(active) == 0 {
            return None;
        }
        let mut flat = zero;
        if T >= 6 {
            let mut dev = _mm_max_epi16(inner, distance(a, c));
            if T >= 8 {
                dev = _mm_max_epi16(dev, distance(a, d));
            }
            flat = _mm_andnot_si128(_mm_cmpgt_epi16(either(dev), splat(st.one)), active);
        }
        let mut out = pair;
        let narrow = _mm_andnot_si128(flat, active);
        if _mm_movemask_epi8(narrow) != 0 {
            let hev = _mm_cmpgt_epi16(either(inner), splat(st.thresh));
            let clamp = |v| _mm_min_epi16(splat(st.hi), _mm_max_epi16(splat(st.lo), v));
            let clip = |v| _mm_min_epi16(splat(st.half + st.hi), _mm_max_epi16(zero, v));
            let outer = _mm_and_si128(hev, clamp(_mm_sub_epi16(b, swap(b))));
            let diff = _mm_sub_epi16(swap(a), a);
            let delta = clamp(_mm_add_epi16(outer, _mm_mullo_epi16(diff, splat(3))));
            // Use the p-side delta for both asymmetric rounding rules.
            let q = _mm_srai_epi16::<3>(clamp(_mm_add_epi16(delta, splat(4))));
            let p = _mm_srai_epi16::<3>(clamp(_mm_add_epi16(delta, splat(3))));
            let centre = _mm_unpacklo_epi64(p, _mm_sub_epi16(zero, q));
            let half = _mm_srai_epi16::<1>(_mm_add_epi16(q, splat(1)));
            let side = _mm_unpacklo_epi64(half, _mm_sub_epi16(zero, half));
            out[0] = clip(_mm_add_epi16(a, _mm_and_si128(narrow, centre)));
            out[1] = clip(_mm_add_epi16(
                b,
                _mm_and_si128(_mm_andnot_si128(hev, narrow), side),
            ));
        }
        if T >= 6 && _mm_movemask_epi8(flat) != 0 {
            if T == 14 {
                let dev = _mm_max_epi16(
                    distance(a, e),
                    _mm_max_epi16(distance(a, f), distance(a, g)),
                );
                let far = _mm_andnot_si128(_mm_cmpgt_epi16(either(dev), splat(st.one)), flat);
                if _mm_movemask_epi8(far) != 0 {
                    wide::<6>(&pair, far, &mut out);
                }
                flat = _mm_andnot_si128(far, flat);
            }
            if T == 6 {
                wide::<2>(&pair, flat, &mut out);
            } else if _mm_movemask_epi8(flat) != 0 {
                wide::<3>(&pair, flat, &mut out);
            }
        }
        let mut result = taps;
        for (k, &v) in out[..h].iter().enumerate() {
            _mm_storeu_si128(
                result[h - 1 - k].as_mut_ptr().cast(),
                _mm_unpacklo_epi16(v, zero),
            );
            _mm_storeu_si128(
                result[h + k].as_mut_ptr().cast(),
                _mm_unpackhi_epi16(v, zero),
            );
        }
        Some(result)
    }
}
