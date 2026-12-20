//! §7.15 arithmetic in eight signed 16-bit SSE4.1 lanes, the x86-64 twin
//! of `cdef/neon.rs`.
//! Samples and differences fit 13 bits; the weighted constrained sum is
//! bounded by 24 * 240 = 5760 at 12-bit depth. No saturating arithmetic
//! changes the specification's result.
//!
//! The entry points are safe and report whether they ran: they check for
//! SSE4.1 at run time and leave their outputs untouched when it is
//! missing, so the caller's scalar path is the fallback.
use crate::loop_filter::Sample;
use core::arch::x86_64::*;

#[inline(always)]
fn available() -> bool {
    std::arch::is_x86_feature_detected!("sse4.1")
}

/// `W` samples at `p` in 16-bit lanes (the upper four zero for `W == 4`).
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn load<const W: usize, P: Sample>(p: *const P) -> __m128i {
    // SAFETY: `Sample` storage is u8, u16 or i32 and the caller proves W
    // readable samples. Four-byte loads avoid overreading chroma rows.
    unsafe {
        if core::mem::size_of::<P>() == 1 {
            let bytes = if W == 8 {
                _mm_loadl_epi64(p.cast())
            } else {
                _mm_cvtsi32_si128(p.cast::<i32>().read_unaligned())
            };
            _mm_cvtepu8_epi16(bytes)
        } else if core::mem::size_of::<P>() == 2 {
            if W == 8 {
                _mm_loadu_si128(p.cast())
            } else {
                _mm_loadl_epi64(p.cast())
            }
        } else {
            let p = p.cast::<i32>();
            let lo = _mm_loadu_si128(p.cast());
            let hi = if W == 8 {
                _mm_loadu_si128(p.add(4).cast())
            } else {
                _mm_setzero_si128()
            };
            // Samples fit 16 bits, so the saturation never engages.
            _mm_packs_epi32(lo, hi)
        }
    }
}

/// §7.15.3 `constrain( d, strength, damping )` with the hoisted shift:
/// `sign( d ) * Min( |d|, Max( 0, strength - ( |d| >> shift ) ) )`.
#[inline]
#[target_feature(enable = "sse4.1")]
fn constrained(d: __m128i, strength: __m128i, shift: __m128i) -> __m128i {
    let a = _mm_abs_epi16(d);
    // `a` is non-negative, so the logical shift is the arithmetic one; a
    // count of 16 or more clears every lane, as `|d| >> shift` does.
    let limit = _mm_subs_epu16(strength, _mm_srl_epi16(a, shift));
    // `sign` zeroes the lanes where `d == 0`, where the magnitude is zero.
    _mm_sign_epi16(_mm_min_epi16(a, limit), d)
}

/// The §7.15.3 filter over a `W × height` block whose every tap lies
/// inside `src`: `base` is the block's first sample in `src`, `dst` starts
/// at the block's first output sample, `pri` / `sec` are the `(offset,
/// weight)` taps grouped by distance (pairs for primary, groups of four
/// for secondary) and the shifts the hoisted `dampingAdj` terms.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn filter<const W: usize, P: Sample>(
    src: &[P],
    base: usize,
    src_stride: usize,
    dst: &mut [P],
    dst_stride: usize,
    height: usize,
    pri: &[(isize, i32); 4],
    sec: &[(isize, i32); 8],
    pri_strength: i32,
    sec_strength: i32,
    pri_shift: i32,
    sec_shift: i32,
) -> bool {
    if !available() {
        return false;
    }
    assert!(W == 4 || W == 8);
    assert!(height > 0);
    let mut lowest = 0isize;
    let mut highest = 0isize;
    for &(off, _) in pri.iter().chain(sec.iter()) {
        lowest = lowest.min(off);
        highest = highest.max(off);
    }
    assert!(base as isize + lowest >= 0);
    assert!((base as isize + highest) as usize + (height - 1) * src_stride + W <= src.len());
    assert!((height - 1) * dst_stride + W <= dst.len());
    // SAFETY: SSE4.1 was detected above, and the complete source tap
    // rectangle and destination rectangle were just checked, once for this
    // block.
    unsafe {
        filter_sse41::<W, P>(
            src,
            base,
            src_stride,
            dst,
            dst_stride,
            height,
            pri,
            sec,
            pri_strength,
            sec_strength,
            pri_shift,
            sec_shift,
        );
    }
    true
}

/// # Safety
///
/// Every tap row of the `W × height` block at `base` must lie inside `src`
/// and the block's output rectangle inside `dst` ([`filter`] checks both).
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse4.1")]
unsafe fn filter_sse41<const W: usize, P: Sample>(
    src: &[P],
    base: usize,
    src_stride: usize,
    dst: &mut [P],
    dst_stride: usize,
    height: usize,
    pri: &[(isize, i32); 4],
    sec: &[(isize, i32); 8],
    pri_strength: i32,
    sec_strength: i32,
    pri_shift: i32,
    sec_shift: i32,
) {
    // SAFETY: the caller checked the source tap rectangle and the
    // destination rectangle. Narrowing is exact for AV1 8/10/12-bit
    // samples.
    unsafe {
        let ps = _mm_set1_epi16(pri_strength as i16);
        let ss = _mm_set1_epi16(sec_strength as i16);
        let pshift = _mm_cvtsi32_si128(pri_shift.clamp(0, 16));
        let sshift = _mm_cvtsi32_si128(sec_shift.clamp(0, 16));
        // Constrain before adding: only the final weight is shared.
        // Even four constrained differences fit in a signed lane.
        let zero = _mm_setzero_si128();
        let eight = _mm_set1_epi16(8);
        for y in 0..height {
            let row = src.as_ptr().add(base + y * src_stride);
            let center = load::<W, P>(row);
            let mut min = center;
            let mut max = center;
            let mut sum = zero;
            if pri_strength != 0 {
                for group in pri.chunks_exact(2) {
                    let mut pair = zero;
                    for &(off, _) in group {
                        let value = load::<W, P>(row.offset(off));
                        min = _mm_min_epi16(min, value);
                        max = _mm_max_epi16(max, value);
                        let c = constrained(_mm_sub_epi16(value, center), ps, pshift);
                        pair = _mm_add_epi16(pair, c);
                    }
                    let weight = _mm_set1_epi16(group[0].1 as i16);
                    sum = _mm_add_epi16(sum, _mm_mullo_epi16(pair, weight));
                }
            }
            if sec_strength != 0 {
                for group in sec.chunks_exact(4) {
                    let mut quartet = zero;
                    for &(off, _) in group {
                        let value = load::<W, P>(row.offset(off));
                        min = _mm_min_epi16(min, value);
                        max = _mm_max_epi16(max, value);
                        let c = constrained(_mm_sub_epi16(value, center), ss, sshift);
                        quartet = _mm_add_epi16(quartet, c);
                    }
                    let weight = _mm_set1_epi16(group[0].1 as i16);
                    sum = _mm_add_epi16(sum, _mm_mullo_epi16(quartet, weight));
                }
            }
            // `( 8 + sum - ( sum < 0 ) ) >> 4`.
            let negative = _mm_cmplt_epi16(sum, zero);
            let delta = _mm_srai_epi16::<4>(_mm_add_epi16(_mm_add_epi16(sum, eight), negative));
            let out = _mm_min_epi16(max, _mm_max_epi16(min, _mm_add_epi16(center, delta)));
            let target = dst.as_mut_ptr().add(y * dst_stride);
            if core::mem::size_of::<P>() == 1 {
                let bytes = _mm_packus_epi16(out, out);
                if W == 8 {
                    _mm_storel_epi64(target.cast(), bytes);
                } else {
                    target.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(bytes));
                }
            } else if core::mem::size_of::<P>() == 2 {
                if W == 8 {
                    _mm_storeu_si128(target.cast(), out);
                } else {
                    _mm_storel_epi64(target.cast(), out);
                }
            } else {
                _mm_storeu_si128(target.cast(), _mm_cvtepi16_epi32(out));
                if W == 8 {
                    _mm_storeu_si128(
                        target.cast::<i32>().add(4).cast(),
                        _mm_cvtepi16_epi32(_mm_unpackhi_epi64(out, out)),
                    );
                }
            }
        }
    }
}

/// The §7.15.2 `partial[ 8 ][ 15 ]` projection sums of the 8×8 block at
/// `base` in `src`.
#[inline]
pub(super) fn partial<P: Sample>(
    src: &[P],
    base: usize,
    stride: usize,
    shift: i32,
) -> Option<[[i32; 15]; 8]> {
    if !available() {
        return None;
    }
    assert!(base + 7 * stride + 8 <= src.len());
    // SAFETY: SSE4.1 was detected above and the eight source rows were
    // just checked.
    Some(unsafe { partial_sse41(src, base, stride, shift) })
}

/// # Safety
///
/// `src` must hold the eight 8-sample rows at `base + i * stride`
/// ([`partial`] checks it).
#[target_feature(enable = "sse4.1")]
unsafe fn partial_sse41<P: Sample>(
    src: &[P],
    base: usize,
    stride: usize,
    shift: i32,
) -> [[i32; 15]; 8] {
    let mut partial = [[0i16; 16]; 8];
    // SAFETY: the caller checked the eight complete source rows. Every
    // projection offset lies in 0..15 (16 allocated lanes), so vector
    // loads/stores stay inside one projection row. Each sum is at most
    // eight normalized samples (-1024..1016), exactly representable in i16.
    unsafe {
        let count = _mm_cvtsi32_si128(shift);
        let bias = _mm_set1_epi16(128);
        let ones = _mm_set1_epi16(1);
        let reversal = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
        for i in 0..8 {
            let values = _mm_sub_epi16(
                _mm_sra_epi16(load::<8, P>(src.as_ptr().add(base + i * stride)), count),
                bias,
            );
            let reverse = _mm_shuffle_epi8(values, reversal);
            for (dir, offset, v) in [
                (0, i, values),
                (4, i, reverse),
                (5, 3 - i / 2, values),
                (6, 0, values),
                (7, i / 2, values),
            ] {
                let p = partial[dir].as_mut_ptr().add(offset);
                _mm_storeu_si128(p.cast(), _mm_add_epi16(_mm_loadu_si128(p.cast()), v));
            }
            // Adjacent pair sums in 32-bit lanes, then their total.
            let pairs32 = _mm_madd_epi16(values, ones);
            let total = _mm_add_epi32(pairs32, _mm_shuffle_epi32::<0x4e>(pairs32));
            let total = _mm_add_epi32(total, _mm_shuffle_epi32::<0xb1>(total));
            partial[2][i] = _mm_cvtsi128_si32(total) as i16;
            let pairs = _mm_packs_epi32(pairs32, pairs32);
            let p = partial[1].as_mut_ptr().add(i);
            _mm_storel_epi64(p.cast(), _mm_add_epi16(_mm_loadl_epi64(p.cast()), pairs));
            let p = partial[3].as_mut_ptr().add(i);
            _mm_storel_epi64(
                p.cast(),
                _mm_add_epi16(
                    _mm_loadl_epi64(p.cast()),
                    _mm_shufflelo_epi16::<0x1b>(pairs),
                ),
            );
        }
    }
    core::array::from_fn(|d| core::array::from_fn(|i| partial[d][i] as i32))
}
