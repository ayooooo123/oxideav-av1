//! §7.11.3 prediction rows in explicit x86-64 lanes: the horizontal and
//! the vertical pass of the §7.11.3.4 convolution in eight AVX2 lanes, and
//! the §7.11.3.1 `Clip1` of one prediction and of the rounded average of
//! two in SSE4.1 lanes.
//!
//! Every kernel computes the integers the specification's process does:
//! the convolutions widen each sample to 32 bits and accumulate the tap
//! products modulo 2^32, exactly as the portable `i32` sums do, and the
//! average halves each operand before it rounds, so no 33-bit sum is ever
//! formed.
//!
//! The entry points are safe and report whether they ran: they check for
//! the instruction set at run time and leave their outputs untouched when
//! it is missing or the row is not one they handle, so the caller's
//! portable code is the fallback.
use core::arch::x86_64::*;

#[inline(always)]
fn avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[inline(always)]
fn sse41() -> bool {
    std::arch::is_x86_feature_detected!("sse4.1")
}

/// Whether every tap fits the 16-bit magnitude the other targets' lanes
/// take (every `Subpel_Filters` tap does); the same rows are declined
/// everywhere.
fn taps_fit(k: &[i32; 8]) -> bool {
    k.iter().all(|c| c.unsigned_abs() <= u32::from(u16::MAX))
}

/// One output row of the §7.11.3.4 horizontal pass, `out[ c ] = Round2(
/// sum_t k[ t ] * src[ c + t ], shift )` for `c in 0..out.len()`.
///
/// Runs for rows of a whole number of four-sample groups (every block
/// width from 4 up) whose taps fit 16 bits in magnitude.
#[inline]
pub(super) fn convolve_row(k: &[i32; 8], src: &[u16], out: &mut [i32], shift: u32) -> bool {
    let w = out.len();
    if !avx2() || w == 0 || !w.is_multiple_of(4) || !(1..32).contains(&shift) || !taps_fit(k) {
        return false;
    }
    assert!(src.len() >= w + 7);
    // SAFETY: AVX2 was detected above, `out` is a whole number of
    // four-sample groups and `src` holds the `w + 7` samples their taps read.
    unsafe { convolve_row_avx2(k, src, out, shift) };
    true
}

/// Same as [`convolve_row`] for 8-bit `u8` reference planes (the §7.20
/// byte-per-sample reference store).
#[inline]
pub(super) fn convolve_row_u8(k: &[i32; 8], src: &[u8], out: &mut [i32], shift: u32) -> bool {
    let w = out.len();
    if !avx2() || w == 0 || !w.is_multiple_of(4) || !(1..32).contains(&shift) || !taps_fit(k) {
        return false;
    }
    assert!(src.len() >= w + 7);
    // SAFETY: as in `convolve_row`.
    unsafe { convolve_row_avx2(k, src, out, shift) };
    true
}

/// Eight consecutive samples at `p`, zero-extended to 32-bit lanes.
///
/// # Safety
///
/// The eight samples at `p` must be readable; `T` is `u8` or `u16`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn widen8<T>(p: *const T) -> __m256i {
    // SAFETY: the caller proves the eight samples readable.
    unsafe {
        if core::mem::size_of::<T>() == 1 {
            _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()))
        } else {
            _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()))
        }
    }
}

/// Four consecutive samples at `p`, zero-extended to 32-bit lanes.
///
/// # Safety
///
/// The four samples at `p` must be readable; `T` is `u8` or `u16`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn widen4<T>(p: *const T) -> __m128i {
    // SAFETY: the caller proves the four samples readable.
    unsafe {
        if core::mem::size_of::<T>() == 1 {
            _mm_cvtepu8_epi32(_mm_cvtsi32_si128(p.cast::<i32>().read_unaligned()))
        } else {
            _mm_cvtepu16_epi32(_mm_loadl_epi64(p.cast()))
        }
    }
}

/// # Safety
///
/// `out.len()` must be a multiple of four, `src.len() >= out.len() + 7`
/// and `T` is `u8` or `u16` ([`convolve_row`] / [`convolve_row_u8`]).
#[target_feature(enable = "avx2")]
unsafe fn convolve_row_avx2<T>(k: &[i32; 8], src: &[T], out: &mut [i32], shift: u32) {
    let w = out.len();
    let (src, dst) = (src.as_ptr(), out.as_mut_ptr());
    let bias = _mm256_set1_epi32(1 << (shift - 1));
    let count = _mm_cvtsi32_si128(shift as i32);
    // The six- and four-tap filter sets carry zero outer taps.
    let mut taps = [(0usize, _mm256_setzero_si256()); 8];
    let mut live = 0;
    for (t, &c) in k.iter().enumerate() {
        if c != 0 {
            taps[live] = (t, _mm256_set1_epi32(c));
            live += 1;
        }
    }
    let taps = &taps[..live];
    let mut x = 0;
    while x + 8 <= w {
        let mut acc = bias;
        for &(t, tap) in taps {
            // SAFETY: the eight samples at `x + t` end at most at
            // `x + 7 + 8 <= w + 7 <= src.len()`.
            let v = unsafe { widen8(src.add(x + t)) };
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, tap));
        }
        // SAFETY: `x + 8 <= w` outputs are writable.
        unsafe { _mm256_storeu_si256(dst.add(x).cast(), _mm256_sra_epi32(acc, count)) };
        x += 8;
    }
    if x < w {
        // The last four outputs, in the low half of each lane set.
        let mut acc = _mm256_castsi256_si128(bias);
        for &(t, tap) in taps {
            // SAFETY: the four samples at `x + t` end at most at
            // `x + 7 + 4 <= w + 7 <= src.len()`.
            let v = unsafe { widen4(src.add(x + t)) };
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(v, _mm256_castsi256_si128(tap)));
        }
        // SAFETY: `x + 4 == w` outputs are writable.
        unsafe { _mm_storeu_si128(dst.add(x).cast(), _mm_sra_epi32(acc, count)) };
    }
}

/// One output row of the §7.11.3.4 vertical pass, `out[ c ] = Round2(
/// sum_t k[ t ] * rows[ t * w + c ], shift )` for `c in 0..w`, `w =
/// out.len()`, over the eight intermediate rows of `w` values in `rows`.
///
/// Runs for rows of a whole number of four-sample groups.
#[inline]
pub(super) fn convolve_column(k: &[i32; 8], rows: &[i32], out: &mut [i32], shift: u32) -> bool {
    let w = out.len();
    if !avx2() || w == 0 || !w.is_multiple_of(4) || !(1..32).contains(&shift) {
        return false;
    }
    assert!(rows.len() >= 8 * w);
    // SAFETY: AVX2 was detected above, `out` is a whole number of
    // four-sample groups and `rows` holds the eight rows of `w`.
    unsafe { convolve_column_avx2(k, rows, out, shift) };
    true
}

/// # Safety
///
/// `out.len()` must be a multiple of four and `rows.len() >= 8 *
/// out.len()` ([`convolve_column`] checks both).
#[target_feature(enable = "avx2")]
unsafe fn convolve_column_avx2(k: &[i32; 8], rows: &[i32], out: &mut [i32], shift: u32) {
    let w = out.len();
    let (src, dst) = (rows.as_ptr(), out.as_mut_ptr());
    let bias = _mm256_set1_epi32(1 << (shift - 1));
    let count = _mm_cvtsi32_si128(shift as i32);
    let mut taps = [(0usize, _mm256_setzero_si256()); 8];
    let mut live = 0;
    for (t, &c) in k.iter().enumerate() {
        if c != 0 {
            taps[live] = (t * w, _mm256_set1_epi32(c));
            live += 1;
        }
    }
    let taps = &taps[..live];
    let mut x = 0;
    while x + 8 <= w {
        let mut acc = bias;
        for &(row, tap) in taps {
            // SAFETY: `row + x + 8 <= 7 * w + w <= rows.len()`.
            let v = unsafe { _mm256_loadu_si256(src.add(row + x).cast()) };
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, tap));
        }
        // SAFETY: `x + 8 <= w` outputs are writable.
        unsafe { _mm256_storeu_si256(dst.add(x).cast(), _mm256_sra_epi32(acc, count)) };
        x += 8;
    }
    if x < w {
        let mut acc = _mm256_castsi256_si128(bias);
        for &(row, tap) in taps {
            // SAFETY: `row + x + 4 <= 7 * w + w <= rows.len()`.
            let v = unsafe { _mm_loadu_si128(src.add(row + x).cast()) };
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(v, _mm256_castsi256_si128(tap)));
        }
        // SAFETY: `x + 4 == w` outputs are writable.
        unsafe { _mm_storeu_si128(dst.add(x).cast(), _mm_sra_epi32(acc, count)) };
    }
}

/// §7.11.3.1 `Clip1` of a single prediction: `out[ i ] = Clip3( 0, max,
/// pred[ i ] )` for every `i` of `pred`, for a `max` a sample can hold.
#[inline]
pub(super) fn clip(max: i32, pred: &[i32], out: &mut [u16]) -> bool {
    let Ok(max) = u16::try_from(max) else {
        return false;
    };
    if !sse41() || out.len() < pred.len() {
        return false;
    }
    // SAFETY: SSE4.1 was detected above.
    unsafe { clip_sse41(max, pred, &mut out[..pred.len()]) };
    true
}

/// `Clip3( 0, max, v )` of eight 32-bit lanes: the narrowing saturates to
/// `0 ..= 65535`, the minimum brings it under `max`.
#[inline]
#[target_feature(enable = "sse4.1")]
fn clip8(lo: __m128i, hi: __m128i, max: __m128i) -> __m128i {
    _mm_min_epu16(_mm_packus_epi32(lo, hi), max)
}

/// # Safety
///
/// Needs SSE4.1 only; `out` is as long as `pred` ([`clip`] slices it).
#[target_feature(enable = "sse4.1")]
unsafe fn clip_sse41(max: u16, pred: &[i32], out: &mut [u16]) {
    let high = _mm_set1_epi16(max as i16);
    let mut groups = pred.chunks_exact(8);
    let mut outputs = out.chunks_exact_mut(8);
    for (p, o) in groups.by_ref().zip(outputs.by_ref()) {
        // SAFETY: each chunk holds exactly eight elements.
        unsafe {
            let p = p.as_ptr();
            let v = clip8(
                _mm_loadu_si128(p.cast()),
                _mm_loadu_si128(p.add(4).cast()),
                high,
            );
            _mm_storeu_si128(o.as_mut_ptr().cast(), v);
        }
    }
    for (o, &p) in outputs.into_remainder().iter_mut().zip(groups.remainder()) {
        *o = p.clamp(0, i32::from(max)) as u16;
    }
}

/// §7.11.3.1 average of two predictions: `out[ i ] = Clip3( 0, max,
/// Round2( a[ i ] + b[ i ], shift ) )` for every `i` of `a`, for a `max`
/// a sample can hold.
#[inline]
pub(super) fn average(max: i32, shift: u32, a: &[i32], b: &[i32], out: &mut [u16]) -> bool {
    let n = a.len();
    let Ok(max) = u16::try_from(max) else {
        return false;
    };
    if !sse41() || b.len() < n || out.len() < n || !(1..32).contains(&shift) {
        return false;
    }
    // SAFETY: SSE4.1 was detected above.
    unsafe { average_sse41(max, shift, a, &b[..n], &mut out[..n]) };
    true
}

/// `Round2( a + b, shift )` of four lanes without forming the 33-bit sum:
/// `floor( ( a + b ) / 2 )` (rounded up for `shift == 1`, which is the
/// whole `Round2`) from the halves and the low bits, then that rounded by
/// the remaining `shift - 1` bits — the same integer as rounding the sum
/// by `shift` — as the plain shift plus the last bit shifted out.
#[inline]
#[target_feature(enable = "sse4.1")]
fn round_sum(a: __m128i, b: __m128i, shift: u32) -> __m128i {
    let one = _mm_set1_epi32(1);
    let halves = _mm_add_epi32(_mm_srai_epi32::<1>(a), _mm_srai_epi32::<1>(b));
    if shift == 1 {
        return _mm_add_epi32(halves, _mm_and_si128(_mm_or_si128(a, b), one));
    }
    let h = _mm_add_epi32(halves, _mm_and_si128(_mm_and_si128(a, b), one));
    let rest = _mm_cvtsi32_si128(shift as i32 - 1);
    let last = _mm_cvtsi32_si128(shift as i32 - 2);
    _mm_add_epi32(_mm_sra_epi32(h, rest), _mm_and_si128(_mm_sra_epi32(h, last), one))
}

/// # Safety
///
/// Needs SSE4.1 only; the three slices are equally long and `1 <= shift <
/// 32` ([`average`] checks both).
#[target_feature(enable = "sse4.1")]
unsafe fn average_sse41(max: u16, shift: u32, a: &[i32], b: &[i32], out: &mut [u16]) {
    let high = _mm_set1_epi16(max as i16);
    let mut lefts = a.chunks_exact(8);
    let mut rights = b.chunks_exact(8);
    let mut outputs = out.chunks_exact_mut(8);
    for ((a, b), o) in lefts.by_ref().zip(rights.by_ref()).zip(outputs.by_ref()) {
        // SAFETY: each chunk holds exactly eight elements.
        unsafe {
            let (a, b) = (a.as_ptr(), b.as_ptr());
            let lo = round_sum(
                _mm_loadu_si128(a.cast()),
                _mm_loadu_si128(b.cast()),
                shift,
            );
            let hi = round_sum(
                _mm_loadu_si128(a.add(4).cast()),
                _mm_loadu_si128(b.add(4).cast()),
                shift,
            );
            _mm_storeu_si128(o.as_mut_ptr().cast(), clip8(lo, hi, high));
        }
    }
    let tail = lefts.remainder().iter().zip(rights.remainder());
    for (o, (&a, &b)) in outputs.into_remainder().iter_mut().zip(tail) {
        let sum = i64::from(a) + i64::from(b);
        *o = ((sum + (1 << (shift - 1))) >> shift).clamp(0, i64::from(max)) as u16;
    }
}
