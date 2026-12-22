//! §7.11.3 prediction rows in explicit x86-64 lanes: the horizontal and
//! the vertical pass of the §7.11.3.4 convolution in eight AVX2 lanes, and
//! the §7.11.3.1 `Clip1` of one prediction and of the rounded average of
//! two in SSE4.1 lanes.
//!
//! Every kernel computes the integers the specification's process does:
//! the general convolutions accumulate in 32 bits, the packed byte path
//! narrows only where every partial sum fits, and the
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

/// Interior unscaled 8-bit prediction, InterRound0 = 3. With no vertical
/// filter the source starts on the centre row, not three rows above it.
#[allow(clippy::too_many_arguments)]
pub(super) fn convolve_bytes(
    k: &[i32; 8], ky: Option<&[i32; 8]>, src: &[u8], stride: usize,
    w: usize, shift: u32, dst: &mut [i32], scratch: &mut Vec<u16>,
) -> bool {
    if !sse41() || w == 0 || !w.is_multiple_of(4) || !dst.len().is_multiple_of(w)
        || !matches!(shift, 7 | 11)
    {
        return false;
    }
    // Halve the even taps before multiplying. Every partial sum fits
    // i16 (255 * 120 + 2 = 30602); PMADDUBSW cannot saturate. After
    // rounding, 8 * 128 * 7651 + 1024 fits i32 in the vertical pass.
    if k.iter().any(|&c| c & 1 != 0 || c.unsigned_abs() > 240)
        || k.iter().map(|c| c.unsigned_abs()).sum::<u32>() > 240
        || ky.is_some_and(|v| v.iter().any(|c| c.unsigned_abs() > 128))
    {
        return false;
    }
    assert!(stride >= w + 7);
    let rows = dst.len() / w + if ky.is_some() { 7 } else { 0 };
    if ky.is_some() && scratch.len() < rows * w {
        scratch.resize(rows * w, 0);
    }
    // SAFETY: SSE4.1 includes SSSE3. The horizontal pass reads a
    // bounded row at a time and fills all signed words the second uses.
    unsafe {
        horizontal_pairs(k, src, stride, w, rows, shift, dst, ky.map(|_| scratch.as_mut_slice()));
        if let Some(vertical) = ky {
            vertical_pairs(vertical, scratch, w, shift, dst);
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse4.1")]
unsafe fn horizontal_pairs(
    k: &[i32; 8], src: &[u8], stride: usize, w: usize, rows: usize, shift: u32,
    dst: &mut [i32], mut scratch: Option<&mut [u16]>,
) {
    let taps: [__m128i; 4] = core::array::from_fn(|i| {
        let pair = [(k[2 * i] / 2) as u8, (k[2 * i + 1] / 2) as u8];
        _mm_set1_epi16(i16::from_le_bytes(pair))
    });
    let identity = *k == [0, 0, 0, 128, 0, 0, 0, 0];
    for r in 0..rows {
        let row = &src[r * stride..][..w + 7];
        for x in (0..w).step_by(8) {
            let n = (w - x).min(8);
            let group = &row[x..x + n + 7];
            let mut rounded = if identity {
                // SAFETY: even the last four-output group has 11 bytes.
                let centre = unsafe { _mm_loadl_epi64(group.as_ptr().add(3).cast()) };
                _mm_slli_epi16::<4>(_mm_cvtepu8_epi16(centre))
            } else {
                // SAFETY: the last eight-byte load ends at n + 7.
                let (first, last) = unsafe {
                    let p = group.as_ptr();
                    (_mm_loadl_epi64(p.cast()), _mm_loadl_epi64(p.add(n - 1).cast()))
                };
                let high = if n == 8 { _mm_srli_si128::<1>(last) } else { _mm_srli_si128::<5>(last) };
                let pixels = _mm_unpacklo_epi64(first, high);
                let mut mask = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
                let mut sum = _mm_set1_epi16(2);
                for tap in taps {
                    sum = _mm_add_epi16(sum, _mm_maddubs_epi16(_mm_shuffle_epi8(pixels, mask), tap));
                    mask = _mm_add_epi8(mask, _mm_set1_epi8(2));
                }
                _mm_srai_epi16::<2>(sum)
            };
            let at = r * w + x;
            if let Some(tmp) = &mut scratch {
                let p = tmp[at..at + n].as_mut_ptr();
                // SAFETY: write exactly n words; preserve the sign bits.
                unsafe {
                    if n == 8 { _mm_storeu_si128(p.cast(), rounded) }
                    else { _mm_storel_epi64(p.cast(), rounded) }
                }
            } else {
                if shift == 11 {
                    rounded = _mm_srai_epi16::<4>(_mm_add_epi16(rounded, _mm_set1_epi16(8)));
                }
                let p = dst[at..at + n].as_mut_ptr();
                // SAFETY: write exactly n sign-extended outputs.
                unsafe {
                    _mm_storeu_si128(p.cast(), _mm_cvtepi16_epi32(rounded));
                    if n == 8 {
                        _mm_storeu_si128(p.add(4).cast(), _mm_cvtepi16_epi32(_mm_srli_si128::<8>(rounded)));
                    }
                }
            }
        }
    }
}

/// One fractional axis. The identity tap has weight 128. Before a
/// vertical filter it scales exactly; after a horizontal filter it
/// leaves a second rounding bias when round1 exceeds seven.
#[allow(clippy::too_many_arguments)]
pub(super) fn convolve_axis(
    k: &[i32; 8], src: &[u16], stride: usize, w: usize, vertical: bool,
    r0: u32, r1: u32, dst: &mut [i32],
) -> bool {
    if !sse41() || w == 0 || !w.is_multiple_of(4) || !dst.len().is_multiple_of(w)
        || !matches!((r0, r1), (3, 7 | 11) | (5, 7 | 9))
        || k.iter().any(|c| c.unsigned_abs() > 128)
    {
        return false;
    }
    let shift = r0 + r1 - 7;
    let bias = (1 << (shift - 1)) + if !vertical && r1 > 7 { 1 << (r0 - 1) } else { 0 };
    // SAFETY: SSE4.1 is available and each output row has whole groups
    // of four. Both shifts are at least three and at most seven.
    unsafe { axis(k, src, stride, w, if vertical { stride } else { 1 }, bias, shift, dst) };
    true
}

#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn axis(
    k: &[i32; 8], src: &[u16], stride: usize, w: usize, step: usize,
    bias: i32, shift: u32, dst: &mut [i32],
) {
    let taps = tap_pairs(k);
    // Rebase unsigned input for PMADDWD, including out-of-depth samples.
    // The correction and all partial sums fit i32: 8 * 128 * 65535.
    let centre = _mm_set1_epi16(i16::MIN);
    let start = _mm_set1_epi32(bias + 32768 * k.iter().sum::<i32>());
    let count = _mm_cvtsi32_si128(shift as i32);
    let span = step.checked_mul(7).and_then(|n| n.checked_add(w)).expect("filter span");
    for (r, row) in dst.chunks_exact_mut(w).enumerate() {
        let window = &src[r * stride..][..span];
        for (i, out) in row.chunks_exact_mut(4).enumerate() {
            // SAFETY: i*4 + 4 <= w and t <= 7. Even the last load of
            // four words ends at or before the checked span.
            let load = |t: usize| unsafe {
                _mm_loadl_epi64(window.as_ptr().add(i * 4 + t * step).cast())
            };
            let mut sum = start;
            for (j, tap) in taps.iter().enumerate() {
                let pair = _mm_unpacklo_epi16(load(j * 2), load(j * 2 + 1));
                sum = _mm_add_epi32(sum, _mm_madd_epi16(_mm_xor_si128(pair, centre), *tap));
            }
            // SAFETY: out contains exactly four i32 values.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_sra_epi32(sum, count)) };
        }
    }
}

/// Two non-integer axes, 10- or 12-bit samples. Round0 = 3 bounds
/// the horizontal result by (1023 * 240 + 4) >> 3 = 30690; Round0 = 5
/// bounds it by (4095 * 240 + 16) >> 5 = 30713. Check the source as
/// we read it; a higher sample needs the general 32-bit path.
#[allow(clippy::too_many_arguments)]
pub(super) fn convolve_words(
    k: &[i32; 8], ky: &[i32; 8], src: &[u16], stride: usize, w: usize,
    r0: u32, r1: u32, dst: &mut [i32], scratch: &mut Vec<u16>,
) -> bool {
    if !sse41() || w == 0 || !w.is_multiple_of(8) || !dst.len().is_multiple_of(w)
        || !matches!((r0, r1), (3, 7 | 11) | (5, 7 | 9))
        || k.iter().any(|c| c.unsigned_abs() > 240)
        || k.iter().map(|c| c.unsigned_abs()).sum::<u32>() > 240
        || ky.iter().any(|c| c.unsigned_abs() > 128)
    {
        return false;
    }
    assert!(stride >= w + 7);
    let len = dst.len() + 7 * w;
    if scratch.len() < len {
        scratch.resize(len, 0);
    }
    // SAFETY: each intermediate row holds whole eight-word groups.
    // No destination sample changes unless the range check succeeds.
    unsafe {
        if !horizontal_words(k, src, stride, w, r0, &mut scratch[..len]) {
            return false;
        }
        vertical_pairs(ky, scratch, w, r1, dst);
    }
    true
}

#[target_feature(enable = "sse4.1")]
fn tap_pairs(k: &[i32; 8]) -> [__m128i; 4] {
    core::array::from_fn(|i| {
        let (a, b) = (k[2 * i], k[2 * i + 1]);
        _mm_set1_epi32((a & 0xffff) | (b << 16))
    })
}

#[target_feature(enable = "sse4.1")]
unsafe fn horizontal_words(
    k: &[i32; 8], src: &[u16], stride: usize, w: usize, shift: u32, dst: &mut [u16],
) -> bool {
    let taps = tap_pairs(k);
    let bias = _mm_set1_epi32(1 << (shift - 1));
    let count = _mm_cvtsi32_si128(shift as i32);
    let mut seen = _mm_setzero_si128();
    for (y, out) in dst.chunks_exact_mut(w).enumerate() {
        let row = &src[y * stride..][..w + 7];
        for (i, group) in out.chunks_exact_mut(8).enumerate() {
            let samples = &row[i * 8..][..15];
            // SAFETY: for offsets 0..=7 the entire load is in samples.
            let load = |off: usize| unsafe { _mm_loadu_si128(samples.as_ptr().add(off).cast()) };
            let mut even = bias;
            let mut odd = bias;
            for (j, tap) in taps.iter().enumerate() {
                even = _mm_add_epi32(even, _mm_madd_epi16(load(2 * j), *tap));
                odd = _mm_add_epi32(odd, _mm_madd_epi16(load(2 * j + 1), *tap));
            }
            // Together the first and last vectors contain every sample.
            seen = _mm_or_si128(seen, _mm_or_si128(load(0), load(7)));
            let a = _mm_sra_epi32(even, count);
            let b = _mm_sra_epi32(odd, count);
            let words = _mm_packs_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
            // SAFETY: group has exactly eight words.
            unsafe { _mm_storeu_si128(group.as_mut_ptr().cast(), words) };
        }
    }
    let high = _mm_set1_epi16(if shift == 3 { !1023 } else { !4095 });
    _mm_testz_si128(seen, high) != 0
}

#[target_feature(enable = "sse4.1")]
unsafe fn vertical_pairs(k: &[i32; 8], src: &[u16], w: usize, shift: u32, dst: &mut [i32]) {
    let taps = tap_pairs(k);
    let bias = _mm_set1_epi32(1 << (shift - 1));
    let count = _mm_cvtsi32_si128(shift as i32);
    for (y, row) in dst.chunks_exact_mut(w).enumerate() {
        let rows = &src[y * w..][..8 * w];
        for (i, out) in row.chunks_mut(8).enumerate() {
            let full = out.len() == 8;
            let (mut lo, mut hi) = (bias, bias);
            for (pair, tap) in taps.iter().enumerate() {
                // SAFETY: each of the eight rows contains at least this
                // group's four or eight words. PMADDWD reads signed lanes.
                let load = |r: usize| unsafe {
                    let p = rows.as_ptr().add(r * w + i * 8);
                    if full { _mm_loadu_si128(p.cast()) } else { _mm_loadl_epi64(p.cast()) }
                };
                let a = load(2 * pair);
                let b = load(2 * pair + 1);
                lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(a, b), *tap));
                if full {
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(a, b), *tap));
                }
            }
            // SAFETY: out contains four lanes or two groups of four.
            unsafe {
                let p = out.as_mut_ptr();
                _mm_storeu_si128(p.cast(), _mm_sra_epi32(lo, count));
                if full {
                    _mm_storeu_si128(p.add(4).cast(), _mm_sra_epi32(hi, count));
                }
            }
        }
    }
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
