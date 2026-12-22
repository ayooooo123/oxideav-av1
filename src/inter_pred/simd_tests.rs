//! The explicit-lane prediction rows (`inter_pred/neon.rs`,
//! `inter_pred/x86.rs`) against the §7.11.3.4 / §7.11.3.1 sample processes
//! written out literally.
use super::simd::{average, clip, convolve_row, convolve_row_u8};

fn next(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

#[test]
fn convolve_rows_match_spec_every_filter_width_and_sample_range() {
    const UNTOUCHED: i32 = 0x1234_5678;
    let mut state = 0x5bd1_e995;
    for (index, k) in test_kernels().iter().enumerate() {
        for &w in widths() {
            for (case, shift) in [(0, 3u32), (1, 5), (2, 3), (3, 5), (4, 1), (5, 31)] {
                let src: Vec<u16> = (0..w + 7)
                    .map(|i| match case {
                        0 => 0xffff,
                        1 => [0, 0x0fff][i & 1],
                        2 => (next(&mut state) & 0xff) as u16,
                        3 => (next(&mut state) & 0x0fff) as u16,
                        _ => next(&mut state) as u16,
                    })
                    .collect();
                // One slot past the row: the kernel must not write it.
                let mut out = vec![UNTOUCHED; w + 1];
                assert!(convolve_row(k, &src, &mut out[..w], shift));
                for c in 0..w {
                    let sum = (0..8).fold(0i32, |sum, t| {
                        sum.wrapping_add(k[t].wrapping_mul(i32::from(src[c + t])))
                    });
                    let expected = sum.wrapping_add(1 << (shift - 1)) >> shift;
                    assert_eq!(out[c], expected, "kernel={index} w={w} case={case} c={c}");
                }
                assert_eq!(out[w], UNTOUCHED);
            }
        }
    }
}

/// The row widths the kernels take: whole eight-sample groups, and on
/// x86-64 whole four-sample groups.
fn widths() -> &'static [usize] {
    if cfg!(target_arch = "x86_64") {
        &[4, 8, 12, 16, 24, 32, 64, 128]
    } else {
        &[8, 16, 24, 32, 64, 128]
    }
}

/// Every `Subpel_Filters` row, then taps at the limits the kernels take.
fn test_kernels() -> Vec<[i32; 8]> {
    let mut kernels: Vec<[i32; 8]> = crate::inter_pred::SUBPEL_FILTERS
        .iter()
        .flat_map(|set| set.iter().copied())
        .collect();
    kernels.push([-65535, 65535, -65535, 65535, -65535, 65535, -65535, 65535]);
    kernels.push([65535; 8]);
    kernels.push([0; 8]);
    kernels
}

#[test]
fn convolve_u8_rows_match_spec_every_filter_width_and_sample_range() {
    const UNTOUCHED: i32 = 0x1234_5678;
    let mut state = 0x7f4a_7c15;
    for (index, k) in test_kernels().iter().enumerate() {
        for &w in widths() {
            for (case, shift) in [(0, 3u32), (1, 5), (2, 3), (3, 1), (4, 31)] {
                let src: Vec<u8> = (0..w + 7)
                    .map(|i| match case {
                        0 => 0xff,
                        1 => [0, 0xff][i & 1],
                        _ => next(&mut state) as u8,
                    })
                    .collect();
                let mut out = vec![UNTOUCHED; w + 1];
                assert!(convolve_row_u8(k, &src, &mut out[..w], shift));
                for c in 0..w {
                    let sum = (0..8).fold(0i32, |sum, t| {
                        sum.wrapping_add(k[t].wrapping_mul(i32::from(src[c + t])))
                    });
                    let expected = sum.wrapping_add(1 << (shift - 1)) >> shift;
                    assert_eq!(out[c], expected, "kernel={index} w={w} case={case} c={c}");
                }
                assert_eq!(out[w], UNTOUCHED);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn packed_horizontal_rows_keep_signed_rounding_and_exact_edges() {
    if !std::arch::is_x86_feature_detected!("sse4.1") {
        return;
    }
    use super::simd::convolve_bytes;
    let mut scratch = Vec::new();
    let mut state = 0xec1d_3987;
    for k in crate::inter_pred::SUBPEL_FILTERS.iter().flatten() {
        for &w in widths() {
            let stride = w + 13;
            let mut src = vec![0u8; stride * 2 + w + 7];
            for (i, v) in src.iter_mut().enumerate() {
                *v = match i / stride {
                    0 => next(&mut state) as u8,
                    1 => if k[(i - stride) % 8] < 0 { 255 } else { 0 },
                    _ => 255,
                };
            }
            let mut actual = vec![i32::MAX; w * 3 + 1];
            assert!(convolve_bytes(k, None, &src, stride, w, 7, &mut actual[..w * 3], &mut scratch));
            for (i, &value) in actual[..w * 3].iter().enumerate() {
                let base = (i / w) * stride + i % w;
                let dot = (0..8).map(|t| k[t] * i32::from(src[base + t])).sum::<i32>();
                assert_eq!(value, (dot + 4) >> 3, "w={w} i={i} taps={k:?}");
            }
            assert_eq!(actual[w * 3], i32::MAX);
        }
    }
    let mut guard = [123; 4];
    for k in [[1; 8], [64; 8], [i32::MIN; 8]] {
        assert!(!convolve_bytes(&k, None, &[255; 11], 11, 4, 7, &mut guard, &mut scratch));
        assert_eq!(guard, [123; 4]);
    }
    for v in [[129; 8], [i32::MIN; 8]] {
        assert!(!convolve_bytes(&[16; 8], Some(&v), &[255; 88], 11, 4, 11, &mut guard, &mut scratch));
        assert_eq!(guard, [123; 4]);
    }
}

/// The vertical pass, x86-64 only (the other targets leave it to the
/// portable loops).
#[cfg(target_arch = "x86_64")]
#[test]
fn single_axis_preserves_both_roundings_on_minimum_spans() {
    if !std::arch::is_x86_feature_detected!("sse4.1") { return; }
    let mut seed = 5129;
    let round = |v: i64, n: u32| (v + (1 << (n - 1))) >> n;
    for k in crate::inter_pred::SUBPEL_FILTERS.iter().flatten() {
        for vertical in [false, true] {
            for (r0, r1) in [(3, 7), (3, 11), (5, 7), (5, 9)] {
                for w in [4, 8, 16, 32] {
                    let stride = w + if vertical { 2 } else { 7 };
                    let step = if vertical { stride } else { 1 };
                    let mut src = vec![0u16; 2 * stride + 7 * step + w];
                    for (i, v) in src.iter_mut().enumerate() {
                        *v = match i % 9 {
                            0 => u16::MAX,
                            1 => 0,
                            2 => 32768,
                            _ => (next(&mut seed) & 4095) as u16,
                        };
                    }
                    let mut out = vec![i32::MIN; 3 * w];
                    assert!(super::simd::convolve_axis(k, &src, stride, w, vertical, r0, r1, &mut out));
                    for (i, &got) in out.iter().enumerate() {
                        let at = i / w * stride + i % w;
                        let mut sum = 0i64;
                        for t in 0..8 {
                            let x = i64::from(src[at + t * step]);
                            sum += i64::from(k[t]) * if vertical { round(128 * x, r0) } else { x };
                        }
                        let want = round(if vertical { sum } else { 128 * round(sum, r0) }, r1);
                        assert_eq!(i64::from(got), want, "{k:?} {r0}/{r1} {vertical} {w} {i}");
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn convolve_columns_match_spec_every_filter_width_and_range() {
    use super::simd::convolve_column;
    const UNTOUCHED: i32 = 0x1234_5678;
    let mut state = 0x2f69_3a1d;
    for (index, k) in test_kernels().iter().enumerate() {
        for &w in widths() {
            for (case, shift) in [(0, 7u32), (1, 11), (2, 7), (3, 1), (4, 31)] {
                let rows: Vec<i32> = (0..8 * w)
                    .map(|i| match case {
                        // The intermediate range at 8 and at 12 bits.
                        0 => (next(&mut state) % (1 << 15)) as i32 - (1 << 13),
                        1 => (next(&mut state) % (1 << 17)) as i32 - (1 << 16),
                        2 => [i32::MIN, i32::MAX, -1, 0, 1][i % 5],
                        _ => next(&mut state) as i32,
                    })
                    .collect();
                let mut out = vec![UNTOUCHED; w + 1];
                assert!(convolve_column(k, &rows, &mut out[..w], shift));
                for c in 0..w {
                    let sum = (0..8).fold(0i32, |sum, t| {
                        sum.wrapping_add(k[t].wrapping_mul(rows[t * w + c]))
                    });
                    let expected = sum.wrapping_add(1 << (shift - 1)) >> shift;
                    assert_eq!(out[c], expected, "kernel={index} w={w} case={case} c={c}");
                }
                assert_eq!(out[w], UNTOUCHED);
            }
        }
    }
    let rows = [3i32; 8 * 10];
    let mut out = [7i32; 10];
    assert!(!convolve_column(&[0, 0, 0, 128, 0, 0, 0, 0], &rows, &mut out, 7));
    assert!(!convolve_column(&[0, 0, 0, 128, 0, 0, 0, 0], &rows, &mut out[..8], 0));
    assert_eq!(out, [7; 10]);
}

#[test]
fn convolve_row_declines_what_it_does_not_handle() {
    let k = [0, 2, -10, 72, 72, -10, 2, 0];
    let src = [100u16; 71];
    let declined: &[usize] = if cfg!(target_arch = "x86_64") {
        &[0, 2, 6, 10]
    } else {
        &[0, 2, 4, 12, 20]
    };
    for &w in declined {
        let mut out = vec![7i32; w];
        assert!(!convolve_row(&k, &src, &mut out, 3));
        assert!(out.iter().all(|&v| v == 7), "w={w}");
    }
    let mut out = [7i32; 8];
    assert!(!convolve_row(&k, &src, &mut out, 0));
    assert!(!convolve_row(&k, &src, &mut out, 32));
    assert!(!convolve_row(
        &[0, 0, 0, 65536, 0, 0, 0, 0],
        &src,
        &mut out,
        3
    ));
    assert_eq!(out, [7; 8]);
}

fn prediction(state: &mut u32, case: usize, i: usize) -> i32 {
    match case {
        0 => i32::MAX,
        1 => i32::MIN,
        2 => [i32::MIN, i32::MAX, -1, 0, 1, 4095, 4096, 65535, 65536][i % 9],
        // A compound prediction's range at 12 bits, and beyond it.
        3 => (next(state) % (1 << 17)) as i32 - (1 << 16),
        _ => next(state) as i32,
    }
}

#[test]
fn clip_matches_spec_every_depth_length_and_extreme() {
    let mut state = 0x2545_f491;
    for max in [255, 1023, 4095, 65535] {
        for len in [0usize, 1, 7, 8, 9, 16, 31, 64, 130] {
            for case in 0..6 {
                let pred: Vec<i32> = (0..len).map(|i| prediction(&mut state, case, i)).collect();
                // The output may be longer than the prediction: the rest stays.
                let mut out = vec![0xa5a5u16; len + 3];
                assert!(clip(max, &pred, &mut out));
                for (i, &p) in pred.iter().enumerate() {
                    assert_eq!(
                        i32::from(out[i]),
                        p.clamp(0, max),
                        "max={max} len={len} case={case} i={i}"
                    );
                }
                assert!(out[len..].iter().all(|&v| v == 0xa5a5));
            }
        }
    }
    let mut out = [9u16; 8];
    assert!(!clip(65536, &[1; 8], &mut out));
    assert!(!clip(-1, &[1; 8], &mut out));
    assert!(!clip(255, &[1; 9], &mut out));
    assert_eq!(out, [9; 8]);
}

#[test]
fn average_matches_spec_every_depth_shift_and_extreme() {
    let mut state = 0x9e37_79b9;
    for max in [255, 1023, 4095, 65535] {
        for shift in [1u32, 2, 3, 5, 7, 16, 31] {
            for len in [0usize, 1, 7, 8, 9, 16, 31, 64, 130] {
                for case in 0..6 {
                    let a: Vec<i32> = (0..len).map(|i| prediction(&mut state, case, i)).collect();
                    let b: Vec<i32> = (0..len)
                        .map(|i| prediction(&mut state, (case + i) % 6, i / 2))
                        .collect();
                    let mut out = vec![0xa5a5u16; len + 3];
                    assert!(average(max, shift, &a, &b, &mut out));
                    for i in 0..len {
                        let sum = i64::from(a[i]) + i64::from(b[i]);
                        let rounded = (sum + (1i64 << (shift - 1))) >> shift;
                        assert_eq!(
                            i64::from(out[i]),
                            rounded.clamp(0, i64::from(max)),
                            "max={max} shift={shift} len={len} case={case} i={i}"
                        );
                    }
                    assert!(out[len..].iter().all(|&v| v == 0xa5a5));
                }
            }
        }
    }
    let mut out = [9u16; 8];
    assert!(!average(65536, 1, &[1; 8], &[1; 8], &mut out));
    assert!(!average(255, 0, &[1; 8], &[1; 8], &mut out));
    assert!(!average(255, 32, &[1; 8], &[1; 8], &mut out));
    assert!(!average(255, 1, &[1; 8], &[1; 7], &mut out));
    assert!(!average(255, 1, &[1; 9], &[1; 9], &mut out));
    assert_eq!(out, [9; 8]);
}
