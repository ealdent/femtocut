//! Dense vector kernels and the cache-line aligned buffer they run on.
//!
//! Every hot loop in the solver is a dot product or an axpy over one padded
//! row. The kernels are written as fixed-width chunk loops so LLVM turns them
//! into SIMD code, and they are generic over `FMA` so the same source compiles
//! to a fused multiply-add version (AVX2+FMA on x86_64, always on aarch64) and
//! a plain multiply/add version for older CPUs.

/// Number of `f64` lanes in one 64-byte cache line. Rows and weight vectors are
/// padded to a multiple of this, so the kernels never need a scalar tail.
pub(crate) const LANES: usize = 8;

/// Whether the baseline compilation target already has hardware FMA.
pub(crate) const BASELINE_FMA: bool = cfg!(any(target_arch = "aarch64", target_feature = "fma"));

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f64; LANES]);

/// A growable `f64` buffer whose start is 64-byte aligned and whose length is
/// always a multiple of [`LANES`].
#[derive(Clone, Default)]
pub(crate) struct AlignedVec {
    lines: Vec<Line>,
}

impl AlignedVec {
    pub(crate) fn zeros(len: usize) -> Self {
        debug_assert_eq!(len % LANES, 0);
        AlignedVec { lines: vec![Line([0.0; LANES]); len / LANES] }
    }

    /// An empty buffer with room for `len` values, or `None` if that much
    /// memory cannot be allocated.
    pub(crate) fn with_capacity(len: usize) -> Option<Self> {
        let mut lines = Vec::new();
        lines.try_reserve_exact(len.div_ceil(LANES)).ok()?;
        Some(AlignedVec { lines })
    }

    pub(crate) fn reserve_lines(&mut self, additional: usize) {
        self.lines.reserve(additional);
    }

    pub(crate) fn try_reserve_lines(&mut self, additional: usize) -> bool {
        self.lines.try_reserve(additional).is_ok()
    }

    /// Copies a row without first clearing the elements that will be
    /// overwritten. Only its final, partial cache line needs zero padding.
    pub(crate) fn push_row(&mut self, x: &[f64], bias: Option<f64>) {
        let (full, tail) = x.as_chunks::<LANES>();
        self.lines.extend(full.iter().map(|&values| Line(values)));
        if !tail.is_empty() || bias.is_some() {
            let mut last = [0.0; LANES];
            last[..tail.len()].copy_from_slice(tail);
            if let Some(bias) = bias {
                last[tail.len()] = bias;
            }
            self.lines.push(Line(last));
        }
    }

    pub(crate) fn fill(&mut self, value: f64) {
        self.as_mut_slice().fill(value);
    }

    pub(crate) fn len(&self) -> usize {
        self.lines.len() * LANES
    }

    pub(crate) fn as_slice(&self) -> &[f64] {
        // SAFETY: `Line` is `repr(C)` around `[f64; LANES]` with size 64 and no
        // padding, so a slice of lines is a contiguous run of `len * LANES` f64.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast::<f64>(), self.len()) }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [f64] {
        // SAFETY: see `as_slice`.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast::<f64>(), self.len()) }
    }
}

#[inline(always)]
fn madd<const FMA: bool>(a: f64, b: f64, acc: f64) -> f64 {
    if FMA { a.mul_add(b, acc) } else { acc + a * b }
}

/// Dot product. Uses 16 independent accumulators (four AVX2 registers) so the
/// loop is bound by loads rather than by add latency.
#[inline(always)]
pub(crate) fn dot<const FMA: bool>(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a16, a_rest) = a[..n].as_chunks::<16>();
    let (b16, b_rest) = b[..n].as_chunks::<16>();
    let mut acc = [0.0f64; 16];
    for (x, y) in a16.iter().zip(b16) {
        for k in 0..16 {
            acc[k] = madd::<FMA>(x[k], y[k], acc[k]);
        }
    }
    let (a8, a_tail) = a_rest.as_chunks::<8>();
    let (b8, b_tail) = b_rest.as_chunks::<8>();
    for (x, y) in a8.iter().zip(b8) {
        for k in 0..8 {
            acc[k] = madd::<FMA>(x[k], y[k], acc[k]);
        }
    }
    let mut tail = 0.0;
    for (x, y) in a_tail.iter().zip(b_tail) {
        tail = madd::<FMA>(*x, *y, tail);
    }
    let mut s = [0.0f64; 4];
    for k in 0..4 {
        s[k] = (acc[k] + acc[k + 4]) + (acc[k + 8] + acc[k + 12]);
    }
    ((s[0] + s[2]) + (s[1] + s[3])) + tail
}

/// Dot product for short padded rows. Keep the general kernel's lane order,
/// using SIMD explicitly so register-resident weights do not scalarize it.
#[inline(always)]
pub(crate) fn dot_short<const FMA: bool, const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    assert!(N > 0 && N <= 72 && N.is_multiple_of(8));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::{vaddq_f64, vdupq_n_f64, vfmaq_f64, vgetq_lane_f64, vld1q_f64, vmulq_f64};
        // SAFETY: NEON is enabled for this target. N is a supported multiple
        // of eight. Offsets start at even literals and advance by sixteen,
        // so each conditional two-lane load stays inside its N-element array.
        unsafe {
            let pair = |offset| {
                if offset >= N {
                    return vdupq_n_f64(0.0);
                }
                let mut acc = vmulq_f64(vld1q_f64(a.as_ptr().add(offset)), vld1q_f64(b.as_ptr().add(offset)));
                let mut k = offset + 16;
                while k < N {
                    let (x, y) = (vld1q_f64(a.as_ptr().add(k)), vld1q_f64(b.as_ptr().add(k)));
                    acc = if FMA { vfmaq_f64(acc, x, y) } else { vaddq_f64(acc, vmulq_f64(x, y)) };
                    k += 16;
                }
                acc
            };
            let s01 = if N == 8 {
                vaddq_f64(pair(0), pair(4))
            } else {
                vaddq_f64(vaddq_f64(pair(0), pair(4)), vaddq_f64(pair(8), pair(12)))
            };
            let s23 = if N == 8 {
                vaddq_f64(pair(2), pair(6))
            } else {
                vaddq_f64(vaddq_f64(pair(2), pair(6)), vaddq_f64(pair(10), pair(14)))
            };
            let sum = vaddq_f64(s01, s23);
            // Adding zero canonicalizes a zero result just as the padded
            // general kernel does after its final (empty) scalar tail.
            vgetq_lane_f64::<0>(sum) + vgetq_lane_f64::<1>(sum) + 0.0
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        dot::<FMA>(a, b)
    }
}

/// `y += alpha * x`.
#[inline(always)]
pub(crate) fn axpy<const FMA: bool>(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    let (y8, y_tail) = y[..n].as_chunks_mut::<8>();
    let (x8, x_tail) = x[..n].as_chunks::<8>();
    for (yc, xc) in y8.iter_mut().zip(x8) {
        // Read the whole chunk before writing it. This exposes independent
        // lanes to the vectorizer even after inlining into the solver.
        let next = std::array::from_fn(|k| madd::<FMA>(alpha, xc[k], yc[k]));
        *yc = next;
    }
    #[inline(always)]
    fn tail<const FMA: bool, const N: usize>(alpha: f64, x: &[f64; N], y: &mut [f64; N]) {
        *y = std::array::from_fn(|k| madd::<FMA>(alpha, x[k], y[k]));
    }
    macro_rules! update_tail {
        ($n:literal) => {
            tail::<FMA, $n>(alpha, x_tail.try_into().unwrap(), y_tail.try_into().unwrap())
        };
    }
    match y_tail.len() {
        0 => {}
        1 => update_tail!(1),
        2 => update_tail!(2),
        3 => update_tail!(3),
        4 => update_tail!(4),
        5 => update_tail!(5),
        6 => update_tail!(6),
        7 => update_tail!(7),
        _ => unreachable!(),
    }
}

/// Dense update for the indexed-dot path. Check the updated weights while
/// they are in registers so non-finite values can use the full dense dot.
#[inline(always)]
pub(crate) fn axpy_finite<const FMA: bool>(alpha: f64, x: &[f64], y: &mut [f64]) -> bool {
    assert_eq!(x.len(), y.len());
    let (y8, y_tail) = y.as_chunks_mut::<8>();
    let (x8, x_tail) = x.as_chunks::<8>();
    let mut finite = true;
    for (yc, xc) in y8.iter_mut().zip(x8) {
        let next = std::array::from_fn(|k| madd::<FMA>(alpha, xc[k], yc[k]));
        finite &= next.iter().all(|v| v.is_finite());
        *yc = next;
    }
    for (yv, xv) in y_tail.iter_mut().zip(x_tail) {
        *yv = madd::<FMA>(alpha, *xv, *yv);
        finite &= yv.is_finite();
    }
    finite
}

/// Applies the preceding coordinate update while computing the next dot
/// product. Each weight is loaded once, and both operations keep the same
/// rounding and reduction order as separate `axpy` and `dot` calls.
#[inline(always)]
pub(crate) fn axpy_dot<const FMA: bool>(alpha: f64, prev: &[f64], w: &mut [f64], x: &[f64]) -> f64 {
    assert_eq!(w.len(), x.len());
    assert_eq!(w.len(), prev.len());
    let (w16, w_rest) = w.as_chunks_mut::<16>();
    let (x16, x_rest) = x.as_chunks::<16>();
    let (p16, p_rest) = prev.as_chunks::<16>();
    let mut acc = [0.0; 16];
    for ((w, x), p) in w16.iter_mut().zip(x16).zip(p16) {
        let next = std::array::from_fn(|k| madd::<FMA>(alpha, p[k], w[k]));
        for k in 0..16 {
            acc[k] = madd::<FMA>(next[k], x[k], acc[k]);
        }
        *w = next;
    }
    let (w8, w_tail) = w_rest.as_chunks_mut::<8>();
    let (x8, x_tail) = x_rest.as_chunks::<8>();
    let (p8, p_tail) = p_rest.as_chunks::<8>();
    for ((w, x), p) in w8.iter_mut().zip(x8).zip(p8) {
        let next = std::array::from_fn(|k| madd::<FMA>(alpha, p[k], w[k]));
        for k in 0..8 {
            acc[k] = madd::<FMA>(next[k], x[k], acc[k]);
        }
        *w = next;
    }
    let mut tail = 0.0;
    for ((w, x), p) in w_tail.iter_mut().zip(x_tail).zip(p_tail) {
        *w = madd::<FMA>(alpha, *p, *w);
        tail = madd::<FMA>(*w, *x, tail);
    }
    let mut s = [0.0; 4];
    for k in 0..4 {
        s[k] = (acc[k] + acc[k + 4]) + (acc[k + 8] + acc[k + 12]);
    }
    ((s[0] + s[2]) + (s[1] + s[3])) + tail
}

/// True when the AVX2+FMA code path should be used on this machine.
#[inline]
#[cfg(target_arch = "x86_64")]
pub(crate) fn use_avx2_fma() -> bool {
    // `is_x86_feature_detected!` caches its answer, so this is a load and a branch.
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Defines `$name`, a function that calls the generic `$imp::<FMA>` compiled
/// for AVX2+FMA when the CPU has them and for the baseline target otherwise.
/// `$imp` must be `#[inline(always)]` (as must everything it calls in its hot
/// loops) so that its body is compiled inside the `target_feature` wrapper.
macro_rules! multiversion {
    ($(#[$meta:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty => $imp:ident) => {
        $(#[$meta])*
        $vis fn $name($($arg: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn avx2_fma($($arg: $ty),*) -> $ret {
                    $imp::<true>($($arg),*)
                }
                if $crate::kernels::use_avx2_fma() {
                    // SAFETY: the CPU supports AVX2 and FMA (checked just above).
                    return unsafe { avx2_fma($($arg),*) };
                }
            }
            $imp::<{ $crate::kernels::BASELINE_FMA }>($($arg),*)
        }
    };
}
pub(crate) use multiversion;

multiversion! {
    /// Dot product with runtime dispatch, for one-off calls outside the solver.
    pub(crate) fn dot_dispatch(a: &[f64], b: &[f64]) -> f64 => dot
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn data(n: usize, seed: f64) -> Vec<f64> {
        (0..n).map(|i| ((i as f64 + 1.0) * seed).sin()).collect()
    }

    #[test]
    fn dot_matches_naive_for_all_tail_lengths() {
        for n in 0..80 {
            let a = data(n, 0.37);
            let b = data(n, 1.91);
            let expect = naive_dot(&a, &b);
            for got in [dot::<false>(&a, &b), dot::<true>(&a, &b), dot_dispatch(&a, &b)] {
                assert!((got - expect).abs() <= 1e-12 * (1.0 + expect.abs()), "n={n} got={got} expect={expect}");
            }
        }
    }

    #[test]
    fn short_dots_preserve_rounding_and_zero_signs() {
        fn check<const FMA: bool, const N: usize>() {
            let values = [
                0.0,
                -0.0,
                f64::from_bits(1),
                -f64::from_bits(1),
                f64::MIN_POSITIVE,
                -f64::MIN_POSITIVE,
                0.5,
                -0.5,
                1.0,
                -1.0,
                1e150,
                -1e150,
                f64::MAX,
            ];
            for &a in &values {
                for &b in &values {
                    for offset in 0..N {
                        let x = std::array::from_fn(|k| if k == offset { a } else { -0.0 });
                        let y = std::array::from_fn(|k| if k == offset { b } else { 1.0 });
                        assert_eq!(dot_short::<FMA, N>(&x, &y).to_bits(), dot::<FMA>(&x, &y).to_bits());
                    }
                }
            }
            for seed in 1..100 {
                let x = std::array::from_fn(|k| ((k * seed) as f64 * 0.73).sin());
                let y = std::array::from_fn(|k| ((k + seed) as f64 * 1.31).cos());
                assert_eq!(dot_short::<FMA, N>(&x, &y).to_bits(), dot::<FMA>(&x, &y).to_bits());
            }
        }
        check::<false, 8>();
        check::<true, 8>();
        check::<false, 16>();
        check::<true, 16>();
        check::<false, 24>();
        check::<true, 24>();
        check::<false, 32>();
        check::<true, 32>();
        check::<false, 40>();
        check::<true, 40>();
        check::<false, 48>();
        check::<true, 48>();
        check::<false, 56>();
        check::<true, 56>();
        check::<false, 64>();
        check::<true, 64>();
        check::<false, 72>();
        check::<true, 72>();
    }

    #[test]
    fn axpy_matches_naive_for_all_tail_lengths() {
        for n in 0..80 {
            let x = data(n, 0.77);
            let y0 = data(n, 2.3);
            let expect: Vec<f64> = x.iter().zip(&y0).map(|(x, y)| y + 0.5 * x).collect();
            let mut y1 = y0.clone();
            axpy::<false>(0.5, &x, &mut y1);
            let mut y2 = y0.clone();
            axpy::<true>(0.5, &x, &mut y2);
            for (k, e) in expect.iter().enumerate() {
                assert!((y1[k] - e).abs() < 1e-15 && (y2[k] - e).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn fused_update_and_dot_preserve_every_rounding_step() {
        fn check<const FMA: bool>() {
            for n in 0..145 {
                let prev = data(n, 0.77);
                let x = data(n, 1.91);
                for alpha in [0.0, -0.0, 0.3, -13.7] {
                    let mut expected = data(n, 2.3);
                    let mut actual = expected.clone();
                    axpy::<FMA>(alpha, &prev, &mut expected);
                    let expected_dot = dot::<FMA>(&expected, &x);
                    let actual_dot = axpy_dot::<FMA>(alpha, &prev, &mut actual, &x);
                    assert_eq!(actual, expected, "n={n} alpha={alpha}");
                    assert_eq!(actual_dot.to_bits(), expected_dot.to_bits(), "n={n} alpha={alpha}");
                }
            }
        }
        check::<false>();
        check::<true>();
    }

    #[test]
    fn checked_update_matches_axpy_and_detects_overflow() {
        for n in 0..40 {
            for scale in [0.0, 0.3, f64::MAX] {
                let x = vec![2.0; n];
                let mut expected = data(n, 0.7);
                let mut actual = expected.clone();
                axpy::<true>(scale, &x, &mut expected);
                let finite = axpy_finite::<true>(scale, &x, &mut actual);
                assert_eq!(actual, expected);
                assert_eq!(finite, actual.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn appended_rows_are_aligned_and_keep_bias_and_padding_at_every_boundary() {
        for n in 0..40 {
            for bias in [None, Some(0.0), Some(1.5)] {
                let x = data(n, 0.73);
                let dim = n + usize::from(bias.is_some());
                let stride = dim.div_ceil(LANES) * LANES;
                let mut rows = AlignedVec::default();
                for count in 1..=3 {
                    rows.push_row(&x, bias);
                    assert_eq!(rows.len(), count * stride);
                    assert_eq!(rows.as_slice().as_ptr() as usize % 64, 0);
                    if stride == 0 {
                        continue;
                    }
                    for row in rows.as_slice().chunks_exact(stride) {
                        assert_eq!(&row[..n], x);
                        if let Some(bias) = bias {
                            assert_eq!(row[n], bias);
                        }
                        assert!(row[dim..].iter().all(|&v| v == 0.0));
                    }
                }
            }
        }
    }
}
