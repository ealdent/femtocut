//! Primal truncated Newton method for the squared hinge loss.
//!
//! Dual coordinate descent is fast when C is small or moderate but can need
//! thousands of passes when C is large. For the squared hinge loss the primal
//!
//! ```text
//! f(w) = 1/2 |w|^2 + C sum_i max(0, 1 - y_i w.x_i)^2
//! ```
//!
//! is differentiable with a generalized Hessian `I + 2C sum_{i in I} x_i x_i^T`
//! (`I` = rows with margin below 1), so Newton's method converges in a
//! handful of iterations regardless of C. Afterwards the dual variables are
//! recovered from the KKT conditions, `alpha_i = 2C max(0, 1 - y_i w.x_i)`, so
//! the solution can keep being warm-started by coordinate descent.
//!
//! The Newton direction comes from a Cholesky factorization of the explicit
//! Hessian when the dimension is small, and from diagonally preconditioned
//! conjugate gradient otherwise. The step length is found by an exact line
//! search.

use crate::kernels::{axpy, dot, dot_short, multiversion};
use crate::linalg::{cholesky_solve, cholesky_substitute};
use crate::solver::Rows;

const MAX_NEWTON: u32 = 100;
/// Largest dimension (features + bias) for which the Hessian is formed
/// explicitly. Forming it costs about as much as `dim / 4` CG iterations, and
/// the exact directions save Newton iterations at large C. At a few hundred
/// features CG wins on the benchmark suite.
const EXPLICIT_MAX_DIM: usize = 256;
const MAX_CG: usize = 250;
/// CG stops when the residual is below this fraction of the gradient norm.
const CG_FORCING: f64 = 0.1;

multiversion! {
    /// Minimizes the primal from the current `w`, then sets `alpha` from the KKT
    /// conditions and recomputes `w = sum alpha_i y_i x_i`. `coef[i][0]` is `y_i`.
    /// Returns the number of Newton iterations.
    ///
    /// Rebuilding `w` from `alpha` moves it by exactly the primal gradient `g`,
    /// which shifts every dual gradient by `y_i g.x_i`. Stopping at
    /// `|g| <= eps / (2 max_i |x_i|)` therefore leaves every dual projected
    /// gradient within `eps / 2`, so coordinate descent's stopping rule holds
    /// immediately afterwards.
    #[inline(never)]
    pub(crate) fn squared_hinge(
        w: &mut [f64],
        alpha: &mut [f64],
        rows: &Rows<'_>,
        coef: &[[f64; 2]],
        c: f64,
        eps: f64,
    ) -> u32 => squared_hinge_impl
}

#[inline(always)]
fn squared_hinge_impl<const FMA: bool>(
    w: &mut [f64],
    alpha: &mut [f64],
    rows: &Rows<'_>,
    coef: &[[f64; 2]],
    c: f64,
    eps: f64,
) -> u32 {
    let (x, stride, dim) = (rows.x, rows.stride, rows.dim);
    assert_eq!(w.len(), stride);
    assert_eq!(stride % crate::kernels::LANES, 0);
    let n = coef.len();
    let row = |i: usize| &x[i * stride..(i + 1) * stride];
    let max_sq = (0..n).map(|i| dot::<FMA>(row(i), row(i))).fold(0.0, f64::max);
    let target = 0.5 * eps / max_sq.sqrt().max(f64::MIN_POSITIVE);
    let mut g = vec![0.0; stride];

    let mut z = vec![0.0; n];
    let mut zs = vec![0.0; n];
    let mut active: Vec<u32> = Vec::with_capacity(n);
    let (mut s, mut r) = (vec![0.0; stride], vec![0.0; stride]);
    // Direct solves do not need the CG workspace. Allocate it only if the
    // dimension or a failed factorization actually selects that path.
    let (mut d, mut hd, mut m, mut mr) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    let mut events: Vec<(f64, u32)> = Vec::new();
    let explicit = dim <= EXPLICIT_MAX_DIM;
    let mut hess = if explicit { vec![0.0; dim * dim] } else { Vec::new() };
    let mut factored_active: Option<Vec<u32>> = None;
    margins::<FMA>(w, rows, coef, &mut z);
    let mut iters = 0;
    while iters < MAX_NEWTON {
        // Gradient, active set and diagonal preconditioner.
        g.copy_from_slice(w);
        active.clear();
        for i in 0..n {
            if z[i] < 1.0 {
                active.push(i as u32);
                let xi = row(i);
                axpy::<FMA>(2.0 * c * (z[i] - 1.0) * coef[i][0], xi, &mut g);
            }
        }
        let gnorm = dot::<FMA>(&g, &g).sqrt();
        if gnorm <= target {
            break;
        }
        iters += 1;

        let direct = if explicit {
            if factored_active.as_ref() == Some(&active) {
                for j in 0..dim {
                    r[j] = -g[j];
                }
                s.fill(0.0);
                cholesky_substitute::<FMA>(&hess, dim, &r[..dim], &mut s[..dim]);
                true
            } else if newton_direction_explicit::<FMA>(&mut hess, dim, &active, row, c, &g, &mut s, &mut r) {
                factored_active.get_or_insert_with(|| Vec::with_capacity(n)).clone_from(&active);
                true
            } else {
                factored_active = None;
                false
            }
        } else {
            false
        };
        if !direct {
            // Preconditioned CG for H s = -g.
            d.resize(stride, 0.0);
            hd.resize(stride, 0.0);
            m.resize(stride, 1.0);
            mr.resize(stride, 0.0);
            m.fill(1.0);
            for &i in &active {
                for (mj, &xj) in m.iter_mut().zip(row(i as usize)) {
                    *mj += 2.0 * c * xj * xj;
                }
            }
            s.fill(0.0);
            for j in 0..stride {
                r[j] = -g[j];
                mr[j] = r[j] / m[j];
                d[j] = mr[j];
            }
            let mut rz = dot::<FMA>(&r, &mr);
            for _ in 0..MAX_CG {
                if dot::<FMA>(&r, &r).sqrt() <= CG_FORCING * gnorm {
                    break;
                }
                hd.copy_from_slice(&d);
                for &i in &active {
                    let xi = row(i as usize);
                    axpy::<FMA>(2.0 * c * dot::<FMA>(xi, &d), xi, &mut hd);
                }
                let dhd = dot::<FMA>(&d, &hd);
                if dhd.is_nan() || dhd <= 0.0 {
                    break;
                }
                let a = rz / dhd;
                axpy::<FMA>(a, &d, &mut s);
                axpy::<FMA>(-a, &hd, &mut r);
                for j in 0..stride {
                    mr[j] = r[j] / m[j];
                }
                let rz_new = dot::<FMA>(&r, &mr);
                let beta = rz_new / rz;
                rz = rz_new;
                for j in 0..stride {
                    d[j] = mr[j] + beta * d[j];
                }
            }
        }

        // Exact line search: along s the objective is a convex piecewise
        // quadratic in the step t, so its minimizer is found by sweeping the
        // breakpoints where rows enter or leave the margin.
        margins::<FMA>(&s, rows, coef, &mut zs);
        let ws = dot::<FMA>(w, &s);
        let ss = dot::<FMA>(&s, &s);
        if events.capacity() < n {
            // There is at most one margin crossing per training row.
            events.reserve(n - events.len());
        }
        let Some(step) = exact_step(ws, ss, &z, &zs, c, &mut events) else { break };
        // Stop if rounding noise is all that is left to optimize.
        if step * ss.sqrt() <= 1e-12 * (1.0 + dot::<FMA>(w, w).sqrt()) {
            break;
        }
        axpy::<FMA>(step, &s, w);
        for i in 0..n {
            z[i] += step * zs[i];
        }
    }

    // Back to the dual, keeping w = sum alpha_i y_i x_i exact. If extreme
    // c * ||x|| overflowed in the primal, fall back to the incoming dual state.
    w.fill(0.0);
    let mut finite = true;
    for i in 0..n {
        let a = if z[i].is_finite() { 2.0 * c * (1.0 - z[i]).max(0.0) } else { f64::NAN };
        if !a.is_finite() {
            finite = false;
            break;
        }
        if a > 0.0 {
            axpy::<FMA>(a * coef[i][0], row(i), w);
        }
    }
    if finite && w.iter().all(|v| v.is_finite()) {
        for i in 0..n {
            alpha[i] = 2.0 * c * (1.0 - z[i]).max(0.0);
        }
    } else {
        w.fill(0.0);
        for i in 0..n {
            if alpha[i] != 0.0 {
                axpy::<FMA>(alpha[i] * coef[i][0], row(i), w);
            }
        }
    }
    iters
}

/// Project every row with one dispatch per pass. Short rows use the same
/// reduction as coordinate descent, avoiding a dynamic loop for each dot.
#[inline(always)]
fn margins<const FMA: bool>(w: &[f64], rows: &Rows<'_>, coef: &[[f64; 2]], out: &mut [f64]) {
    #[inline(always)]
    fn short<const FMA: bool, const N: usize>(w: &[f64; N], x: &[f64], coef: &[[f64; 2]], out: &mut [f64]) {
        for ((xi, ci), zi) in x.as_chunks::<N>().0.iter().zip(coef).zip(out) {
            *zi = ci[0] * dot_short::<FMA, N>(w, xi);
        }
    }
    macro_rules! project {
        ($n:literal) => {
            short::<FMA, $n>(w.try_into().unwrap(), rows.x, coef, out)
        };
    }
    match w.len() {
        8 => project!(8),
        16 => project!(16),
        24 => project!(24),
        32 => project!(32),
        40 => project!(40),
        48 => project!(48),
        56 => project!(56),
        64 => project!(64),
        72 => project!(72),
        _ => {
            for (i, (ci, zi)) in coef.iter().zip(out).enumerate() {
                let xi = &rows.x[i * rows.stride..(i + 1) * rows.stride];
                *zi = ci[0] * dot::<FMA>(w, xi);
            }
        }
    }
}

/// Solves `H s = -g` with `H = I + 2C sum_{i in active} x_i x_i^T` restricted
/// to the first `dim` coordinates, via Cholesky. Returns false if the
/// factorization fails (only possible through rounding), leaving `s` unusable.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn newton_direction_explicit<'a, const FMA: bool>(
    h: &mut [f64],
    dim: usize,
    active: &[u32],
    row: impl Fn(usize) -> &'a [f64],
    c: f64,
    g: &[f64],
    s: &mut [f64],
    rhs: &mut [f64],
) -> bool {
    // Lower triangle of H, row-major.
    h.fill(0.0);
    for j in 0..dim {
        h[j * dim + j] = 1.0;
    }
    for &i in active {
        let xi = &row(i as usize)[..dim];
        for j in 0..dim {
            let v = 2.0 * c * xi[j];
            if v != 0.0 {
                axpy::<FMA>(v, &xi[..=j], &mut h[j * dim..j * dim + j + 1]);
            }
        }
    }
    for j in 0..dim {
        rhs[j] = -g[j];
    }
    s.fill(0.0);
    cholesky_solve::<FMA>(h, dim, &rhs[..dim], &mut s[..dim])
}

/// Minimizer over t > 0 of `phi(t) = 1/2 |w + t s|^2 + C sum_i max(0, 1 - z_i - t zs_i)^2`
/// given `ws = w.s` and `ss = s.s`. `phi'` is piecewise linear and increasing;
/// returns `None` if `s` is not a descent direction.
fn exact_step(ws: f64, ss: f64, z: &[f64], zs: &[f64], c: f64, events: &mut Vec<(f64, u32)>) -> Option<f64> {
    // phi'(t) = a + b t on the current piece.
    let mut a = ws;
    let mut b = ss;
    events.clear();
    for (i, (&zi, &zsi)) in z.iter().zip(zs).enumerate() {
        let m = 1.0 - zi;
        if m > 0.0 {
            a -= 2.0 * c * m * zsi;
            b += 2.0 * c * zsi * zsi;
            if zsi > 0.0 {
                events.push((m / zsi, i as u32)); // leaves the margin
            }
        } else if zsi < 0.0 {
            events.push((m / zsi, i as u32)); // enters the margin
        }
    }
    if a.is_nan() || a >= 0.0 {
        return None;
    }
    // If the quadratic's minimizer precedes every margin crossing, sorting
    // the breakpoints cannot change the result.
    if b > 0.0 {
        let t = -a / b;
        if t > 0.0 && t.is_finite() && events.iter().all(|event| t <= event.0) {
            return Some(t);
        }
    }
    events.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
    for &(t, i) in events.iter() {
        if b > 0.0 && -a / b <= t {
            break;
        }
        // Crossing breakpoint t flips row i's membership in the margin set:
        // a member contributes -2C (m - t zs_i) zs_i to phi'(t).
        let (m, zsi) = (1.0 - z[i as usize], zs[i as usize]);
        if m > 0.0 {
            a += 2.0 * c * m * zsi;
            b -= 2.0 * c * zsi * zsi;
        } else {
            a -= 2.0 * c * m * zsi;
            b += 2.0 * c * zsi * zsi;
        }
    }
    if b.is_nan() || b <= 0.0 {
        return None;
    }
    let t = -a / b;
    (t > 0.0 && t.is_finite()).then_some(t)
}

#[cfg(test)]
mod tests {
    use super::exact_step;

    #[test]
    fn exact_step_matches_brute_force_minimum() {
        let mut state = 0x1234_5678_u64;
        let mut rnd = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0
        };
        // A step along which the objective only falls has no minimizer.
        assert_eq!(exact_step(-1.0, 0.0, &[], &[], 1.0, &mut Vec::new()), None);
        for trial in 0..200 {
            let n = 1 + trial % 17;
            let z: Vec<f64> = (0..n).map(|_| rnd()).collect();
            let zs: Vec<f64> = (0..n).map(|_| rnd()).collect();
            let (ws, ss, c) = (rnd() - 2.0, rnd().abs() + 0.1, rnd().abs() + 0.05);
            let phi = |t: f64| {
                let loss: f64 = z.iter().zip(&zs).map(|(zi, si)| (1.0 - zi - t * si).max(0.0).powi(2)).sum();
                0.5 * (2.0 * t * ws + t * t * ss) + c * loss
            };
            let mut events = Vec::new();
            let Some(t) = exact_step(ws, ss, &z, &zs, c, &mut events) else {
                // Not a descent direction: phi must not decrease for small t.
                assert!(phi(1e-6) >= phi(0.0) - 1e-12);
                continue;
            };
            for k in 1..2000 {
                let u = k as f64 * 0.005;
                assert!(phi(t) <= phi(u) + 1e-9, "trial {trial}: t={t} phi(t)={} > phi({u})={}", phi(t), phi(u));
            }
        }
    }
}
