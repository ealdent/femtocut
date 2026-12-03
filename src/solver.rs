//! Dual coordinate descent for L2-regularized linear SVMs.
//!
//! Solves, for one binary subproblem with labels `y_i in {-1, +1}`,
//!
//! ```text
//! min_a  1/2 a^T (Q + D) a - e^T a   s.t.  0 <= a_i <= U,   Q_ij = y_i y_j x_i . x_j
//! ```
//!
//! with `D = 0, U = C` for the hinge loss and `D = 1/(2C), U = inf` for the
//! squared hinge loss (Hsieh et al., "A Dual Coordinate Descent Method for
//! Large-scale Linear SVM", ICML 2008). The primal weights `w = sum a_i y_i x_i`
//! are maintained alongside `a`, so one coordinate step costs one dot product
//! and at most one axpy over a single row. Shrinking and the stopping rule
//! follow LIBLINEAR's `solve_l2r_l1l2_svc`, so `eps` means the same thing in
//! both libraries.
//!
//! The solver always starts from the `a` it is given. A previous solution,
//! padded with zeros for newly added examples, is feasible, which is what makes
//! incremental updates cheap.

use crate::Loss;
use crate::kernels::{AlignedVec, axpy, axpy_dot, axpy_finite, dot, dot_short, multiversion};
use crate::newton;
use crate::rng::Rng;
use crate::sparse::SparseDots;

/// Training rows shared by every binary subproblem.
pub(crate) struct Rows<'a> {
    /// `n * stride` values; row `i` is `x[i * stride..(i + 1) * stride]`,
    /// including the bias column and zero padding.
    pub x: &'a [f64],
    pub stride: usize,
    /// Number of meaningful columns per row (features plus the bias column).
    pub dim: usize,
    /// `||x_i||^2` including the bias column.
    pub sqnorm: &'a [f64],
    /// Class index of each row.
    pub class: &'a [u32],
}

/// One binary subproblem: rows whose class is `pos` are +1, all others -1.
#[derive(Clone)]
pub(crate) struct Binary {
    pub pos: u32,
    pub alpha: Vec<f64>,
    pub w: AlignedVec,
    /// Number of rows this subproblem had at the end of its last fit.
    pub seen: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Settings {
    pub c: f64,
    pub loss: Loss,
    pub eps: f64,
    pub max_iter: u32,
    /// Squared hinge only: switch to the primal Newton method if coordinate
    /// descent has not converged after this many passes (0 disables).
    pub newton_after: u32,
}

impl Settings {
    /// `(D_ii, U)` for the dual problem.
    pub(crate) fn diag_upper(&self) -> (f64, f64) {
        match self.loss {
            Loss::Hinge => (0.0, self.c),
            Loss::SquaredHinge => (0.5 / self.c, f64::INFINITY),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Outcome {
    pub passes: u32,
    pub converged: bool,
    pub newton_iters: u32,
}

/// Where to look first. A warm start after adding examples sweeps only the
/// new rows before falling back to full passes.
#[derive(Clone, Copy)]
pub(crate) struct Start {
    /// Rows `fresh_from..n` have never been optimized in this subproblem.
    pub fresh_from: usize,
}

/// Buffers reused across fits so a fit does not allocate.
#[derive(Clone, Default)]
pub(crate) struct Scratch {
    index: Vec<u32>,
    /// Per row: label sign `y_i` and `1 / (||x_i||^2 + D_ii)`.
    coef: Vec<[f64; 2]>,
    coef_diag: Option<f64>,
    coef_pos: u32,
    sparse: SparseDots,
}

pub(crate) fn solve(
    prob: &mut Binary,
    rows: &Rows<'_>,
    settings: &Settings,
    start: Start,
    rng: &mut Rng,
    scratch: &mut Scratch,
) -> Outcome {
    if scratch.sparse.prepare(rows) {
        solve_sparse(prob, rows, settings, start, rng, scratch)
    } else {
        match settings.loss {
            Loss::Hinge => solve_hinge(prob, rows, settings, start, rng, scratch),
            Loss::SquaredHinge => solve_squared(prob, rows, settings, start, rng, scratch),
        }
    }
}

multiversion! {
    #[inline(never)]
    fn solve_hinge(prob: &mut Binary, rows: &Rows<'_>, settings: &Settings, start: Start, rng: &mut Rng, scratch: &mut Scratch) -> Outcome => hinge_impl
}

multiversion! {
    #[inline(never)]
    fn solve_squared(prob: &mut Binary, rows: &Rows<'_>, settings: &Settings, start: Start, rng: &mut Rng, scratch: &mut Scratch) -> Outcome => squared_impl
}

multiversion! {
    #[inline(never)]
    fn solve_sparse(prob: &mut Binary, rows: &Rows<'_>, settings: &Settings, start: Start, rng: &mut Rng, scratch: &mut Scratch) -> Outcome => sparse_impl
}

#[inline(always)]
fn hinge_impl<const FMA: bool>(
    prob: &mut Binary,
    rows: &Rows<'_>,
    settings: &Settings,
    start: Start,
    rng: &mut Rng,
    scratch: &mut Scratch,
) -> Outcome {
    solve_impl::<FMA, false, true>(prob, rows, settings, start, rng, scratch)
}

#[inline(always)]
fn squared_impl<const FMA: bool>(
    prob: &mut Binary,
    rows: &Rows<'_>,
    settings: &Settings,
    start: Start,
    rng: &mut Rng,
    scratch: &mut Scratch,
) -> Outcome {
    solve_impl::<FMA, false, false>(prob, rows, settings, start, rng, scratch)
}

#[inline(always)]
fn sparse_impl<const FMA: bool>(
    prob: &mut Binary,
    rows: &Rows<'_>,
    settings: &Settings,
    start: Start,
    rng: &mut Rng,
    scratch: &mut Scratch,
) -> Outcome {
    solve_impl::<FMA, true, false>(prob, rows, settings, start, rng, scratch)
}

#[inline(always)]
fn solve_impl<const FMA: bool, const SPARSE: bool, const HINGE: bool>(
    prob: &mut Binary,
    rows: &Rows<'_>,
    settings: &Settings,
    start: Start,
    rng: &mut Rng,
    scratch: &mut Scratch,
) -> Outcome {
    let n = rows.class.len();
    let stride = rows.stride;
    // Expose the storage invariant to the inlined vector kernels, so their
    // scalar tails are removed from every coordinate update.
    assert_eq!(stride % crate::kernels::LANES, 0);
    let (diag, upper) = if HINGE { (0.0, settings.c) } else { settings.diag_upper() };
    let eps = settings.eps;
    let alpha = &mut prob.alpha[..n];
    let w = &mut prob.w.as_mut_slice()[..stride];
    let x = &rows.x[..n * stride];
    let row = |i: usize| &x[i * stride..(i + 1) * stride];
    let Scratch { index, coef, coef_diag, coef_pos, sparse } = scratch;
    let mut finite = SPARSE && w.iter().all(|v| v.is_finite());
    // Rows are append-only. Norms and their inverses survive warm fits;
    // another one-vs-rest subproblem changes only the label signs.
    if *coef_diag != Some(diag) {
        coef.clear();
        *coef_diag = Some(diag);
    }
    if *coef_pos != prob.pos {
        for (ci, &class) in coef.iter_mut().zip(rows.class) {
            ci[0] = if class == prob.pos { 1.0 } else { -1.0 };
        }
        *coef_pos = prob.pos;
    }
    let from = coef.len();
    coef.extend(
        rows.class[from..n]
            .iter()
            .zip(&rows.sqnorm[from..n])
            .map(|(&c, &sq)| [if c == prob.pos { 1.0 } else { -1.0 }, 1.0 / (sq + diag)]),
    );
    let coef = &coef[..n];

    // Phase 1 (warm start only): a few sweeps over the rows that were added
    // since the last fit. The old rows are already near-optimal, so most of
    // the work of absorbing new data happens here at O(new rows) per sweep.
    let fresh_from = start.fresh_from.min(n);
    if fresh_from > 0 && fresh_from < n {
        index.clear();
        index.extend(fresh_from as u32..n as u32);
        for _ in 0..FRESH_SWEEPS {
            rng.shuffle(index);
            let mut pg_max = f64::NEG_INFINITY;
            let mut pg_min = f64::INFINITY;
            for &i in index.iter() {
                let i = i as usize;
                let xi = row(i);
                let no_shrink = Bounds { diag, upper, pg_max_old: f64::INFINITY, pg_min_old: f64::NEG_INFINITY };
                let wx = if SPARSE && finite { sparse.dot::<FMA>(i, w) } else { dot::<FMA>(w, xi) };
                let (pg, delta) = step::<FMA, HINGE, false>(wx, coef[i], &mut alpha[i], no_shrink);
                if let Some(delta) = delta {
                    if SPARSE {
                        finite = axpy_finite::<FMA>(delta, xi, w);
                    } else {
                        axpy::<FMA>(delta, xi, w);
                    }
                }
                if let Some(pg) = pg {
                    if pg > pg_max {
                        pg_max = pg;
                    }
                    if pg < pg_min {
                        pg_min = pg;
                    }
                }
            }
            if pg_max - pg_min <= eps {
                break;
            }
        }
    }

    // Phase 2: passes over all rows with shrinking.
    index.clear();
    index.extend(0..n as u32);
    let mut active = n;
    let mut pg_max_old = f64::INFINITY;
    let mut pg_min_old = f64::NEG_INFINITY;
    let mut out = Outcome::default();
    while out.passes < settings.max_iter {
        let mut pg_max_new = f64::NEG_INFINITY;
        let mut pg_min_new = f64::INFINITY;
        // A forward Fisher-Yates draw fixes the current position. When
        // shrinking is disabled, later draws cannot change any visited row,
        // so they can overlap coordinate work without changing the RNG stream.
        let shuffle_during_pass = pg_max_old == f64::INFINITY && pg_min_old == f64::NEG_INFINITY;
        if !shuffle_during_pass {
            for s in 0..active {
                let j = s + rng.below(active - s);
                index.swap(s, j);
            }
        }
        let short = matches!(stride, 8 | 16)
            || (cfg!(all(target_arch = "aarch64", target_feature = "neon"))
                && (matches!(stride, 24 | 32 | 40) || (shuffle_during_pass && matches!(stride, 48 | 56 | 64 | 72))));
        if !SPARSE && short {
            let b = Bounds { diag, upper, pg_max_old, pg_min_old };
            macro_rules! pass {
                ($n:literal, $shrink:literal) => {
                    short_pass::<FMA, HINGE, $n, $shrink>(
                        w.try_into().unwrap(),
                        x,
                        alpha,
                        coef,
                        index,
                        &mut active,
                        b,
                        rng,
                    )
                };
            }
            (pg_max_new, pg_min_new) = match (stride, shuffle_during_pass) {
                (8, true) => pass!(8, false),
                (16, true) => pass!(16, false),
                (24, true) => pass!(24, false),
                (32, true) => pass!(32, false),
                (40, true) => pass!(40, false),
                (48, true) => pass!(48, false),
                (56, true) => pass!(56, false),
                (64, true) => pass!(64, false),
                (72, true) => pass!(72, false),
                (8, false) => pass!(8, true),
                (16, false) => pass!(16, true),
                (24, false) => pass!(24, true),
                (32, false) => pass!(32, true),
                (40, false) => pass!(40, true),
                _ => unreachable!(),
            };
        } else {
            let mut s = 0;
            // Defer at most one weight update so its loads can be shared with
            // the next dot product. Flush it before any stopping/fallback logic.
            let mut pending = None;
            let mut prev = &x[..0];
            while s < active {
                if shuffle_during_pass {
                    let j = s + rng.below(active - s);
                    index.swap(s, j);
                }
                let i = index[s] as usize;
                let xi = row(i);
                let wx = if SPARSE {
                    if let Some(delta) = pending {
                        finite = axpy_finite::<FMA>(delta, prev, w);
                    }
                    if finite { sparse.dot::<FMA>(i, w) } else { dot::<FMA>(w, xi) }
                } else {
                    match pending {
                        Some(delta) => axpy_dot::<FMA>(delta, prev, w, xi),
                        None => dot::<FMA>(w, xi),
                    }
                };
                let (pg, delta) = step::<FMA, HINGE, true>(
                    wx,
                    coef[i],
                    &mut alpha[i],
                    Bounds { diag, upper, pg_max_old, pg_min_old },
                );
                pending = delta;
                prev = xi;
                match pg {
                    Some(pg) => {
                        if pg > pg_max_new {
                            pg_max_new = pg;
                        }
                        if pg < pg_min_new {
                            pg_min_new = pg;
                        }
                        s += 1;
                    }
                    None => {
                        active -= 1;
                        index.swap(s, active);
                    }
                }
            }
            if let Some(delta) = pending {
                if SPARSE {
                    finite = axpy_finite::<FMA>(delta, prev, w);
                } else {
                    axpy::<FMA>(delta, prev, w);
                }
            }
        }
        out.passes += 1;
        if active == 0 || (pg_max_new - pg_min_new <= eps && pg_max_new.abs() <= eps && pg_min_new.abs() <= eps) {
            if active == n {
                out.converged = true;
                break;
            }
            // Converged on the shrunk set: verify on every row before stopping.
            active = n;
            pg_max_old = f64::INFINITY;
            pg_min_old = f64::NEG_INFINITY;
            continue;
        }
        if !HINGE && out.passes == settings.newton_after && settings.loss == Loss::SquaredHinge {
            // Slow progress: finish with the primal Newton method, then let
            // coordinate descent verify the stopping rule on every row.
            out.newton_iters += newton::squared_hinge(w, alpha, rows, coef, settings.c, eps);
            if SPARSE {
                finite = w.iter().all(|v| v.is_finite());
            }
            active = n;
            pg_max_old = f64::INFINITY;
            pg_min_old = f64::NEG_INFINITY;
            continue;
        }
        pg_max_old = if pg_max_new <= 0.0 { f64::INFINITY } else { pg_max_new };
        pg_min_old = if pg_min_new >= 0.0 { f64::NEG_INFINITY } else { pg_min_new };
    }
    out
}

// Returns the projected gradient (None means shrink this row) and the
// weight-update coefficient, if the coordinate changed.
#[inline(always)]
fn step<const FMA: bool, const HINGE: bool, const SHRINK: bool>(
    wx: f64,
    [yi, inv_qd]: [f64; 2],
    alpha_i: &mut f64,
    b: Bounds,
) -> (Option<f64>, Option<f64>) {
    let a = *alpha_i;
    let margin_gradient = if FMA { yi.mul_add(wx, -1.0) } else { yi * wx - 1.0 };
    let g = if HINGE { margin_gradient } else { margin_gradient + a * b.diag };
    let pg = if a == 0.0 {
        if SHRINK && g > b.pg_max_old {
            return (None, None);
        }
        if g < 0.0 { g } else { 0.0 }
    } else if a == b.upper {
        if SHRINK && g < b.pg_min_old {
            return (None, None);
        }
        if g > 0.0 { g } else { 0.0 }
    } else {
        g
    };
    if pg.abs() > 1.0e-12 {
        let candidate = a - g * inv_qd;
        let a_new = if candidate > 0.0 { if candidate < b.upper { candidate } else { b.upper } } else { 0.0 };
        *alpha_i = a_new;
        return (Some(pg), Some((a_new - a) * yi));
    }
    (Some(pg), None)
}

/// Fixed row sizes let the compiler retain weights in registers across the
/// coordinate pass. Without shrinking, bounds and shrinking branches vanish.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn short_pass<const FMA: bool, const HINGE: bool, const N: usize, const SHRINK: bool>(
    w: &mut [f64; N],
    x: &[f64],
    alpha: &mut [f64],
    coef: &[[f64; 2]],
    index: &mut [u32],
    active: &mut usize,
    bounds: Bounds,
    rng: &mut Rng,
) -> (f64, f64) {
    let mut weights = *w;
    let mut hi = f64::NEG_INFINITY;
    let mut lo = f64::INFINITY;
    let mut s = 0;
    while s < *active {
        if !SHRINK {
            let j = s + rng.below(*active - s);
            index.swap(s, j);
        }
        let i = index[s] as usize;
        let xi: &[f64; N] = x[i * N..(i + 1) * N].try_into().unwrap();
        let wx = dot_short::<FMA, N>(&weights, xi);
        let (pg, delta) = step::<FMA, HINGE, SHRINK>(wx, coef[i], &mut alpha[i], bounds);
        if let Some(delta) = delta {
            weights =
                std::array::from_fn(
                    |k| if FMA { delta.mul_add(xi[k], weights[k]) } else { weights[k] + delta * xi[k] },
                );
        }
        match pg {
            Some(pg) => {
                if pg > hi {
                    hi = pg;
                }
                if pg < lo {
                    lo = pg;
                }
                s += 1;
            }
            None => {
                *active -= 1;
                index.swap(s, *active);
            }
        }
    }
    *w = weights;
    (hi, lo)
}

#[derive(Clone, Copy)]
struct Bounds {
    diag: f64,
    upper: f64,
    pg_max_old: f64,
    pg_min_old: f64,
}

/// Upper bound on phase-1 sweeps over newly added rows.
const FRESH_SWEEPS: usize = 8;

/// Recomputes `w = sum_i alpha_i y_i x_i` from scratch.
pub(crate) fn rebuild_w(prob: &mut Binary, rows: &Rows<'_>) {
    let n = rows.class.len();
    let stride = rows.stride;
    prob.w.fill(0.0);
    let w = prob.w.as_mut_slice();
    for i in 0..n {
        let a = prob.alpha[i];
        if a != 0.0 {
            let yi = if rows.class[i] == prob.pos { 1.0 } else { -1.0 };
            axpy::<false>(a * yi, &rows.x[i * stride..(i + 1) * stride], w);
        }
    }
}

/// Primal and dual objective values of a subproblem (for diagnostics and tests).
pub(crate) fn objectives(prob: &Binary, rows: &Rows<'_>, settings: &Settings) -> (f64, f64) {
    let n = rows.class.len();
    let stride = rows.stride;
    let (diag, _) = settings.diag_upper();
    let w = prob.w.as_slice();
    let ww = dot::<false>(w, w);
    let mut loss = 0.0;
    let mut dual_lin = 0.0;
    for i in 0..n {
        let yi = if rows.class[i] == prob.pos { 1.0 } else { -1.0 };
        let margin = 1.0 - yi * dot::<false>(w, &rows.x[i * stride..(i + 1) * stride]);
        if margin > 0.0 {
            loss += match settings.loss {
                Loss::Hinge => margin,
                Loss::SquaredHinge => margin * margin,
            };
        }
        let a = prob.alpha[i];
        dual_lin += a - 0.5 * diag * a * a;
    }
    (0.5 * ww + settings.c * loss, dual_lin - 0.5 * ww)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_and_dense_paths_match_at_stops_and_after_appending() {
        fn check<const FMA: bool>() {
            let (n, stride) = (24, 136);
            let mut x = vec![0.0; n * stride];
            let classes: Vec<_> = (0..n).map(|i| (i % 3) as u32).collect();
            for i in 0..n {
                for k in 0..5 {
                    x[i * stride + (i * 11 + k * 7) % (stride - 1)] = ((i + k * 3) as f64 * 0.61).sin();
                }
                x[(i + 1) * stride - 1] = 1.0;
            }
            let sq: Vec<_> = x.chunks_exact(stride).map(|row| dot::<FMA>(row, row)).collect();
            for loss in [Loss::Hinge, Loss::SquaredHinge] {
                for limit in [1, 2, 31, 1000] {
                    let mut dense = Binary { pos: 0, alpha: vec![0.0; n], w: AlignedVec::zeros(stride), seen: 0 };
                    let mut indexed = dense.clone();
                    let (mut rd, mut ri) = (Rng::new(7), Rng::new(7));
                    let (mut sd, mut si) = (Scratch::default(), Scratch::default());
                    for (count, fresh_from) in [(12, 0), (24, 12)] {
                        let rows = Rows {
                            x: &x[..count * stride],
                            stride,
                            dim: stride,
                            sqnorm: &sq[..count],
                            class: &classes[..count],
                        };
                        assert!(si.sparse.prepare(&rows));
                        let settings = Settings { c: 16.0, loss, eps: 1e-6, max_iter: limit, newton_after: 1 };
                        let start = Start { fresh_from };
                        let a = solve_impl::<FMA, false, false>(&mut dense, &rows, &settings, start, &mut rd, &mut sd);
                        let b = solve_impl::<FMA, true, false>(&mut indexed, &rows, &settings, start, &mut ri, &mut si);
                        assert_eq!((a.passes, a.converged, a.newton_iters), (b.passes, b.converged, b.newton_iters));
                        assert_eq!(rd.state(), ri.state());
                        assert_eq!(dense.alpha, indexed.alpha);
                        for (a, b) in dense.w.as_slice().iter().zip(indexed.w.as_slice()) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                    }
                }
            }
        }
        check::<false>();
        check::<true>();
    }
}
