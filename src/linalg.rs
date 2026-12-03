//! Dense Cholesky solve for the small symmetric systems of the Newton and
//! active-set steps.

use crate::kernels::dot;

/// Solves `A x = b` for symmetric positive definite `A` (`m x m`, row-major;
/// only the lower triangle is read and it is overwritten with the Cholesky
/// factor). Returns false if `A` is not numerically positive definite.
#[inline(always)]
pub(crate) fn cholesky_solve<const FMA: bool>(a: &mut [f64], m: usize, b: &[f64], x: &mut [f64]) -> bool {
    for k in 0..m {
        let lk = &a[k * m..k * m + k];
        let d = a[k * m + k] - dot::<FMA>(lk, lk);
        if d.is_nan() || d <= 0.0 {
            return false;
        }
        let diag = d.sqrt();
        a[k * m + k] = diag;
        let (done, rest) = a.split_at_mut((k + 1) * m);
        let lk = &done[k * m..k * m + k];
        for lj in rest.chunks_exact_mut(m) {
            lj[k] = (lj[k] - dot::<FMA>(&lj[..k], lk)) / diag;
        }
    }
    cholesky_substitute::<FMA>(a, m, b, x);
    true
}

/// Solves using a previously computed Cholesky factor, without changing it.
#[inline(always)]
pub(crate) fn cholesky_substitute<const FMA: bool>(a: &[f64], m: usize, b: &[f64], x: &mut [f64]) {
    // L y = b, then L^T x = y.
    for j in 0..m {
        let lj = &a[j * m..j * m + j];
        x[j] = (b[j] - dot::<FMA>(lj, &x[..j])) / a[j * m + j];
    }
    for j in (0..m).rev() {
        let mut v = x[j];
        for k in j + 1..m {
            v -= a[k * m + j] * x[k];
        }
        x[j] = v / a[j * m + j];
    }
}

#[cfg(test)]
mod tests {
    use super::{cholesky_solve, cholesky_substitute};

    #[test]
    fn solves_spd_system_keeps_the_factor_and_rejects_indefinite() {
        fn check<const FMA: bool>() {
            // A = B B^T + I for a fixed B.
            let m = 5;
            let bmat: Vec<f64> = (0..m * m).map(|k| ((k * 7 % 11) as f64 - 5.0) / 3.0).collect();
            let mut a = vec![0.0; m * m];
            for i in 0..m {
                for j in 0..m {
                    a[i * m + j] = (0..m).map(|k| bmat[i * m + k] * bmat[j * m + k]).sum::<f64>() + f64::from(i == j);
                }
            }
            let x_true = [1.0, -2.0, 0.5, 3.0, -1.0];
            let b: Vec<f64> = (0..m).map(|i| (0..m).map(|j| a[i * m + j] * x_true[j]).sum()).collect();
            let mut x = vec![0.0; m];
            assert!(cholesky_solve::<FMA>(&mut a, m, &b, &mut x));
            for (got, want) in x.iter().zip(x_true) {
                assert!((got - want).abs() < 1e-10, "{x:?}");
            }
            // `a` now holds the factor, which solves further systems.
            let mut again = vec![0.0; m];
            cholesky_substitute::<FMA>(&a, m, &b, &mut again);
            assert_eq!(again, x);
            let mut indefinite = vec![1.0, 2.0, 2.0, 1.0];
            assert!(!cholesky_solve::<FMA>(&mut indefinite, 2, &[1.0, 1.0], &mut [0.0; 2]));
        }
        check::<false>();
        check::<true>();
    }
}
