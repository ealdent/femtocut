//! Optional dot-product index for wide rows with few nonzero features.
//! Dense storage remains authoritative, including for all weight updates.

use crate::solver::Rows;

#[derive(Clone, Default)]
pub(crate) struct SparseDots {
    enabled: Option<bool>,
    offsets: Vec<usize>,
    entries: Vec<(usize, f64)>,
}

impl SparseDots {
    pub(crate) fn prepare(&mut self, rows: &Rows<'_>) -> bool {
        let n = rows.class.len();
        let stride = rows.stride;
        if self.enabled.is_none() {
            let samples = n.min(8) * stride;
            let limit = samples / 8;
            let sparse =
                stride >= 128 && rows.x[..samples].iter().filter(|&&v| v != 0.0).take(limit + 1).count() <= limit;
            self.enabled = Some(sparse);
            if sparse {
                self.offsets.push(0);
            }
        }
        if self.enabled != Some(true) {
            return false;
        }
        // Training data can only be appended, so the index survives warm fits.
        let budget = n * stride / 8;
        for i in self.offsets.len() - 1..n {
            let xi = &rows.x[i * stride..(i + 1) * stride];
            // Stop at the first over-budget entry, even within a dense row.
            let remaining = budget - self.entries.len();
            self.entries
                .extend(xi.iter().enumerate().filter_map(|(j, &v)| (v != 0.0).then_some((j, v))).take(remaining + 1));
            if self.entries.len() > budget {
                // Release both allocations and permanently use dense storage.
                *self = Self { enabled: Some(false), ..Self::default() };
                return false;
            }
            self.offsets.push(self.entries.len());
        }
        true
    }

    /// Requires finite weights. Skipping a zero term then preserves the dense
    /// kernel's 16 accumulation lanes and reduction order (rows are padded).
    #[inline(always)]
    pub(crate) fn dot<const FMA: bool>(&self, i: usize, w: &[f64]) -> f64 {
        let mut acc = [0.0; 16];
        for &(j, v) in &self.entries[self.offsets[i]..self.offsets[i + 1]] {
            let a = &mut acc[j % 16];
            *a = if FMA { w[j].mul_add(v, *a) } else { *a + w[j] * v };
        }
        let mut s = [0.0; 4];
        for k in 0..4 {
            s[k] = (acc[k] + acc[k + 4]) + (acc[k + 8] + acc[k + 12]);
        }
        ((s[0] + s[2]) + (s[1] + s[3])) + 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_additions_return_to_the_dense_path() {
        let mut x = vec![0.0; 128];
        x[0] = 1.0;
        let mut cache = SparseDots::default();
        fn rows<'a>(x: &'a [f64], class: &'a [u32]) -> Rows<'a> {
            Rows { x, stride: 128, dim: 128, sqnorm: &[1.0, 128.0], class }
        }
        assert!(cache.prepare(&rows(&x, &[0])));
        x.extend([1.0; 128]);
        assert!(!cache.prepare(&rows(&x, &[0, 1])));
        assert_eq!(cache.entries.capacity(), 0);
        assert_eq!(cache.offsets.capacity(), 0);
        // Later sparse additions must not recreate the abandoned index.
        x.extend([0.0; 128 * 16]);
        assert!(!cache.prepare(&rows(&x, &[0; 18])));
        assert_eq!(cache.enabled, Some(false));
        assert_eq!(cache.entries.capacity(), 0);
        assert_eq!(cache.offsets.capacity(), 0);
    }
}
