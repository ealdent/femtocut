//! Labeled data and its sparse text format.
//!
//! Each line is `label index:value index:value ...` with 1-based, strictly
//! increasing feature indices. Missing features are zero. Blank lines and
//! lines starting with `#` are skipped. LIBSVM and LIBLINEAR use the same
//! format, so their data files load as they are.

use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::{Error, Result};

/// Dense, row-major labeled data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dataset {
    /// Row length.
    pub n_features: usize,
    /// `len() * n_features` values, row-major.
    pub x: Vec<f64>,
    /// One label per row.
    pub y: Vec<i32>,
    /// Largest feature index seen in the input (may exceed `n_features` when
    /// a fixed width was requested; those features are dropped).
    pub max_index: usize,
}

impl Dataset {
    /// Number of rows.
    pub fn len(&self) -> usize {
        self.y.len()
    }

    /// True if there are no rows.
    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }

    /// Row `i`.
    ///
    /// # Panics
    /// If `i >= self.len()` or `self.x` is shorter than `(i + 1) * self.n_features`.
    pub fn row(&self, i: usize) -> &[f64] {
        &self.x[i * self.n_features..(i + 1) * self.n_features]
    }

    /// Parses the sparse text format. With `n_features = None` the width is
    /// the largest index in the input; otherwise rows are padded or truncated
    /// to it. Returns [`Error::TooLarge`] if the rows cannot be allocated as
    /// dense data, which a single large index is enough to cause.
    pub fn read_from<R: BufRead>(input: R, n_features: Option<usize>) -> Result<Self> {
        let mut y = Vec::new();
        let mut row_start = vec![0usize];
        let mut idx: Vec<u32> = Vec::new();
        let mut val: Vec<f64> = Vec::new();
        let mut max_index = 0usize;
        for (no, line) in input.lines().enumerate() {
            let line = line?;
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let err = |msg: String| Error::Parse { line: no + 1, msg };
            let mut tok = line.split_ascii_whitespace();
            let label_tok = tok.next().expect("non-empty line has a token");
            let label: f64 = label_tok.parse().map_err(|_| err(format!("bad label {label_tok:?}")))?;
            if !(label.is_finite() && label.fract() == 0.0 && label >= i32::MIN as f64 && label <= i32::MAX as f64) {
                return Err(err(format!("label {label_tok:?} is not an integer class label")));
            }
            y.push(label as i32);
            let mut last = 0usize;
            for t in tok {
                let (i, v) = t.split_once(':').ok_or_else(|| err(format!("expected index:value, got {t:?}")))?;
                let i: usize = i.parse().map_err(|_| err(format!("bad feature index in {t:?}")))?;
                if i <= last {
                    return Err(err(format!("feature indices must be >= 1 and increasing, got {i} after {last}")));
                }
                if i > u32::MAX as usize {
                    return Err(err(format!("feature index {i} is too large")));
                }
                let v: f64 = v.parse().map_err(|_| err(format!("bad feature value in {t:?}")))?;
                if !v.is_finite() {
                    return Err(err(format!("feature value in {t:?} is not finite")));
                }
                last = i;
                idx.push(i as u32);
                val.push(v);
            }
            max_index = max_index.max(last);
            row_start.push(idx.len());
        }
        let d = n_features.unwrap_or(max_index);
        let n = y.len();
        let too_large = || Error::TooLarge { rows: n, features: d };
        let len = n.checked_mul(d).ok_or_else(too_large)?;
        let mut x = Vec::new();
        x.try_reserve_exact(len).map_err(|_| too_large())?;
        x.resize(len, 0.0);
        for r in 0..n {
            for e in row_start[r]..row_start[r + 1] {
                let j = idx[e] as usize - 1;
                if j < d {
                    x[r * d + j] = val[e];
                }
            }
        }
        Ok(Dataset { n_features: d, x, y, max_index })
    }

    /// Loads a file in the sparse text format.
    pub fn load<P: AsRef<Path>>(path: P, n_features: Option<usize>) -> Result<Self> {
        Self::read_from(BufReader::new(std::fs::File::open(path)?), n_features)
    }

    fn check_shape(&self) -> Result<()> {
        if self.y.len().checked_mul(self.n_features) != Some(self.x.len()) {
            return Err(Error::Dimension { expected: self.y.len().saturating_mul(self.n_features), got: self.x.len() });
        }
        Ok(())
    }

    /// Writes the rows in the sparse text format, omitting zero features.
    pub fn write_to<W: Write>(&self, out: W) -> Result<()> {
        self.check_shape()?;
        let mut out = BufWriter::new(out);
        for i in 0..self.len() {
            write!(out, "{}", self.y[i])?;
            for (j, v) in self.row(i).iter().enumerate() {
                if *v != 0.0 {
                    write!(out, " {}:{}", j + 1, v)?;
                }
            }
            writeln!(out)?;
        }
        out.flush()?;
        Ok(())
    }

    /// Saves the rows to `path` in the sparse text format, following symbolic links.
    /// Regular files are replaced atomically. Devices and pipes receive the output directly.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        self.check_shape()?;
        crate::checkpoint::save_output(path.as_ref(), |file| self.write_to(file))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sparse_rows() {
        let text = "+1 1:0.5 3:-2\n# comment\n\n-1 2:1e-3\n2\n";
        let d = Dataset::read_from(text.as_bytes(), None).unwrap();
        assert_eq!(d.n_features, 3);
        assert!(!d.is_empty());
        assert_eq!(d.y, vec![1, -1, 2]);
        assert_eq!(d.row(0), &[0.5, 0.0, -2.0]);
        assert_eq!(d.row(1), &[0.0, 1e-3, 0.0]);
        assert_eq!(d.row(2), &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn fixed_width_pads_and_truncates() {
        let d = Dataset::read_from("1 1:1 4:4\n".as_bytes(), Some(2)).unwrap();
        assert_eq!(d.row(0), &[1.0, 0.0]);
        assert_eq!(d.max_index, 4);
        let d = Dataset::read_from("1 1:1\n".as_bytes(), Some(3)).unwrap();
        assert_eq!(d.row(0), &[1.0, 0.0, 0.0]);
    }

    #[test]
    fn rejects_malformed_input() {
        let cases = [
            ("x 1:1", "bad label"),
            ("1.5 1:1", "not an integer class label"),
            ("3000000000 1:1", "not an integer class label"),
            ("1 1-2", "expected index:value"),
            ("1 a:1", "bad feature index"),
            ("1 0:1", "must be >= 1 and increasing"),
            ("1 2:1 1:1", "must be >= 1 and increasing"),
            ("1 4294967296:1", "is too large"),
            ("1 1:x", "bad feature value"),
            ("1 1:nan", "is not finite"),
            ("1 1:inf", "is not finite"),
        ];
        for (bad, message) in cases {
            let err = Dataset::read_from(format!("1 1:1\n{bad}\n").as_bytes(), None).unwrap_err().to_string();
            assert!(err.starts_with("parse error on line 2: ") && err.contains(message), "{bad}: {err}");
        }
    }

    #[test]
    fn dense_shape_that_cannot_be_allocated_is_an_error() {
        // One row wider than any allocation, and two rows whose number of
        // values overflows.
        for (text, n, width) in [("1 1:1\n", 1, usize::MAX), ("1 1:1\n1 1:1\n", 2, 1 << 63)] {
            let err = Dataset::read_from(text.as_bytes(), Some(width)).unwrap_err();
            assert!(matches!(err, Error::TooLarge { rows, features } if rows == n && features == width), "{err}");
            assert!(err.to_string().ends_with("(128.0 EiB)"), "{err}");
        }
    }

    #[test]
    fn round_trips_through_a_file() {
        let d = Dataset { n_features: 3, x: vec![1.0, 0.0, -0.25, 0.0, 2.0, 0.0], y: vec![3, -7], max_index: 3 };
        let path = std::env::temp_dir().join(format!("femtocut-data-{}.svm", std::process::id()));
        d.save(&path).unwrap();
        let back = Dataset::load(&path, Some(3));
        std::fs::remove_file(&path).unwrap();
        assert_eq!(back.unwrap(), d);

        let inconsistent = Dataset { n_features: 3, x: vec![1.0, 2.0], y: vec![1], max_index: 3 };
        let err = inconsistent.write_to(Vec::new()).unwrap_err();
        assert!(matches!(err, Error::Dimension { expected: 3, got: 2 }), "{err}");
    }
}
