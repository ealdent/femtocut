use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::kernels::dot_dispatch;
use crate::{Error, Loss, Result};

/// Trained weights of a linear SVM, without the training data.
///
/// Saved as plain text. LIBLINEAR reads and writes the same model format, so
/// models move freely between the two.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    loss: Loss,
    /// For a binary model `labels[0]` is the positive class.
    labels: Vec<i32>,
    n_features: usize,
    bias: f64,
    /// `n_weight_vectors` rows of `n_features (+1 if bias >= 0)` values.
    w: Vec<f64>,
}

impl Model {
    pub(crate) fn from_parts(loss: Loss, labels: Vec<i32>, n_features: usize, bias: f64, w: Vec<f64>) -> Self {
        let m = Model { loss, labels, n_features, bias, w };
        debug_assert_eq!(m.w.len(), m.n_weight_vectors() * m.row_len());
        m
    }

    fn row_len(&self) -> usize {
        self.n_features + usize::from(self.bias >= 0.0)
    }

    /// Class labels. For a binary model the first label is the one predicted
    /// when the decision value is positive.
    pub fn labels(&self) -> &[i32] {
        &self.labels
    }

    /// Length of the feature vectors the model expects.
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Value of the constant intercept feature, or a negative number if the
    /// model has no intercept.
    pub fn bias(&self) -> f64 {
        self.bias
    }

    /// Loss the model was trained with.
    pub fn loss(&self) -> Loss {
        self.loss
    }

    /// Number of weight vectors: 1 for a binary model, one per class otherwise.
    pub fn n_weight_vectors(&self) -> usize {
        if self.labels.len() == 2 { 1 } else { self.labels.len().max(1) }
    }

    /// Feature weights of weight vector `k` (without the intercept).
    ///
    /// # Panics
    /// If `k >= n_weight_vectors()`.
    pub fn weights(&self, k: usize) -> &[f64] {
        assert!(k < self.n_weight_vectors(), "weight vector index out of bounds");
        let r = self.row_len();
        &self.w[k * r..k * r + self.n_features]
    }

    /// Intercept of weight vector `k` (the bias weight times the bias value).
    ///
    /// # Panics
    /// If `k >= n_weight_vectors()`.
    pub fn intercept(&self, k: usize) -> f64 {
        assert!(k < self.n_weight_vectors(), "weight vector index out of bounds");
        if self.bias >= 0.0 { self.w[k * self.row_len() + self.n_features] * self.bias } else { 0.0 }
    }

    /// Writes one decision value per weight vector into `out`. Feature values
    /// in `x` are assumed to be finite.
    ///
    /// # Panics
    /// If `x.len() != n_features` or `out.len() != n_weight_vectors()`.
    pub fn decision_values(&self, x: &[f64], out: &mut [f64]) {
        assert_eq!(x.len(), self.n_features, "feature vector length");
        assert_eq!(out.len(), self.n_weight_vectors(), "output length");
        for (k, o) in out.iter_mut().enumerate() {
            *o = dot_dispatch(self.weights(k), x) + self.intercept(k);
        }
    }

    /// Predicts the label of `x`. Feature values in `x` are assumed to be
    /// finite.
    ///
    /// # Panics
    /// If the model has no classes or `x.len() != n_features`.
    pub fn predict(&self, x: &[f64]) -> i32 {
        assert_eq!(x.len(), self.n_features, "feature vector length");
        match self.labels.len() {
            0 => panic!("model has no classes"),
            1 => self.labels[0],
            2 => {
                let s = dot_dispatch(self.weights(0), x) + self.intercept(0);
                if s > 0.0 { self.labels[0] } else { self.labels[1] }
            }
            k => {
                let mut best = 0;
                let mut best_score = f64::NEG_INFINITY;
                for c in 0..k {
                    let s = dot_dispatch(self.weights(c), x) + self.intercept(c);
                    if s > best_score {
                        best = c;
                        best_score = s;
                    }
                }
                self.labels[best]
            }
        }
    }

    /// Predicts every row of row-major `x` (`x.len()` a multiple of `n_features`).
    /// When `n_features == 0`, `x` must be empty and an empty vector is returned.
    ///
    /// # Panics
    /// If the model has no classes or `x.len()` is not a multiple of `n_features`.
    pub fn predict_rows(&self, x: &[f64]) -> Vec<i32> {
        if self.n_features == 0 {
            assert!(x.is_empty(), "data length is not a multiple of n_features");
            return Vec::new();
        }
        assert_eq!(x.len() % self.n_features, 0, "data length is not a multiple of n_features");
        x.chunks_exact(self.n_features).map(|row| self.predict(row)).collect()
    }

    /// Checks that [`Model::read_from`] could read this model back.
    fn check_writable(&self) -> Result<()> {
        if self.labels.is_empty() {
            return Err(Error::InvalidParam("model has no classes".into()));
        }
        let finite =
            self.w.iter().all(|v| v.is_finite()) && (0..self.n_weight_vectors()).all(|k| self.intercept(k).is_finite());
        if !finite {
            return Err(Error::InvalidParam(
                "model weights are not finite; C is too large for the scale of the data".into(),
            ));
        }
        Ok(())
    }

    /// Writes the model in its text format. Returns [`Error::InvalidParam`] if
    /// the model has no classes or its weights are not finite.
    pub fn write_to<W: Write>(&self, out: W) -> Result<()> {
        self.check_writable()?;
        let mut out = BufWriter::new(out);
        let solver = match self.loss {
            Loss::Hinge => "L2R_L1LOSS_SVC_DUAL",
            Loss::SquaredHinge => "L2R_L2LOSS_SVC_DUAL",
        };
        writeln!(out, "solver_type {solver}")?;
        writeln!(out, "nr_class {}", self.labels.len())?;
        write!(out, "label")?;
        for l in &self.labels {
            write!(out, " {l}")?;
        }
        writeln!(out)?;
        writeln!(out, "nr_feature {}", self.n_features)?;
        writeln!(out, "bias {}", Num(self.bias))?;
        writeln!(out, "w")?;
        // w is stored feature-major: one line per feature, one column per
        // weight vector.
        let nr_w = self.n_weight_vectors();
        let r = self.row_len();
        for j in 0..r {
            for k in 0..nr_w {
                write!(out, "{} ", Num(self.w[k * r + j]))?;
            }
            writeln!(out)?;
        }
        out.flush()?;
        Ok(())
    }

    /// Saves the model to `path` in its text format, following symbolic links.
    /// Regular files are replaced atomically. Devices and pipes receive the output directly.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        self.check_writable()?;
        crate::checkpoint::save_output(path.as_ref(), |file| self.write_to(file))
    }

    /// Reads a model in its text format. Accepts the SVM solver types
    /// (`L2R_L2LOSS_SVC_DUAL`, `L2R_L2LOSS_SVC`, `L2R_L1LOSS_SVC_DUAL`).
    /// Weights and the bias must be finite, there must be at least one class
    /// with distinct labels, and the number of weights must match the header.
    pub fn read_from<R: BufRead>(input: R) -> Result<Self> {
        let mut loss = None;
        let mut nr_class = None;
        let mut labels = None;
        let mut n_features = None;
        let mut bias = None;
        let mut rho_seen = false;
        let mut label_line = 1usize;
        let mut feature_line = 1usize;
        let mut last_line = 0usize;
        let mut lines = input.lines().enumerate();
        let perr = |line: usize, msg: String| Error::Parse { line, msg };
        let w_line = loop {
            let Some((no, line)) = lines.next() else {
                return Err(perr(last_line.max(1), "model file ended before the weights".into()));
            };
            let lineno = no + 1;
            last_line = lineno;
            let line = line?;
            let mut tok = line.split_whitespace();
            let Some(key) = tok.next() else { continue };
            let rest: Vec<&str> = tok.collect();
            let one = || match rest.as_slice() {
                [v] => Ok(*v),
                [] => Err(perr(lineno, format!("{key} needs a value"))),
                _ => Err(perr(lineno, format!("unexpected extra values for {key}"))),
            };
            let set_once = |seen: bool| {
                if seen { Err(perr(lineno, format!("duplicate header field {key}"))) } else { Ok(()) }
            };
            match key {
                "solver_type" => {
                    set_once(loss.is_some())?;
                    loss = Some(match one()? {
                        "L2R_L2LOSS_SVC_DUAL" | "L2R_L2LOSS_SVC" => Loss::SquaredHinge,
                        "L2R_L1LOSS_SVC_DUAL" => Loss::Hinge,
                        other => return Err(perr(lineno, format!("unsupported solver_type {other}"))),
                    });
                }
                "nr_class" => {
                    set_once(nr_class.is_some())?;
                    let k = parse::<usize>(one()?)
                        .filter(|&k| k >= 1)
                        .ok_or_else(|| perr(lineno, "bad nr_class".into()))?;
                    nr_class = Some(k);
                }
                "label" => {
                    set_once(labels.is_some())?;
                    let ls: Vec<i32> = rest
                        .iter()
                        .map(|t| parse::<i32>(t))
                        .collect::<Option<_>>()
                        .ok_or_else(|| perr(lineno, "bad label".into()))?;
                    let mut sorted = ls.clone();
                    sorted.sort_unstable();
                    if let Some(pair) = sorted.windows(2).find(|pair| pair[0] == pair[1]) {
                        return Err(perr(lineno, format!("duplicate label {}", pair[0])));
                    }
                    label_line = lineno;
                    labels = Some(ls);
                }
                "nr_feature" => {
                    set_once(n_features.is_some())?;
                    n_features = Some(parse::<usize>(one()?).ok_or_else(|| perr(lineno, "bad nr_feature".into()))?);
                    feature_line = lineno;
                }
                "bias" => {
                    set_once(bias.is_some())?;
                    bias = Some(parse_finite(one()?).ok_or_else(|| perr(lineno, "bad bias".into()))?);
                }
                "rho" => {
                    set_once(rho_seen)?;
                    rho_seen = true;
                }
                "w" => {
                    if !rest.is_empty() {
                        return Err(perr(lineno, "unexpected extra values for w".into()));
                    }
                    break lineno;
                }
                other => return Err(perr(lineno, format!("unknown header field {other}"))),
            }
        };
        let missing = |what: &str| perr(w_line, format!("model header is missing {what}"));
        let loss = loss.ok_or_else(|| missing("solver_type"))?;
        let nr_class = nr_class.ok_or_else(|| missing("nr_class"))?;
        let labels = labels.ok_or_else(|| missing("label"))?;
        let n_features = n_features.ok_or_else(|| missing("nr_feature"))?;
        let bias = bias.ok_or_else(|| missing("bias"))?;
        if labels.len() != nr_class {
            return Err(perr(label_line, format!("nr_class is {nr_class} but {} labels are listed", labels.len())));
        }
        let mut m = Model { loss, labels, n_features, bias, w: Vec::new() };
        let nr_w = m.n_weight_vectors();
        let too_large = || perr(feature_line, "nr_feature is too large".into());
        let r = n_features.checked_add(usize::from(bias >= 0.0)).ok_or_else(too_large)?;
        let count = r.checked_mul(nr_w).ok_or_else(too_large)?;
        // The header only says how many weights to expect; the buffer grows
        // with the weights that are actually present.
        let mut feature_major = Vec::new();
        for (no, line) in lines {
            let lineno = no + 1;
            last_line = lineno;
            for t in line?.split_whitespace() {
                feature_major.push(parse_finite(t).ok_or_else(|| perr(lineno, format!("bad weight {t:?}")))?);
            }
        }
        if feature_major.len() != count {
            return Err(perr(last_line, format!("expected {count} weights, found {}", feature_major.len())));
        }
        m.w = vec![0.0; count];
        for j in 0..r {
            for k in 0..nr_w {
                m.w[k * r + j] = feature_major[j * nr_w + k];
            }
        }
        if !(0..nr_w).all(|k| m.intercept(k).is_finite()) {
            return Err(perr(last_line, "intercept overflows".into()));
        }
        Ok(m)
    }

    /// Loads a model saved in its text format.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::read_from(BufReader::new(std::fs::File::open(path)?))
    }
}

fn parse<T: std::str::FromStr>(s: &str) -> Option<T> {
    s.parse().ok()
}

/// Parses a number, rejecting NaN, infinities and values that overflow.
fn parse_finite(s: &str) -> Option<f64> {
    parse::<f64>(s).filter(|v| v.is_finite())
}

/// Shortest round-trip formatting, switching to exponent form for very large
/// or small magnitudes so lines stay short.
struct Num(f64);

impl std::fmt::Display for Num {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let a = self.0.abs();
        if a == 0.0 || (1e-5..1e16).contains(&a) { write!(f, "{}", self.0) } else { write!(f, "{:e}", self.0) }
    }
}
