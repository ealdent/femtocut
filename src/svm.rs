use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::kernels::{AlignedVec, LANES, dot_dispatch};
use crate::rng::Rng;
use crate::solver::{self, Binary, Rows, Scratch, Settings, Start};
use crate::{Error, Loss, Model, Params, Result};

/// Summary of one call to [`LinearSvm::fit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitStats {
    /// Passes over the data, summed over the binary subproblems.
    pub passes: u32,
    /// False if any subproblem stopped at `max_iter` before reaching `eps`,
    /// or if its solution overflowed (`C` too large for the scale of the data).
    pub converged: bool,
    /// Primal Newton iterations used (squared hinge only, when coordinate
    /// descent was slow), summed over the binary subproblems.
    pub newton_iters: u32,
}

/// Primal and dual objective values of one binary subproblem. At the optimum
/// they are equal; `primal - dual >= 0` is the duality gap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Objective {
    /// Primal objective value (`1/2 |w|^2 + C * sum loss`).
    pub primal: f64,
    /// Dual objective value (maximized; at most `primal`).
    pub dual: f64,
}

/// A linear SVM trainer that keeps its training data and dual solution so it
/// can be updated with new examples.
///
/// Rows are copied into a padded, 64-byte aligned buffer when added. Labels
/// are arbitrary `i32` values; classes are numbered in order of first
/// appearance, except that a binary problem with labels `-1` and `+1` always
/// treats `+1` as the positive class.
#[derive(Clone)]
pub struct LinearSvm {
    params: Params,
    n_features: usize,
    data: Store,
    labels: Vec<i32>,
    problems: Vec<Binary>,
    rng: Rng,
    scratch: Scratch,
}

/// Training rows in the solver's layout: each row padded to `stride` values,
/// with the bias feature (if any) at index `n_features`.
#[derive(Clone)]
struct Store {
    stride: usize,
    /// Meaningful columns per row: features plus bias.
    dim: usize,
    x: AlignedVec,
    sqnorm: Vec<f64>,
    class: Vec<u32>,
}

impl Store {
    fn rows(&self) -> Rows<'_> {
        Rows { x: self.x.as_slice(), stride: self.stride, dim: self.dim, sqnorm: &self.sqnorm, class: &self.class }
    }
}

/// Shows the parameters and the shape of the training data, not the data.
impl std::fmt::Debug for LinearSvm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinearSvm")
            .field("params", &self.params)
            .field("n_features", &self.n_features)
            .field("len", &self.len())
            .field("labels", &self.labels)
            .finish_non_exhaustive()
    }
}

impl LinearSvm {
    /// Creates an empty trainer for vectors with `n_features` values.
    pub fn new(n_features: usize, params: Params) -> Result<Self> {
        Self::with_capacity(n_features, params, 0)
    }

    /// Like [`LinearSvm::new`], reserving room for `n_examples` rows. Returns
    /// [`Error::TooLarge`] if that much memory cannot be allocated.
    pub fn with_capacity(n_features: usize, params: Params, n_examples: usize) -> Result<Self> {
        params.validate()?;
        // A row too wide to store at all is reported as one row.
        let too_large = || Error::TooLarge { rows: n_examples.max(1), features: n_features };
        let dim = n_features.checked_add(usize::from(params.bias >= 0.0)).ok_or_else(too_large)?;
        let stride = dim.checked_next_multiple_of(LANES).ok_or_else(too_large)?;
        let reserved = stride.checked_mul(n_examples).and_then(|len| {
            Some((AlignedVec::with_capacity(len)?, try_with_capacity(n_examples)?, try_with_capacity(n_examples)?))
        });
        let (x, sqnorm, class) = reserved.ok_or_else(too_large)?;
        Ok(LinearSvm {
            params,
            n_features,
            data: Store { stride, dim, x, sqnorm, class },
            labels: Vec::new(),
            problems: Vec::new(),
            rng: Rng::new(params.seed),
            scratch: Scratch::default(),
        })
    }

    /// Builds a trainer from row-major data (`x.len() == y.len() * n_features`)
    /// and fits it.
    pub fn train(n_features: usize, x: &[f64], y: &[i32], params: Params) -> Result<Self> {
        let mut svm = Self::with_capacity(n_features, params, y.len())?;
        svm.extend(x, y)?;
        svm.fit();
        Ok(svm)
    }

    /// Adds one training example. Takes effect at the next [`fit`](Self::fit).
    pub fn add(&mut self, x: &[f64], label: i32) -> Result<()> {
        if x.len() != self.n_features {
            return Err(Error::Dimension { expected: self.n_features, got: x.len() });
        }
        let sq = self.row_sqnorm(x)?;
        self.try_reserve(1)?;
        self.push_row::<true>(x, label, sq);
        Ok(())
    }

    /// Adds many examples from row-major data. Validates everything before
    /// adding anything.
    pub fn extend(&mut self, x: &[f64], labels: &[i32]) -> Result<()> {
        let Some(expected) = labels.len().checked_mul(self.n_features) else {
            return Err(Error::TooLarge { rows: labels.len(), features: self.n_features });
        };
        if x.len() != expected {
            return Err(Error::Dimension { expected, got: x.len() });
        }
        if let [label] = labels {
            return self.add(x, *label);
        }
        let d = self.n_features;
        let row = |i: usize| &x[i * d..(i + 1) * d];
        let mut sq =
            try_with_capacity(labels.len()).ok_or(Error::TooLarge { rows: labels.len(), features: self.n_features })?;
        for i in 0..labels.len() {
            sq.push(self.row_sqnorm(row(i))?);
        }
        self.try_reserve(labels.len())?;
        for (i, &label) in labels.iter().enumerate() {
            self.push_row::<false>(row(i), label, sq[i]);
        }
        self.pad_alpha();
        Ok(())
    }

    /// Reserves room for `additional` more examples.
    ///
    /// # Panics
    /// If the new capacity overflows or cannot be allocated. Use
    /// [`try_reserve`](Self::try_reserve) for a fallible version.
    pub fn reserve(&mut self, additional: usize) {
        let d = &mut self.data;
        let lines = (d.stride / LANES).checked_mul(additional).expect("capacity overflow");
        d.x.reserve_lines(lines);
        d.sqnorm.reserve(additional);
        d.class.reserve(additional);
        for p in &mut self.problems {
            p.alpha.reserve(additional);
        }
    }

    /// Fallibly reserves room for `additional` more examples, returning
    /// [`Error::TooLarge`] if that much memory cannot be allocated.
    pub fn try_reserve(&mut self, additional: usize) -> Result<()> {
        let total = self.len().saturating_add(additional).max(1);
        let too_large = || Error::TooLarge { rows: total, features: self.n_features };
        let _ = self.len().checked_add(additional).ok_or_else(too_large)?;
        let d = &mut self.data;
        let lines = (d.stride / LANES).checked_mul(additional).ok_or_else(too_large)?;
        if !d.x.try_reserve_lines(lines) {
            return Err(too_large());
        }
        d.sqnorm.try_reserve(additional).map_err(|_| too_large())?;
        d.class.try_reserve(additional).map_err(|_| too_large())?;
        for p in &mut self.problems {
            p.alpha.try_reserve(additional).map_err(|_| too_large())?;
        }
        Ok(())
    }

    /// `|x|^2` (including the bias column), rejecting non-finite values and
    /// norms that overflow.
    fn row_sqnorm(&self, x: &[f64]) -> Result<f64> {
        let mut sq = dot_dispatch(x, x);
        if self.params.bias >= 0.0 {
            sq += self.params.bias * self.params.bias;
        }
        if sq.is_finite() { Ok(sq) } else { Err(Error::NonFinite) }
    }

    /// Appends a validated row; `sq` is `|x|^2` including the bias.
    fn push_row<const APPEND_ALPHA: bool>(&mut self, x: &[f64], label: i32, sq: f64) {
        let k = self.class_of(label);
        self.store_row(x, k, sq);
        if APPEND_ALPHA {
            for p in &mut self.problems {
                p.alpha.push(0.0);
            }
        }
    }

    /// Stores a validated row of class index `k` without touching the
    /// subproblems; `sq` is `|x|^2` including the bias.
    #[inline(always)]
    fn store_row(&mut self, x: &[f64], k: u32, sq: f64) {
        let d = &mut self.data;
        let bias = (self.params.bias >= 0.0).then_some(self.params.bias);
        d.x.push_row(x, bias);
        d.sqnorm.push(sq);
        d.class.push(k);
    }

    /// Completes a bulk append before a class transition or returning to callers.
    fn pad_alpha(&mut self) {
        let n = self.data.class.len();
        for p in &mut self.problems {
            p.alpha.resize(n, 0.0);
        }
    }

    /// Class index of `label`, registering it (and reshaping the subproblems)
    /// if it is new.
    fn class_of(&mut self, label: i32) -> u32 {
        if let Some(k) = self.labels.iter().position(|&l| l == label) {
            return k as u32;
        }
        self.pad_alpha();
        self.labels.push(label);
        let n = self.data.class.len();
        let k = self.labels.len();
        match k {
            1 => {}
            2 => {
                let pos = positive_classes(&self.labels).start as u32;
                self.problems.push(self.zero_problem(pos, n));
            }
            3 => {
                // Binary -> one-vs-rest. "c vs rest" for the old positive
                // class is the existing subproblem; for the old negative class
                // it is the same dual problem with every label flipped, so its
                // solution is the same alpha with w negated.
                let old = self.problems.pop().expect("binary subproblem exists");
                let mut flipped = old.clone();
                flipped.pos = 1 - old.pos;
                for v in flipped.w.as_mut_slice() {
                    *v = -*v;
                }
                let (first, second) = if old.pos == 0 { (old, flipped) } else { (flipped, old) };
                self.problems.push(first);
                self.problems.push(second);
                self.problems.push(self.zero_problem(2, n));
            }
            _ => self.problems.push(self.zero_problem(k as u32 - 1, n)),
        }
        (k - 1) as u32
    }

    fn zero_problem(&self, pos: u32, n: usize) -> Binary {
        let mut alpha = Vec::with_capacity(self.data.class.capacity());
        alpha.resize(n, 0.0);
        Binary { pos, alpha, w: AlignedVec::zeros(self.data.stride), seen: 0 }
    }

    /// Trains (or re-trains, starting from the current solution) on all
    /// examples added so far.
    pub fn fit(&mut self) -> FitStats {
        let n = self.data.class.len();
        let (d, bias) = (self.n_features, self.params.bias);
        let rows = self.data.rows();
        let settings = self.settings();
        let mut stats = FitStats { passes: 0, converged: true, newton_iters: 0 };
        for p in &mut self.problems {
            if !finite_weights(p, d, bias) {
                p.alpha.fill(0.0);
                p.w.fill(0.0);
                p.seen = 0;
            }
            let start = Start { fresh_from: p.seen };
            let out = solver::solve(p, &rows, &settings, start, &mut self.rng, &mut self.scratch);
            p.seen = n;
            stats.passes += out.passes;
            // Checking w alone is O(features): an overflowed dual variable
            // always reaches w, since only a nonzero row can drive it there.
            stats.converged &= out.converged && finite_weights(p, d, bias);
            stats.newton_iters += out.newton_iters;
        }
        stats
    }

    fn settings(&self) -> Settings {
        Settings {
            c: self.params.c,
            loss: self.params.loss,
            eps: self.params.eps,
            max_iter: self.params.max_iter,
            newton_after: newton_after(self.params.loss, self.data.class.len(), self.data.dim),
        }
    }

    /// Changes `C`. The current solution is projected onto the new feasible
    /// set, so the next fit warm-starts from it (useful for a sweep over `C`).
    pub fn set_c(&mut self, c: f64) -> Result<()> {
        Params { c, ..self.params }.validate()?;
        self.params.c = c;
        self.project();
        Ok(())
    }

    /// Changes the loss. The current solution is projected as for [`set_c`](Self::set_c).
    ///
    /// # Panics
    /// If the current `C` is out of range for the new loss. Use
    /// [`try_set_loss`](Self::try_set_loss) to handle that error.
    pub fn set_loss(&mut self, loss: Loss) {
        self.try_set_loss(loss).expect("C is out of range for the requested loss");
    }

    /// Changes the loss and projects the current solution. If the current `C`
    /// is out of range for the new loss, the trainer keeps its previous state.
    pub fn try_set_loss(&mut self, loss: Loss) -> Result<()> {
        Params { loss, ..self.params }.validate()?;
        self.params.loss = loss;
        self.project();
        Ok(())
    }

    /// Changes the stopping tolerance used by later fits.
    pub fn set_eps(&mut self, eps: f64) -> Result<()> {
        Params { eps, ..self.params }.validate()?;
        self.params.eps = eps;
        Ok(())
    }

    /// Changes the pass limit used by later fits.
    pub fn set_max_iter(&mut self, max_iter: u32) -> Result<()> {
        Params { max_iter, ..self.params }.validate()?;
        self.params.max_iter = max_iter;
        Ok(())
    }

    fn project(&mut self) {
        let (_, upper) = self.settings().diag_upper();
        let rows = self.data.rows();
        let (d, bias) = (self.n_features, self.params.bias);
        for p in &mut self.problems {
            if !p.alpha.iter().all(|a| a.is_finite()) {
                p.alpha.fill(0.0);
                p.w.fill(0.0);
                p.seen = 0;
                continue;
            }
            let mut changed = false;
            for a in &mut p.alpha {
                if *a > upper {
                    *a = upper;
                    changed = true;
                }
            }
            if changed {
                solver::rebuild_w(p, &rows);
            }
            if !finite_weights(p, d, bias) {
                p.alpha.fill(0.0);
                p.w.fill(0.0);
                p.seen = 0;
            }
        }
    }

    /// The training parameters.
    pub fn params(&self) -> &Params {
        &self.params
    }

    /// Length of the feature vectors.
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Number of training examples added so far.
    pub fn len(&self) -> usize {
        self.data.class.len()
    }

    /// True if no examples have been added.
    pub fn is_empty(&self) -> bool {
        self.data.class.is_empty()
    }

    /// True if examples have been added to a binary or multi-class trainer
    /// since the last [`fit`](Self::fit).
    pub fn has_unfitted_rows(&self) -> bool {
        let n = self.len();
        self.problems.iter().any(|p| p.seen < n)
    }

    /// Distinct labels in order of first appearance.
    ///
    /// Note that for a binary problem with labels `-1` and `+1`, [`Model::labels`]
    /// always places `+1` first even if `-1` appeared first; use
    /// [`subproblem_labels`](Self::subproblem_labels) for the positive class of
    /// each binary subproblem.
    pub fn labels(&self) -> &[i32] {
        &self.labels
    }

    /// Positive class label of each binary subproblem, in the order used by
    /// [`objectives`](Self::objectives), [`dual_coefficients`](Self::dual_coefficients)
    /// and [`decision_values`](Self::decision_values).
    pub fn subproblem_labels(&self) -> Vec<i32> {
        self.problems.iter().map(|p| self.labels[p.pos as usize]).collect()
    }

    /// Number of weight vectors: 1 for up to two classes, one per class otherwise.
    pub fn n_weight_vectors(&self) -> usize {
        self.problems.len().max(1)
    }

    /// Objective values of each binary subproblem at the current solution,
    /// ordered as [`subproblem_labels`](Self::subproblem_labels).
    pub fn objectives(&self) -> Vec<Objective> {
        let rows = self.data.rows();
        let settings = self.settings();
        self.problems
            .iter()
            .map(|p| {
                let (primal, dual) = solver::objectives(p, &rows, &settings);
                Objective { primal, dual }
            })
            .collect()
    }

    /// Dual variables of each binary subproblem (one per training example),
    /// ordered as [`subproblem_labels`](Self::subproblem_labels).
    pub fn dual_coefficients(&self) -> Vec<&[f64]> {
        self.problems.iter().map(|p| p.alpha.as_slice()).collect()
    }

    /// Label order used by [`Model`]: for a binary problem the positive class
    /// comes first.
    fn model_labels(&self) -> Vec<i32> {
        if self.labels.len() == 2 {
            let pos = self.problems[0].pos as usize;
            vec![self.labels[pos], self.labels[1 - pos]]
        } else {
            self.labels.clone()
        }
    }

    fn score(&self, w: &[f64], x: &[f64]) -> f64 {
        let mut s = dot_dispatch(&w[..self.n_features], x);
        if self.params.bias >= 0.0 {
            s += w[self.n_features] * self.params.bias;
        }
        s
    }

    /// Writes one decision value per weight vector into `out` using the current
    /// weights (which are zero before the first [`fit`](Self::fit)). Feature
    /// values in `x` are assumed to be finite.
    ///
    /// # Panics
    /// If `x.len() != n_features` or `out.len() != n_weight_vectors()`.
    pub fn decision_values(&self, x: &[f64], out: &mut [f64]) {
        assert_eq!(x.len(), self.n_features, "feature vector length");
        assert_eq!(out.len(), self.n_weight_vectors(), "output length");
        if self.problems.is_empty() {
            out[0] = 0.0;
            return;
        }
        for (p, o) in self.problems.iter().zip(out) {
            *o = self.score(p.w.as_slice(), x);
        }
    }

    /// Predicts the label of `x` with the current weights (which are zero
    /// before the first [`fit`](Self::fit)). Feature values in `x` are assumed
    /// to be finite.
    ///
    /// # Panics
    /// If no examples have been added or `x.len() != n_features`.
    pub fn predict(&self, x: &[f64]) -> i32 {
        assert_eq!(x.len(), self.n_features, "feature vector length");
        match self.labels.len() {
            0 => panic!("predict called on an SVM with no training data"),
            1 => self.labels[0],
            2 => {
                let p = &self.problems[0];
                let pos = p.pos as usize;
                if self.score(p.w.as_slice(), x) > 0.0 { self.labels[pos] } else { self.labels[1 - pos] }
            }
            _ => {
                let mut best = 0;
                let mut best_score = f64::NEG_INFINITY;
                for (k, p) in self.problems.iter().enumerate() {
                    let s = self.score(p.w.as_slice(), x);
                    if s > best_score {
                        best = k;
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
    /// If no examples have been added or `x.len()` is not a multiple of `n_features`.
    pub fn predict_rows(&self, x: &[f64]) -> Vec<i32> {
        if self.n_features == 0 {
            assert!(x.is_empty(), "data length is not a multiple of n_features");
            return Vec::new();
        }
        assert_eq!(x.len() % self.n_features, 0, "data length is not a multiple of n_features");
        x.chunks_exact(self.n_features).map(|row| self.predict(row)).collect()
    }

    /// A copy of the current weights as a standalone [`Model`]. Before the
    /// first [`fit`](Self::fit), weights are zero; if no examples have been
    /// added, the returned model has no classes and cannot be predicted with
    /// or written to a file.
    pub fn model(&self) -> Model {
        let row_len = self.n_features + usize::from(self.params.bias >= 0.0);
        let mut w = Vec::with_capacity(row_len * self.problems.len().max(1));
        if self.problems.is_empty() {
            w.resize(row_len, 0.0);
        }
        for p in &self.problems {
            w.extend_from_slice(&p.w.as_slice()[..row_len]);
        }
        Model::from_parts(self.params.loss, self.model_labels(), self.n_features, self.params.bias, w)
    }

    fn check_state_writable(&self) -> Result<()> {
        if !self.problems.iter().all(|p| finite_solution(p, self.n_features, self.params.bias)) {
            return Err(Error::InvalidParam(NOT_FINITE.into()));
        }
        Ok(())
    }

    /// Writes the full training state (parameters, data and dual solution) so
    /// training can resume later with [`LinearSvm::load_state`].
    ///
    /// The format is a little-endian binary layout private to this crate; it
    /// starts with the magic bytes `FEMTOCUT` and a version number.
    ///
    /// Returns [`Error::InvalidParam`] without writing anything if the dual
    /// solution has overflowed, since [`load_state`](Self::load_state) could
    /// not read it back.
    pub fn save_state<W: Write>(&self, out: W) -> Result<()> {
        self.check_state_writable()?;
        let mut out = BufWriter::new(out);
        out.write_all(STATE_MAGIC)?;
        out.write_all(&STATE_VERSION.to_le_bytes())?;
        write_u64(&mut out, self.n_features as u64)?;
        write_u64(&mut out, self.data.class.len() as u64)?;
        out.write_all(&self.params.c.to_le_bytes())?;
        out.write_all(&[match self.params.loss {
            Loss::Hinge => 0,
            Loss::SquaredHinge => 1,
        }])?;
        out.write_all(&self.params.bias.to_le_bytes())?;
        out.write_all(&self.params.eps.to_le_bytes())?;
        out.write_all(&self.params.max_iter.to_le_bytes())?;
        write_u64(&mut out, self.params.seed)?;
        for s in self.rng.state() {
            write_u64(&mut out, s)?;
        }
        write_u64(&mut out, self.labels.len() as u64)?;
        for l in &self.labels {
            out.write_all(&l.to_le_bytes())?;
        }
        for c in &self.data.class {
            out.write_all(&c.to_le_bytes())?;
        }
        let (x, stride) = (self.data.x.as_slice(), self.data.stride);
        for i in 0..self.data.class.len() {
            for v in &x[i * stride..i * stride + self.n_features] {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        write_u64(&mut out, self.problems.len() as u64)?;
        for p in &self.problems {
            out.write_all(&p.pos.to_le_bytes())?;
            write_u64(&mut out, p.seen as u64)?;
            for a in &p.alpha {
                out.write_all(&a.to_le_bytes())?;
            }
        }
        out.flush()?;
        Ok(())
    }

    /// Saves the full training state to a temporary file in the same directory,
    /// then atomically replaces `path` after the data has been flushed and synced.
    /// If `path` is a symbolic link, the rename replaces the link itself.
    pub fn save_state_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        self.check_state_writable()?;
        crate::checkpoint::replace(path.as_ref(), |file| self.save_state(file))
    }

    /// Restores a trainer written by [`LinearSvm::save_state`].
    ///
    /// Sizes in the file are not trusted: every buffer grows as its values
    /// are read, so a damaged or truncated file is an error whatever sizes it
    /// declares.
    pub fn load_state<R: Read>(input: R) -> Result<Self> {
        let mut r = StateReader { inner: BufReader::new(input) };
        let mut magic = [0u8; 8];
        r.bytes(&mut magic)?;
        if &magic != STATE_MAGIC {
            return Err(Error::State("not a femtocut state file".into()));
        }
        let version = r.u32()?;
        if version != STATE_VERSION {
            return Err(Error::State(format!("unsupported version {version}")));
        }
        let n_features = r.len()?;
        let n = r.len()?;
        let c = r.f64()?;
        let loss = match r.u8()? {
            0 => Loss::Hinge,
            1 => Loss::SquaredHinge,
            other => return Err(Error::State(format!("unknown loss code {other}"))),
        };
        let bias = r.f64()?;
        let eps = r.f64()?;
        let max_iter = r.u32()?;
        let seed = r.u64()?;
        let rng = [r.u64()?, r.u64()?, r.u64()?, r.u64()?];
        let params = Params { c, loss, bias, eps, max_iter, seed };
        let mut svm = LinearSvm::new(n_features, params).map_err(|e| Error::State(e.to_string()))?;
        svm.rng = Rng::from_state(rng);

        let k = r.len()?;
        for _ in 0..k {
            svm.labels.push(r.i32()?);
        }
        let mut sorted = svm.labels.clone();
        sorted.sort_unstable();
        if let Some(pair) = sorted.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::State(format!("duplicate label {}", pair[0])));
        }
        // Classes are numbered in order of first appearance, and every label
        // belongs to some row.
        let mut class = Vec::new();
        let mut classes = 0;
        for _ in 0..n {
            let c = r.u32()?;
            if c as usize > classes {
                return Err(Error::State(format!("class index {c} is out of order")));
            }
            classes += usize::from(c as usize == classes);
            class.push(c);
        }
        if classes != k {
            return Err(Error::State(format!("{k} labels for {classes} classes")));
        }
        let mut row = Vec::new();
        for &c in &class {
            row.clear();
            for _ in 0..n_features {
                row.push(r.f64()?);
            }
            let sq = svm.row_sqnorm(&row).map_err(|e| Error::State(e.to_string()))?;
            svm.try_reserve(1).map_err(|e| Error::State(e.to_string()))?;
            svm.store_row(&row, c, sq);
        }

        let subproblems = positive_classes(&svm.labels);
        if r.len()? != subproblems.len() {
            return Err(Error::State("subproblem count does not match the labels".into()));
        }
        let (_, upper) = svm.settings().diag_upper();
        let rows = svm.data.rows();
        for pos in subproblems {
            if r.u32()? as usize != pos {
                return Err(Error::State("subproblem order does not match the labels".into()));
            }
            let seen = r.len()?;
            if seen > n {
                return Err(Error::State("subproblem has seen more rows than exist".into()));
            }
            let mut alpha = Vec::new();
            for _ in 0..n {
                let a = r.f64()?;
                if !(a.is_finite() && (0.0..=upper).contains(&a)) {
                    return Err(Error::State(format!("dual variable {a} is not a finite value in [0, {upper}]")));
                }
                alpha.push(a);
            }
            let mut p = Binary { pos: pos as u32, alpha, w: AlignedVec::zeros(rows.stride), seen };
            solver::rebuild_w(&mut p, &rows);
            if !finite_weights(&p, n_features, bias) {
                return Err(Error::State("dual variables do not give finite weights".into()));
            }
            svm.problems.push(p);
        }
        let mut extra = [0u8; 1];
        if r.inner.read(&mut extra)? != 0 {
            return Err(Error::State("trailing bytes after state".into()));
        }
        Ok(svm)
    }

    /// Loads a trainer saved by [`LinearSvm::save_state`] or [`LinearSvm::save_state_file`].
    pub fn load_state_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::load_state(std::fs::File::open(path)?)
    }
}

/// Positive class of each binary subproblem, in order: none for fewer than two
/// labels, one for two (`+1` when the labels are `-1` and `+1`), and one per
/// class (one-vs-rest) for more.
fn positive_classes(labels: &[i32]) -> std::ops::Range<usize> {
    match labels {
        [] | [_] => 0..0,
        [-1, 1] => 1..2,
        [_, _] => 0..1,
        _ => 0..labels.len(),
    }
}

/// True if a subproblem's weights and intercept are all finite. Extreme `C`
/// relative to the data scale can overflow them during a fit.
fn finite_weights(p: &Binary, n_features: usize, bias: f64) -> bool {
    let w = p.w.as_slice();
    w.iter().all(|v| v.is_finite()) && (bias < 0.0 || (w[n_features] * bias).is_finite())
}

/// True if a subproblem's dual variables, weights and intercept are all
/// finite, as [`LinearSvm::load_state`] requires.
fn finite_solution(p: &Binary, n_features: usize, bias: f64) -> bool {
    p.alpha.iter().all(|a| a.is_finite()) && finite_weights(p, n_features, bias)
}

const NOT_FINITE: &str = "the solution is not finite; C is too large for the scale of the data";

/// An empty vector with room for `n` values, or `None` if that much memory
/// cannot be allocated.
fn try_with_capacity<T>(n: usize) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).ok()?;
    Some(v)
}

/// Passes of coordinate descent after which an unconverged squared-hinge
/// subproblem switches to the primal Newton method (0 = never).
///
/// Newton pays off early on tall data with few features: its Hessian is small
/// enough to factor directly, and dual coordinate descent slows down most when
/// the dual is rank-deficient (many more rows than features). Elsewhere it is
/// a last resort, after 300 passes: the dual usually converges first, and
/// Newton's conjugate-gradient solves get slow at large C. Thresholds chosen
/// on the benchmark suite.
fn newton_after(loss: Loss, n: usize, dim: usize) -> u32 {
    match loss {
        Loss::Hinge => 0,
        Loss::SquaredHinge if dim <= NEWTON_EARLY_MAX_DIM && 2 * n >= 5 * dim => NEWTON_AFTER_SMALL,
        Loss::SquaredHinge => NEWTON_LAST_RESORT,
    }
}

const NEWTON_EARLY_MAX_DIM: usize = 128;
const NEWTON_AFTER_SMALL: u32 = 30;
const NEWTON_LAST_RESORT: u32 = 300;

const STATE_MAGIC: &[u8; 8] = b"FEMTOCUT";
const STATE_VERSION: u32 = 1;

fn write_u64<W: Write>(out: &mut W, v: u64) -> std::io::Result<()> {
    out.write_all(&v.to_le_bytes())
}

struct StateReader<R> {
    inner: R,
}

impl<R: Read> StateReader<R> {
    fn bytes(&mut self, buf: &mut [u8]) -> Result<()> {
        self.inner.read_exact(buf).map_err(|e| match e.kind() {
            std::io::ErrorKind::UnexpectedEof => Error::State("file is truncated".into()),
            _ => Error::Io(e),
        })
    }
    fn u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.bytes(&mut b)?;
        Ok(b[0])
    }
    fn u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn len(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| Error::State("length does not fit in memory".into()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn cached_fits_match_rebuilding_scratch_after_supported_updates() {
        fn compare(svm: &mut LinearSvm) {
            let mut rebuilt = svm.clone();
            rebuilt.scratch = Scratch::default();
            assert_eq!(svm.fit(), rebuilt.fit());
            for (a, b) in svm.problems.iter().zip(&rebuilt.problems) {
                for (x, y) in a.w.as_slice().iter().zip(b.w.as_slice()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
            }
            let (mut actual, mut expected) = (Vec::new(), Vec::new());
            svm.save_state(&mut actual).unwrap();
            rebuilt.save_state(&mut expected).unwrap();
            assert_eq!(actual, expected);
        }
        for d in [7, 15, 136] {
            for loss in [Loss::Hinge, Loss::SquaredHinge] {
                let mut svm = LinearSvm::new(d, Params { loss, ..Params::default() }).unwrap();
                for i in 0..24 {
                    let mut x = vec![0.0; d];
                    for k in 0..3 {
                        x[(i * 7 + k * 3) % d] = ((i + k) as f64 * 0.37).sin();
                    }
                    if d == 136 && i >= 16 {
                        x.fill(1.0);
                    }
                    let labels = [-1, 1, 7, 9];
                    let classes = if i < 8 {
                        2
                    } else if i < 16 {
                        3
                    } else {
                        4
                    };
                    svm.add(&x, labels[i % classes]).unwrap();
                    compare(&mut svm);
                    if i % 6 == 5 {
                        svm.set_c(4.0).unwrap();
                        compare(&mut svm);
                        svm.set_loss(Loss::Hinge);
                        compare(&mut svm);
                        svm.set_c(0.125).unwrap();
                        compare(&mut svm);
                        svm.set_loss(Loss::SquaredHinge);
                        compare(&mut svm);
                    }
                }
            }
        }
    }
}
