//! A small, fast linear support vector machine.
//!
//! `femtocut` trains L2-regularized linear SVMs with the squared hinge or
//! hinge loss, using dual coordinate descent on dense, cache-aligned rows
//! with SIMD kernels. It is tuned for small problems: up to about a thousand
//! features and a few thousand examples.
//!
//! Training state is kept between fits, so adding examples and calling
//! [`LinearSvm::fit`] again warm-starts from the previous solution instead of
//! starting over. Multi-class problems use one-vs-rest.
//!
//! ```
//! use femtocut::{LinearSvm, Params};
//!
//! let mut svm = LinearSvm::new(2, Params::default()).unwrap();
//! svm.add(&[1.0, 2.0], 1).unwrap();
//! svm.add(&[2.0, 3.0], 1).unwrap();
//! svm.add(&[-1.0, -1.5], -1).unwrap();
//! svm.add(&[-2.0, -1.0], -1).unwrap();
//! svm.fit();
//! assert_eq!(svm.predict(&[1.5, 2.0]), 1);
//!
//! // New data arrives: add it and refit from the current solution.
//! svm.add(&[0.5, -2.0], -1).unwrap();
//! svm.fit();
//!
//! // A `Model` holds only the weights and can be saved as text.
//! let model = svm.model();
//! assert_eq!(model.predict(&[-1.0, -1.0]), -1);
//! ```
//!
//! # When not to use it
//!
//! Rows are stored dense. Training time and memory follow the number of
//! features, not the number of non-zero values, and the trainer keeps every
//! example it is given. That rules out:
//!
//! - **Sparse data**: bag-of-words text, one-hot encodings of many categories
//!   and other rows with thousands of features and few non-zero values.
//!   `femtocut` is still faster than LIBLINEAR with 30% of the values
//!   non-zero, but it is 2 to 4× slower at 10% and more than 10× slower at
//!   1%. Use LIBLINEAR.
//! - **Data too large to hold dense**: memory is rows × features × 8 bytes
//!   whatever the share of non-zero values, so 20,000 rows of 50,000 features
//!   take 8 GB. Use LIBLINEAR, or an online learner for a stream of examples
//!   that never ends.
//! - **Non-linear boundaries**: only the linear kernel is supported. Use a
//!   kernel SVM such as LIBSVM.
//!
//! Two things to set up in any case: features are not scaled for you, and an
//! unoptimized build trains about 100× slower. Keep the crate optimized in
//! debug builds and tests:
//!
//! ```toml
//! [profile.dev.package.femtocut]
//! opt-level = 3
//! ```

#![warn(missing_docs)]

mod checkpoint;
mod error;
mod kernels;
mod linalg;
mod model;
mod newton;
mod rng;
mod solver;
mod sparse;
mod svm;

pub mod data;

pub use data::Dataset;
pub use error::{Error, Result};
pub use model::Model;
pub use svm::{FitStats, LinearSvm, Objective};

/// Loss function of the SVM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Loss {
    /// `max(0, 1 - y w.x)`, the classic SVM.
    Hinge,
    /// `max(0, 1 - y w.x)^2`, the default.
    #[default]
    SquaredHinge,
}

/// Training parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Penalty on training errors. Larger values fit the training data more
    /// closely; smaller values regularize more. Must be positive.
    pub c: f64,
    /// Loss function.
    pub loss: Loss,
    /// Value of the constant feature appended to every example to learn an
    /// intercept. The intercept weight is regularized like the others. A
    /// negative value disables the intercept.
    pub bias: f64,
    /// Stopping tolerance on the projected gradient.
    pub eps: f64,
    /// Maximum passes over the data per binary subproblem in one fit.
    pub max_iter: u32,
    /// Seed for the coordinate order. Fits are deterministic for a given seed.
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Params { c: 1.0, loss: Loss::SquaredHinge, bias: 1.0, eps: 0.1, max_iter: 1000, seed: 1 }
    }
}

impl Params {
    /// Checks that every parameter is in range.
    pub fn validate(&self) -> Result<()> {
        if !(self.c.is_finite() && self.c > 0.0) {
            return Err(Error::InvalidParam(format!("c must be positive and finite, got {}", self.c)));
        }
        if self.loss == Loss::SquaredHinge {
            let diag = 0.5 / self.c;
            if !(diag.is_finite() && (2.0 * self.c).is_finite() && (1.0 / diag).is_finite()) {
                return Err(Error::InvalidParam(format!("c is out of range for squared hinge, got {}", self.c)));
            }
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(Error::InvalidParam(format!("eps must be positive and finite, got {}", self.eps)));
        }
        if !self.bias.is_finite() {
            return Err(Error::InvalidParam(format!("bias must be finite, got {}", self.bias)));
        }
        if self.bias >= 0.0 && !(self.bias * self.bias).is_finite() {
            return Err(Error::InvalidParam(format!("bias is too large, got {}", self.bias)));
        }
        if self.max_iter == 0 {
            return Err(Error::InvalidParam("max_iter must be at least 1".into()));
        }
        Ok(())
    }
}
