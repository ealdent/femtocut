# femtocut

[![CI](https://github.com/ealdent/femtocut/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ealdent/femtocut/actions/workflows/ci.yml)

A small, fast linear support vector machine in Rust, for dense problems with
up to about a thousand features and a few thousand examples. It works as a
library with no dependencies and as a command-line tool, and it can absorb new
training examples without retraining from scratch. (The name comes from
femtosecond lasers, which make precise cuts in very short pulses. An SVM cuts
a boundary between classes, and this one aims to do it small and fast.)

- **Linear SVM**: L2-regularized, with the squared hinge loss (default) or the
  hinge loss. Multi-class problems use one-vs-rest.
- **Incremental updates**: add examples and call `fit()` again. Training
  resumes from the previous dual solution, so an update typically costs a few
  passes over the data instead of a full retrain. New classes can appear at
  any time.
- **Interoperable**: data files use the common sparse text format
  (`label index:value ...`) that LIBSVM and LIBLINEAR also read. Models are
  saved in a text format that LIBLINEAR also uses, and LIBLINEAR's
  L2-regularized SVM solvers fit the same models, so a model trained by either
  one works in the other.
- **No dependencies, no unsafe in the solver logic**. `unsafe` appears only in
  the aligned buffer, the CPU-feature dispatch and the aarch64 NEON dot
  product for short rows. All three are checked with
  [Miri](https://github.com/rust-lang/miri) (see [Development](#development)).

See the [0.2.0 benchmark results](#benchmarks) for training and incremental-update
times on Intel x86-64 and Apple silicon.

## When to use it

femtocut stores every row dense, so each weight update costs time in
proportion to the number of features. In LIBLINEAR it costs time in
proportion to the row's non-zero values. As rows get wider and sparser,
LIBLINEAR needs fewer operations per weight update. In the 0.2.0 sparse
sweeps, with 2,000 training rows and 1,024 features, femtocut trained faster
at 30% non-zero values and slower at 10% on both machines. Adding one row to
an existing model was still faster than a full LIBLINEAR retrain at both
densities. The [benchmark reports](#benchmarks) include the full sweep.

Memory use depends on the full row width. The trainer keeps rows ×
(features plus the bias column, rounded up to a multiple of 8) × 8 bytes.
The command-line tool also holds a dense copy of the input during training.
For example, 20,000 rows × 50,000 features take about 8 GB per copy.

Use LIBLINEAR for bag-of-words text, one-hot encodings of many categories and
other data with thousands of features and few non-zero values per row, or
when the rows would not fit in memory as dense arrays. femtocut is meant for
dense data of moderate size, especially when examples arrive over time and
the model is refit often.

## Library

Run `cargo add femtocut` in your project. To optimize the solver in debug
builds and tests, set its package profile in `Cargo.toml`.

```toml
[dependencies]
femtocut = "0.2"

[profile.dev.package.femtocut]
opt-level = 3
```

```rust
use femtocut::{LinearSvm, Loss, Model, Params};

// 3 features; defaults: C = 1, squared hinge, intercept, eps = 0.1.
let mut svm = LinearSvm::new(3, Params::default())?;
svm.add(&[0.5, 1.0, -0.2], 1)?;
svm.add(&[-1.0, 0.3, 0.8], -1)?;
// ... or many rows at once (row-major):
svm.extend(&rows, &labels)?;
let stats = svm.fit();                  // FitStats { passes, converged, newton_iters }

let label = svm.predict(&[0.1, 0.2, 0.3]);

// Later: new data arrives. Only the update is paid for.
svm.add(&[0.7, -0.1, 0.4], 1)?;
svm.fit();

// A Model holds only the weights, saved as text.
let model: Model = svm.model();
model.save("my.model")?;
let model = Model::load("my.model")?;
let mut scores = vec![0.0; model.n_weight_vectors()];
model.decision_values(&[0.1, 0.2, 0.3], &mut scores);

// The whole trainer (data + dual solution) can be saved and resumed.
svm.save_state_file("my.state")?;
let mut svm = LinearSvm::load_state_file("my.state")?;
```

Labels are any `i32` values. Classes are numbered in order of first
appearance, except that a binary problem with labels −1 and +1 always treats
+1 as the positive class.

**Scale your features.** Like every linear SVM, results depend on feature
scale. Standardize (or max-abs scale sparse counts) using statistics from the
training data. femtocut does not scale for you.

### Parameters

| field | default | meaning |
|---|---|---|
| `c` | 1.0 | penalty on training errors (larger = less regularization) |
| `loss` | `SquaredHinge` | `SquaredHinge` or `Hinge` |
| `bias` | 1.0 | value of the constant feature used to learn an intercept. The intercept is regularized like the other weights. Negative disables it. |
| `eps` | 0.1 | stopping tolerance on the projected gradient |
| `max_iter` | 1000 | passes per binary subproblem per fit |
| `seed` | 1 | coordinate order; fits are deterministic |

Coming from LIBLINEAR: `eps` means the same as its `-e`, but two defaults
differ. femtocut fits an intercept by default (LIBLINEAR's `-B` defaults to
−1, no intercept), and it allows 1000 passes where LIBLINEAR stops at 300.

`set_c`, `set_loss`, `set_eps` and `set_max_iter` change parameters between
fits. Changing C keeps the current solution as a warm start, which makes a
sweep over C cheap.

## Command line

```bash
cargo install femtocut --locked

femtocut train -c 4 data.svm data.model         # squared hinge (default)
femtocut train --loss hinge --folds 5 data.svm  # 5-fold stratified CV
femtocut predict test.svm data.model out.txt    # accuracy on stderr

# Incremental: keep the training state next to the model.
femtocut train --state data.state data.svm data.model
femtocut update data.state new_rows.svm data.model    # adds rows, refits, rewrites the state
```

Training options are named after the `Params` fields:
`--loss {squared-hinge,hinge}`, `-c`, `--bias`, `--eps`, `--max-iter` and
`--seed`, plus `--folds`, `--state` and `-q`. Run `femtocut --help` for the
full list. Data files are sparse text, one example per line
(`label index:value ...`, 1-based indices).

## How it works

- **Solver**: dual coordinate descent (Hsieh et al., ICML 2008) with
  shrinking and a projected-gradient stopping rule. The primal weights are
  kept in sync with the dual variables, so one step costs one dot product and
  at most one axpy over one row. Each weight update is applied in the same
  sweep over the weights as the next row's dot product.
- **Large C**: for the squared hinge loss, coordinate descent can need
  thousands of passes. If it has not converged, femtocut switches to a primal
  Newton method:
  - after 30 passes on data with ≤128 features and at least 2.5 rows per
    feature; there the dual converges slowly and a Newton step is cheap
  - otherwise after 300 passes, as a last resort

  The Newton direction comes from a Cholesky solve of the explicit Hessian
  (≤256 features; the factor is reused while the set of rows inside the
  margin does not change) or from preconditioned conjugate gradient (more
  features).
  The step length comes from an exact piecewise-quadratic line search. The
  dual variables are then recovered from the KKT conditions, so later
  incremental updates still warm-start. The hinge loss has no such
  fallback.
- **Data layout**: rows are copied into one 64-byte-aligned, zero-padded buffer
  with the bias as an extra column. The dot and axpy kernels then run on fixed
  8-wide chunks with no tail handling. Short rows (8 or 16 values, longer on
  aarch64) use fixed-size kernels that keep the weights in registers for a
  whole pass.
- **Sparse rows**: when padded rows are at least 128 values wide and at most
  one value in eight is non-zero, the solver also indexes the non-zero values
  and computes dot products from the index. Weight updates still use the
  dense rows, and results are bit-for-bit the same as the dense path.
- **SIMD**: the solver is compiled twice, once for the baseline target and once
  with AVX2+FMA, and the right version is chosen at runtime on x86-64. aarch64
  always uses FMA. No `target-cpu=native` is needed.
- **Incremental fits**: new rows start with dual variable 0, which keeps the
  previous solution feasible. A fit first sweeps the new rows, then runs normal
  passes over everything until the stopping rule holds on every row.

Dense storage is a deliberate choice for the target sizes. Each weight update
touches the whole dense row, where a sparse solver such as LIBLINEAR touches
only the non-zero values. See [When to use it](#when-to-use-it) for the memory cost.

## Benchmarks

See [`bench/README.md`](bench/README.md) for the methodology and how to
reproduce. In short:

- nested cross-validation (5 × stratified 5-fold outer CV, 3-fold inner search
  over C) on 15 real UCI datasets and 10 synthetic ones
- folds grouped by subject or molecule where rows are repeated measurements
- per-fold scaling, so no test data leaks into training
- paired comparisons with the corrected repeated-CV t-test
- every training call timed against LIBLINEAR 2.50 (and LIBSVM 3.37 with a
  linear kernel) through the official Python bindings, on identical data

### femtocut 0.2.0

Speedups are geometric means over the 25 datasets. Training times cover every
fit in nested cross-validation. An update adds one row to an existing model.

| Comparison | Intel i5-8400T, squared hinge | Intel i5-8400T, hinge | Apple M5 Pro, squared hinge | Apple M5 Pro, hinge |
|---|---:|---:|---:|---:|
| Training vs LIBLINEAR | 4.6× | 3.1× | 4.9× | 3.5× |
| Training vs LIBSVM (linear kernel) | – | 10.0× | – | 10.2× |
| One-row update vs full femtocut retrain | 4.7× | 6.9× | 4.5× | 7.0× |
| One-row update vs full LIBLINEAR retrain | 25.7× | 23.1× | 24.6× | 23.2× |

femtocut trained faster than LIBLINEAR on 24 of 25 datasets for both losses.
LIBLINEAR was faster on `cnae9`, where only about 1% of the features are non-zero.

The corrected repeated-CV test found no significant accuracy difference
between femtocut and LIBLINEAR on any dataset for either loss (p < 0.05).

Each solver used one thread. The full reports include the per-dataset timings,
confidence intervals, and solution-quality measurements.

- Intel i5-8400T (Linux, pinned to core 3) · [full report](bench/results/v0.2.0/i5-8400T/REPORT.md), [sparse sweep](bench/results/v0.2.0/i5-8400T/sparse.md)
- Apple M5 Pro (macOS, unpinned) · [full report](bench/results/v0.2.0/M5-Pro/REPORT.md), [sparse sweep](bench/results/v0.2.0/M5-Pro/sparse.md)

## Development

```bash
cargo test                       # unit, integration and CLI tests
cargo clippy --all-targets
cargo run --release --example timing -- bench/data/sonar.svm 1   # quick fit timing
```

`examples/bench_worker.rs` is the process the benchmark harness drives.
`examples/timing.rs` times a single dataset.

The `unsafe` code is checked with [Miri](https://github.com/rust-lang/miri),
which runs the unit and integration tests in an interpreter that detects
undefined behavior. The three runs below cover x86-64 without AVX2 and FMA,
x86-64 with them (the dispatched code path) and aarch64 (the NEON dot
product). The five slowest tests are left out; without them each run takes
five to six hours on the i5-8400T. The CLI tests are not run, because Miri
does not start processes.

```bash
rustup toolchain install nightly --component miri,rust-src

miri_tests() {
    MIRIFLAGS=-Zmiri-disable-isolation cargo +nightly miri test "$@" \
        --lib --test solver -- \
        --skip indexed_and_dense --skip cached_fits --skip newton_fallback \
        --skip reaches_optimum --skip incremental_fit
}
miri_tests
RUSTFLAGS="-C target-feature=+avx2,+fma" miri_tests
miri_tests --target aarch64-unknown-linux-gnu
```

## Limitations and possible next steps

- Linear kernel only.
- Rows are stored dense, so sparse data trains slower than with LIBLINEAR and
  takes as much memory as dense data (see [When to use it](#when-to-use-it)).
- Hinge loss at large C converges slowly, as in LIBLINEAR (both stop at their
  pass limit).
- Squared hinge at large C on tall data with more than 256 features uses the
  conjugate-gradient Newton path, which can need dozens of iterations and be
  slower than LIBLINEAR. The benchmark suite does not cover this case.
- Single-threaded. One-vs-rest subproblems could train in parallel.
- No feature scaling, no probability outputs, no class weights.

## Data and licenses

femtocut is licensed under either of [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at your option. Parts of the solver, the
training driver and the model format follow LIBLINEAR's source code; its
BSD-3-Clause notice is in [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES).

The benchmark datasets come from the UCI Machine Learning Repository under
CC BY 4.0. Sources and checksums are in `bench/datasets.json`, and the
downloaded data is not committed. LIBLINEAR and LIBSVM (both BSD-3-Clause)
are installed from PyPI by the benchmark setup and are not included here.
