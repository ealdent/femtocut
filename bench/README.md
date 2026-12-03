# Benchmarks

This directory compares femtocut with LIBLINEAR (which solves the same
problem) and LIBSVM (linear kernel, for context) on real and synthetic
datasets, using evaluation methods suitable for publication. One Python
harness drives every implementation, so folds, scaling, hyperparameter search
and metrics are identical. Only the training call differs.

## Running

```bash
python3 -m venv bench/.venv
bench/.venv/bin/pip install -r bench/requirements.txt
bench/run_all.sh bench/results/v0.2.0/i5-8400T --cpu 3     # pin to one core; takes about two hours
```

`run_all.sh` builds `target/release/examples/bench_worker`, prepares the data,
runs every protocol and writes `REPORT.md` and `summary.json` in the output directory.
The steps can also be run on their own:

```bash
bench/.venv/bin/python -I bench/prepare_data.py                 # data + splits
bench/.venv/bin/python -I bench/run_benchmarks.py --out DIR \
    [--protocols cv,fidelity,incremental,scaling] [--datasets iris sonar ...] \
    [--repeats N] [--cpu CORE]
bench/.venv/bin/python -I bench/report.py DIR
```

Runs are resumable: each (protocol, dataset) pair writes a completion marker
to `DIR/raw/<protocol>.jsonl.gz`, and finished pairs are skipped on restart.

External tools: `bsdtar` (libarchive) and `gzip` unpack two of the UCI
archives.

### Platforms that regenerate the synthetic data differently

On some platforms (macOS, for example) numpy regenerates the synthetic
datasets with other bytes, so `prepare_data.py` stops with a hash mismatch.
There, write a manifest with the regenerated hashes into the results
directory and point the harness at it. macOS cannot pin a process to one
core, so `--cpu` is left out:

```bash
DIR=bench/results/v0.2.0/M5-Pro
cargo build --release --example bench_worker
bench/.venv/bin/python -I bench/prepare_data.py --manifest-out "$DIR/datasets.json"
export FEMTOCUT_DATASET_MANIFEST="$DIR/datasets.json"
bench/.venv/bin/python -I bench/run_benchmarks.py --out "$DIR"
bench/.venv/bin/python -I bench/report.py "$DIR"
```

`--manifest-out` refuses to write the manifest if any real dataset differs;
only synthetic data may change. The committed `datasets.json` is not touched.

### Comparing two femtocut builds

Build `bench_worker` at each revision and copy the executables to fixed
paths. `compare_revisions.py` trains both on the same data with the worker's
timed regions, one at a time and in alternating order:

```bash
bench/.venv/bin/python -I bench/compare_revisions.py \
    --baseline /tmp/femtocut-a --candidate /tmp/femtocut-b \
    --out /tmp/femtocut-comparison
```

A comparison covers all four protocols, datasets, folds and CV repeats.
`--quick` uses only the first outer fold and repeat (but all inner folds and
C values, and the full scaling grid). Write the output outside
`bench/results/`, which holds measurements for each release.

`pairs.jsonl.gz` records paired times, model checksums, solver statistics and
whether both builds produced bit-identical results. CV refits also record
held-out accuracy; incremental records include every step. `env.json` records
binary, input, split and source hashes. `summary.json` gives the time ratio
(candidate / baseline) and the slowest case for every dataset, loss and
protocol cell and every scaling-grid cell, whether all results were
identical, and whether every expected case ran.

### Sparse data

```bash
bench/.venv/bin/python -I bench/sparse_sweep.py --cpu 3
```

`sparse_sweep.py` times femtocut and LIBLINEAR on synthetic count-like data
over a grid of row widths (256 to 16,384 features) and non-zero shares (100%
down to 0.3%). It uses 2,000 training rows, both losses and C ∈ {1, 16}, and
the same adapters and timed regions as `run_benchmarks.py`. It also compares
a warm-started femtocut update of one row with a full LIBLINEAR retrain. The
script prints Markdown tables and writes nothing to `bench/results/`; the
printed tables can be saved alongside a release report.

## Datasets

`prepare_data.py` builds 25 datasets in `bench/data/` (gitignored). Their
metadata, licenses and SHA-256 checksums are in `datasets.json`, which is
committed. If a rebuild produces different bytes, for example with a
different numpy or scikit-learn version, `prepare_data.py` exits with an error
and `run_benchmarks.py` refuses to use the changed files. On a platform whose
numpy or BLAS regenerates the synthetic datasets with different bytes,
`FEMTOCUT_DATASET_MANIFEST` can point the harness at a copy of `datasets.json`
with the regenerated hashes, written by `prepare_data.py --manifest-out` (see
above). The hashes are still checked, and the real datasets must match.

- **15 real datasets** from the UCI Machine Learning Repository, all CC BY
  4.0. They range from 150×4 (iris) to 1797×64 (digits) and 1080×856
  (cnae9), with 2 to 15 classes. Four of them (iris, wine, breast_cancer,
  digits) are the copies bundled with scikit-learn. The other eleven are
  downloaded once and checked against pinned archive hashes.
- **10 synthetic datasets** from scikit-learn's `make_classification`: binary
  problems on the grid n ∈ {50, 200, 1000} × d ∈ {10, 100, 1000}, plus one
  5-class problem (500×50). About 3% of labels are flipped, so none is
  perfectly separable.

Three real datasets contain repeated measurements of one unit:

- parkinsons: about 6 recordings per person
- pd_speech: 3 recordings per subject
- musk1: several conformations per molecule

For these, all folds are split by group (`StratifiedGroupKFold`) so the same
subject never appears in both training and test data. Without grouping, test
accuracy would be optimistic.

## Splits

`splits/<dataset>.json` (committed) fixes every fold assignment:

- outer: 5 repeats of stratified 5-fold CV
- inner: stratified 3-fold CV inside every outer training set
- incremental: an insertion order for the outer training rows of the first
  repeat

Every implementation reads the same files.

## Protocols

### cv: nested cross-validation

For each outer fold, each implementation picks C from
{2^-6, 2^-4, …, 2^6} by inner 3-fold CV accuracy (ties go to the smaller C).
It then refits on the full outer training set and predicts the outer test
fold.

Scaling is fit on the training part of every split, inner and outer, and
applied to the held-out part, so nothing leaks from test data:

- `standard` (z-score) for dense data
- `maxabs` for the sparse cnae9, which keeps it sparse

The protocol reports:

- accuracy, balanced accuracy and macro-F1 per outer fold
- a majority-class baseline
- a paired comparison with the **corrected repeated k-fold t-test** (Nadeau &
  Bengio 2003; Bouckaert & Frank 2004). The plain paired t-test over
  overlapping training sets is anti-conservative.
- the share of test rows on which two implementations predict the same label

Every training call in the protocol is timed: each inner fold × C value, plus
the final refit. These calls form paired speed observations: same rows, same
C, same tolerance. Speedups are summarized by the geometric mean of the time
ratios, with a 95% bootstrap CI that resamples whole outer folds, because fits
within a fold share data.

LIBSVM runs only on the first repeat (`--libsvm-repeats`), because it is much
slower at large C.

### fidelity: solution quality, certified

Both solvers stop on the same rule (projected gradient within `eps`), but
that rule says little about how close the objective is to optimal. To measure
that, the protocol runs a tight reference solve (eps = 1e-5) on each outer
training fold of the first repeat, for C ∈ {1/16, 1, 16} and both losses.
The reference's dual objective D is a lower bound on the optimum P*, so

    (P(w) − D) / D  ≥  (P(w) − P*) / P*

is a certified upper bound on any solver's relative suboptimality. P(w) is
computed in numpy from the returned weights, so the bound does not depend on
trusting either implementation. The report also gives the reference's own
gap.

### incremental: adding examples one at a time

Each outer training fold of the first repeat is put in a fixed shuffled
order. The model is trained on the first rows; the remaining rows (at most
200) are then added one at a time, refitting after each:

- **femtocut warm**: `add` + `fit`, which warm-starts from the previous
  solution
- **femtocut scratch**: a new model trained on the whole prefix each time
- **liblinear scratch**: LIBLINEAR retrained on the whole prefix (it has no
  update API)

The final warm-started model is compared with femtocut trained from scratch
on the same rows: relative primal objective difference and test prediction
agreement.

### scaling: synthetic grid

Single fits on binary `make_classification` data:

- n ∈ {50, 100, 200, 500, 1000, 2000, 5000} × d ∈ {10, 30, 100, 300, 1000}
- C = 1, both losses

## Timing rules

- **femtocut** runs in a separate process (`examples/bench_worker.rs`) and
  times itself with `Instant`. The timed region includes copying the rows into
  the trainer, not just the solver.
- **LIBLINEAR and LIBSVM** are timed around the C `train()` call made through
  ctypes. Their Python-side conversion to sparse `feature_node` arrays is
  *excluded*. This choice favors LIBLINEAR and LIBSVM.
- **Progress output.** LIBLINEAR and LIBSVM report progress through a print
  callback. The `-q` option of the Python bindings installs a *Python*
  function, which would add callback overhead to every timed call. The
  harness instead points the callback at libc's `strlen`, a C function that
  does nothing harmful with the string. One untimed warm-up run per fit
  captures LIBLINEAR's log to record iteration counts and whether it fell
  back to its primal solver.
- **Repetitions.** Each fit gets one untimed warm-up run, then timed runs
  until at least 20 ms have accumulated (at most 25 runs). The median is
  reported.
- **Threads and pinning.** BLAS is limited to one thread. `--cpu N` pins the
  harness and the worker to one core. All solvers are single-threaded.

## What is and isn't the same problem

| | femtocut | LIBLINEAR | LIBSVM (`-t 0`) |
|---|---|---|---|
| loss | squared hinge or hinge | same (`-s 1` or `-s 3`) | hinge |
| intercept | bias feature B = 1, regularized | same (`-B 1`) | separate, unregularized |
| multi-class | one-vs-rest | one-vs-rest | one-vs-one |
| stopping | projected gradient ≤ eps (0.1) | same | KKT tolerance 0.001 |
| pass limit | 1000 per subproblem | 300 | none |
| fallback | squared hinge: primal Newton after 30 passes (≤128 features and rows ≥ 2.5 × columns), otherwise after 300 passes | squared hinge: primal Newton after 300 passes | n/a |

femtocut and LIBLINEAR solve the same optimization problem, which the
fidelity protocol checks. LIBSVM solves a slightly different one, so it is
compared on accuracy and time only.

femtocut's coordinate order comes from its `seed`, so its results are
identical across runs. LIBLINEAR draws its order from the C library's
`rand()`, which is shared by every fit in the harness process, so its
results depend on what ran before and can differ slightly between runs.

## Files

- `prepare_data.py`: download, convert, generate, split
- `run_benchmarks.py`: the four protocols
- `report.py`: aggregation, statistics and the Markdown report
- `compare_revisions.py`: paired timing and exact-result comparison of two
  femtocut builds
- `sparse_sweep.py`: femtocut vs LIBLINEAR timings over row width and
  non-zero share
- `test_*.py`: harness tests (`bench/.venv/bin/python -m unittest discover -s bench`)
- `svmbench/`: dataset loading and scaling, implementation adapters, metrics,
  statistics
- `datasets.json`, `splits/`: committed inputs
- `results/<run>/`: `env.json` (machine, versions, source hash), `raw/`
  (every record, gzipped JSONL), `REPORT.md`, `summary.json`

Release reports identify femtocut by the package version in `Cargo.toml`.
The source hash is a SHA-256 over `src/`, `Cargo.toml`, the worker and the
harness (`source_hash()` in `run_benchmarks.py`), so a result can be matched
to the exact code that produced it.
