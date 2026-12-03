//! Optimality and incremental-update tests for the solver, and the model and
//! state formats.

use femtocut::{Dataset, Error, FitStats, LinearSvm, Loss, Model, Objective, Params};

/// Small deterministic generator so tests need no dependencies.
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-300), self.next());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// Gaussian blobs, one per class, overlapping enough that some points are
/// margin violators.
fn blobs(n: usize, d: usize, classes: &[i32], seed: u64) -> (Vec<f64>, Vec<i32>) {
    let mut g = Gen(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let centers: Vec<Vec<f64>> = classes.iter().map(|_| (0..d).map(|_| g.normal()).collect()).collect();
    let mut x = Vec::with_capacity(n * d);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let c = (g.next() * classes.len() as f64) as usize % classes.len();
        let c = if i < classes.len() { i } else { c };
        for &center in &centers[c] {
            x.push(center + 1.5 * g.normal());
        }
        y.push(classes[c]);
    }
    (x, y)
}

fn params(loss: Loss, c: f64) -> Params {
    Params { c, loss, eps: 1e-6, max_iter: 100_000, ..Params::default() }
}

fn assert_near_optimal(svm: &LinearSvm) {
    for o in svm.objectives() {
        let Objective { primal, dual } = o;
        assert!(primal >= dual - 1e-9 * primal.abs().max(1.0), "{o:?}");
        let gap = (primal - dual) / primal.abs().max(1.0);
        assert!(gap < 1e-4, "relative duality gap {gap} too large: {o:?}");
    }
}

#[test]
fn separable_toy_problem_has_max_margin_solution() {
    // Points at -1 and +1 on a line, intercept feature 1: the hard-margin
    // solution of min |w|^2 + b^2 is w = 1, b = 0.
    let mut svm = LinearSvm::new(1, params(Loss::Hinge, 1e3)).unwrap();
    svm.extend(&[1.0, -1.0, 2.0, -3.0], &[1, -1, 1, -1]).unwrap();
    assert!(svm.fit().converged);
    let m = svm.model();
    assert_eq!(m.labels(), &[1, -1]);
    assert!((m.weights(0)[0] - 1.0).abs() < 1e-5, "{:?}", m.weights(0));
    assert!(m.intercept(0).abs() < 1e-5);
}

#[test]
fn reaches_optimum_for_both_losses_and_shapes() {
    for &loss in &[Loss::Hinge, Loss::SquaredHinge] {
        for &(n, d) in &[(40, 3), (60, 100), (300, 20)] {
            for classes in [&[1, -1][..], &[0, 1, 2, 3][..]] {
                let (x, y) = blobs(n, d, classes, (n * d) as u64);
                let svm = LinearSvm::train(d, &x, &y, params(loss, 0.5)).unwrap();
                assert_near_optimal(&svm);
            }
        }
    }
}

#[test]
fn incremental_fit_matches_fit_from_scratch() {
    for &loss in &[Loss::Hinge, Loss::SquaredHinge] {
        for classes in [&[3, 7][..], &[0, 1, 2][..]] {
            let (n, d) = (240, 12);
            let (x, y) = blobs(n, d, classes, 11);
            let full = LinearSvm::train(d, &x, &y, params(loss, 1.0)).unwrap();

            let mut inc = LinearSvm::new(d, params(loss, 1.0)).unwrap();
            let first = 100;
            inc.extend(&x[..first * d], &y[..first]).unwrap();
            inc.fit();
            // Then one example at a time for a while, then a batch.
            for i in first..160 {
                inc.add(&x[i * d..(i + 1) * d], y[i]).unwrap();
                assert!(inc.fit().converged);
            }
            inc.extend(&x[160 * d..], &y[160..]).unwrap();
            inc.fit();

            assert_near_optimal(&inc);
            for (a, b) in inc.objectives().iter().zip(full.objectives()) {
                let rel = (a.primal - b.primal).abs() / b.primal.abs();
                assert!(rel < 1e-5, "{loss:?} {classes:?}: incremental {a:?} vs scratch {b:?}");
            }
            let (mi, mf) = (inc.model(), full.model());
            let agree =
                (0..n).filter(|&i| mi.predict(&x[i * d..(i + 1) * d]) == mf.predict(&x[i * d..(i + 1) * d])).count();
            assert!(agree >= n - 1, "predictions agree on {agree}/{n}");
        }
    }
}

#[test]
fn new_classes_can_arrive_after_training() {
    let d = 5;
    let (x, y) = blobs(200, d, &[-1, 1, 5, 9], 3);
    // Order the data so the classes appear one at a time.
    let mut order: Vec<usize> = (0..200).collect();
    order.sort_by_key(|&i| [-1, 1, 5, 9].iter().position(|&c| c == y[i]).unwrap());
    let mut inc = LinearSvm::new(d, params(Loss::SquaredHinge, 1.0)).unwrap();
    let mut seen = 0;
    for &i in &order {
        inc.add(&x[i * d..(i + 1) * d], y[i]).unwrap();
        seen += 1;
        if seen % 25 == 0 {
            inc.fit();
            assert_near_optimal(&inc);
        }
    }
    inc.fit();
    let xs: Vec<f64> = order.iter().flat_map(|&i| x[i * d..(i + 1) * d].iter().copied()).collect();
    let ys: Vec<i32> = order.iter().map(|&i| y[i]).collect();
    let fresh = LinearSvm::train(d, &xs, &ys, params(Loss::SquaredHinge, 1.0)).unwrap();
    assert_eq!(inc.labels(), fresh.labels());
    for (a, b) in inc.objectives().iter().zip(fresh.objectives()) {
        assert!((a.primal - b.primal).abs() / b.primal < 1e-5, "{a:?} vs {b:?}");
    }
}

#[test]
fn bulk_append_matches_individual_additions_through_class_transitions() {
    for d in [0, 1, 7, 8, 15, 30, 129] {
        for loss in [Loss::Hinge, Loss::SquaredHinge] {
            let y = [-1, 1, -1, 1, -1, 1, 7, 7, -1, 1, 7, 7, 9, -1, 7, 1, 9, 9];
            let x: Vec<_> = (0..y.len() * d).map(|i| (i as f64 * 0.37).sin()).collect();
            let p = Params { loss, c: 0.125, ..Params::default() };
            let mut bulk = LinearSvm::with_capacity(d, p, y.len()).unwrap();
            let mut single = LinearSvm::with_capacity(d, p, y.len()).unwrap();
            let mut begin = 0;
            for end in [1, 2, 6, 7, 12, 13, y.len()] {
                bulk.extend(&x[begin * d..end * d], &y[begin..end]).unwrap();
                for i in begin..end {
                    single.add(&x[i * d..(i + 1) * d], y[i]).unwrap();
                }
                for fit in [false, true] {
                    if fit {
                        assert_eq!(bulk.fit(), single.fit());
                    }
                    let (mut a, mut b) = (Vec::new(), Vec::new());
                    bulk.save_state(&mut a).unwrap();
                    single.save_state(&mut b).unwrap();
                    assert_eq!(a, b, "d={d} loss={loss:?} end={end} fit={fit}");
                }
                begin = end;
            }
        }
    }
}

#[test]
fn changing_c_warm_starts_to_the_new_optimum() {
    let d = 8;
    let (x, y) = blobs(150, d, &[0, 1], 5);
    for &loss in &[Loss::Hinge, Loss::SquaredHinge] {
        let mut svm = LinearSvm::train(d, &x, &y, params(loss, 4.0)).unwrap();
        svm.set_c(0.25).unwrap();
        assert_eq!(svm.params().c, 0.25);
        svm.fit();
        let fresh = LinearSvm::train(d, &x, &y, params(loss, 0.25)).unwrap();
        let (a, b) = (svm.objectives()[0], fresh.objectives()[0]);
        assert!((a.primal - b.primal).abs() / b.primal < 1e-5, "{a:?} vs {b:?}");
    }
}

#[test]
fn binary_minus_one_first_still_puts_plus_one_first() {
    let mut svm = LinearSvm::new(1, Params::default()).unwrap();
    assert!(!svm.has_unfitted_rows());
    svm.extend(&[-2.0, 2.0, -1.0, 1.0], &[-1, 1, -1, 1]).unwrap();
    assert!(svm.has_unfitted_rows());
    svm.fit();
    assert!(!svm.has_unfitted_rows());
    assert_eq!(svm.labels(), &[-1, 1]);
    assert_eq!(svm.subproblem_labels(), vec![1]);
    assert_eq!(svm.n_weight_vectors(), 1);
    let m = svm.model();
    assert_eq!(m.labels(), &[1, -1]);
    assert!(m.weights(0)[0] > 0.0);
    assert_eq!(svm.predict(&[3.0]), 1);
    assert_eq!(m.predict(&[-3.0]), -1);
    assert_eq!(svm.predict_rows(&[3.0, -3.0]), vec![1, -1]);
    let (mut s_svm, mut s_model) = ([0.0], [0.0]);
    svm.decision_values(&[1.5], &mut s_svm);
    m.decision_values(&[1.5], &mut s_model);
    assert_eq!(s_svm, s_model);
}

#[test]
fn single_class_predicts_that_class() {
    let mut svm = LinearSvm::new(2, Params::default()).unwrap();
    svm.add(&[1.0, 2.0], 4).unwrap();
    assert!(!svm.has_unfitted_rows());
    let stats = svm.fit();
    assert_eq!(stats, FitStats { passes: 0, converged: true, newton_iters: 0 });
    assert_eq!(svm.n_weight_vectors(), 1);
    assert!(svm.subproblem_labels().is_empty());
    let mut dv = [1.0];
    svm.decision_values(&[0.0, 0.0], &mut dv);
    assert_eq!(dv, [0.0]);
    assert_eq!(svm.predict(&[0.0, 0.0]), 4);
    assert_eq!(svm.model().predict(&[5.0, 5.0]), 4);
}

#[test]
fn no_intercept_option() {
    let p = Params { bias: -1.0, ..params(Loss::Hinge, 1e3) };
    let mut svm = LinearSvm::new(2, p).unwrap();
    svm.extend(&[1.0, 1.0, -1.0, -1.0], &[1, -1]).unwrap();
    svm.fit();
    let m = svm.model();
    assert_eq!(m.intercept(0), 0.0);
    assert!((m.weights(0)[0] - 0.5).abs() < 1e-5 && (m.weights(0)[1] - 0.5).abs() < 1e-5);
}

#[test]
fn rejects_bad_input() {
    let mut svm = LinearSvm::new(2, Params::default()).unwrap();
    assert_eq!(svm.add(&[1.0], 1).unwrap_err().to_string(), "feature vector has 1 values, expected 2");
    assert!(svm.add(&[1.0, f64::NAN], 1).is_err());
    assert!(svm.extend(&[1.0, 2.0, 3.0], &[1, 2]).is_err());
    assert!(svm.is_empty());
    assert!(svm.set_c(f64::INFINITY).is_err());
    for bad in [
        Params { c: 0.0, ..Params::default() },
        Params { c: 1e-309, ..Params::default() },
        Params { c: f64::MAX, ..Params::default() },
        Params { eps: -1.0, ..Params::default() },
        Params { bias: f64::NAN, ..Params::default() },
        Params { bias: 1e200, ..Params::default() },
        Params { max_iter: 0, ..Params::default() },
    ] {
        assert!(matches!(LinearSvm::new(2, bad), Err(Error::InvalidParam(_))), "{bad:?}");
    }
    // Combined |x|^2 + bias^2 overflow is rejected even when each is finite.
    let mut large_bias = LinearSvm::new(1, Params { bias: 1e154, ..Params::default() }).unwrap();
    assert!(matches!(large_bias.add(&[1e154], 1), Err(Error::NonFinite)));
    // Shapes that cannot be stored: a row wider than any allocation, and more
    // rows than fit in memory (including through extend/add/try_reserve).
    for (n_features, n_examples) in [(usize::MAX, 0), (1, usize::MAX), (1, usize::MAX / 8)] {
        let err = LinearSvm::with_capacity(n_features, Params::default(), n_examples).unwrap_err();
        assert!(matches!(err, Error::TooLarge { .. }), "{err}");
    }
    let mut wide = LinearSvm::new(1 << 60, Params::default()).unwrap();
    assert!(matches!(wide.try_reserve(1), Err(Error::TooLarge { .. })));
    let mut overflow = LinearSvm::new(1 << 61, Params::default()).unwrap();
    assert!(matches!(overflow.extend(&[], &[1; 8]), Err(Error::TooLarge { rows: 8, .. })));
    let err = Error::TooLarge { rows: 20_000, features: 50_000 };
    assert_eq!(err.to_string(), "cannot allocate dense storage for 20000 x 50000 values (7.5 GiB)");
}

#[test]
fn hinge_accepts_extreme_c_and_checks_it_before_switching_losses() {
    let p = Params { c: f64::MAX, loss: Loss::Hinge, bias: -1e200, ..Params::default() };
    let svm = LinearSvm::train(1, &[-1.0, 1.0], &[-1, 1], p).unwrap();
    assert_eq!(svm.predict_rows(&[-1.0, 1.0]), [-1, 1]);
    let mut saved = Vec::new();
    svm.save_state(&mut saved).unwrap();
    let mut svm = LinearSvm::load_state(saved.as_slice()).unwrap();
    assert!(matches!(svm.try_set_loss(Loss::SquaredHinge), Err(Error::InvalidParam(_))));
    let mut after = Vec::new();
    svm.save_state(&mut after).unwrap();
    assert_eq!(after, saved);
    svm.set_c(1.0).unwrap();
    svm.try_set_loss(Loss::SquaredHinge).unwrap();
    assert!(svm.fit().converged);
    assert_eq!(svm.predict_rows(&[-1.0, 1.0]), [-1, 1]);
}

#[test]
fn predicting_without_classes_or_out_of_bounds_panics() {
    let svm = LinearSvm::new(1, Params::default()).unwrap();
    let model = svm.model();
    assert!(matches!(model.write_to(Vec::new()), Err(Error::InvalidParam(_))));
    assert!(std::panic::catch_unwind(|| svm.predict(&[1.0])).is_err());
    assert!(std::panic::catch_unwind(|| model.predict(&[1.0])).is_err());
    assert!(std::panic::catch_unwind(|| model.weights(1)).is_err());
    assert!(std::panic::catch_unwind(|| model.intercept(1)).is_err());
    let zero_feat = LinearSvm::new(0, Params::default()).unwrap();
    assert!(std::panic::catch_unwind(|| zero_feat.predict_rows(&[1.0])).is_err());
    assert!(std::panic::catch_unwind(|| zero_feat.model().predict_rows(&[1.0])).is_err());
}

#[test]
fn state_round_trip_resumes_training() {
    let d = 6;
    let (x, y) = blobs(120, d, &[1, 2, 3], 9);
    let mut a = LinearSvm::new(d, params(Loss::Hinge, 2.0)).unwrap();
    a.extend(&x[..80 * d], &y[..80]).unwrap();
    a.fit();
    let path = std::env::temp_dir().join(format!("femtocut-state-{}.state", std::process::id()));
    a.save_state_file(&path).unwrap();
    let mut b = LinearSvm::load_state_file(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(a.labels(), b.labels());
    assert_eq!(a.subproblem_labels(), vec![1, 2, 3]);
    assert_eq!(a.dual_coefficients(), b.dual_coefficients());
    let (mut da, mut db) = ([0.0; 3], [0.0; 3]);
    for i in 0..120 {
        let row = &x[i * d..(i + 1) * d];
        assert_eq!(a.predict(row), b.predict(row));
        a.decision_values(row, &mut da);
        a.model().decision_values(row, &mut db);
        assert_eq!(da, db);
    }
    // Both continue identically: same data, same alphas, same RNG state.
    a.extend(&x[80 * d..], &y[80..]).unwrap();
    b.extend(&x[80 * d..], &y[80..]).unwrap();
    a.fit();
    b.fit();
    for (oa, ob) in a.objectives().iter().zip(b.objectives()) {
        assert!((oa.primal - ob.primal).abs() <= 1e-9 * ob.primal.abs());
    }
}

#[cfg(unix)]
#[test]
fn model_and_dataset_save_through_links_and_respect_target_permissions() {
    use std::fs;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::path::Path;

    let dir = std::env::temp_dir().join(format!("femtocut-output-links-{}", std::process::id()));
    let versions = dir.join("versions");
    fs::create_dir_all(&versions).unwrap();
    let alias = dir.join("current");
    let link = versions.join("latest");
    let target = versions.join("v1");
    symlink("versions/latest", &alias).unwrap();
    symlink("v1", &link).unwrap();

    let check = |save: &dyn Fn(&Path) -> femtocut::Result<()>, expected: &[u8]| {
        // Create a missing target and then update an existing one.
        save(&alias).unwrap();
        assert_eq!(fs::read(&target).unwrap(), expected);
        fs::write(&target, b"previous contents").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o444)).unwrap();
        // Privileged processes can legitimately open a mode-0444 file for writing.
        if fs::OpenOptions::new().write(true).open(&target).is_err() {
            assert!(matches!(save(&alias), Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::PermissionDenied));
            assert_eq!(fs::read(&target).unwrap(), b"previous contents");
        }
        fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
        save(&alias).unwrap();
        assert_eq!(fs::read(&target).unwrap(), expected);
        assert_eq!(fs::read_link(&alias).unwrap(), Path::new("versions/latest"));
        assert_eq!(fs::read_link(&link).unwrap(), Path::new("v1"));
        fs::remove_file(&target).unwrap();
    };

    let data = Dataset::read_from(&b"1 1:1\n-1 1:-1\n"[..], None).unwrap();
    let model = LinearSvm::train(data.n_features, &data.x, &data.y, Params::default()).unwrap().model();
    let mut bytes = Vec::new();
    model.write_to(&mut bytes).unwrap();
    check(&|path| model.save(path), &bytes);
    bytes.clear();
    data.write_to(&mut bytes).unwrap();
    check(&|path| data.save(path), &bytes);
    fs::remove_file(alias).unwrap();
    fs::remove_file(link).unwrap();
    fs::remove_dir(versions).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
fn corrupt_state_is_rejected() {
    // Three classes, the last of them on the final row only.
    let (d, n, k) = (2, 6, 3);
    let x = [1.0, 0.5, -1.0, 0.25, 0.75, 1.0, -0.5, -1.0, 1.25, 0.0, 0.0, 2.0];
    let mut svm = LinearSvm::new(d, params(Loss::Hinge, 2.0)).unwrap();
    svm.extend(&x, &[5, 7, 5, 7, 5, 9]).unwrap();
    svm.fit();
    let mut state = Vec::new();
    svm.save_state(&mut state).unwrap();
    // Sections after the fixed-size header: labels, class indices, rows, then
    // a count and one (positive class, rows seen, dual variables) per subproblem.
    let labels = 105;
    let class = labels + 4 * k;
    let rows = class + 4 * n;
    let problems = rows + 8 * n * d;
    let alpha = problems + 8 + 12;
    assert_eq!(state.len(), problems + 8 + k * (12 + 8 * n));

    let huge = (1u64 << 40).to_le_bytes();
    let patches: [(&str, usize, &[u8]); 19] = [
        ("not a femtocut state file", 0, b"X"),
        ("unsupported version 2", 8, &2u32.to_le_bytes()),
        ("cannot allocate dense storage", 12, &u64::MAX.to_le_bytes()),
        ("file is truncated", 12, &huge),
        ("class index", 20, &huge),
        ("c must be positive", 28, &(-1.0f64).to_le_bytes()),
        ("unknown loss code 7", 36, &[7]),
        ("file is truncated", 97, &huge),
        ("duplicate label 5", labels + 4, &5i32.to_le_bytes()),
        ("class index 1 is out of order", class, &1u32.to_le_bytes()),
        ("3 labels for 2 classes", class + 4 * (n - 1), &0u32.to_le_bytes()),
        ("feature values must be finite", rows, &f64::NAN.to_le_bytes()),
        ("subproblem count does not match", problems, &2u64.to_le_bytes()),
        ("subproblem order does not match", problems + 8, &1u32.to_le_bytes()),
        ("seen more rows than exist", problems + 12, &7u64.to_le_bytes()),
        ("dual variable -1 is not", alpha, &(-1.0f64).to_le_bytes()),
        ("dual variable 2.5 is not", alpha, &2.5f64.to_le_bytes()),
        ("dual variable NaN is not", alpha, &f64::NAN.to_le_bytes()),
        ("trailing bytes", state.len(), &[0]),
    ];
    for (message, offset, bytes) in patches {
        let mut bad = state.clone();
        bad.resize(bad.len().max(offset + bytes.len()), 0);
        bad[offset..offset + bytes.len()].copy_from_slice(bytes);
        let err = LinearSvm::load_state(&bad[..]).unwrap_err().to_string();
        assert!(err.starts_with("invalid state file: ") && err.contains(message), "{message}: {err}");
    }
    let err = LinearSvm::load_state(&state[..state.len() - 3]).unwrap_err().to_string();
    assert!(err.contains("file is truncated"), "{err}");

    // The squared hinge loss puts no upper bound on the dual variables, so
    // an infinite one, or one that overflows the weights, needs its own check.
    let mut svm = LinearSvm::new(1, Params::default()).unwrap();
    svm.extend(&[2.0, -2.0], &[1, -1]).unwrap();
    svm.fit();
    state.clear();
    svm.save_state(&mut state).unwrap();
    let last = state.len() - 8;
    for (message, a) in [("dual variable inf is not", f64::INFINITY), ("do not give finite weights", f64::MAX)] {
        state[last..].copy_from_slice(&a.to_le_bytes());
        let err = LinearSvm::load_state(&state[..]).unwrap_err().to_string();
        assert!(err.contains(message), "{message}: {err}");
    }
}

#[test]
fn read_failures_are_io_errors() {
    struct Failing;
    impl std::io::Read for Failing {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("device failed"))
        }
    }
    let reader = || std::io::BufReader::new(Failing);
    let errors = [
        LinearSvm::load_state(reader()).unwrap_err(),
        Model::read_from(reader()).unwrap_err(),
        Dataset::read_from(reader(), None).unwrap_err(),
    ];
    for err in errors {
        assert!(matches!(err, Error::Io(_)), "{err}");
        assert_eq!(err.to_string(), "I/O error: device failed");
        assert!(std::error::Error::source(&err).is_some());
    }
    assert!(std::error::Error::source(&Error::NonFinite).is_none());
}

#[test]
fn model_text_round_trip_is_exact() {
    let d = 7;
    for loss in [Loss::Hinge, Loss::SquaredHinge] {
        for classes in [&[1, -1][..], &[10, 20, 30][..]] {
            let (x, y) = blobs(90, d, classes, 21);
            let m = LinearSvm::train(d, &x, &y, Params { loss, ..Params::default() }).unwrap().model();
            let mut buf = Vec::new();
            m.write_to(&mut buf).unwrap();
            let back = Model::read_from(&buf[..]).unwrap();
            assert_eq!(m, back);
            assert_eq!((back.loss(), back.bias()), (loss, 1.0));
        }
    }
}

#[test]
fn reads_multiclass_model_text() {
    // Feature-major layout: one line per feature, one column per class.
    let text = "solver_type L2R_L2LOSS_SVC_DUAL\nnr_class 3\nlabel 2 0 1\nnr_feature 2\nbias 1\nw\n\
                1 -1 0 \n0 0 1 \n0.5 0.25 0 \n";
    let m = Model::read_from(text.as_bytes()).unwrap();
    assert_eq!(m.labels(), &[2, 0, 1]);
    assert_eq!(m.weights(0), &[1.0, 0.0]);
    assert_eq!(m.weights(2), &[0.0, 1.0]);
    assert_eq!(m.intercept(1), 0.25);
    assert_eq!(m.predict(&[3.0, 0.0]), 2);
    assert_eq!(m.predict(&[-3.0, 0.0]), 0);
    assert_eq!(m.predict(&[0.0, 3.0]), 1);
    let mut dv = [0.0; 3];
    m.decision_values(&[1.0, 1.0], &mut dv);
    assert_eq!(dv, [1.5, -0.75, 1.0]);
    // Without features the number of rows is unknown, so nothing is predicted.
    let text = "solver_type L2R_L1LOSS_SVC_DUAL\nnr_class 2\nlabel 1 -1\nnr_feature 0\nbias 1\nw\n0.5 \n";
    assert!(Model::read_from(text.as_bytes()).unwrap().predict_rows(&[]).is_empty());
}

#[test]
fn prediction_accepts_large_bias_with_a_finite_intercept() {
    for (bias, weights, intercept) in [("1e200", "1\n1e-200", 1.0), ("-1e200", "1", 0.0)] {
        let text = format!(
            "solver_type L2R_L2LOSS_SVC_DUAL\nnr_class 2\nlabel 1 -1\nnr_feature 1\nbias {bias}\nw\n{weights}\n"
        );
        let model = Model::read_from(text.as_bytes()).unwrap();
        assert_eq!(model.intercept(0), intercept);
        assert_eq!(model.predict_rows(&[-2.0, 2.0]), [-1, 1]);
    }
}

#[test]
fn malformed_model_is_rejected() {
    let header = "solver_type L2R_L2LOSS_SVC_DUAL\nnr_class 2\nlabel 1 -1\nnr_feature 2\nbias 1\n";
    let with = |old: &str, new: &str, weights: &str| format!("{}w\n{weights}", header.replace(old, new));
    let cases = [
        ("line 1: unsupported solver_type L2R_LR", with("L2R_L2LOSS_SVC_DUAL", "L2R_LR", "")),
        ("line 2: nr_class needs a value", with("nr_class 2", "nr_class", "")),
        ("line 2: unexpected extra values for nr_class", with("nr_class 2", "nr_class 2 3", "")),
        ("line 2: bad nr_class", with("nr_class 2", "nr_class two", "")),
        ("line 2: bad nr_class", with("nr_class 2", "nr_class 0", "")),
        ("line 3: duplicate header field nr_class", with("nr_class 2", "nr_class 2\nnr_class 2", "")),
        ("line 3: bad label", with("label 1 -1", "label 1 x", "")),
        ("line 3: duplicate label 1", with("label 1 -1", "label 1 1", "")),
        ("line 4: bad nr_feature", with("nr_feature 2", "nr_feature -2", "")),
        ("line 5: bad bias", with("bias 1", "bias nan", "")),
        ("line 5: unknown header field weights", with("bias 1", "weights 3", "")),
        ("line 6: unexpected extra values for w", format!("{header}w extra\n")),
        ("line 5: model header is missing bias", with("bias 1\n", "", "")),
        ("line 5: model file ended before the weights", header.to_string()),
        ("line 3: nr_class is 3 but 2 labels are listed", with("nr_class 2", "nr_class 3", "")),
        ("line 4: nr_feature is too large", with("nr_feature 2", "nr_feature 18446744073709551615", "")),
        ("line 8: expected 3 weights, found 2", with("", "", "1 \n2 \n")),
        ("line 10: expected 3 weights, found 4", with("", "", "1 \n2 \n3 \n4 \n")),
        ("line 8: bad weight \"inf\"", with("", "", "1 \ninf \n3 \n")),
        ("line 7: bad weight \"1e999\"", with("", "", "1e999 \n2 \n3 \n")),
        ("line 9: intercept overflows", with("bias 1", "bias 1e150", "1 \n2 \n1e200 \n")),
    ];
    for (message, text) in cases {
        let err = Model::read_from(text.as_bytes()).unwrap_err().to_string();
        assert!(err.starts_with("parse error on ") && err.contains(message), "{message}: {err}");
    }
}

/// Flips every fourth label, so the classes cannot be separated. That is what
/// makes coordinate descent slow at large C.
fn add_label_noise(y: &mut [i32]) {
    for label in y.iter_mut().step_by(4) {
        *label = -*label;
    }
}

#[test]
fn newton_fallback_converges_at_large_c_and_stays_warm_startable() {
    // One feature count for each padded row length that has its own kernel,
    // up to 72 values.
    for d in [10, 28, 36, 44, 52, 68] {
        let (x, mut y) = blobs(300, d, &[1, -1], 17);
        add_label_noise(&mut y);
        let p = Params { c: 1000.0, loss: Loss::SquaredHinge, eps: 1e-3, max_iter: 100_000, ..Params::default() };
        let mut svm = LinearSvm::new(d, p).unwrap();
        svm.extend(&x[..250 * d], &y[..250]).unwrap();
        let stats = svm.fit();
        assert!(stats.converged);
        assert!(stats.newton_iters > 0, "expected the Newton fallback to run: {stats:?}");
        assert_near_optimal(&svm);
        // The dual state recovered from the Newton solution must support warm starts.
        svm.extend(&x[250 * d..], &y[250..]).unwrap();
        assert!(svm.fit().converged);
        assert_near_optimal(&svm);
        let fresh = LinearSvm::train(d, &x, &y, p).unwrap();
        let (a, b) = (svm.objectives()[0], fresh.objectives()[0]);
        assert!((a.primal - b.primal).abs() / b.primal < 1e-5, "{a:?} vs {b:?}");
    }
}

#[test]
fn newton_last_resort_on_wide_data() {
    // Fewer than 2.5 rows per feature, so the early switch does not apply and
    // coordinate descent runs until the last-resort one. With 60 features the
    // Newton direction comes from the factored Hessian, with 256 from
    // conjugate gradient. The 256 columns repeat three, which keeps those
    // rows far from separable.
    for (n, d, rank) in [(100, 60, 60), (40, 256, 3)] {
        let (z, mut y) = blobs(n, rank, &[1, -1], 5);
        add_label_noise(&mut y);
        let x: Vec<f64> = (0..n * d).map(|i| z[i / d * rank + i % d % rank]).collect();
        let p = Params { c: 1000.0, loss: Loss::SquaredHinge, eps: 1e-5, ..Params::default() };
        let mut svm = LinearSvm::new(d, p).unwrap();
        svm.extend(&x, &y).unwrap();
        let stats = svm.fit();
        assert!(stats.converged, "{stats:?}");
        assert!(stats.newton_iters > 0, "expected the Newton fallback to run: {stats:?}");
        assert_near_optimal(&svm);
    }
}

#[test]
fn newton_stops_at_a_tolerance_below_rounding_noise() {
    // The gradient cannot get this small, so Newton repeats a margin set,
    // solves again with the same factorization and stops on a step of noise.
    let d = 10;
    let (x, y) = blobs(300, d, &[1, -1], 17);
    let p = Params { c: 1000.0, loss: Loss::SquaredHinge, eps: 1e-12, max_iter: 40, ..Params::default() };
    let mut svm = LinearSvm::new(d, p).unwrap();
    svm.extend(&x, &y).unwrap();
    let stats = svm.fit();
    assert!(stats.newton_iters > 0, "expected the Newton fallback to run: {stats:?}");
    assert_near_optimal(&svm);
}

#[test]
fn debug_output_summarizes_without_the_rows() {
    let mut svm = LinearSvm::new(2, Params::default()).unwrap();
    svm.add(&[1.0, 123.456], 3).unwrap();
    svm.add(&[-1.0, 0.5], 7).unwrap();
    let s = format!("{svm:?}");
    assert!(s.starts_with("LinearSvm {"), "{s}");
    assert!(s.contains("n_features: 2") && s.contains("len: 2") && s.contains("labels: [3, 7]"), "{s}");
    assert!(!s.contains("123.456"), "{s}");
}

#[test]
fn newton_overflow_falls_back_to_finite_dual_state() {
    // Both C and ||x||^2 are finite, yet 2 * C * x overflows f64 in Newton.
    let p = Params { c: 1e200, loss: Loss::SquaredHinge, eps: 1e-6, max_iter: 301, ..Params::default() };
    let mut svm = LinearSvm::new(1, p).unwrap();
    svm.extend(&[1e120, 1e120], &[1, -1]).unwrap();
    assert!(svm.fit().newton_iters > 0);
    let m = svm.model();
    let mut mbuf = Vec::new();
    m.write_to(&mut mbuf).unwrap();
    assert!(Model::read_from(&mbuf[..]).is_ok());
    let mut sbuf = Vec::new();
    svm.save_state(&mut sbuf).unwrap();
    assert!(LinearSvm::load_state(&sbuf[..]).is_ok());
}

#[test]
fn overflowed_solution_is_not_reported_as_converged_or_saved() {
    // Accepted C values that, at these data scales, overflow the dual
    // solution after Newton hands back to coordinate descent. Exactly which
    // ones overflow depends on rounding, so check the contract on each and
    // require that at least one overflowed.
    let dir = std::env::temp_dir().join(format!("femtocut-overflow-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (model_path, state_path) = (dir.join("previous.model"), dir.join("previous.state"));
    let mut overflowed = 0;
    for (c, scale) in [(1e305, 1e2), (1e304, 1e3), (1e306, 1e1), (1e307, 1.0), (1e300, 1e5)] {
        let x: Vec<f64> = (0..12).map(|i| scale * (1.0 + 0.37 * ((i * 7 % 5) as f64))).collect();
        let y: Vec<i32> = (0..12).map(|i| if i % 3 == 0 { -1 } else { 1 }).collect();
        let mut svm = LinearSvm::new(1, Params { c, ..Params::default() }).unwrap();
        svm.extend(&x, &y).unwrap();
        let stats = svm.fit();
        let model = svm.model();
        let written = model.write_to(Vec::new());
        let saved = svm.save_state(Vec::new());
        assert_eq!(written.is_ok(), saved.is_ok(), "c={c:e}");
        if written.is_ok() {
            continue;
        }
        overflowed += 1;
        assert!(!stats.converged, "c={c:e}: {stats:?}");
        assert!(matches!(written, Err(Error::InvalidParam(ref m)) if m.contains("C is too large")), "{written:?}");
        assert!(matches!(saved, Err(Error::InvalidParam(_))), "{saved:?}");
        // Earlier checkpoints survive a failed save, and invalid state fails
        // before touching the filesystem.
        assert!(matches!(svm.save_state_file(dir.join("missing_dir/out.state")), Err(Error::InvalidParam(_))));
        std::fs::write(&model_path, "previous model").unwrap();
        std::fs::write(&state_path, "previous state").unwrap();
        assert!(model.save(&model_path).is_err());
        assert!(svm.save_state_file(&state_path).is_err());
        assert_eq!(std::fs::read_to_string(&model_path).unwrap(), "previous model");
        assert_eq!(std::fs::read_to_string(&state_path).unwrap(), "previous state");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2, "temporary checkpoint left behind");

        // Lowering C recovers the trainer instead of leaving poisoned weights.
        svm.set_c(1.0).unwrap();
        assert!(svm.fit().converged);
        let fresh = LinearSvm::train(1, &x, &y, Params::default()).unwrap();
        let (a, b) = (svm.objectives()[0], fresh.objectives()[0]);
        assert!((a.primal - b.primal).abs() <= 1e-2 * b.primal.abs().max(1.0), "{a:?} vs {b:?}");
        assert!(svm.model().write_to(Vec::new()).is_ok());
        assert!(svm.save_state(Vec::new()).is_ok());
    }
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(overflowed > 0, "no configuration overflowed");

    // Finite weights and duals whose intercept w_bias * bias overflows are
    // rejected consistently by Model, save_state and load_state.
    let p = Params { c: 1e10, loss: Loss::SquaredHinge, bias: 1e150, max_iter: 30, ..Params::default() };
    let mut base = LinearSvm::new(1, p).unwrap();
    base.extend(&[-1e150, -0.5e150, -1e150, -0.5e150, -1e150], &[1, -1, -1, 1, 1]).unwrap();
    let mut raw = Vec::new();
    base.save_state(&mut raw).unwrap();
    // Set the first row's dual variable to 1e10: w = [-1e160, 1e160] is finite,
    // while w_bias * bias = 1e310 overflows.
    let first_alpha = raw.len() - 40;
    raw[first_alpha..first_alpha + 8].copy_from_slice(&1e10_f64.to_le_bytes());
    let err = LinearSvm::load_state(&raw[..]).unwrap_err().to_string();
    assert!(err.contains("do not give finite weights"), "{err}");

    let stats = base.fit();
    assert!(!stats.converged);
    let m = base.model();
    assert!(m.weights(0)[0].is_finite() && !m.intercept(0).is_finite());
    assert!(m.write_to(Vec::new()).is_err());
    assert!(base.save_state(Vec::new()).is_err());
    base.set_c(1e-302).unwrap();
    base.set_max_iter(1000).unwrap();
    assert!(base.fit().converged);
    assert!(base.save_state(Vec::new()).is_ok());
}

#[test]
fn public_types_are_send_sync_and_loss_has_default_and_hash() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LinearSvm>();
    assert_send_sync::<Model>();
    assert_send_sync::<Dataset>();
    assert_send_sync::<Params>();
    assert_send_sync::<Loss>();
    assert_send_sync::<FitStats>();
    assert_send_sync::<Objective>();
    assert_send_sync::<Error>();

    assert_eq!(Loss::default(), Loss::SquaredHinge);
    let mut set = std::collections::HashSet::new();
    set.insert(Loss::Hinge);
    set.insert(Loss::SquaredHinge);
    assert_eq!(set.len(), 2);
}
