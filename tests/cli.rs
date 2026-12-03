//! End-to-end tests of the `femtocut` binary.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use femtocut::{LinearSvm, Model, Params};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_femtocut"))
}

fn run(cmd: &mut Command) -> Output {
    let out = cmd.output().expect("run femtocut");
    assert!(
        out.status.success(),
        "{cmd:?} failed\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

/// A fresh scratch directory per test.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("femtocut-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Two well-separated classes in 3 features, in the sparse text format.
fn write_data(path: &Path, n: usize, offset: usize) {
    let mut s = String::new();
    for i in offset..offset + n {
        let label = if i % 2 == 0 { 1 } else { -1 };
        let t = i as f64 * 0.37;
        let (a, b) = (label as f64 * 2.0 + t.sin(), label as f64 + t.cos());
        s.push_str(&format!("{label:+} 1:{a} 2:{b} 3:{}\n", (t * 1.7).sin()));
    }
    std::fs::write(path, s).unwrap();
}

#[test]
fn train_then_predict() {
    let dir = scratch("train");
    let data = dir.join("train.svm");
    let model = dir.join("m.model");
    let preds = dir.join("pred.txt");
    write_data(&data, 60, 0);
    run(bin().args(["train", "-q", "-c", "2"]).arg(&data).arg(&model));
    let m = Model::load(&model).unwrap();
    assert_eq!(m.labels(), &[1, -1]);
    assert_eq!(m.n_features(), 3);

    let out = run(bin().arg("predict").arg(&data).arg(&model).arg(&preds));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("accuracy: 100.00% (60/60)"), "{stderr}");
    let lines: Vec<String> = std::fs::read_to_string(&preds).unwrap().lines().map(String::from).collect();
    assert_eq!(lines.len(), 60);
    assert_eq!(lines[0], "1");
    assert_eq!(lines[1], "-1");

    // Without an output file the predictions go to stdout; -q drops the accuracy.
    let out = run(bin().args(["predict", "-q"]).arg(&data).arg(&model));
    assert_eq!(String::from_utf8_lossy(&out.stdout).lines().collect::<Vec<_>>(), lines);
    assert!(out.stderr.is_empty());

    // Intercept-only data (0 features) still predicts one label per row.
    let zero_data = dir.join("zero.svm");
    let zero_model = dir.join("zero.model");
    std::fs::write(&zero_data, "1\n1\n-1\n").unwrap();
    run(bin().args(["train", "-q"]).arg(&zero_data).arg(&zero_model));
    let out = run(bin().args(["predict", "-q"]).arg(&zero_data).arg(&zero_model));
    assert_eq!(String::from_utf8_lossy(&out.stdout).lines().collect::<Vec<_>>(), vec!["1", "1", "1"]);
}

#[test]
fn prints_usage_and_version() {
    let out = run(bin().arg("--help"));
    assert!(String::from_utf8_lossy(&out.stdout).contains("Usage:"));
    let out = run(bin().arg("--version"));
    assert_eq!(String::from_utf8_lossy(&out.stdout), format!("femtocut {}\n", env!("CARGO_PKG_VERSION")));
}

#[cfg(unix)]
#[test]
fn model_output_to_dev_null_still_saves_the_requested_state() {
    let dir = scratch("discard-model");
    let rows = dir.join("rows.svm");
    let state = dir.join("run.state");
    write_data(&rows, 6, 0);
    run(bin().args(["train", "-q", "--state"]).arg(&state).arg(&rows).arg("/dev/null"));
    assert_eq!(LinearSvm::load_state_file(state).unwrap().len(), 6);
}

#[cfg(unix)]
#[test]
fn model_output_to_redirected_stdout_reaches_the_open_file() {
    let dir = scratch("stdout-model");
    let rows = dir.join("rows.svm");
    let output = dir.join("stdout");
    write_data(&rows, 6, 0);
    let stdout = std::fs::File::create(&output).unwrap();
    let reader = std::fs::File::open(output).unwrap();
    run(bin().args(["train", "-q"]).arg(&rows).arg("/dev/stdout").stdout(stdout));
    let model = Model::read_from(std::io::BufReader::new(reader)).unwrap();
    assert_eq!(model.n_features(), 3);
}

#[test]
fn cross_validation_reports_accuracy() {
    let dir = scratch("cv");
    let data = dir.join("d.svm");
    write_data(&data, 40, 0);
    let out = run(bin().args(["train", "--folds", "4", "--loss", "hinge"]).arg(&data));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("4-fold CV accuracy: 100.00%"), "{stdout}");
}

#[test]
fn update_resumes_from_saved_state() {
    let dir = scratch("update");
    let first = dir.join("a.svm");
    let more = dir.join("b.svm");
    let all = dir.join("all.svm");
    let state = dir.join("s.state");
    write_data(&first, 30, 0);
    write_data(&more, 30, 30);
    std::fs::write(&all, [std::fs::read(&first).unwrap(), std::fs::read(&more).unwrap()].concat()).unwrap();

    run(bin().args(["train", "-q", "--eps", "0.001"]).arg(&first).arg(dir.join("a.model")).arg("--state").arg(&state));
    run(bin().args(["update", "-q"]).arg(&state).arg(&more).arg(dir.join("updated.model")));
    run(bin().args(["train", "-q", "--eps", "0.001"]).arg(&all).arg(dir.join("full.model")));

    let updated = Model::load(dir.join("updated.model")).unwrap();
    let full = Model::load(dir.join("full.model")).unwrap();
    for (a, b) in updated.weights(0).iter().zip(full.weights(0)) {
        assert!((a - b).abs() < 1e-2, "{:?} vs {:?}", updated.weights(0), full.weights(0));
    }
    // The state now holds all 60 rows. An update with no new rows refits
    // them with the options it is given and reports the fit.
    std::fs::write(dir.join("empty.svm"), "").unwrap();
    let options = ["update", "-c", "0.5", "--eps", "1e-9", "--max-iter", "1"];
    let out = run(bin().args(options).arg(&state).arg(dir.join("empty.svm")));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("60 examples, 3 features, 2 classes, 1 passes, WARNING: reached --max-iter"), "{stderr}");
    assert!(dir.join("s.state.model").exists());
}

#[test]
fn update_validates_c_against_the_saved_loss() {
    let dir = scratch("update-c");
    let data = dir.join("data.svm");
    let state = dir.join("trainer.state");
    let model = dir.join("trainer.model");
    std::fs::write(&data, "-1 1:-1\n1 1:1\n").unwrap();
    for loss in ["hinge", "squared-hinge"] {
        run(bin().args(["train", "-q", "--loss", loss, "--state"]).arg(&state).arg(&data).arg(&model));
        let out = bin().args(["update", "-q", "-c", "1e308"]).arg(&state).arg(&data).arg(&model).output().unwrap();
        let saved = LinearSvm::load_state_file(&state).unwrap();
        if loss == "hinge" {
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            assert_eq!(saved.params().c, 1e308);
            assert_eq!(saved.len(), 4);
        } else {
            assert!(!out.status.success());
            assert!(String::from_utf8_lossy(&out.stderr).contains("out of range for squared hinge"));
            assert_eq!(saved.params().c, 1.0);
            assert_eq!(saved.len(), 2);
        }
    }
}

/// Runs a command that must fail and returns what it wrote to stderr.
fn failure(args: &[&str]) -> String {
    let out = bin().args(args).output().expect("run femtocut");
    assert!(!out.status.success(), "{args:?} succeeded");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn rejects_bad_usage() {
    let dir = scratch("usage");
    let data = dir.join("d.svm");
    write_data(&data, 4, 0);
    let d = data.to_str().unwrap();
    let cases: [(&[&str], &str); 16] = [
        (&[], "expected a command"),
        (&["frobnicate"], "expected a command"),
        (&["train"], "train takes <data> [model]"),
        (&["update", d], "update takes <state> <data> [model]"),
        (&["predict", d], "predict takes <data> <model> [predictions]"),
        (&["predict", "--state", "s", d, "m"], "unknown option --state"),
        (&["train", d, "-c"], "-c needs a value"),
        (&["train", "-c", "x", d], "-c must be a number, got \"x\""),
        (&["train", "--loss", "logistic", d], "--loss must be squared-hinge or hinge"),
        (&["train", "--folds", "x", d], "--folds must be an integer"),
        (&["train", "--max-iter", "x", d], "--max-iter must be an integer"),
        (&["train", "--seed", "x", d], "--seed must be an integer"),
        (&["train", "--bias", "inf", d], "invalid parameter: bias must be finite"),
        (&["train", "--folds", "5", d], "--folds needs 2 <= k <= number of examples (4)"),
        (&["train", "missing.svm"], "missing.svm: I/O error"),
        (&["update", "missing.state", d], "missing.state: "),
    ];
    for (args, message) in cases {
        let stderr = failure(args);
        assert!(stderr.starts_with("femtocut: ") && stderr.contains(message), "{args:?}: {stderr}");
    }
}

#[test]
fn reports_unusable_files_instead_of_crashing() {
    let dir = scratch("files");
    let path = |name: &str| dir.join(name).to_str().unwrap().to_owned();
    write_data(&dir.join("good.svm"), 4, 0);
    std::fs::write(path("empty.svm"), "").unwrap();
    std::fs::write(path("bad.svm"), "1 1:1\n1 0:1\n").unwrap();
    std::fs::write(path("wide.svm"), "1 4:1\n").unwrap();
    std::fs::write(path("garbage"), "not a model or a state\n").unwrap();
    run(bin().args(["train", "-q", "--state", &path("good.state"), &path("good.svm"), &path("good.model")]));
    // A trainer may be declared wider than any data that could be stored.
    let wide = LinearSvm::new(1 << 61, Params::default()).unwrap();
    wide.save_state_file(path("wide.state")).unwrap();

    let cases: [(&str, &[&str], &str); 6] = [
        ("train", &["empty.svm", "empty.model"], "model has no classes"),
        ("train", &["bad.svm"], "bad.svm: parse error on line 2: feature indices must be >= 1"),
        ("predict", &["good.svm", "garbage"], "garbage: parse error on line 1: unknown header field not"),
        ("update", &["garbage", "good.svm"], "garbage: invalid state file: not a femtocut state file"),
        ("update", &["good.state", "wide.svm"], "wide.svm: feature index 4 is beyond the 3 features"),
        ("update", &["wide.state", "good.svm"], "good.svm: cannot allocate dense storage for 4 x 2305843009213693952"),
    ];
    for (command, files, message) in cases {
        let files: Vec<String> = files.iter().map(|name| path(name)).collect();
        let args: Vec<&str> = std::iter::once(command).chain(files.iter().map(String::as_str)).collect();
        let stderr = failure(&args);
        assert!(stderr.contains(message), "{args:?}: {stderr}");
    }

    // Overflowing fits report overflow (not --max-iter) and fail in CV too.
    let mut overflowed = 0;
    for (c, scale) in [("1e305", 1e2), ("1e304", 1e3), ("1e306", 1e1), ("1e307", 1.0), ("1e300", 1e5)] {
        let mut s = String::new();
        for i in 0..13 {
            let label = if i % 3 == 0 { -1 } else { 1 };
            let v = scale * (1.0 + 0.37 * ((i * 7 % 5) as f64));
            s.push_str(&format!("{label} 1:{v}\n"));
            if i == 11 {
                std::fs::write(path("overflow.svm"), &s).unwrap();
            }
        }
        std::fs::write(path("overflow13.svm"), &s).unwrap();
        let out = bin().args(["train", "-c", c, &path("overflow.svm"), &path("overflow.model")]).output().unwrap();
        if out.status.success() {
            continue;
        }
        overflowed += 1;
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("WARNING: solution overflowed") && !stderr.contains("--max-iter"), "{stderr}");
        assert!(stderr.contains("C is too large"), "{stderr}");
        // Leave-one-out CV has a fold whose training rows are 0..12 in order.
        let cv_stderr = failure(&["train", "--folds", "13", "-c", c, &path("overflow13.svm")]);
        assert!(cv_stderr.contains("C is too large"), "{cv_stderr}");
    }
    assert!(overflowed > 0, "no CLI configuration overflowed");
}
