//! Command-line interface. Training options are named after the fields of
//! `Params`.

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use femtocut::{Dataset, LinearSvm, Loss, Model, Params};

const USAGE: &str = "\
femtocut: small, fast linear SVM with incremental updates

Usage:
  femtocut train [options] <data> [model]
  femtocut predict [-q] <data> <model> [predictions]
  femtocut update [options] <state> <data> [model]

Data files are sparse text, one example per line: `label index:value ...`
with 1-based indices. Models are saved as text.

train options:
  --loss <loss>    squared-hinge (default) or hinge
  -c <C>           penalty parameter (default 1)
  --bias <b>       intercept feature value; < 0 disables the intercept (default 1)
  --eps <eps>      stopping tolerance (default 0.1)
  --folds <k>      k-fold stratified cross-validation instead of saving a model
  --max-iter <n>   passes per subproblem before giving up (default 1000)
  --seed <n>       seed for the coordinate order and CV folds (default 1)
  --state <file>   also save the training state so `update` can add data later
  -q               quiet

update:
  Loads a state written by `train --state`, adds the examples in <data>,
  refits from the previous solution, and overwrites <state>. Accepts -c,
  --eps, --max-iter and -q. The model defaults to <state>.model.

predict:
  Writes one predicted label per line to [predictions] (stdout if omitted)
  and reports accuracy on stderr.
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("train") => train(&args[1..]),
        Some("predict") => predict(&args[1..]),
        Some("update") => update(&args[1..]),
        Some("-h" | "--help" | "help") => {
            print!("{USAGE}");
            Ok(())
        }
        Some("-V" | "--version") => {
            println!("femtocut {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        _ => Err(format!("expected a command\n\n{USAGE}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("femtocut: {e}");
            ExitCode::FAILURE
        }
    }
}

type CliResult<T = ()> = Result<T, String>;

struct Opts {
    params: Params,
    folds: Option<usize>,
    state: Option<PathBuf>,
    quiet: bool,
    positional: Vec<String>,
    // Which options were given, so `update` can apply only those.
    c_set: bool,
    eps_set: bool,
    max_iter_set: bool,
}

fn parse_opts(args: &[String], allowed: &[&str]) -> CliResult<Opts> {
    let mut o = Opts {
        params: Params::default(),
        folds: None,
        state: None,
        quiet: false,
        positional: Vec::new(),
        c_set: false,
        eps_set: false,
        max_iter_set: false,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if !a.starts_with('-') || a == "-" {
            o.positional.push(a.clone());
            continue;
        }
        if !allowed.contains(&a.as_str()) {
            return Err(format!("unknown option {a}\n\n{USAGE}"));
        }
        if a == "-q" {
            o.quiet = true;
            continue;
        }
        let v = it.next().ok_or_else(|| format!("{a} needs a value"))?;
        let num =
            |what: &str| -> CliResult<f64> { v.parse().map_err(|_| format!("{what} must be a number, got {v:?}")) };
        match a.as_str() {
            "--loss" => {
                o.params.loss = match v.as_str() {
                    "squared-hinge" => Loss::SquaredHinge,
                    "hinge" => Loss::Hinge,
                    _ => return Err(format!("--loss must be squared-hinge or hinge, got {v:?}")),
                }
            }
            "-c" => {
                o.params.c = num("-c")?;
                o.c_set = true;
            }
            "--bias" => o.params.bias = num("--bias")?,
            "--eps" => {
                o.params.eps = num("--eps")?;
                o.eps_set = true;
            }
            "--folds" => o.folds = Some(v.parse().map_err(|_| format!("--folds must be an integer, got {v:?}"))?),
            "--max-iter" => {
                o.params.max_iter = v.parse().map_err(|_| format!("--max-iter must be an integer, got {v:?}"))?;
                o.max_iter_set = true;
            }
            "--seed" => o.params.seed = v.parse().map_err(|_| format!("--seed must be an integer, got {v:?}"))?,
            "--state" => o.state = Some(PathBuf::from(v)),
            _ => unreachable!("option list and match arms agree"),
        }
    }
    Ok(o)
}

fn load_data(path: &str, n_features: Option<usize>) -> CliResult<Dataset> {
    Dataset::load(path, n_features).map_err(|e| format!("{path}: {e}"))
}

fn default_model_path(data: &str) -> PathBuf {
    let name = Path::new(data).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    PathBuf::from(format!("{name}.model"))
}

fn has_finite_weights(model: &Model) -> bool {
    (0..model.n_weight_vectors())
        .all(|k| model.weights(k).iter().all(|v| v.is_finite()) && model.intercept(k).is_finite())
}

fn fit_svm(svm: &mut LinearSvm, quiet: bool) -> Model {
    let t = Instant::now();
    let stats = svm.fit();
    let model = svm.model();
    if !quiet {
        let status = if stats.converged {
            "converged"
        } else if !has_finite_weights(&model) {
            "WARNING: solution overflowed"
        } else {
            "WARNING: reached --max-iter"
        };
        eprintln!(
            "fit: {} examples, {} features, {} classes, {} passes, {status}, {:.3} ms",
            svm.len(),
            svm.n_features(),
            svm.labels().len(),
            stats.passes,
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    model
}

fn save_model(model: &Model, path: &Path) -> CliResult {
    model.save(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn save_state(svm: &LinearSvm, path: &Path) -> CliResult {
    svm.save_state_file(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn train(args: &[String]) -> CliResult {
    let o = parse_opts(args, &["--loss", "-c", "--bias", "--eps", "--folds", "--max-iter", "--seed", "--state", "-q"])?;
    o.params.validate().map_err(|e| e.to_string())?;
    let (data_path, model_path) = match o.positional.as_slice() {
        [d] => (d.as_str(), default_model_path(d)),
        [d, m] => (d.as_str(), PathBuf::from(m)),
        _ => return Err(format!("train takes <data> [model]\n\n{USAGE}")),
    };
    let data = load_data(data_path, None)?;
    if let Some(k) = o.folds {
        return cross_validate(&data, o.params, k);
    }
    let mut svm = LinearSvm::with_capacity(data.n_features, o.params, data.len()).map_err(|e| e.to_string())?;
    svm.extend(&data.x, &data.y).map_err(|e| e.to_string())?;
    let model = fit_svm(&mut svm, o.quiet);
    save_model(&model, &model_path)?;
    if let Some(state) = &o.state {
        save_state(&svm, state)?;
    }
    Ok(())
}

fn update(args: &[String]) -> CliResult {
    let o = parse_opts(args, &["-c", "--eps", "--max-iter", "-q"])?;
    let (state_path, data_path, model_path) = match o.positional.as_slice() {
        [s, d] => (s.as_str(), d.as_str(), PathBuf::from(format!("{s}.model"))),
        [s, d, m] => (s.as_str(), d.as_str(), PathBuf::from(m)),
        _ => return Err(format!("update takes <state> <data> [model]\n\n{USAGE}")),
    };
    let mut svm = LinearSvm::load_state_file(state_path).map_err(|e| format!("{state_path}: {e}"))?;
    let data = load_data(data_path, Some(svm.n_features()))?;
    if data.max_index > svm.n_features() {
        return Err(format!(
            "{data_path}: feature index {} is beyond the {} features of the saved state",
            data.max_index,
            svm.n_features()
        ));
    }
    let err = |e: femtocut::Error| e.to_string();
    if o.c_set {
        svm.set_c(o.params.c).map_err(err)?;
    }
    if o.eps_set {
        svm.set_eps(o.params.eps).map_err(err)?;
    }
    if o.max_iter_set {
        svm.set_max_iter(o.params.max_iter).map_err(err)?;
    }
    svm.extend(&data.x, &data.y).map_err(err)?;
    let model = fit_svm(&mut svm, o.quiet);
    save_model(&model, &model_path)?;
    save_state(&svm, Path::new(state_path))
}

fn predict(args: &[String]) -> CliResult {
    let o = parse_opts(args, &["-q"])?;
    let (data_path, model_path, out_path) = match o.positional.as_slice() {
        [d, m] => (d, m, None),
        [d, m, p] => (d, m, Some(p)),
        _ => return Err(format!("predict takes <data> <model> [predictions]\n\n{USAGE}")),
    };
    let model = Model::load(model_path).map_err(|e| format!("{model_path}: {e}"))?;
    let data = load_data(data_path, Some(model.n_features()))?;
    let pred: Vec<i32> = (0..data.len()).map(|i| model.predict(data.row(i))).collect();
    let mut out: Box<dyn Write> = match out_path {
        Some(p) => Box::new(BufWriter::new(std::fs::File::create(p).map_err(|e| format!("{p}: {e}"))?)),
        None => Box::new(BufWriter::new(std::io::stdout().lock())),
    };
    for p in &pred {
        writeln!(out, "{p}").map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())?;
    if !o.quiet {
        let correct = pred.iter().zip(&data.y).filter(|(p, y)| p == y).count();
        eprintln!("accuracy: {:.2}% ({correct}/{})", 100.0 * correct as f64 / data.len().max(1) as f64, data.len());
    }
    Ok(())
}

/// Stratified k-fold cross-validation accuracy.
fn cross_validate(data: &Dataset, params: Params, k: usize) -> CliResult {
    let n = data.len();
    if k < 2 || k > n {
        return Err(format!("--folds needs 2 <= k <= number of examples ({n})"));
    }
    // Deal each class's examples round-robin into folds after a seeded shuffle.
    let mut labels: Vec<i32> = Vec::new();
    for &y in &data.y {
        if !labels.contains(&y) {
            labels.push(y);
        }
    }
    let mut state = params.seed ^ 0x5EED_CAFE_F00D;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut fold = vec![0usize; n];
    let mut slot = 0usize;
    for l in &labels {
        let mut idx: Vec<usize> = (0..n).filter(|&i| data.y[i] == *l).collect();
        for i in (1..idx.len()).rev() {
            idx.swap(i, (next() % (i as u64 + 1)) as usize);
        }
        for i in idx {
            fold[i] = slot % k;
            slot += 1;
        }
    }
    let mut correct = 0usize;
    let t = Instant::now();
    for f in 0..k {
        let mut svm = LinearSvm::new(data.n_features, params).map_err(|e| e.to_string())?;
        for i in (0..n).filter(|&i| fold[i] != f) {
            svm.add(data.row(i), data.y[i]).map_err(|e| e.to_string())?;
        }
        svm.fit();
        if !has_finite_weights(&svm.model()) {
            return Err("model weights are not finite; C is too large for the scale of the data".into());
        }
        correct += (0..n).filter(|&i| fold[i] == f && svm.predict(data.row(i)) == data.y[i]).count();
    }
    println!("{k}-fold CV accuracy: {:.2}%", 100.0 * correct as f64 / n as f64);
    eprintln!("{k}-fold CV took {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
    Ok(())
}
