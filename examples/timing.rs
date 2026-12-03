//! Times training on a data file in the sparse text format, separating data
//! ingestion from the solver. Features are standardized first.
//!
//!   cargo run --release --example timing -- <data.svm> [C] [hinge|squared_hinge] [reps]

use std::time::Instant;

use femtocut::data::Dataset;
use femtocut::{LinearSvm, Loss, Params};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("usage: timing <data.svm> [C] [loss] [reps]");
    let c: f64 = args.get(1).map_or(1.0, |v| v.parse().unwrap());
    let loss = match args.get(2).map(String::as_str) {
        Some("hinge") => Loss::Hinge,
        _ => Loss::SquaredHinge,
    };
    let reps: usize = args.get(3).map_or(200, |v| v.parse().unwrap());
    let mut data = Dataset::load(path, None).unwrap();
    let (n, d) = (data.len(), data.n_features);
    for j in 0..d {
        let mean = (0..n).map(|i| data.x[i * d + j]).sum::<f64>() / n as f64;
        let var = (0..n).map(|i| (data.x[i * d + j] - mean).powi(2)).sum::<f64>() / n as f64;
        let sd = if var > 0.0 { var.sqrt() } else { 1.0 };
        for i in 0..n {
            data.x[i * d + j] = (data.x[i * d + j] - mean) / sd;
        }
    }
    let params = Params { c, loss, ..Params::default() };
    let mut ingest = Vec::with_capacity(reps);
    let mut fit = Vec::with_capacity(reps);
    let mut last = None;
    for _ in 0..reps {
        let t0 = Instant::now();
        let mut svm = LinearSvm::with_capacity(d, params, n).unwrap();
        svm.extend(&data.x, &data.y).unwrap();
        let t1 = Instant::now();
        let stats = svm.fit();
        let t2 = Instant::now();
        ingest.push((t1 - t0).as_secs_f64());
        fit.push((t2 - t1).as_secs_f64());
        last = Some(stats);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let stats = last.unwrap();
    let (mi, mf) = (med(&mut ingest), med(&mut fit));
    println!(
        "n={n} d={d} C={c} {loss:?}: ingest {:.1} us, fit {:.1} us, passes {}, newton {}, {}, {:.3} us/pass",
        mi * 1e6,
        mf * 1e6,
        stats.passes,
        stats.newton_iters,
        if stats.converged { "converged" } else { "NOT converged" },
        mf * 1e6 / stats.passes.max(1) as f64
    );
}
