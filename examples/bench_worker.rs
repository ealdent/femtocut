//! Benchmark worker: exposes femtocut to the Python harness in `bench/` over a
//! little-endian binary protocol on stdin/stdout. The harness owns folds,
//! scaling and metrics; this process only trains and times.
//!
//! Requests (one opcode byte, then fields):
//!   'D' u32 n, u32 d, f64[n*d] x (row-major), i32[n] y        -> 'K'
//!   'F' <params> u32 warmup, u32 min_reps, u32 max_reps, f64 min_seconds
//!       -> 'K' u32 reps, f64[reps] seconds, <stats> <model>
//!   'I' <params> u32 n0, u32 batch, u8 mode (0 warm, 1 scratch)
//!       -> 'K' u32 steps, (f64 seconds, <stats>)[steps] <model>
//!   'Q'                                                        -> exit
//! <params> = f64 c, u8 solver (1 squared hinge, 3 hinge), f64 bias, f64 eps,
//!            u32 max_iter, u64 seed
//! <stats>  = u32 passes, u8 converged, u32 newton_iters
//! <model>  = u32 K, i32[K] labels, u32 nr_w, u32 d+1, f64[nr_w*(d+1)] weights
//!            (bias weight last), u32 P, (f64 primal, f64 dual)[P]
//! Errors reply 'E', u32 len, utf-8 message.
//!
//! Timed regions include copying rows into the trainer (`extend`/`add`), not
//! just the solver.

use std::io::{self, BufReader, BufWriter, Read, Write};
use std::time::Instant;

use femtocut::{FitStats, LinearSvm, Loss, Params};

struct Data {
    d: usize,
    x: Vec<f64>,
    y: Vec<i32>,
}

fn main() {
    let mut r = BufReader::with_capacity(1 << 20, io::stdin().lock());
    let mut w = BufWriter::with_capacity(1 << 20, io::stdout().lock());
    let mut data: Option<Data> = None;
    while let Ok(op) = get_u8(&mut r) {
        let result = match op {
            b'D' => read_data(&mut r).map(|d| {
                data = Some(d);
                w.write_all(b"K").unwrap();
            }),
            b'F' => fit(&mut r, &mut w, data.as_ref()),
            b'I' => incremental(&mut r, &mut w, data.as_ref()),
            b'Q' => break,
            other => Err(format!("unknown opcode {other}")),
        };
        if let Err(msg) = result {
            w.write_all(b"E").unwrap();
            w.write_all(&(msg.len() as u32).to_le_bytes()).unwrap();
            w.write_all(msg.as_bytes()).unwrap();
        }
        w.flush().unwrap();
    }
}

fn read_data(r: &mut impl Read) -> Result<Data, String> {
    let n = get_u32(r)? as usize;
    let d = get_u32(r)? as usize;
    let mut xb = vec![0u8; n * d * 8];
    r.read_exact(&mut xb).map_err(|e| e.to_string())?;
    let x = xb.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect();
    let mut yb = vec![0u8; n * 4];
    r.read_exact(&mut yb).map_err(|e| e.to_string())?;
    let y = yb.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect();
    Ok(Data { d, x, y })
}

fn read_params(r: &mut impl Read) -> Result<Params, String> {
    let c = get_f64(r)?;
    let loss = match get_u8(r)? {
        1 => Loss::SquaredHinge,
        3 => Loss::Hinge,
        s => return Err(format!("unsupported solver {s}")),
    };
    let bias = get_f64(r)?;
    let eps = get_f64(r)?;
    let max_iter = get_u32(r)?;
    let seed = get_u64(r)?;
    let p = Params { c, loss, bias, eps, max_iter, seed };
    p.validate().map_err(|e| e.to_string())?;
    Ok(p)
}

fn fit(r: &mut impl Read, w: &mut impl Write, data: Option<&Data>) -> Result<(), String> {
    let params = read_params(r)?;
    let warmup = get_u32(r)?;
    let min_reps = get_u32(r)?.max(1);
    let max_reps = get_u32(r)?.max(min_reps);
    let min_seconds = get_f64(r)?;
    let data = data.ok_or("no data loaded")?;
    let train = || {
        let mut svm = LinearSvm::with_capacity(data.d, params, data.y.len()).unwrap();
        svm.extend(&data.x, &data.y).unwrap();
        let stats = svm.fit();
        (svm, stats)
    };
    for _ in 0..warmup {
        std::hint::black_box(train());
    }
    let mut times = Vec::new();
    let mut total = 0.0;
    let mut last = None;
    while (times.len() as u32) < min_reps || ((times.len() as u32) < max_reps && total < min_seconds) {
        let t = Instant::now();
        let out = train();
        let secs = t.elapsed().as_secs_f64();
        std::hint::black_box(&out);
        times.push(secs);
        total += secs;
        last = Some(out);
    }
    let (svm, stats) = last.expect("at least one rep");
    let mut b = vec![b'K'];
    put_u32(&mut b, times.len() as u32);
    for t in &times {
        put_f64(&mut b, *t);
    }
    put_stats(&mut b, &stats);
    put_model(&mut b, &svm);
    w.write_all(&b).map_err(|e| e.to_string())
}

fn incremental(r: &mut impl Read, w: &mut impl Write, data: Option<&Data>) -> Result<(), String> {
    let params = read_params(r)?;
    let n0 = get_u32(r)? as usize;
    let batch = get_u32(r)?.max(1) as usize;
    let mode = get_u8(r)?;
    let data = data.ok_or("no data loaded")?;
    let (n, d) = (data.y.len(), data.d);
    if n0 == 0 || n0 > n {
        return Err(format!("n0 must be in 1..={n}"));
    }
    let mut b = vec![b'K'];
    let mut steps = Vec::new();
    let mut svm = LinearSvm::with_capacity(d, params, n).unwrap();
    let mut m = 0;
    while m < n {
        let next = if m == 0 { n0 } else { (m + batch).min(n) };
        let t = Instant::now();
        let stats = if mode == 0 {
            svm.extend(&data.x[m * d..next * d], &data.y[m..next]).unwrap();
            svm.fit()
        } else {
            svm = LinearSvm::with_capacity(d, params, next).unwrap();
            svm.extend(&data.x[..next * d], &data.y[..next]).unwrap();
            svm.fit()
        };
        steps.push((t.elapsed().as_secs_f64(), stats));
        m = next;
    }
    put_u32(&mut b, steps.len() as u32);
    for (secs, stats) in &steps {
        put_f64(&mut b, *secs);
        put_stats(&mut b, stats);
    }
    put_model(&mut b, &svm);
    w.write_all(&b).map_err(|e| e.to_string())
}

fn put_stats(b: &mut Vec<u8>, s: &FitStats) {
    put_u32(b, s.passes);
    b.push(s.converged as u8);
    put_u32(b, s.newton_iters);
}

/// Labels, weights (with the bias weight as the last column) and objectives.
fn put_model(b: &mut Vec<u8>, svm: &LinearSvm) {
    let m = svm.model();
    put_u32(b, m.labels().len() as u32);
    for l in m.labels() {
        b.extend_from_slice(&l.to_le_bytes());
    }
    let nr_w = m.n_weight_vectors();
    put_u32(b, nr_w as u32);
    put_u32(b, m.n_features() as u32 + 1);
    for k in 0..nr_w {
        for v in m.weights(k) {
            put_f64(b, *v);
        }
        // Report the raw weight on the bias feature (like LIBLINEAR's w).
        let bw = if m.bias() > 0.0 { m.intercept(k) / m.bias() } else { 0.0 };
        put_f64(b, bw);
    }
    let objs = svm.objectives();
    put_u32(b, objs.len() as u32);
    for o in objs {
        put_f64(b, o.primal);
        put_f64(b, o.dual);
    }
}

fn get_u8(r: &mut impl Read) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}
fn get_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn get_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn get_f64(r: &mut impl Read) -> Result<f64, String> {
    Ok(f64::from_bits(get_u64(r)?))
}
fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_f64(b: &mut Vec<u8>, v: f64) {
    b.extend_from_slice(&v.to_le_bytes());
}
