#!/usr/bin/env bash
# Builds the worker, prepares data, runs every protocol and writes the report.
# Usage: bench/run_all.sh [results-dir] [extra run_benchmarks.py args...]
# Run from the repo root. Expects bench/.venv (see bench/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-bench/results/$(date +%F)}"
shift || true
py=bench/.venv/bin/python
cargo build --release --example bench_worker
"$py" -I bench/prepare_data.py
"$py" -I bench/run_benchmarks.py --out "$out" "$@"
"$py" -I bench/report.py "$out"
