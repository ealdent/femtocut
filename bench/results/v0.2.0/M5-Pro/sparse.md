# femtocut 0.2.0 sparse sweep

Apple M5 Pro on Darwin 27.2.0. The [full report](REPORT.md) lists the build and dependency versions.

Reproduce with `bench/.venv/bin/python -I bench/sparse_sweep.py`

Sweep script SHA-256 `fceedd8298d4dde046a48f0dc8e152bef0376701f7741af5ca51a34859f03ba2`

2000 training rows. Each cell says how femtocut compares with LIBLINEAR.

Training time (geometric mean over both losses, C = 1 and 16)

| features | 100% non-zero | 30% non-zero | 10% non-zero | 3% non-zero | 1% non-zero | 0.3% non-zero |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 5.0× faster | 1.6× faster | 2.5× slower | 3.4× slower | – | – |
| 1024 | 3.5× faster | 1.6× faster | 2.7× slower | 7.1× slower | 11× slower | – |
| 4096 | 4.4× faster | 1.5× faster | 3.2× slower | 8.7× slower | 24× slower | 49× slower |
| 16384 | – | – | 3.0× slower | 6.2× slower | 20× slower | 76× slower |

femtocut warm update of one row (median of 20) vs a full LIBLINEAR retrain (geometric mean over both losses, C = 1)

| features | 100% non-zero | 30% non-zero | 10% non-zero | 3% non-zero | 1% non-zero | 0.3% non-zero |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 100× faster | 13× faster | 2.6× faster | 1.7× faster | – | – |
| 1024 | 493× faster | 37× faster | 23× faster | 1.2× faster | 2.4× faster | – |
| 4096 | 24× faster | 4.9× faster | 1.2× faster | 1.9× slower | 6.5× slower | 10× slower |
| 16384 | – | – | 1.0× faster | 2.2× slower | 7.2× slower | 26× slower |

Lowest test-prediction agreement in any cell: 89.2%
