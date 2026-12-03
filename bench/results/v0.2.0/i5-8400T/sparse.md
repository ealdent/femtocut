# femtocut 0.2.0 sparse sweep

Intel(R) Core(TM) i5-8400T CPU @ 1.70GHz on Linux 7.2.15-1-omarchy. The [full report](REPORT.md) lists the build and dependency versions.

Reproduce with `bench/.venv/bin/python -I bench/sparse_sweep.py --cpu 3`

Sweep script SHA-256 `fceedd8298d4dde046a48f0dc8e152bef0376701f7741af5ca51a34859f03ba2`

2000 training rows. Each cell says how femtocut compares with LIBLINEAR.

Training time (geometric mean over both losses, C = 1 and 16)

| features | 100% non-zero | 30% non-zero | 10% non-zero | 3% non-zero | 1% non-zero | 0.3% non-zero |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 5.9× faster | 1.8× faster | 2.8× slower | 4.5× slower | – | – |
| 1024 | 2.5× faster | 1.4× faster | 3.4× slower | 6.9× slower | 17× slower | – |
| 4096 | 3.9× faster | 1.0× slower | 4.3× slower | 12× slower | 30× slower | 74× slower |
| 16384 | – | – | 5.4× slower | 15× slower | 41× slower | 128× slower |

femtocut warm update of one row (median of 20) vs a full LIBLINEAR retrain (geometric mean over both losses, C = 1)

| features | 100% non-zero | 30% non-zero | 10% non-zero | 3% non-zero | 1% non-zero | 0.3% non-zero |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 223× faster | 43× faster | 2.8× faster | 2.4× faster | – | – |
| 1024 | 303× faster | 14× faster | 16× faster | 1.2× faster | 1.3× faster | – |
| 4096 | 23× faster | 3.8× faster | 1.2× faster | 2.3× slower | 4.7× slower | 8.1× slower |
| 16384 | – | – | 1.3× slower | 3.9× slower | 9.9× slower | 30× slower |

Lowest test-prediction agreement in any cell: 95.8%
