# mbsoas-rs

Price a level-pay agency mortgage pool or a CMO waterfall against a dated Treasury curve. The Rust core projects borrower cashflows, solves for option-adjusted spread (OAS) and zero-volatility spread (Z-spread), then reprices at fixed OAS for duration, convexity and ten key-rate durations.

## Treasury data and model results

The [Federal Reserve nominal yield curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm) is a fitted off-the-run Treasury curve. The [committed extract](data/gsw.csv) has 7,035 dated rows, including 6,744 complete curves and 291 dates without yields. The [manifest](data/MANIFEST.md) identifies the source vintage, fields and hashes.

Continuously compounded zero yields in percent, rounded to four decimal places from the daily data.

| Observation | Date | 1Y | 10Y | 30Y |
|---|---|---:|---:|---:|
| First | 2000-01-03 | 6.1055 | 6.7992 | 6.4720 |
| Highest 10Y | 2000-01-12 | 6.1805 | 6.8682 | 6.5505 |
| Lowest 10Y | 2020-08-04 | 0.1335 | 0.5202 | 1.3765 |
| Last | 2026-12-18 | 4.7105 | 5.0185 | 5.5474 |

The historical exercise reprices the **same new 360-month FNMA pool** on each month's last available curve. Face is 100, dirty price 101.50, WAC 6.5%, investor coupon 6% and the refinancing spread 140 bp. These are scenario assumptions. Only the Treasury inputs are empirical. The last month ends at the extract cutoff.

| Curve date | Zero-OAS PV | OAS (bp) | Mean CPR | WAL (years) | OAD (years) | OAC (years²) |
|---|---:|---:|---:|---:|---:|---:|
| 2000-01-31 | 92.5054 | -142.63 | 9.51% | 10.24 | 5.32 | -116.79 |
| 2020-08-31 | 118.6251 | 494.38 | 18.36% | 3.56 | 3.26 | 1.97 |
| 2026-12-18 | 101.4687 | -0.62 | 11.28% | 7.45 | 4.70 | -131.84 |

In August 2020 the model projects faster refinancing and a shorter life than in January 2000. Holding the price fixed requires a larger spread to discount those cashflows. Convexity was negative on 316 of 324 dates with a 100 bp central bump. [All monthly outputs](benchmarks/results.json) include both shifted prices and the fitted price. Mean CPR is the unweighted average across projected months and paths.

## Run locally

```bash
cargo build --release --locked
target/release/mbsoas pool --curve data/gsw.csv --date 2026-12-18 --paths 256 --bump-bps 100
target/release/mbsoas pool --curve data/gsw.csv --date 2026-12-18 --model lmm --paths 64 --agency gnma2 --prepay rr
target/release/mbsoas cmo --curve data/gsw.csv --paths 128 --prices 55,25,20,0.75
target/release/mbsoas prepay --wam 360 --prepay psa --psa 1.5
target/release/mbsoas prepay --wam 180 --prepay fixed --cpr 0.08
target/release/mbsoas attribution --curve data/gsw.csv --spreads benchmarks/results.json --lags 6
```

- Supply a GSW CSV or a JSON array of objects with `Date` (YYYY-MM-DD) and `SVENY01` through `SVENY30` in percentage points. The reader accepts quoted CSV, the Fed preamble, JSON null and missing markers including NA and NaN. It requires both endpoint yields and interpolates missing interior knots linearly in zero rates. Extrapolation below one year and beyond 30 years is flat.
- `--date` selects exactly one curve. Omit it for the latest usable date. Seasonality starts the following calendar month. Without `--curve`, the CLI uses its original illustrative curve and a January start.
- CLI coupon, WAC, volatility, CPR and refinancing spreads are decimals. A PSA multiplier of 1.5 means 150% PSA. Agency choices are `fnma`, `fhlmc`, `fhlmc-pc`, `gnma1` and `gnma2`. The program discounts the additional payment delay on an actual/365 basis.
- The example CMO takes total dirty prices in PAC, support, Z and IO order. Without prices each tranche is valued at its own zero-spread PV. Use [CmoStructure](crates/mbsoas-core/src/cmo.rs) for custom sequential, PAC, support, Z, IO, PO, floater and inverse-floater priorities.
- [mbsoas-core](crates/mbsoas-core/src/lib.rs) uses only the Rust standard library and forbids unsafe code. The CLI package supplies CSV/JSON parsing and the regression dependencies.

## Same-host benchmark

Measured on 2026-12-31 UTC on an Apple M5 Max with 18 logical CPUs and 36 GiB RAM. Each engine ran one warm-up and nine timed iterations in-process. Both native engines used 18 workers, two valuation dates per work item. Rust used `-C target-cpu=native`, release level 3, fat LTO and one codegen unit. C used `clang -O3 -mcpu=native` and pthreads. Python used vectorized NumPy with SciPy Brent solves. Rscript was unavailable.

| Engine | Median ms | Reference time / Rust time | Mean OAS checksum (bp) | Max absolute error vs Rust |
|---|---:|---:|---:|---:|
| Rust | 78.926958 | 1.000x | 199.170059202839 | 0.000000e+00 |
| Clang C | 106.275000 | 1.346x | 199.170059202840 | 5.464074e-11 |
| NumPy / SciPy | 1356.955250 | 17.193x | 199.170059202839 | 2.083311e-11 |

The kernel processes 324 dates × 256 paths × 360 months × 3 curves = **89,579,520 path-months**. Timing includes worker launch, Hayre-style prepayment, amortization, discounting, spread calibration, bumped pricing, OAD, OAC, WAL, CPR and burnout. Rust uses a continued fraction for CPR conversion through 65% and a log1p/expm1 fallback above it. C and Python use log1p/expm1 directly.

All engines consume the same precomputed Hull-White paths and delay factors. File I/O, process startup, path generation, Z-spread, key-rate and tranche valuations, and regression are outside the timer. The runner compares ten outputs per date after timing, with a maximum absolute difference across engine pairs of 6.441070e-11 (Clang versus Python). The receipt includes raw times, tool versions, SHA-256 hashes and metric-level errors. This comparison measures a shared pricing kernel. It establishes no parity with commercial systems or independent rate simulators.

## Model and inference limits

The Hull-White run uses mean reversion 0.05, volatility 0.012 and digitally shifted antithetic Sobol draws with seed 42. Monthly OU transitions use conditional bridge discounting. Refinancing uses a semiannual 10-year par benchmark plus a spread. The logistic and Richard-Roll-style arctangent models include loan age, accumulated refinancing incentive and monthly turnover. The coefficients are assumptions without loan-level calibration. Defaults, loss severity, servicing advances and deal-specific triggers are outside the model.

The lognormal forward model requires positive initial forwards, including on bumped curves. It uses a normalized low-rank correlation projection. The PAC schedule scales the smaller monthly principal of two PSA boundary paths. Interest is paid in deal order, with funded Z interest diverted to principal. Residual interest and unpaid interest are not carried forward. Key-rate durations can sum to a different value from parallel duration at finite bump sizes.

The attribution command fits changes in model OAS to an intercept and changes in 1Y, 10Y and 30Y zero yields, all in basis points. It accepts a JSON `month_end` object keyed by consecutive observation dates with an `oas_bps` field per date. On 323 changes, the 10Y coefficient was -0.9211 with a six-lag Bartlett HAC standard error of 0.0413. This describes the fixed-price exercise. These errors do not measure Monte Carlo uncertainty or predict market spreads.

The SVD fit rejects rank deficiency and reports conditioning, leverage, HC0–HC3, HAC, [calendar-year cluster adjustments](https://jepusto.github.io/clubSandwich/reference/vcovCR.html) and a 999-draw Rademacher wild cluster bootstrap. CRV1 uses G/(G−1) on the covariance. CRV2 and CRV3 adjust each cluster's residuals by the inverse square root and inverse of its residual-maker block, respectively.

## Local verification

```bash
./scripts/verify.sh
```

The full gate targets Apple Silicon macOS with Rust, Clang, Xcode command line tools, Python and uv. It reproduces the legacy Mach-O kernel and synthetic fixture checks, runs release tests, reruns the empirical benchmark and checks the saved receipt and timing table. The large legacy fixture is regenerated locally if missing. Run `uv run --python 3.12 --with numpy==2.6.0 --with scipy==1.18.1 python benchmarks/run_benchmarks.py` to replace the receipt after a deliberate remeasurement. Update the table to match before verification.
