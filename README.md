# mbsoas-rs

High-speed Agency MBS/CMO path-dependent prepayment and Monte Carlo Option-Adjusted Spread (OAS) engine in Pure Rust (`std`-only, `#![forbid(unsafe_code)]`, zero external dependencies) paired with a standalone Apple Silicon ARM64+NEON Mach-O kernel (`16.25 KiB`, zero `libc`, zero `libm`).

Replaces Bloomberg OAS1/YieldBook/PolyPaths mortgage prepayment, stochastic rate simulation, Brent OAS, Z-spread, OAD, negative convexity (OAC), and 10-bucket Key-Rate Duration workflows with Class A numerical parity (`max_abs_diff = 2.30e-11`, `max_rel_diff = 1.05e-11`).

## Features & Analytics Surface

- **Path-Dependent Prepayment Models (`crates/mbsoas-core/src/prepay.rs`):**
  - **PSA Benchmarks (`0%`–`500%+` PSA)** & Fixed CPR with exact `SMM = 1 - (1 - CPR)^(1/12)` conversion and scheduled level-pay mortgage amortization.
  - **Richard & Roll (1989) Arctan** & **Hayre Logistic S-Curve** refinancing incentive (`CPR = min(cap, RI * AgeRamp * Burnout * Seasonality)`), 30-month seasoning ramp, path-dependent cumulative incentive & factor burnout tracking, and 12-month US housing-turnover seasonality multipliers.
  - **Agency Payment Delay Conventions:** FNMA/FHLMC (54 stated / 24 effective delay days), FHLMC Legacy PC (75 / 45 days), GNMA I (45 / 15 days), and GNMA II (50 / 20 days).
- **Stochastic Rate Models (`crates/mbsoas-core/src/rates.rs`):**
  - **1-Factor Hull-White** exact analytical & trinomial-calibrated curve-fitting short-rate simulation with closed-form `P(t, T | r_t)` 10Y benchmark mortgage rate projection.
  - **LIBOR Market Model (LMM)** lognormal forward-rate Monte Carlo over 360 monthly steps with Rebonato hump volatility, exponential correlation factorization, and predictor-corrector spot-measure log-Euler integration.
  - **Sobol QMC + Antithetic Variates** up to 1,111 dimensions via primitive GF(2) polynomials and multi-threaded `std::thread::scope` execution.
- **CMO Tranche Waterfalls (`crates/mbsoas-core/src/cmo.rs`):**
  - Sequential Pay (with Z-accrual tranches), Planned Amortization Class (PAC) PSA collar bands + Companion/Support tranches, IO/PO strips, and capped/floored Floater/Inverse Floater tranches.
- **OAS, Z-Spread, OAD, Negative Convexity & KRD (`crates/mbsoas-core/src/valuation.rs`):**
  - Brent/Secant root-finding for stochastic **OAS** and deterministic **Z-spread**, central-bump **OAD** and **OAC**, Weighted Average Life (**WAL**), and 10-bucket **Key-Rate Durations** (`3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y`) using partition-of-unity tent shifts (`sum(KRD) ≈ OAD`).
- **Apple Silicon ARM64+NEON Mach-O Kernel (`silicon/kernel_mbsoas.py`):**
  - Emits `build/silicon_mbsoas` (`16,635` bytes, `1,164` instructions, `130` 128-bit NEON `.2d` instructions including `fmla.2d`/`fmls.2d` and `movi.2d #0`, vectorized 2-wide `_exp_2d` and `_log_2d`, direct `svc #0x80` XNU syscalls, `CNTVCT_EL0` timing, empty `nm -u`, valid ad-hoc `LC_CODE_SIGNATURE`, NaN-safe `fcmp` branches).

## Measured Scale Benchmark (`mbsoas_scale`, Apple M5)

Workload: `1,024` stochastic Hull-White 1F paths x `360` monthly steps (`368,640` base + `737,280` bumped path-months, Hayre S-curve + burnout + seasoning + seasonality, Brent OAS root-finding, OAD, negative convexity OAC, and WAL; `benchmarks/results.json`):

| Engine | Threads | Median (ms) | Peak RSS (MiB) | Speedup vs Python | Speedup vs C `-O3` |
|---|---:|---:|---:|---:|---:|
| Pure Rust `std`-only (`mbsoas bench-bin`) | 10 (`std::thread::scope`) | 31.3663 | 18.984 | 6.85x | 2.72x |
| Raw ARM64+NEON Mach-O (`build/silicon_mbsoas`) | 1 | 57.9637 | 18.281 | 3.71x | 1.47x |
| C `-O3 -mcpu=native -lm` (`build/c_mbsoas`) | 1 | 85.353 | 12.781 | 2.52x | 1.00x |
| Python NumPy vectorized loop | 1 | 214.8399 | 46.125 | 1.00x | 0.40x |

- **Single-threaded Silicon vs C `-O3`:** `1.47x` faster than strict IEEE-754 `clang -O3 -mcpu=native -lm` (`57.9637 ms` vs `85.353 ms`).
- **Class A Numerical Parity (`mbsoas_scale`):** `max_abs_diff = 2.300e-11`, `max_rel_diff = 1.050e-11` across Silicon ARM64+NEON, C `-O3`, and Pure Rust.

## Usage

### Rust CLI

```bash
cargo build --release
./target/release/mbsoas bench-bin data/mbsoas_parity.bin
./target/release/mbsoas pool --wac 0.065 --coupon 0.060 --price 101.5 --wam 360 --agency fnma --prepay hayre --model hw --paths 256
./target/release/mbsoas pool --wac 0.065 --coupon 0.060 --price 101.5 --wam 360 --model lmm --paths 256
./target/release/mbsoas cmo --wac 0.065 --coupon 0.060 --wam 180 --model hw --paths 128
./target/release/mbsoas prepay --wac 0.06 --coupon 0.055 --wam 360 --prepay psa --psa 1.5
```

### Local Verification

```bash
./scripts/verify.sh
```
