# Codebase ledger

## VERIFIED 2026-12-30 (New York)

The baseline was `3892cc1` on [deluair/mbsoas-rs](https://github.com/deluair/mbsoas-rs). That checkout had no ledger. The [benchmark receipt](../benchmarks/results.json) uses UTC, so its date is 2026-12-31.

| Area | Finding and resolution | Verification |
|---|---|---|
| Inputs | CLI pricing previously used a built-in curve. The [reader](../crates/mbsoas-cli/src/lib.rs) converts SVENY percentages once, requires valid dated endpoints and retains unavailable rows. | [Source and extract digests](../data/MANIFEST.md). On 2026-12-18, CSV and JSON produced identical CLI reports for three paths with one versus two workers under both rate models. An unavailable 2026-01-01 curve failed explicitly. |
| Rate paths | Both generators dropped the last odd antithetic path. Round pair counts up, shift Sobol coordinates by seed and use high bits to initialize direction numbers. Hull-White now integrates out the monthly OU bridge and caches affine bond terms. Lognormal forwards reject nonpositive starting values. | One-path zero-volatility OAS and Z-spread matched at CLI precision across all five agency settings. Release tests cover lattice fit, negative convexity, LMM and KRD. |
| Discounting | The former cache retained cashflows and rates for every spread trial and copied rates per tranche. [Valuation](../crates/mbsoas-core/src/valuation.rs) now reduces discounted cashflows by month before Horner evaluation. The root finder rejects nonfinite evaluations and iteration exhaustion. | Checked both error paths directly. The empirical gate checks fitted-price residuals and all engine pairs at 1e-10 absolute tolerance. |
| Prepayment | Stable level payments, exact terminal principal, age and calendar validation. The continued fraction uses the numerator and denominator recurrence through order 13. | Maximum absolute SMM difference from log1p/expm1 was 5.551115123125783e-17 over 1,000,001 evenly spaced CPRs from zero to one. |
| CMO | The cumulative minimum had made the upper PAC speed ineffective. Monthly boundary minima now constrain scheduled cash. Interest and Z diversions share the collateral interest budget. | Changing the upper speed from 300% to 200% PSA changed the schedule at unchanged 55 face. A 360-month reconciliation of the CLI structure at constant 6.4185% refinancing showed maximum excess distribution below 3e-16 face units. |
| Attribution | [SVD regression](../crates/mbsoas-cli/src/attribution.rs) uses year clusters and reports separate residual, leverage, HAC and bootstrap diagnostics. | Independent statsmodels 0.15.0 OLS, HC, HAC and cluster checks plus SciPy block matrix powers for CRV2 and CRV3 agreed within 3e-15 on the committed book, including coefficients and R². |
| Timing | The former generated-only comparison included process startup and unequal native thread counts. Historical timing uses common month-major inputs, identical worker counts and a separate in-process timer in each engine. | [Runner](../benchmarks/run_benchmarks.py) verifies month selection, per-date values, all nine samples, median ratios, digests and README benchmark rows. Legacy binary fixtures remain regression-only. |

## Open limits, 2026-12-30

- **High, empirical interpretation.** Treasury yields are observed inputs. No observed mortgage prices, loan-level performance or proprietary engine outputs were supplied. The measured spread series is a controlled repricing exercise.
- **Medium, model scope.** Primary mortgage spreads and prepayment coefficients are fixed. The lognormal model uses anchor-based correlation and a pseudorandom tail beyond the Sobol dimension budget. The CMO waterfall omits residual accounting, arrears and deal-specific triggers.
- **Medium, reproducibility.** The complete gate requires Apple Silicon macOS and exact numerical replay of the saved host receipt. Rscript was absent. The path generator is shared by the timed references.
