//! Valuation, Brent/Secant OAS & Z-spread root-finding, OAD, negative convexity (OAC),
//! and 10-bucket Key-Rate Durations (KRD) for Agency MBS pass-throughs and CMOs.

use crate::cmo::{compute_pac_schedule, run_cmo_waterfall, CmoStructure};
use crate::curve::{YieldCurve, KRD_TENORS};
use crate::error::{MbsError, Result};
use crate::prepay::{scheduled_payment_rate, simulate_pool_path, PoolSpec, PoolState};
use crate::rates::{simulate_rate_paths, McConfig, RateModel, RatePaths};

/// Summary valuation and interest-rate risk metrics for an Agency MBS pool or CMO tranche.
#[derive(Debug, Clone, PartialEq)]
pub struct RiskReport {
    /// Instrument identifier.
    pub name: String,
    /// Zero-OAS Monte Carlo present value at base yield curve.
    pub base_mc_pv: f64,
    /// Target market dirty price used for Z-spread and OAS calibration.
    pub market_price: f64,
    /// Deterministic Zero-Volatility Spread in basis points.
    pub z_spread_bps: f64,
    /// Monte Carlo Option-Adjusted Spread in basis points.
    pub oas_bps: f64,
    /// Option-Adjusted Duration (effective duration in years).
    pub oad: f64,
    /// Option-adjusted convexity in years squared.
    pub oac: f64,
    /// Expected Weighted Average Life in years.
    pub wal_years: f64,
    /// Average annualized CPR across simulated months and paths.
    pub mean_cpr: f64,
    /// Average burnout multiplier across simulated months and paths.
    pub mean_burnout: f64,
    /// 10-bucket Key-Rate Durations (`3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y`).
    pub krd: [f64; 10],
    /// Sum of the ten KRDs. Finite bumps leave a nonlinear residual versus OAD.
    pub krd_sum: f64,
}

/// Monthly average discounted cashflows, reusable across spread trials.
pub struct PoolProjection {
    delay_years: f64,
    monthly: Vec<f64>,
    /// Principal-weighted payment time in years.
    pub wal_years: f64,
    /// Arithmetic average CPR over months and paths.
    pub mean_cpr: f64,
    /// Arithmetic average burnout over months and paths.
    pub mean_burnout: f64,
}

impl PoolProjection {
    /// Price at a continuously compounded decimal spread.
    pub fn price_at_oas(&self, oas: f64) -> f64 {
        // The common monthly grid is a polynomial in the one-month spread factor.
        let step = (-oas / 12.0).exp();
        let pv = self
            .monthly
            .iter()
            .rev()
            .fold(0.0_f64, |v, &cf| v.mul_add(step, cf));
        pv * (-oas * (1.0 / 12.0 + self.delay_years)).exp()
    }

    /// Solve for the decimal spread at a dirty price in face units.
    pub fn spread(&self, price: f64) -> Result<f64> {
        if !price.is_finite() || price <= 0.0 {
            return Err(MbsError::InvalidInput(
                "positive finite price required".into(),
            ));
        }
        brent_solve(|s| self.price_at_oas(s) - price, -0.05, 0.20, 1e-15, 100)
    }
}

fn compute_delay_df(curve: &YieldCurve, n_months: usize, delay_years: f64) -> Vec<f64> {
    (0..n_months)
        .map(|m| {
            let t_cf = ((m + 1) as f64) / 12.0;
            let t_pay = t_cf + delay_years;
            curve.discount_factor(t_pay) / curve.discount_factor(t_cf).max(1e-300)
        })
        .collect()
}

/// Project a pool on month-major paths. Discount each path before averaging
/// to retain correlation between prepayments and rates.
pub fn project_pool(
    pool: &PoolSpec,
    paths: &RatePaths,
    curve: &YieldCurve,
) -> Result<PoolProjection> {
    pool.validate()?;
    let delay = compute_delay_df(curve, pool.wam, pool.agency.delay_years());
    project_with_delay(pool, paths, &delay)
}

/// Project on cached scenarios with month-specific delay factors P(t + delay)/P(t).
pub fn project_with_delay(
    pool: &PoolSpec,
    paths: &RatePaths,
    delay: &[f64],
) -> Result<PoolProjection> {
    pool.validate()?;
    let n = paths.n_paths;
    let months = pool.wam;
    if n == 0
        || delay.len() != months
        || delay.iter().any(|&df| !df.is_finite() || df <= 0.0)
        || paths.n_months < months
        || n.checked_mul(months).is_none_or(|len| {
            len > paths.refi_bench_rates.len() || len > paths.cum_short_rates.len()
        })
    {
        return Err(MbsError::InvalidInput(
            "invalid pool path dimensions".into(),
        ));
    }
    let delay_years = pool.agency.delay_years();
    let mut monthly = delay.to_vec();
    let mut wal = 0.0;
    let mut cpr = 0.0;
    let mut burn = 0.0;
    let mut states = vec![PoolState::new(pool); n];
    for (m, df) in monthly.iter_mut().enumerate() {
        let payment = scheduled_payment_rate(pool.wac / 12.0, months - m);
        let off = m * n;
        let mut pv = 0.0;
        let mut principal = 0.0;
        for ((state, &rate), &cum) in states
            .iter_mut()
            .zip(&paths.refi_bench_rates[off..off + n])
            .zip(&paths.cum_short_rates[off..off + n])
        {
            if !rate.is_finite() || !cum.is_finite() {
                return Err(MbsError::InvalidInput("non-finite path input".into()));
            }
            let row = state.step(pool, m, rate + pool.refi_spread, payment);
            pv += row.total_cashflow * (-cum).exp();
            principal += row.total_principal;
            cpr += row.cpr;
            burn += row.burnout;
        }
        *df *= pv / n as f64;
        if !df.is_finite() {
            return Err(MbsError::InvalidInput(
                "non-finite discounted cashflow".into(),
            ));
        }
        wal += principal * ((m + 1) as f64 / 12.0 + delay_years);
    }
    Ok(PoolProjection {
        delay_years,
        monthly,
        wal_years: wal / (pool.initial_balance * n as f64),
        mean_cpr: cpr / (months * n) as f64,
        mean_burnout: burn / (months * n) as f64,
    })
}

/// Robust Brent-Secant hybrid root-finder solving `f(x) = 0`.
pub fn brent_solve<F>(mut f: F, mut a: f64, mut b: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: FnMut(f64) -> f64,
{
    if !a.is_finite() || !b.is_finite() || a >= b || !tol.is_finite() || tol <= 0.0 || max_iter == 0
    {
        return Err(MbsError::InvalidInput(
            "invalid Brent bracket, tolerance or iteration limit".into(),
        ));
    }
    let mut eval = |x: f64| {
        let y = f(x);
        if y.is_finite() && x.is_finite() {
            Ok(y)
        } else {
            Err(MbsError::ConvergenceFailed(
                "non-finite root evaluation".into(),
            ))
        }
    };
    let mut fa = eval(a)?;
    let mut fb = eval(b)?;
    let unbracketed =
        |x: f64, y: f64| x != 0.0 && y != 0.0 && x.is_sign_positive() == y.is_sign_positive();

    // Auto-expand bracket monotonically if root is not yet straddled.
    let mut expand = 0;
    while unbracketed(fa, fb) && expand < 24 {
        let width = (b - a).abs().max(0.01);
        if fa.abs() < fb.abs() {
            a -= 1.6 * width;
            fa = eval(a)?;
        } else {
            b += 1.6 * width;
            fb = eval(b)?;
        }
        expand += 1;
    }

    if unbracketed(fa, fb) {
        return Err(MbsError::ConvergenceFailed(format!(
            "could not bracket root in [{a}, {b}] (fa={fa}, fb={fb})"
        )));
    }

    if fa.abs() < fb.abs() {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }

    let mut c = a;
    let mut fc = fa;
    let mut d = c;
    let mut mflag = true;

    for _ in 0..max_iter {
        if fb == 0.0 || (b - a).abs() <= tol {
            return Ok(b);
        }

        let mut s = if (fa - fc).abs() > 1e-15 && (fb - fc).abs() > 1e-15 {
            // Inverse quadratic interpolation
            a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
        } else {
            // Secant step
            b - fb * (b - a) / (fb - fa)
        };

        let cond1 = !(s > (3.0 * a + b) / 4.0 && s < b || s < (3.0 * a + b) / 4.0 && s > b);
        let cond2 = mflag && (s - b).abs() >= 0.5 * (b - c).abs();
        let cond3 = !mflag && (s - b).abs() >= 0.5 * (c - d).abs();
        let cond4 = mflag && (b - c).abs() < tol;
        let cond5 = !mflag && (c - d).abs() < tol;

        if cond1 || cond2 || cond3 || cond4 || cond5 {
            s = 0.5 * (a + b);
            mflag = true;
        } else {
            mflag = false;
        }

        let fs = eval(s)?;
        if fs == 0.0 {
            return Ok(s);
        }
        d = c;
        c = b;
        fc = fb;

        if !unbracketed(fa, fs) {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }

        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
    }

    if (b - a).abs() <= tol {
        Ok(b)
    } else {
        Err(MbsError::ConvergenceFailed(
            "Brent iteration limit reached".into(),
        ))
    }
}

/// Compute deterministic Z-spread (decimal) matching `market_price` on zero-volatility path.
pub fn solve_z_spread(pool: &PoolSpec, curve: &YieldCurve, market_price: f64) -> Result<f64> {
    pool.validate()?;
    if !market_price.is_finite() || market_price <= 0.0 {
        return Err(MbsError::InvalidInput(
            "market_price must be positive and finite".to_string(),
        ));
    }
    let delay_years = pool.agency.delay_years();
    let mut refi_rates = Vec::with_capacity(pool.wam);
    for m in 0..pool.wam {
        let t = (m as f64) / 12.0;
        refi_rates.push(curve.par_rate(t, 10.0) + pool.refi_spread);
    }
    let cfs = simulate_pool_path(pool, &refi_rates)?;

    let pv_fn = |z: f64| -> f64 {
        let mut pv = 0.0;
        for (m, row) in cfs.iter().enumerate() {
            let t_pay = ((m + 1) as f64) / 12.0 + delay_years;
            pv += row.total_cashflow * curve.discount_factor(t_pay) * (-z * t_pay).exp();
        }
        pv - market_price
    };

    brent_solve(pv_fn, -0.05, 0.20, 1e-12, 100)
}

/// Full Monte Carlo valuation & hedging analytics (`OAS`, `Z-spread`, `OAD`, `OAC`, `WAL`, `KRD`)
/// for an Agency MBS pass-through pool.
pub fn evaluate_pool_risk(
    pool: &PoolSpec,
    curve: &YieldCurve,
    rate_model: RateModel,
    mc_cfg: &McConfig,
    market_price: f64,
    bump_bps: f64,
) -> Result<RiskReport> {
    pool.validate()?;
    if !market_price.is_finite() || market_price <= 0.0 {
        return Err(MbsError::InvalidInput(
            "market_price must be finite and positive".to_string(),
        ));
    }
    if !(0.01..=200.0).contains(&bump_bps) {
        return Err(MbsError::InvalidInput(
            "bump_bps must be in [0.01, 200]".to_string(),
        ));
    }

    let dy = bump_bps * 1e-4;
    let project = |c: &YieldCurve| {
        project_pool(
            pool,
            &simulate_rate_paths(c, rate_model, pool.wam, mc_cfg)?,
            c,
        )
    };
    let base_cached = project(curve)?;
    let base_mc_pv = base_cached.price_at_oas(0.0);

    let z_spread = solve_z_spread(pool, curve, market_price)?;
    let oas = base_cached.spread(market_price)?;
    let p0 = base_cached.price_at_oas(oas);

    // Parallel up/down curve bumps using identical QMC/PRNG seed & Sobol draws (CRN).
    let up_curve = curve.shift_parallel(dy);
    let dn_curve = curve.shift_parallel(-dy);
    let p_up = project(&up_curve)?.price_at_oas(oas);
    let p_dn = project(&dn_curve)?.price_at_oas(oas);

    let oad = (p_dn - p_up) / (2.0 * p0 * dy);
    let oac = (p_dn + p_up - 2.0 * p0) / (p0 * dy * dy);

    // 10-bucket Key-Rate Durations
    let mut krd = [0.0_f64; 10];
    for (idx, krd_slot) in krd.iter_mut().enumerate().take(KRD_TENORS.len()) {
        let kc_up = curve.shift_key_rate(idx, dy)?;
        let kc_dn = curve.shift_key_rate(idx, -dy)?;
        let pv_u = project(&kc_up)?.price_at_oas(oas);
        let pv_d = project(&kc_dn)?.price_at_oas(oas);
        *krd_slot = (pv_d - pv_u) / (2.0 * p0 * dy);
    }
    let krd_sum: f64 = krd.iter().sum();

    Ok(RiskReport {
        name: "Pool".to_string(),
        base_mc_pv,
        market_price,
        z_spread_bps: z_spread * 1e4,
        oas_bps: oas * 1e4,
        oad,
        oac,
        wal_years: base_cached.wal_years,
        mean_cpr: base_cached.mean_cpr,
        mean_burnout: base_cached.mean_burnout,
        krd,
        krd_sum,
    })
}

/// Evaluate all tranches of a CMO deal under Monte Carlo rate paths.
///
/// `market_prices` aligns 1-to-1 with `cmo.tranches` (pass `None` to calibrate OAS at model zero-OAS PV).
pub fn evaluate_cmo_tranches(
    pool: &PoolSpec,
    cmo: &CmoStructure,
    curve: &YieldCurve,
    rate_model: RateModel,
    mc_cfg: &McConfig,
    market_prices: Option<&[f64]>,
    bump_bps: f64,
) -> Result<Vec<RiskReport>> {
    pool.validate()?;
    cmo.validate(pool)?;
    if !(0.01..=200.0).contains(&bump_bps) {
        return Err(MbsError::InvalidInput(
            "bump_bps must be in [0.01, 200]".to_string(),
        ));
    }
    if let Some(prices) = market_prices {
        if prices.len() != cmo.tranches.len() {
            return Err(MbsError::InvalidInput(
                "market_prices len must equal cmo.tranches len".to_string(),
            ));
        }
        for (idx, &pr) in prices.iter().enumerate() {
            if !pr.is_finite() || pr <= 0.0 {
                return Err(MbsError::InvalidInput(format!(
                    "market_prices[{idx}] must be finite and positive"
                )));
            }
        }
    }
    let dy = bump_bps * 1e-4;
    let delay_years = pool.agency.delay_years();
    let n_tr = cmo.tranches.len();

    let mut pac_schedules: Vec<Option<Vec<f64>>> = Vec::with_capacity(n_tr);
    for tr in &cmo.tranches {
        if let crate::cmo::CmoTrancheSpec::Pac {
            balance,
            lower_psa,
            upper_psa,
            ..
        } = tr
        {
            pac_schedules.push(Some(compute_pac_schedule(
                pool, *balance, *lower_psa, *upper_psa,
            )?));
        } else {
            pac_schedules.push(None);
        }
    }

    let simulate_tranche_caches =
        |target_curve: &YieldCurve| -> Result<(Vec<PoolProjection>, Vec<f64>, f64, f64)> {
            let paths = simulate_rate_paths(target_curve, rate_model, pool.wam, mc_cfg)?;
            let n_paths = paths.n_paths;
            let n_months = pool.wam.min(paths.n_months);
            let delay_df = compute_delay_df(target_curve, n_months, delay_years);
            let mut cfs_by_tr: Vec<Vec<f64>> = vec![vec![0.0_f64; n_months]; n_tr];
            let mut wal_num = vec![0.0_f64; n_tr];
            let mut prin_sum = vec![0.0_f64; n_tr];

            let mut path_refi = vec![0.0_f64; n_months];
            let mut path_short = vec![0.0_f64; n_months];
            let mut cpr_acc = 0.0_f64;
            let mut burn_acc = 0.0_f64;

            for p in 0..n_paths {
                for m in 0..n_months {
                    path_refi[m] = paths.refi_bench_rates[m * n_paths + p] + pool.refi_spread;
                    path_short[m] = paths.short_rates[m * n_paths + p];
                }
                let pcf = simulate_pool_path(pool, &path_refi)?;
                for row in &pcf {
                    cpr_acc += row.cpr;
                    burn_acc += row.burnout;
                }
                let cmo_cf = run_cmo_waterfall(pool, cmo, &pcf, &path_short, &pac_schedules)?;
                for (m, rates) in paths.cum_short_rates.chunks_exact(n_paths).enumerate() {
                    let t_pay = ((m + 1) as f64) / 12.0 + delay_years;
                    let disc = (-rates[p]).exp();
                    for ti in 0..n_tr {
                        cfs_by_tr[ti][m] += cmo_cf.cashflows[ti][m] * disc;
                        wal_num[ti] += cmo_cf.principals[ti][m] * t_pay;
                        prin_sum[ti] += cmo_cf.principals[ti][m];
                    }
                }
            }

            let mean_cpr = cpr_acc / ((n_months * n_paths) as f64);
            let mean_burnout = burn_acc / ((n_months * n_paths) as f64);

            let mut caches = Vec::with_capacity(n_tr);
            let mut wals = Vec::with_capacity(n_tr);
            for ti in 0..n_tr {
                for (pv, df) in cfs_by_tr[ti].iter_mut().zip(&delay_df) {
                    *pv *= df / n_paths as f64;
                }
                caches.push(PoolProjection {
                    delay_years,
                    monthly: std::mem::take(&mut cfs_by_tr[ti]),
                    wal_years: 0.0,
                    mean_cpr,
                    mean_burnout,
                });
                let wal = if prin_sum[ti] > 1e-12 {
                    wal_num[ti] / prin_sum[ti]
                } else {
                    0.0
                };
                wals.push(wal);
            }
            Ok((caches, wals, mean_cpr, mean_burnout))
        };

    let (base_caches, wals, mean_cpr, mean_burnout) = simulate_tranche_caches(curve)?;
    let (up_caches, _, _, _) = simulate_tranche_caches(&curve.shift_parallel(dy))?;
    let (dn_caches, _, _, _) = simulate_tranche_caches(&curve.shift_parallel(-dy))?;

    // Deterministic tranche cashflows for Z-spread
    let mut det_refi = Vec::with_capacity(pool.wam);
    let mut det_short = Vec::with_capacity(pool.wam);
    for m in 0..pool.wam {
        let t = (m as f64) / 12.0;
        det_refi.push(curve.par_rate(t, 10.0) + pool.refi_spread);
        det_short.push(curve.inst_forward(t));
    }
    let det_pcf = simulate_pool_path(pool, &det_refi)?;
    let det_cmo = run_cmo_waterfall(pool, cmo, &det_pcf, &det_short, &pac_schedules)?;

    let mut base_pvs = Vec::with_capacity(n_tr);
    let mut mkt_prices = Vec::with_capacity(n_tr);
    let mut oas_vec = Vec::with_capacity(n_tr);
    let mut z_vec = Vec::with_capacity(n_tr);
    let mut p0_vec = Vec::with_capacity(n_tr);
    let mut oad_vec = Vec::with_capacity(n_tr);
    let mut oac_vec = Vec::with_capacity(n_tr);

    for ti in 0..n_tr {
        let base_pv = base_caches[ti].price_at_oas(0.0);
        let mkt = market_prices.map_or(base_pv, |arr| arr[ti]);
        if !base_pv.is_finite() || base_pv <= 0.0 {
            return Err(MbsError::InvalidInput(format!(
                "tranche {ti} has no positive model PV"
            )));
        }
        let oas = if market_prices.is_none() {
            0.0
        } else {
            base_caches[ti].spread(mkt)?
        };
        let z_spread = brent_solve(
            |z| {
                let mut pv = 0.0;
                for m in 0..pool.wam {
                    let t_pay = ((m + 1) as f64) / 12.0 + delay_years;
                    pv += det_cmo.cashflows[ti][m]
                        * curve.discount_factor(t_pay)
                        * (-z * t_pay).exp();
                }
                pv - mkt
            },
            -0.05,
            0.25,
            1e-12,
            100,
        )?;

        let p0 = base_caches[ti].price_at_oas(oas);
        let pu = up_caches[ti].price_at_oas(oas);
        let pd = dn_caches[ti].price_at_oas(oas);
        let oad = (pd - pu) / (2.0 * p0 * dy);
        let oac = (pd + pu - 2.0 * p0) / (p0 * dy * dy);

        base_pvs.push(base_pv);
        mkt_prices.push(mkt);
        oas_vec.push(oas);
        z_vec.push(z_spread);
        p0_vec.push(p0);
        oad_vec.push(oad);
        oac_vec.push(oac);
    }

    // 10-bucket Key-Rate Durations per CMO tranche
    let mut krd_by_tr = vec![[0.0_f64; 10]; n_tr];
    for (idx, _) in KRD_TENORS.iter().enumerate() {
        let kc_up = curve.shift_key_rate(idx, dy)?;
        let kc_dn = curve.shift_key_rate(idx, -dy)?;
        let (k_up_caches, _, _, _) = simulate_tranche_caches(&kc_up)?;
        let (k_dn_caches, _, _, _) = simulate_tranche_caches(&kc_dn)?;
        for ti in 0..n_tr {
            let pv_u = k_up_caches[ti].price_at_oas(oas_vec[ti]);
            let pv_d = k_dn_caches[ti].price_at_oas(oas_vec[ti]);
            krd_by_tr[ti][idx] = (pv_d - pv_u) / (2.0 * p0_vec[ti] * dy);
        }
    }

    let mut reports = Vec::with_capacity(n_tr);
    for ti in 0..n_tr {
        let krd = krd_by_tr[ti];
        let krd_sum: f64 = krd.iter().sum();
        reports.push(RiskReport {
            name: cmo.tranches[ti].name().to_string(),
            base_mc_pv: base_pvs[ti],
            market_price: mkt_prices[ti],
            z_spread_bps: z_vec[ti] * 1e4,
            oas_bps: oas_vec[ti] * 1e4,
            oad: oad_vec[ti],
            oac: oac_vec[ti],
            wal_years: wals[ti],
            mean_cpr,
            mean_burnout,
            krd,
            krd_sum,
        });
    }

    Ok(reports)
}
