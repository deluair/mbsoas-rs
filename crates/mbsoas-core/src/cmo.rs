//! Agency CMO (Collateralized Mortgage Obligation) tranche waterfall engine:
//! Sequential Pay (with Z-accrual), PAC/Support collar bands, IO/PO strips, and Floater/Inverse Floater.

use crate::error::{MbsError, Result};
use crate::prepay::{simulate_pool_path, PoolMonthCashflow, PoolSpec, PrepayModel};

/// Specification of a single CMO tranche backed by an Agency MBS pool.
#[derive(Debug, Clone, PartialEq)]
pub enum CmoTrancheSpec {
    /// Sequential-pay tranche (or Z-accrual tranche when `is_z_accrual = true`).
    Sequential {
        /// Tranche identifier (e.g., `"A1"`, `"A2"`, `"Z"`).
        name: String,
        /// Initial principal face balance.
        balance: f64,
        /// Annualized coupon rate (decimal).
        coupon: f64,
        /// If true, accrues interest to its own balance until prior principal tranches retire.
        is_z_accrual: bool,
    },
    /// Planned Amortization Class (PAC) tranche protected by PSA collar `[lower_psa, upper_psa]`.
    Pac {
        /// Tranche identifier.
        name: String,
        /// Initial principal face balance.
        balance: f64,
        /// Annualized coupon rate (decimal).
        coupon: f64,
        /// Lower PSA collar multiplier (e.g. `1.0` = 100% PSA).
        lower_psa: f64,
        /// Upper PSA collar multiplier (e.g. `3.0` = 300% PSA).
        upper_psa: f64,
    },
    /// Companion / Support tranche absorbing prepayment volatility around PAC tranches.
    Support {
        /// Tranche identifier.
        name: String,
        /// Initial principal face balance.
        balance: f64,
        /// Annualized coupon rate (decimal).
        coupon: f64,
    },
    /// Interest-Only (IO) strip receiving `coupon_strip` on `notional_share` of remaining pool balance.
    Io {
        /// Tranche identifier.
        name: String,
        /// Share of pool notional (`0..=1`).
        notional_share: f64,
        /// Annualized IO strip coupon rate (decimal).
        coupon_strip: f64,
    },
    /// Principal-Only (PO) strip receiving principal cashflows without coupon interest.
    Po {
        /// Tranche identifier.
        name: String,
        /// Initial principal face balance.
        balance: f64,
    },
    /// Floating-rate tranche: `coupon = clamp(multiplier * short_rate + spread, floor, cap)`.
    Floater {
        /// Tranche identifier.
        name: String,
        /// Initial principal face balance.
        balance: f64,
        /// Spread over index rate (decimal).
        spread: f64,
        /// Index multiplier (typically `1.0`).
        multiplier: f64,
        /// Maximum coupon cap (decimal).
        cap: f64,
        /// Minimum coupon floor (decimal).
        floor: f64,
    },
    /// Inverse floating-rate tranche: `coupon = clamp(max_coupon - multiplier * short_rate, floor, max_coupon)`.
    InverseFloater {
        /// Tranche identifier.
        name: String,
        /// Initial principal face balance.
        balance: f64,
        /// Maximum coupon at zero short rate (decimal).
        max_coupon: f64,
        /// Inverse leverage multiplier on short rate.
        multiplier: f64,
        /// Minimum coupon floor (decimal).
        floor: f64,
    },
}

impl CmoTrancheSpec {
    /// Tranche name.
    pub fn name(&self) -> &str {
        match self {
            Self::Sequential { name, .. }
            | Self::Pac { name, .. }
            | Self::Support { name, .. }
            | Self::Io { name, .. }
            | Self::Po { name, .. }
            | Self::Floater { name, .. }
            | Self::InverseFloater { name, .. } => name,
        }
    }

    /// Principal face balance (`0.0` for IO notional strips).
    pub fn principal_balance(&self) -> f64 {
        match self {
            Self::Sequential { balance, .. }
            | Self::Pac { balance, .. }
            | Self::Support { balance, .. }
            | Self::Po { balance, .. }
            | Self::Floater { balance, .. }
            | Self::InverseFloater { balance, .. } => *balance,
            Self::Io { .. } => 0.0,
        }
    }
}

/// Complete CMO deal structure backed by an Agency MBS pool.
#[derive(Debug, Clone, PartialEq)]
pub struct CmoStructure {
    /// Ordered list of tranches defining waterfall priority.
    pub tranches: Vec<CmoTrancheSpec>,
}

impl CmoStructure {
    /// Validate tranche balances against collateral pool face balance.
    pub fn validate(&self, pool: &PoolSpec) -> Result<()> {
        if self.tranches.is_empty() {
            return Err(MbsError::InvalidInput(
                "CMO structure must contain at least one tranche".to_string(),
            ));
        }
        let mut total_prin = 0.0;
        for tr in &self.tranches {
            let bal = tr.principal_balance();
            if !bal.is_finite() || bal < 0.0 {
                return Err(MbsError::InvalidInput(format!(
                    "tranche {} has invalid balance",
                    tr.name()
                )));
            }
            match tr {
                CmoTrancheSpec::Sequential { coupon, .. }
                | CmoTrancheSpec::Support { coupon, .. } => {
                    if !coupon.is_finite() || *coupon < 0.0 {
                        return Err(MbsError::InvalidInput(format!(
                            "tranche {} has invalid coupon",
                            tr.name()
                        )));
                    }
                }
                CmoTrancheSpec::Pac {
                    coupon,
                    lower_psa,
                    upper_psa,
                    ..
                } => {
                    if !coupon.is_finite()
                        || *coupon < 0.0
                        || !lower_psa.is_finite()
                        || !upper_psa.is_finite()
                        || *lower_psa < 0.0
                        || *upper_psa < *lower_psa
                    {
                        return Err(MbsError::InvalidInput(format!(
                            "PAC tranche {} has invalid coupon or PSA collar [{lower_psa}, {upper_psa}]",
                            tr.name()
                        )));
                    }
                }
                CmoTrancheSpec::Io {
                    notional_share,
                    coupon_strip,
                    ..
                } => {
                    if !notional_share.is_finite()
                        || *notional_share < 0.0
                        || *notional_share > 1.0
                        || !coupon_strip.is_finite()
                        || *coupon_strip < 0.0
                    {
                        return Err(MbsError::InvalidInput(format!(
                            "IO tranche {} has invalid notional_share or coupon_strip",
                            tr.name()
                        )));
                    }
                }
                CmoTrancheSpec::Po { .. } => {}
                CmoTrancheSpec::Floater {
                    spread,
                    multiplier,
                    cap,
                    floor,
                    ..
                } => {
                    if !spread.is_finite()
                        || !multiplier.is_finite()
                        || !cap.is_finite()
                        || !floor.is_finite()
                        || *cap < *floor
                    {
                        return Err(MbsError::InvalidInput(format!(
                            "Floater tranche {} has invalid rate/cap/floor bounds",
                            tr.name()
                        )));
                    }
                }
                CmoTrancheSpec::InverseFloater {
                    max_coupon,
                    multiplier,
                    floor,
                    ..
                } => {
                    if !max_coupon.is_finite()
                        || !multiplier.is_finite()
                        || !floor.is_finite()
                        || *max_coupon < *floor
                    {
                        return Err(MbsError::InvalidInput(format!(
                            "InverseFloater tranche {} has invalid coupon/floor bounds",
                            tr.name()
                        )));
                    }
                }
            }
            total_prin += bal;
        }
        if (total_prin - pool.initial_balance).abs() > 1e-4 {
            return Err(MbsError::InvalidInput(format!(
                "CMO tranche principal sum {total_prin:.6} != pool initial_balance {:.6}",
                pool.initial_balance
            )));
        }
        Ok(())
    }
}

/// Monthly tranche cashflow arrays over a single path (`[tranche][month]`).
#[derive(Debug, Clone)]
pub struct CmoPathCashflows {
    /// Tranche total cashflow (`principal + interest`) `[tranche][month]`.
    pub cashflows: Vec<Vec<f64>>,
    /// Tranche principal payments `[tranche][month]`.
    pub principals: Vec<Vec<f64>>,
}

/// Precompute PAC minimum-balance scheduled principal bands per month for a given PAC tranche.
pub fn compute_pac_schedule(
    pool: &PoolSpec,
    pac_balance: f64,
    lower_psa: f64,
    upper_psa: f64,
) -> Result<Vec<f64>> {
    pool.validate()?;
    if !pac_balance.is_finite() || pac_balance <= 0.0 || lower_psa > upper_psa {
        return Err(MbsError::InvalidInput(
            "invalid PAC balance or collar".into(),
        ));
    }
    let mut low_pool = pool.clone();
    low_pool.prepay_model = PrepayModel::Psa {
        multiplier: lower_psa,
    };
    let mut high_pool = pool.clone();
    high_pool.prepay_model = PrepayModel::Psa {
        multiplier: upper_psa,
    };
    let flat_rates = vec![pool.wac; pool.wam];
    let cf_low = simulate_pool_path(&low_pool, &flat_rates)?;
    let cf_high = simulate_pool_path(&high_pool, &flat_rates)?;

    // Both boundary paths must be able to fund each scheduled installment.
    let mut raw_sched: Vec<_> = cf_low
        .iter()
        .zip(&cf_high)
        .map(|(lo, hi)| lo.total_principal.min(hi.total_principal))
        .collect();
    let capacity: f64 = raw_sched.iter().sum();
    if pac_balance > capacity + 1e-10 {
        return Err(MbsError::InvalidInput(format!(
            "PAC balance exceeds collar capacity {capacity}"
        )));
    }
    for v in &mut raw_sched {
        *v *= pac_balance / capacity;
    }
    Ok(raw_sched)
}

/// Route a single path of pool cashflows and short rates through the CMO waterfall.
pub fn run_cmo_waterfall(
    pool: &PoolSpec,
    cmo: &CmoStructure,
    pool_cfs: &[PoolMonthCashflow],
    short_rates: &[f64],
    pac_schedules: &[Option<Vec<f64>>],
) -> Result<CmoPathCashflows> {
    let n_tr = cmo.tranches.len();
    let n_m = pool_cfs.len();
    if short_rates.len() < n_m {
        return Err(MbsError::InvalidInput(
            "short_rates shorter than pool cashflows".to_string(),
        ));
    }

    cmo.validate(pool)?;
    if short_rates[..n_m].iter().any(|v| !v.is_finite()) {
        return Err(MbsError::InvalidInput(
            "non-finite waterfall short rate".into(),
        ));
    }
    for (i, tr) in cmo.tranches.iter().enumerate() {
        if matches!(tr, CmoTrancheSpec::Pac { .. })
            && !pac_schedules
                .get(i)
                .and_then(Option::as_ref)
                .is_some_and(|s| {
                    s.len() >= n_m && s[..n_m].iter().all(|v| v.is_finite() && *v >= 0.0)
                })
        {
            return Err(MbsError::InvalidInput(
                "missing or invalid PAC schedule".into(),
            ));
        }
    }
    let mut balances: Vec<f64> = cmo.tranches.iter().map(|t| t.principal_balance()).collect();
    let mut cashflows = vec![vec![0.0_f64; n_m]; n_tr];
    let mut principals = vec![vec![0.0_f64; n_m]; n_tr];

    for t in 0..n_m {
        let pcf = &pool_cfs[t];
        let r_m = short_rates[t].max(0.0);
        let mut avail_prin = pcf.total_principal;

        // Interest is funded in deal order. Divert only funded Z interest to principal.
        let mut available_interest = pcf.interest;
        for (i, tr) in cmo.tranches.iter().enumerate() {
            if let CmoTrancheSpec::Sequential {
                coupon,
                is_z_accrual: true,
                ..
            } = tr
            {
                if balances[..i].iter().any(|&b| b > 1e-10) {
                    let diverted = (balances[i] * coupon / 12.0).min(available_interest);
                    available_interest -= diverted;
                    balances[i] += diverted;
                    avail_prin += diverted;
                    continue;
                }
            }
            let beg_bal = balances[i];
            let tr_int = match tr {
                CmoTrancheSpec::Sequential { coupon, .. }
                | CmoTrancheSpec::Pac { coupon, .. }
                | CmoTrancheSpec::Support { coupon, .. } => beg_bal * (*coupon / 12.0),
                CmoTrancheSpec::Io {
                    notional_share,
                    coupon_strip,
                    ..
                } => pcf.beginning_balance * (*notional_share) * (*coupon_strip / 12.0),
                CmoTrancheSpec::Po { .. } => 0.0,
                CmoTrancheSpec::Floater {
                    spread,
                    multiplier,
                    cap,
                    floor,
                    ..
                } => {
                    let cpn = (multiplier * r_m + spread).clamp(*floor, *cap);
                    beg_bal * (cpn / 12.0)
                }
                CmoTrancheSpec::InverseFloater {
                    max_coupon,
                    multiplier,
                    floor,
                    ..
                } => {
                    let cpn = (max_coupon - multiplier * r_m).clamp(*floor, *max_coupon);
                    beg_bal * (cpn / 12.0)
                }
            };
            let paid = tr_int.max(0.0).min(available_interest);
            available_interest -= paid;
            cashflows[i][t] += paid;
        }

        // Principal distribution pass 1: PAC tranches up to scheduled PAC target.
        for (i, tr) in cmo.tranches.iter().enumerate() {
            if let CmoTrancheSpec::Pac { .. } = tr {
                if balances[i] > 1e-12 && avail_prin > 1e-12 {
                    let sched = pac_schedules
                        .get(i)
                        .and_then(|opt| opt.as_ref())
                        .and_then(|vec| vec.get(t))
                        .copied()
                        .unwrap_or(0.0);
                    let pay = sched.min(balances[i]).min(avail_prin);
                    balances[i] -= pay;
                    avail_prin -= pay;
                    principals[i][t] += pay;
                    cashflows[i][t] += pay;
                }
            }
        }

        // Principal distribution pass 2: Support tranches absorb excess principal before breaking PACs.
        for (i, tr) in cmo.tranches.iter().enumerate() {
            if let CmoTrancheSpec::Support { .. } = tr {
                if balances[i] > 1e-12 && avail_prin > 1e-12 {
                    let pay = balances[i].min(avail_prin);
                    balances[i] -= pay;
                    avail_prin -= pay;
                    principals[i][t] += pay;
                    cashflows[i][t] += pay;
                }
            }
        }

        // Principal distribution pass 3: Sequential / PO / Floater / InverseFloater / leftover PACs in order.
        for (i, tr) in cmo.tranches.iter().enumerate() {
            if avail_prin <= 1e-12 {
                break;
            }
            match tr {
                CmoTrancheSpec::Io { .. } => {}
                _ => {
                    if balances[i] > 1e-12 {
                        let pay = balances[i].min(avail_prin);
                        balances[i] -= pay;
                        avail_prin -= pay;
                        principals[i][t] += pay;
                        cashflows[i][t] += pay;
                    }
                }
            }
        }
    }

    Ok(CmoPathCashflows {
        cashflows,
        principals,
    })
}
